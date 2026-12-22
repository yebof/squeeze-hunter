"""The one reserve-before / settle-after wrapper for every agent LLM call
(spec 2026-12-12 §5.6, §8). `run_tool_loop` drives a stateless Responses tool
loop; `structured_call` is the same per-call machinery with no tools. Every
model call is reserved at its worst-case estimate first (so the session and
monthly caps are checked before each turn), settled at its actual cost after,
and written as one `agent_calls` row. A call that does not complete keeps its
reservation as spend."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime
from typing import Any, Literal, Protocol

import httpx
import openai

from squeeze_hunter.agents.evidence import answer_schema
from squeeze_hunter.agents.prompts import prompt_hash
from squeeze_hunter.agents.tools import ToolLedger
from squeeze_hunter.budget.ledger import (
    BudgetLedger,
    Reservation,
    estimate_input_tokens,
    llm_worst_case_usd,
    settle_cost_usd,
)
from squeeze_hunter.llm import openai_client
from squeeze_hunter.llm.client import LLMClient, LLMRequest, LLMResponse
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.records import RecordStore

log = get_logger("llm.tool_loop")

Status = Literal["ok", "truncated", "refused", "invalid_output", "budget", "tool_limit", "error"]
TOOL_LIMIT_MESSAGE = "tool_call_limit_reached; write the final report now"


@dataclass(frozen=True)
class ToolLoopResult:
    output: dict[str, Any] | None
    status: Status
    tool_ledger: ToolLedger


class Tools(Protocol):
    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]: ...


def _is_transient(e: BaseException) -> bool:
    return openai_client.is_transient_error(e) or isinstance(
        e, httpx.HTTPError | TimeoutError | OSError | ConnectionError
    )


@dataclass
class _Ctx:
    client: LLMClient
    ledger: BudgetLedger
    namespace: str
    session: date
    records: RecordStore
    run_id: str
    loop_id: str
    seq: int = 0


@dataclass(frozen=True)
class _Done:
    resp: LLMResponse
    reserved_usd: float
    cost_usd: float
    latency_ms: int


def _record_call(
    ctx: _Ctx,
    req: LLMRequest,
    *,
    status: str,
    resp: LLMResponse | None,
    reserved_usd: float,
    cost_usd: float,
    latency_ms: int,
    error: str = "",
) -> None:
    usage = resp.usage if resp is not None else None
    ctx.records.write(
        "agent_calls",
        ctx.session,
        [
            {
                "run_id": ctx.run_id,
                "loop_id": ctx.loop_id,
                "call_seq": ctx.seq,
                "stage": req.stage,
                "model": req.model,
                "response_model": resp.model if resp is not None else "",
                "prompt_hash": prompt_hash(req.system),
                "request_json": json.dumps(asdict(req), default=str),
                "response_json": json.dumps(asdict(resp), default=str) if resp else "",
                "stop_reason": resp.stop_reason if resp is not None else "",
                "status": status,
                "error": error,
                "input_tokens": usage.input_tokens if usage else 0,
                "output_tokens": usage.output_tokens if usage else 0,
                "cache_creation_input_tokens": usage.cache_creation_input_tokens if usage else 0,
                "cache_read_input_tokens": usage.cache_read_input_tokens if usage else 0,
                "reasoning_tokens": usage.reasoning_tokens if usage else 0,
                "usage_reported": bool(usage.reported) if usage else False,
                "reserved_usd": float(reserved_usd),
                "cost_usd": float(cost_usd),
                "over_reservation_usd": max(float(cost_usd) - float(reserved_usd), 0.0),
                "latency_ms": int(latency_ms),
                "request_id": (resp.request_id or "") if resp is not None else "",
                "input_transformations_json": json.dumps(
                    resp.input_transformations if resp is not None else [], default=str
                ),
                "ts": datetime.now(UTC),
            }
        ],
        dedup_keys=["run_id", "loop_id", "call_seq"],
    )


async def _call_once(
    ctx: _Ctx, req: LLMRequest, *, reservation: Reservation | None = None
) -> _Done | Status:
    """Reserve (unless a hold is given), send, settle. Returns the completed
    call, or `budget` / `error`. A non-transient error propagates after its
    reservation is kept."""
    if reservation is None:
        usd = llm_worst_case_usd(
            req.model, estimate_input_tokens(req), req.max_tokens, ctx.ledger.cfg.prices
        )
        res = await ctx.ledger.reserve(
            kind="llm", namespace=ctx.namespace, session=ctx.session, stage=req.stage, usd=usd
        )
        if res is None:
            log.warning("llm_call_refused_by_budget", stage=req.stage, usd=usd)
            return "budget"
    else:
        res = reservation
    ctx.seq += 1
    t0 = time.monotonic()
    try:
        resp = await ctx.client.create(req)
    except BaseException as e:  # re-raised below unless transient: never swallows bugs
        # A request the provider refused was never worked on; whatever else went
        # wrong may have been billed at the other end.
        refused = isinstance(e, openai.RateLimitError)
        if refused:
            detail = {"reason": type(e).__name__}
            await asyncio.shield(ctx.ledger.settle(res, actual_usd=0.0, detail=detail))
        else:
            await asyncio.shield(ctx.ledger.keep_reserved(res, reason=type(e).__name__))
        _record_call(
            ctx,
            req,
            status="error",
            resp=None,
            reserved_usd=res.usd,
            cost_usd=0.0 if refused else res.usd,
            latency_ms=int((time.monotonic() - t0) * 1000),
            error=type(e).__name__,
        )
        if isinstance(e, Exception) and _is_transient(e):
            log.warning("llm_call_transient_error", stage=req.stage, err=repr(e))
            return "error"
        raise
    latency = int((time.monotonic() - t0) * 1000)
    cost = settle_cost_usd(req.model, resp, ctx.ledger.cfg.prices, reserved_usd=res.usd)
    await ctx.ledger.settle(
        res,
        actual_usd=cost,
        detail={"model": resp.model, "request_id": resp.request_id, "stage": req.stage},
    )
    return _Done(resp=resp, reserved_usd=res.usd, cost_usd=cost, latency_ms=latency)


def _final_answer(resp: LLMResponse) -> tuple[Status, dict[str, Any] | None]:
    """Map a non-tool response to a status; only `text` blocks are parsed."""
    if resp.stop_reason == "refusal":
        return "refused", None
    if resp.stop_reason == "max_tokens":
        return "truncated", None
    if resp.stop_reason != "end_turn":
        return "error", None
    texts = [b for b in resp.content if b.get("type") == "text"]
    if not texts:
        return "invalid_output", None
    try:
        out = json.loads(texts[-1].get("text", ""))
    except (json.JSONDecodeError, TypeError):
        return "invalid_output", None
    if not isinstance(out, dict):
        return "invalid_output", None
    return "ok", out


def _record_done(ctx: _Ctx, req: LLMRequest, done: _Done, status: str) -> None:
    _record_call(
        ctx,
        req,
        status=status,
        resp=done.resp,
        reserved_usd=done.reserved_usd,
        cost_usd=done.cost_usd,
        latency_ms=done.latency_ms,
    )


async def structured_call(
    client: LLMClient,
    ledger: BudgetLedger,
    request: LLMRequest,
    *,
    namespace: str,
    session: date,
    records: RecordStore,
    run_id: str,
    reservation: Reservation | None = None,
) -> ToolLoopResult:
    """One call with no tools. With `reservation`, no new reservation is taken
    and no cap check runs: the call settles against that hold, booking the
    actual cost in full even above it."""
    tool_ledger = ToolLedger()
    ctx = _Ctx(client, ledger, namespace, session, records, run_id, tool_ledger.loop_id)
    done = await _call_once(ctx, request, reservation=reservation)
    if not isinstance(done, _Done):
        return ToolLoopResult(None, done, tool_ledger)
    if done.resp.stop_reason == "tool_use":
        status, output = "invalid_output", None
    else:
        status, output = _final_answer(done.resp)
    _record_done(ctx, request, done, status)
    return ToolLoopResult(output, status, tool_ledger)


async def run_tool_loop(
    client: LLMClient,
    ledger: BudgetLedger,
    request: LLMRequest,
    tools: Tools,
    *,
    max_tool_calls: int,
    namespace: str,
    session: date,
    records: RecordStore,
    run_id: str,
    evidence_ticker: str | None = None,
    reminder: Callable[[ToolLedger, dict[str, Any] | None], str | None] | None = None,
    owed: Callable[[ToolLedger, str, dict[str, Any]], bool] | None = None,
    max_turns: int | None = None,
) -> ToolLoopResult:
    """`reminder` gets the calls and the last answer, if there was one, and may
    name what is still missing. A model that answers without it is told once and
    may go on; the caller judges the second answer. A call that
    is `owed` does not count against `max_tool_calls`, and the model can make
    calls as long as something is missing.

    With `evidence_ticker`, each turn's output schema offers post evidence
    only for posts get_social_evidence returned for that ticker so far."""
    tool_ledger = ToolLedger()
    ctx = _Ctx(client, ledger, namespace, session, records, run_id, tool_ledger.loop_id)
    messages: list[dict[str, Any]] = list(request.messages)
    n_tools = 0
    reminded = False
    output: dict[str, Any] | None = None
    for _ in range(max_turns if max_turns is not None else max_tool_calls + 3):
        missing = reminder(tool_ledger, output) if reminder is not None else None
        capped = n_tools >= max_tool_calls and missing is None
        schema = request.output_schema
        if evidence_ticker is not None and schema is not None:
            schema = answer_schema(schema, tool_ledger, evidence_ticker)
        req = replace(
            request,
            messages=list(messages),
            tool_choice="none" if capped else request.tool_choice,
            output_schema=schema,
        )
        done = await _call_once(ctx, req)
        if not isinstance(done, _Done):
            return ToolLoopResult(None, done, tool_ledger)
        resp = done.resp
        if resp.stop_reason != "tool_use":
            status, output = _final_answer(resp)
            _record_done(ctx, req, done, status)
            if status == "ok" and reminder is not None:
                missing = reminder(tool_ledger, output)
            if status == "ok" and missing is not None and not reminded:
                reminded = True
                messages.append({"role": "assistant", "content": resp.content})
                messages.append({"role": "user", "content": missing})
                continue
            return ToolLoopResult(output, status, tool_ledger)
        uses = [b for b in resp.content if b.get("type") == "tool_use"]
        if not uses:
            _record_done(ctx, req, done, "invalid_output")
            return ToolLoopResult(None, "invalid_output", tool_ledger)
        if capped:
            _record_done(ctx, req, done, "tool_limit")
            return ToolLoopResult(None, "tool_limit", tool_ledger)
        # The assistant turn goes back unchanged: reasoning, commentary and raw
        # items are replayed byte-identical by the adapter.
        messages.append({"role": "assistant", "content": resp.content})
        results: list[dict[str, Any]] = []
        tool_rows: list[dict[str, Any]] = []
        for block in uses:
            args = block.get("input")
            free = owed is not None and owed(
                tool_ledger, str(block.get("name")), args if isinstance(args, dict) else {}
            )
            if n_tools >= max_tool_calls and not free:
                result: dict[str, Any] = {"error": TOOL_LIMIT_MESSAGE}
            else:
                raw = await tools.call(
                    str(block.get("name")), args if isinstance(args, dict) else {}
                )
                rec = tool_ledger.add(
                    str(block.get("name")),
                    args if isinstance(args, dict) else {},
                    raw,
                    str(block.get("id", "")),
                )
                result = rec.result
                n_tools += not free
                tool_rows.append(
                    {
                        "run_id": run_id,
                        "loop_id": tool_ledger.loop_id,
                        "call_id": rec.call_id,
                        "tool_use_id": rec.tool_use_id,
                        "name": rec.name,
                        "args_json": json.dumps(rec.args, default=str, sort_keys=True),
                        "result_json": json.dumps(rec.result, default=str, sort_keys=True),
                        "ts": datetime.now(UTC),
                    }
                )
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.get("id"),
                    "content": json.dumps(result, default=str),
                    "is_error": "error" in result,
                }
            )
        messages.append({"role": "user", "content": results})
        _record_done(ctx, req, done, "ok")
        records.write("agent_tool_calls", session, tool_rows, dedup_keys=["loop_id", "call_id"])
    return ToolLoopResult(None, "tool_limit", tool_ledger)
