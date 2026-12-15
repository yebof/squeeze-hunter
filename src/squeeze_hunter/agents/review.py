"""Position review (spec 2026-12-12 §5.8): one `gpt-6.1-sol` tool loop per
held agent position. A review that passes the evidence check is applied in
full; one that fails is still honoured when it reduces risk (trim or exit) but
never refreshes conviction; a failed hold changes nothing. A position with no
committed review for `max_stale_sessions` sessions is trimmed."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

import pydantic

from squeeze_hunter.agents.evidence import check_review
from squeeze_hunter.agents.prompts import data_block, load_prompt
from squeeze_hunter.agents.research import report_session
from squeeze_hunter.agents.schemas import (
    PositionReview,
    PositionReviewDraft,
    ResearchReport,
    api_schema,
)
from squeeze_hunter.agents.tools import ResearchTools
from squeeze_hunter.agents.universe import sessions_after
from squeeze_hunter.budget.ledger import BudgetLedger
from squeeze_hunter.config import Settings
from squeeze_hunter.decision.source import PositionAction
from squeeze_hunter.llm.client import LLMClient, LLMRequest
from squeeze_hunter.llm.tool_loop import run_tool_loop
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.records import RecordStore

log = get_logger("agents.review")

_POSITION_FIELDS = (
    "qty",
    "entry_price",
    "peak_price",
    "entry_score",
    "current_score",
    "bars_held",
    "setup_type",
    "agent_stop_price",
    "horizon_sessions",
)
_RISK_REDUCING = frozenset({"trim", "exit"})


@dataclass(frozen=True)
class ReviewOutcome:
    ticker: str
    status: str
    review: PositionReview | None
    evidence_ok: bool
    committed: bool
    action: Literal["hold", "trim", "exit"] | None
    refresh_conviction: float | None
    reason: str | None


def load_report(records: RecordStore, report_id: str) -> ResearchReport | None:
    """The accepted report behind a position, or None when it cannot be found."""
    session = report_session(report_id)
    if session is None:
        return None
    df = records.read("agent_reports", session)
    if df.empty or "report_id" not in df.columns:
        return None
    rows = df[(df["report_id"] == report_id) & (df["status"] == "accepted")]
    if rows.empty or not rows.iloc[-1]["report_json"]:
        return None
    return ResearchReport.model_validate_json(rows.iloc[-1]["report_json"])


def build_review_request(
    tools: ResearchTools,
    *,
    ticker: str,
    meta: Mapping[str, Any],
    original: ResearchReport | None,
    session: date,
    settings: Settings,
) -> LLMRequest:
    cfg = settings.agents
    return LLMRequest(
        stage="review",
        model=cfg.models.review,
        system=load_prompt("review"),
        messages=[
            {
                "role": "user",
                "content": data_block(
                    {
                        "ticker": ticker,
                        "position": {k: meta.get(k) for k in _POSITION_FIELDS},
                        "original_report": (
                            original.model_dump(mode="json") if original is not None else None
                        ),
                        "session": session.isoformat(),
                        "time_stop_days": settings.stops.time_stop_days,
                    }
                ),
            }
        ],
        max_tokens=cfg.review.output_token_ceiling,
        effort=cfg.effort.review,
        tools=tools.specs(),
        output_schema=api_schema(PositionReviewDraft),
    )


def _not_committed(ticker: str, status: str, reason: str | None) -> ReviewOutcome:
    return ReviewOutcome(ticker, status, None, False, False, None, None, reason)


async def review_position(
    client: LLMClient,
    ledger: BudgetLedger,
    records: RecordStore,
    tools: ResearchTools,
    *,
    ticker: str,
    meta: Mapping[str, Any],
    original: ResearchReport | None,
    session: date,
    run_id: str,
    namespace: str,
    settings: Settings,
) -> ReviewOutcome:
    request = build_review_request(
        tools, ticker=ticker, meta=meta, original=original, session=session, settings=settings
    )
    result = await run_tool_loop(
        client,
        ledger,
        request,
        tools,
        max_tool_calls=settings.agents.research.max_tool_calls,
        namespace=namespace,
        session=session,
        records=records,
        run_id=run_id,
        evidence_ticker=ticker,
    )
    if result.status != "ok" or result.output is None:
        log.warning("review_failed", ticker=ticker, status=result.status)
        return _not_committed(ticker, result.status, None)
    try:
        review = PositionReview.model_validate({**result.output, "session": session})
    except pydantic.ValidationError as exc:
        log.warning("review_invalid", ticker=ticker, err=str(exc)[:500])
        return _not_committed(ticker, "invalid_output", str(exc)[:500])
    check = check_review(review, result.tool_ledger, ticker=ticker, cfg=settings.agents)
    if check.ok:
        outcome = ReviewOutcome(
            ticker, "ok", review, True, True, review.action, review.conviction, None
        )
    elif review.action in _RISK_REDUCING and review.ticker == ticker:
        log.warning(
            "risk_reducing_review_honoured",
            ticker=ticker,
            action=review.action,
            reason=check.reason,
        )
        outcome = ReviewOutcome(
            ticker, "evidence_failed", review, False, True, review.action, None, check.reason
        )
    else:
        log.warning("review_rejected", ticker=ticker, reason=check.reason)
        return ReviewOutcome(ticker, "rejected", review, False, False, None, None, check.reason)
    records.write(
        "agent_reviews",
        session,
        [
            {
                "run_id": run_id,
                "loop_id": result.tool_ledger.loop_id,
                "ticker": ticker,
                "session": session.isoformat(),
                "action": review.action,
                "conviction": float(review.conviction),
                "evidence_ok": outcome.evidence_ok,
                "reason": outcome.reason or "",
                "review_json": review.model_dump_json(),
            }
        ],
        dedup_keys=["ticker", "run_id"],
    )
    return outcome


def _as_session(value: object) -> date | None:
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            return None
    return None


def stale_review_action(
    ticker: str,
    meta: Mapping[str, Any],
    *,
    session: date,
    max_stale_sessions: int,
    run_id: str,
) -> PositionAction | None:
    """Trim when the last committed review (or, before any, the entry report)
    is `max_stale_sessions` or more sessions old, or when no anchor exists."""
    anchor = _as_session(meta.get("last_review_session"))
    if anchor is None:
        rid = meta.get("report_id")
        anchor = report_session(rid) if isinstance(rid, str) else None
    if anchor is None or sessions_after(anchor, session) >= max_stale_sessions:
        return PositionAction(ticker, "trim", "agent_review_stale", run_id, session)
    return None
