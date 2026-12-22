"""Phase 4 Task 9: the budgeted tool loop and structured call."""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import replace
from datetime import UTC, date, datetime
from typing import Any

import pytest

from squeeze_hunter.agents.prompts import load_prompt
from squeeze_hunter.agents.schemas import ResearchReportDraft, api_schema
from squeeze_hunter.agents.tools import ResearchTools
from squeeze_hunter.budget.ledger import (
    estimate_input_tokens,
    llm_cost_usd,
    llm_worst_case_usd,
)
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.llm.client import LLMRequest, LLMResponse, Usage
from squeeze_hunter.llm.tool_loop import run_tool_loop, structured_call
from tests.agents.fakes import seed_bars
from tests.agents.llm_script import StageRouter, final, stopped, tool_calls
from tests.agents.test_tools import tools_for
from tests.fakes.fake_llm import FakeLLMClient
from tests.fakes.fake_social import make_post

S = date(2026, 12, 11)
CLOCK_TOOLS = datetime(2026, 12, 11, 23, 0, tzinfo=UTC)


def req(*, tools: list[dict[str, Any]] | None = None) -> LLMRequest:
    specs = tools if tools is not None else _SPECS
    return LLMRequest(
        stage="research",
        model="gpt-6.1-sol",
        system=load_prompt("research"),
        messages=[{"role": "user", "content": '<data>\n{"ticker": "GME"}\n</data>'}],
        max_tokens=16000,
        effort="medium",
        tools=specs,
        output_schema=api_schema(ResearchReportDraft),
    )


_SPECS: list[dict[str, Any]] = []


@pytest.fixture(autouse=True)
def _specs(agent_settings: Settings, tmp_path) -> None:
    _SPECS[:] = tools_for(
        ParquetCache(root=tmp_path / "specs"), agent_settings, clock=CLOCK_TOOLS, static=frozenset()
    ).specs()


def _tools(cache: ParquetCache, settings: Settings) -> ResearchTools:
    return tools_for(cache, settings, clock=CLOCK_TOOLS, static=frozenset())


def worst_case_of(request: LLMRequest, settings: Settings) -> float:
    return llm_worst_case_usd(
        request.model, estimate_input_tokens(request), request.max_tokens, settings.budget.prices
    )


async def _loop(client, ledger, records, cache, settings, *, max_tool_calls=12):
    return await run_tool_loop(
        client,
        ledger,
        req(),
        _tools(cache, settings),
        max_tool_calls=max_tool_calls,
        namespace="live",
        session=S,
        records=records,
        run_id="r1",
    )


async def test_tool_loop_runs_tools_and_passes_assistant_content_back_unchanged(
    cache,
    ledger,
    records,
    agent_settings,
) -> None:
    seed_bars(cache, "GME", S, 30)
    first = tool_calls(("get_price_history", {"ticker": "GME", "days": 2}))
    client = FakeLLMClient([first, final({"ok": 1})])
    out = await _loop(client, ledger, records, cache, agent_settings)
    assert out.status == "ok"
    assert out.output == {"ok": 1}
    assert list(out.tool_ledger.entries) == ["c1"]
    second = client.requests[1].messages
    assert second[-2] == {"role": "assistant", "content": first.content}
    assert second[-2]["content"] is first.content or second[-2]["content"] == first.content
    (block,) = second[-1]["content"]
    assert block["type"] == "tool_result"
    assert block["tool_use_id"] == "call_1"
    assert block["is_error"] is False
    assert json.loads(block["content"])["call_id"] == "c1"
    calls = records.read("agent_calls", S)
    assert len(calls) == 2
    assert list(calls["call_seq"]) == [1, 2]
    assert set(calls["loop_id"]) == {out.tool_ledger.loop_id}
    assert len(records.read("agent_tool_calls", S)) == 1


async def test_tool_loop_settles_each_call_at_actual_cost(
    cache,
    ledger,
    records,
    agent_settings,
) -> None:
    seed_bars(cache, "GME", S, 30)
    script = [tool_calls(("get_technicals", {"ticker": "GME"})), final({"ok": 1})]
    prices = agent_settings.budget.prices
    expected = sum(llm_cost_usd(r.model, r.usage, prices) for r in script)
    await _loop(FakeLLMClient(list(script)), ledger, records, cache, agent_settings)
    assert ledger.session_spent(S, "llm") == pytest.approx(expected)


async def test_budget_refusal_returns_budget_without_calling_the_client(
    cache,
    ledger,
    records,
    agent_settings,
) -> None:
    agent_settings.budget.llm_usd_per_trading_session = 0.0001
    client = FakeLLMClient([final({})])
    out = await _loop(client, ledger, records, cache, agent_settings)
    assert out.status == "budget"
    assert client.requests == []


async def test_cancelled_call_keeps_worst_case_reservation(
    cache,
    ledger,
    records,
    agent_settings,
) -> None:
    client = StageRouter({"research": [final({})]}, delay=5.0)
    call = asyncio.create_task(_loop(client, ledger, records, cache, agent_settings))
    async with asyncio.timeout(4):
        while not client.requests:  # sent; a fixed wait was too short on a busy machine
            await asyncio.sleep(0.01)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert ledger.session_spent(S, "llm") == pytest.approx(worst_case_of(req(), agent_settings))


async def test_transient_error_after_send_keeps_reservation_and_returns_error(
    cache,
    ledger,
    records,
    agent_settings,
) -> None:
    out = await _loop(
        FakeLLMClient([ConnectionError("reset")]), ledger, records, cache, agent_settings
    )
    assert out.status == "error"
    assert ledger.session_spent(S, "llm") == pytest.approx(worst_case_of(req(), agent_settings))
    row = records.read("agent_calls", S).iloc[0]
    assert row["status"] == "error"


async def test_programming_error_propagates_after_keeping_reservation(
    cache,
    ledger,
    records,
    agent_settings,
) -> None:
    with pytest.raises(TypeError):
        await _loop(FakeLLMClient([TypeError("bug")]), ledger, records, cache, agent_settings)
    assert ledger.session_spent(S, "llm") == pytest.approx(worst_case_of(req(), agent_settings))


async def test_tool_limit_answers_extra_calls_then_stops(
    cache,
    ledger,
    records,
    agent_settings,
) -> None:
    seed_bars(cache, "GME", S, 30)
    two = tool_calls(("get_technicals", {"ticker": "GME"}), ("get_earnings", {"ticker": "GME"}))
    again = tool_calls(("get_technicals", {"ticker": "GME"}))
    client = FakeLLMClient([two, again])
    out = await _loop(client, ledger, records, cache, agent_settings, max_tool_calls=1)
    assert out.status == "tool_limit"
    assert list(out.tool_ledger.entries) == ["c1"]
    results = client.requests[1].messages[-1]["content"]
    assert json.loads(results[1]["content"]) == {
        "error": "tool_call_limit_reached; write the final report now"
    }
    assert results[1]["is_error"] is True


async def test_tool_limit_turn_sends_tool_choice_none(
    cache,
    ledger,
    records,
    agent_settings,
) -> None:
    seed_bars(cache, "GME", S, 30)
    client = FakeLLMClient([tool_calls(("get_technicals", {"ticker": "GME"})), final({"ok": 2})])
    out = await _loop(client, ledger, records, cache, agent_settings, max_tool_calls=1)
    assert client.requests[0].tool_choice == "auto"
    assert client.requests[1].tool_choice == "none"
    assert client.requests[1].tools == client.requests[0].tools
    assert out.status == "ok"
    assert out.output == {"ok": 2}


async def test_loop_stops_after_max_tool_calls_plus_two_model_calls(
    cache,
    ledger,
    records,
    agent_settings,
) -> None:
    seed_bars(cache, "GME", S, 30)
    bad_tool = tool_calls(("get_technicals", {"ticker": "gme"}))
    client = FakeLLMClient([bad_tool, bad_tool, bad_tool, bad_tool])
    out = await _loop(client, ledger, records, cache, agent_settings, max_tool_calls=1)
    assert out.status == "tool_limit"
    assert len(client.requests) <= 3


async def test_input_transformations_are_recorded_on_the_agent_calls_row(
    cache,
    ledger,
    records,
    agent_settings,
) -> None:
    resp = replace(final({"ok": 1}), input_transformations=[{"type": "reasoning_dropped"}])
    await _loop(FakeLLMClient([resp]), ledger, records, cache, agent_settings)
    row = records.read("agent_calls", S).iloc[0]
    assert json.loads(row["input_transformations_json"]) == [{"type": "reasoning_dropped"}]
    assert row["prompt_hash"]
    assert row["response_model"] == "gpt-6.1-sol"


async def test_structured_call_with_a_reservation_skips_reserve_and_settles_against_it(
    cache,
    ledger,
    records,
    agent_settings,
) -> None:
    hold = await ledger.reserve(
        kind="llm", namespace="live", session=S, stage="portfolio", usd=0.001
    )
    assert hold is not None
    agent_settings.budget.llm_usd_per_trading_session = 0.001  # the hold fills the cap
    resp = final({"ok": 1}, usage=Usage(1000, 1000))
    actual = llm_cost_usd("gpt-6.1-sol", resp.usage, agent_settings.budget.prices)
    assert actual > hold.usd
    out = await structured_call(
        FakeLLMClient([resp]),
        ledger,
        req(tools=[]),
        namespace="live",
        session=S,
        records=records,
        run_id="r1",
        reservation=hold,
    )
    assert out.status == "ok"
    events = cache.read_partition("budget", f"live__{S.isoformat()}")
    assert (events["event"] == "reserve").sum() == 1
    assert ledger.session_spent(S, "llm") == pytest.approx(actual)


async def test_refusal_and_max_tokens_map_to_statuses(
    cache,
    ledger,
    records,
    agent_settings,
) -> None:
    for resp, status in (
        (stopped("refusal"), "refused"),
        (stopped("max_tokens"), "truncated"),
        (stopped("failed"), "error"),
        (stopped("weird"), "error"),
    ):
        out = await _loop(FakeLLMClient([resp]), ledger, records, cache, agent_settings)
        assert out.status == status
        assert out.output is None
    not_json = LLMResponse(
        content=[{"type": "text", "text": "not json"}],
        stop_reason="end_turn",
        usage=Usage(10, 10),
        model="gpt-6.1-sol",
        request_id=None,
    )
    a_list = replace(not_json, content=[{"type": "text", "text": "[1, 2]"}])
    for resp in (not_json, a_list):
        out = await _loop(FakeLLMClient([resp]), ledger, records, cache, agent_settings)
        assert out.status == "invalid_output"


async def test_structured_call_tool_use_is_invalid_output(
    cache,
    ledger,
    records,
    agent_settings,
) -> None:
    out = await structured_call(
        FakeLLMClient([tool_calls(("get_technicals", {"ticker": "GME"}))]),
        ledger,
        req(tools=[]),
        namespace="live",
        session=S,
        records=records,
        run_id="r1",
    )
    assert out.status == "invalid_output"


async def test_commentary_is_never_parsed_as_the_answer(
    cache,
    ledger,
    records,
    agent_settings,
) -> None:
    only_commentary = LLMResponse(
        content=[{"type": "commentary", "text": '{"ok": 0}'}],
        stop_reason="end_turn",
        usage=Usage(10, 10),
        model="gpt-6.1-sol",
        request_id=None,
    )
    out = await _loop(FakeLLMClient([only_commentary]), ledger, records, cache, agent_settings)
    assert out.status == "invalid_output"
    out = await _loop(
        FakeLLMClient([final({"ok": 1}, commentary="{}")]), ledger, records, cache, agent_settings
    )
    assert out.output == {"ok": 1}


async def test_provider_400_propagates_after_keeping_reservation(
    cache,
    ledger,
    records,
    agent_settings,
) -> None:
    openai, httpx2 = pytest.importorskip("openai"), pytest.importorskip("httpx2")
    err = {"code": "invalid_json_schema", "type": "invalid_request_error"}
    rq = httpx2.Request("POST", "https://relay.invalid/v1/responses")
    bad = openai.BadRequestError(
        "m", response=httpx2.Response(400, request=rq, json={"error": err}), body=err
    )
    with pytest.raises(openai.BadRequestError):
        await _loop(FakeLLMClient([bad]), ledger, records, cache, agent_settings)
    assert ledger.session_spent(S, "llm") == pytest.approx(worst_case_of(req(), agent_settings))


async def test_answer_above_the_ceiling_is_booked_and_stops_the_next_call(
    cache,
    ledger,
    records,
    agent_settings,
) -> None:
    seed_bars(cache, "GME", S, 30)
    first_res = worst_case_of(req(), agent_settings)
    agent_settings.budget.llm_usd_per_trading_session = 1.5 * first_res
    out_tokens = math.ceil(1.2 * first_res * 1e6 / 10.0)  # gpt-6.1-sol output: $10 / M
    big = tool_calls(("get_technicals", {"ticker": "GME"}), usage=Usage(0, out_tokens))
    client = FakeLLMClient([big, final({"ok": 1})])
    out = await _loop(client, ledger, records, cache, agent_settings)
    actual = llm_cost_usd("gpt-6.1-sol", big.usage, agent_settings.budget.prices)
    assert out.status == "budget"
    assert len(client.requests) == 1
    row = records.read("agent_calls", S).iloc[0]
    assert row["status"] == "ok"
    assert row["over_reservation_usd"] > 0
    assert ledger.session_spent(S, "llm") == pytest.approx(actual)


async def test_served_model_missing_from_price_table_is_charged_worst_case(
    cache,
    ledger,
    records,
    agent_settings,
) -> None:
    client = FakeLLMClient([final({"ok": 1}, model="gpt-unpriced-9")])
    out = await structured_call(
        client, ledger, req(tools=[]), namespace="live", session=S, records=records, run_id="r1"
    )
    assert out.status == "ok"
    assert ledger.session_spent(S, "llm") == pytest.approx(
        worst_case_of(client.requests[0], agent_settings)
    )


async def test_evidence_ticker_narrows_post_evidence_to_posts_returned_so_far(
    cache, ledger, records, agent_settings
) -> None:
    """Full sim 2026-12-14: invented post ids dropped 15% of research reports.
    Each turn's output schema offers post evidence only for posts that
    get_social_evidence returned for the ticker earlier in this loop."""
    tools = tools_for(
        cache,
        agent_settings,
        clock=CLOCK_TOOLS,
        static=frozenset(),
        extra_posts={"GME": [make_post(post_id="t3_real")]},
    )
    first = tool_calls(("get_social_evidence", {"ticker": "GME", "limit": 5}))
    client = FakeLLMClient([first, final({"ok": 1})])
    out = await run_tool_loop(
        client,
        ledger,
        req(),
        tools,
        max_tool_calls=12,
        namespace="live",
        session=S,
        records=records,
        run_id="r1",
        evidence_ticker="GME",
    )
    assert out.status == "ok"
    before, after = (r.output_schema for r in client.requests)
    assert before is not None
    assert after is not None
    assert "PostEvidence" not in json.dumps(before)
    assert after["$defs"]["PostEvidence"]["properties"]["post_id"]["enum"] == ["t3_real"]
    sent = json.loads(records.read("agent_calls", S)["request_json"].iloc[-1])
    assert sent["output_schema"] == after


async def test_loop_without_evidence_ticker_sends_the_schema_unchanged(
    cache, ledger, records, agent_settings
) -> None:
    client = FakeLLMClient([final({"ok": 1})])
    await _loop(client, ledger, records, cache, agent_settings)
    assert client.requests[0].output_schema == api_schema(ResearchReportDraft)
