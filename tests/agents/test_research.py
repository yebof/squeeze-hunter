"""Phase 4 Task 14: research per candidate, failures isolated, outcomes recorded."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from typing import Any

import pytest

from squeeze_hunter.agents.research import (
    build_research_request,
    report_id_for,
    report_session,
    research_candidates,
)
from squeeze_hunter.agents.schemas import ResearchReport
from squeeze_hunter.budget.ledger import (
    BudgetLedger,
    estimate_input_tokens,
    llm_cost_usd,
    llm_worst_case_usd,
)
from squeeze_hunter.config import Settings
from tests.agents.fakes import seed_bars
from tests.agents.llm_script import StageRouter, final, stopped, tool_calls
from tests.agents.test_tools import tools_for
from tests.fakes.fake_social import make_post

S = date(2026, 12, 11)
CLOCK = datetime(2026, 12, 11, 23, 0, tzinfo=UTC)


def valid_report_json(ticker: str, *, cite: tuple[str, str, float]) -> dict[str, Any]:
    call_id, fld, value = cite
    return {
        "ticker": ticker,
        "no_trade": False,
        "setup_type": "CAR",
        "conviction": 0.7,
        "thesis": "crowded short",
        "bull_points": [],
        "bear_points": [],
        "catalysts": [],
        "invalidation_price": 9.0,
        "horizon_sessions": 10,
        "evidence": [{"kind": "metric", "call_id": call_id, "field": fld, "value": value}],
    }


def _tools(cache, settings):
    return tools_for(cache, settings, clock=CLOCK, static=frozenset())


async def _run(client, ledger, records, cache, settings, tickers):
    return await research_candidates(
        client,
        ledger,
        records,
        _tools(cache, settings),
        candidates=[(t, 10.0) for t in tickers],
        session=S,
        run_id="r1",
        namespace="live",
        settings=settings,
    )


async def test_research_loop_truncated_or_refused_yields_no_report(
    cache, ledger, records, agent_settings
) -> None:
    tickers = ("AAAA", "BBBB", "CCCC", "DDDD")
    for t in tickers:
        seed_bars(cache, t, S, 30, close=10.0)
    good = valid_report_json("DDDD", cite=("c1", "close", 10.0))
    client = StageRouter(
        {
            "research": [
                tool_calls(("get_technicals", {"ticker": "AAAA"})),
                stopped("max_tokens"),
                stopped("refusal"),
                final({"ticker": "CCCC", "conviction": "high"}),
                tool_calls(("get_technicals", {"ticker": "DDDD"})),
                final(good),
            ]
        }
    )
    out = await _run(client, ledger, records, cache, agent_settings, tickers)
    assert [(o.ticker, o.status, o.report is None) for o in out] == [
        ("AAAA", "truncated", True),
        ("BBBB", "refused", True),
        ("CCCC", "invalid_output", True),
        ("DDDD", "accepted", False),
    ]
    rows = records.read("agent_reports", S).set_index("ticker")
    assert rows.loc["AAAA", "status"] == "truncated"
    assert rows.loc["CCCC", "status"] == "invalid_output"
    assert rows.loc["DDDD", "report_id"] == report_id_for(S, "DDDD", "r1")
    accepted = ResearchReport.model_validate_json(rows.loc["DDDD", "report_json"])
    assert accepted == out[3].report
    assert accepted.session == S
    spent = sum(
        llm_cost_usd(r.model, r.usage, agent_settings.budget.prices)
        for r in client.responses_returned
    )
    assert ledger.session_spent(S, "llm") == pytest.approx(spent)


async def test_research_request_uses_sol_medium_effort_and_tools(
    cache, agent_settings: Settings
) -> None:
    rq = build_research_request(
        _tools(cache, agent_settings),
        ticker="GME",
        last_close=10.0,
        session=S,
        settings=agent_settings,
    )
    assert (rq.stage, rq.model, rq.effort, rq.max_tokens) == (
        "research",
        "gpt-6.1-sol",
        "medium",
        16000,
    )
    assert len(rq.tools) == 7
    assert '"time_stop_days": 21' in rq.messages[0]["content"]
    assert '"max_tool_calls": 12' in rq.messages[0]["content"]


async def test_budget_refusal_skips_remaining_candidates_in_discovery_order(
    cache, records, agent_settings: Settings
) -> None:
    rq = build_research_request(
        _tools(cache, agent_settings),
        ticker="AAAA",
        last_close=10.0,
        session=S,
        settings=agent_settings,
    )
    worst = llm_worst_case_usd(
        rq.model, estimate_input_tokens(rq), rq.max_tokens, agent_settings.budget.prices
    )
    agent_settings.budget.llm_usd_per_trading_session = worst / 2
    tight = BudgetLedger(cache.root, agent_settings.budget, clock=lambda: CLOCK)
    client = StageRouter({})
    out = await _run(client, tight, records, cache, agent_settings, ("AAAA", "BBBB", "CCCC"))
    assert [o.status for o in out] == ["budget", "skipped_budget", "skipped_budget"]
    assert client.requests == []
    assert set(records.read("agent_reports", S)["status"]) == {"budget", "skipped_budget"}


async def test_report_failing_evidence_is_rejected_not_repaired(
    cache, ledger, records, agent_settings
) -> None:
    seed_bars(cache, "GME", S, 30, close=10.0)
    bad = valid_report_json("GME", cite=("c1", "close", 10.5))
    client = StageRouter(
        {"research": [tool_calls(("get_technicals", {"ticker": "GME"})), final(bad)]}
    )
    out = await _run(client, ledger, records, cache, agent_settings, ("GME",))
    assert out[0].status == "rejected"
    assert (out[0].reason or "").startswith("evidence_mismatch")
    assert len(client.requests) == 2


async def test_no_trade_report_is_recorded_as_no_trade(
    cache, ledger, records, agent_settings
) -> None:
    seed_bars(cache, "GME", S, 30, close=10.0)
    nt = {
        **valid_report_json("GME", cite=("c1", "close", 10.0)),
        "no_trade": True,
        "setup_type": None,
        "invalidation_price": None,
        "horizon_sessions": None,
        "evidence": [],
    }
    out = await _run(
        StageRouter({"research": [final(nt)]}), ledger, records, cache, agent_settings, ("GME",)
    )
    assert out[0].status == "no_trade"
    assert out[0].report is not None


def test_report_session_parses_the_id() -> None:
    assert report_session(report_id_for(S, "GME", "r1")) == S
    assert report_session("garbage") is None


async def test_research_offers_no_post_evidence_when_social_returned_no_posts(
    cache, ledger, records, agent_settings
) -> None:
    """Full sim 2026-12-14: with zero posts returned the model still cited
    post ids like "none" and the report was dropped; now it cannot write one."""
    seed_bars(cache, "GME", S, 30, close=10.0)
    nt = {
        **valid_report_json("GME", cite=("c1", "close", 10.0)),
        "no_trade": True,
        "setup_type": None,
        "invalidation_price": None,
        "horizon_sessions": None,
        "evidence": [],
    }
    client = StageRouter(
        {
            "research": [
                tool_calls(("get_social_evidence", {"ticker": "GME", "limit": 5})),
                final(nt),
            ]
        }
    )
    out = await _run(client, ledger, records, cache, agent_settings, ("GME",))
    assert out[0].status == "no_trade"
    assert "PostEvidence" not in json.dumps(client.requests[-1].output_schema)


async def test_research_accepts_a_report_citing_a_returned_post(
    cache, ledger, records, agent_settings
) -> None:
    seed_bars(cache, "GME", S, 30, close=10.0)
    tools = tools_for(
        cache,
        agent_settings,
        clock=CLOCK,
        static=frozenset(),
        extra_posts={"GME": [make_post(post_id="t3_real")]},
    )
    report = valid_report_json("GME", cite=("c1", "rows.-1.close", 10.0))
    report["evidence"].append({"kind": "post", "post_id": "t3_real"})
    client = StageRouter(
        {
            "research": [
                tool_calls(
                    ("get_price_history", {"ticker": "GME", "days": 2}),
                    ("get_social_evidence", {"ticker": "GME", "limit": 5}),
                ),
                final(report),
            ]
        }
    )
    out = await research_candidates(
        client,
        ledger,
        records,
        tools,
        candidates=[("GME", 10.0)],
        session=S,
        run_id="r1",
        namespace="live",
        settings=agent_settings,
    )
    assert out[0].status == "accepted", out[0].reason
    schema = client.requests[-1].output_schema
    assert schema["$defs"]["PostEvidence"]["properties"]["post_id"]["enum"] == ["t3_real"]
