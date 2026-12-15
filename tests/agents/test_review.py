"""Phase 4 Task 15: position review and the stale-review trim."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from typing import Any

import pytest

from squeeze_hunter.agents.research import report_id_for
from squeeze_hunter.agents.review import (
    build_review_request,
    load_report,
    review_position,
    stale_review_action,
)
from squeeze_hunter.agents.schemas import ResearchReport
from squeeze_hunter.config import Settings
from tests.agents.fakes import seed_bars
from tests.agents.llm_script import StageRouter, final, stopped, tool_calls
from tests.agents.test_tools import tools_for

S = date(2026, 12, 11)
CLOCK = datetime(2026, 12, 11, 23, 0, tzinfo=UTC)
META: dict[str, Any] = {
    "qty": 100,
    "entry_price": 9.5,
    "peak_price": 10.4,
    "entry_score": 1.2,
    "current_score": 1.1,
    "bars_held": 3,
    "setup_type": "CAR",
    "agent_stop_price": 8.8,
    "horizon_sessions": 10,
    "report_id": "2026-12-08_GME_r0",
    "unrelated": "dropped",
}


def _review(action: str, value: float, conviction: float = 0.55) -> dict[str, Any]:
    return {
        "ticker": "GME",
        "action": action,
        "conviction": conviction,
        "reason": "r",
        "evidence": [{"kind": "metric", "call_id": "c1", "field": "close", "value": value}],
    }


async def _run(cache, ledger, records, settings, script):
    seed_bars(cache, "GME", S, 30, close=10.0)
    client = StageRouter({"review": script})
    out = await review_position(
        client,
        ledger,
        records,
        tools_for(cache, settings, clock=CLOCK, static=frozenset()),
        ticker="GME",
        meta=META,
        original=None,
        session=S,
        run_id="r1",
        namespace="live",
        settings=settings,
    )
    return out, client


async def test_passed_hold_review_is_committed_and_refreshes_conviction(
    cache, ledger, records, agent_settings
) -> None:
    out, _ = await _run(
        cache,
        ledger,
        records,
        agent_settings,
        [tool_calls(("get_technicals", {"ticker": "GME"})), final(_review("hold", 10.0))],
    )
    assert out.committed
    assert out.evidence_ok
    assert out.action == "hold"
    assert out.refresh_conviction == 0.55
    rows = records.read("agent_reviews", S)
    assert bool(rows.iloc[0]["evidence_ok"])
    assert rows.iloc[0]["action"] == "hold"


async def test_failed_evidence_exit_is_still_honoured_without_refresh(
    cache, ledger, records, agent_settings
) -> None:
    out, _ = await _run(
        cache,
        ledger,
        records,
        agent_settings,
        [tool_calls(("get_technicals", {"ticker": "GME"})), final(_review("exit", 99.0))],
    )
    assert out.committed
    assert out.action == "exit"
    assert not out.evidence_ok
    assert out.refresh_conviction is None
    assert not bool(records.read("agent_reviews", S).iloc[0]["evidence_ok"])


async def test_failed_evidence_hold_changes_nothing(cache, ledger, records, agent_settings) -> None:
    out, _ = await _run(
        cache,
        ledger,
        records,
        agent_settings,
        [tool_calls(("get_technicals", {"ticker": "GME"})), final(_review("hold", 99.0))],
    )
    assert not out.committed
    assert out.action is None
    assert records.read("agent_reviews", S).empty


async def test_refused_review_is_not_committed(cache, ledger, records, agent_settings) -> None:
    out, _ = await _run(cache, ledger, records, agent_settings, [stopped("refusal")])
    assert (out.committed, out.action, out.status) == (False, None, "refused")


async def test_schema_failing_review_is_not_committed(
    cache, ledger, records, agent_settings
) -> None:
    out, _ = await _run(
        cache, ledger, records, agent_settings, [final({"ticker": "GME", "action": "sell_all"})]
    )
    assert (out.committed, out.action, out.status) == (False, None, "invalid_output")


def test_review_request_uses_sol_medium_effort_and_tools(cache, agent_settings: Settings) -> None:
    rq = build_review_request(
        tools_for(cache, agent_settings, clock=CLOCK, static=frozenset()),
        ticker="GME",
        meta=META,
        original=None,
        session=S,
        settings=agent_settings,
    )
    assert (rq.stage, rq.model, rq.effort, rq.max_tokens) == (
        "review",
        "gpt-6.1-sol",
        "medium",
        16000,
    )
    assert len(rq.tools) == 7
    assert "unrelated" not in rq.messages[0]["content"]
    assert '"agent_stop_price": 8.8' in rq.messages[0]["content"]


def test_load_report_round_trips_the_accepted_row(records) -> None:
    rid = report_id_for(date(2026, 12, 8), "GME", "r0")
    report = ResearchReport.model_validate(
        {
            "ticker": "GME",
            "no_trade": False,
            "setup_type": "CAR",
            "conviction": 0.7,
            "thesis": "t",
            "bull_points": [],
            "bear_points": [],
            "catalysts": [],
            "invalidation_price": 9.0,
            "horizon_sessions": 10,
            "evidence": [],
            "report_id": rid,
            "session": date(2026, 12, 8),
        }
    )
    records.write(
        "agent_reports",
        date(2026, 12, 8),
        [
            {
                "report_id": rid,
                "ticker": "GME",
                "status": "accepted",
                "report_json": report.model_dump_json(),
            }
        ],
        dedup_keys=["report_id"],
    )
    assert load_report(records, rid) == report
    assert load_report(records, "garbage") is None
    assert load_report(records, report_id_for(date(2026, 12, 9), "GME", "r0")) is None


@pytest.mark.parametrize(
    ("meta", "expected"),
    [
        ({"last_review_session": "2026-12-09"}, "trim"),
        ({"last_review_session": date(2026, 12, 9)}, "trim"),
        ({"last_review_session": "2026-12-10"}, None),
        ({"report_id": "2026-12-09_GME_r0"}, "trim"),
        ({"report_id": "2026-12-10_GME_r0"}, None),
        ({"report_id": "garbage"}, "trim"),
        ({}, "trim"),
    ],
)
def test_stale_review_trims_after_two_missed_sessions(
    meta: dict[str, Any], expected: str | None
) -> None:
    act = stale_review_action("GME", meta, session=S, max_stale_sessions=2, run_id="r1")
    assert (act.action if act else None) == expected
    if act:
        assert act.reason == "agent_review_stale"
        assert (act.ticker, act.run_id, act.session) == ("GME", "r1", S)


async def test_review_offers_no_post_evidence_when_social_returned_no_posts(
    cache, ledger, records, agent_settings
) -> None:
    script = [
        tool_calls(("get_social_evidence", {"ticker": "GME", "limit": 5})),
        stopped("end_turn"),
    ]
    _, client = await _run(cache, ledger, records, agent_settings, script)
    assert "PostEvidence" not in json.dumps(client.requests[-1].output_schema)
