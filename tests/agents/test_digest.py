"""Daily agent digest (P5 Task 14)."""

from __future__ import annotations

from datetime import date

from squeeze_hunter.agents.digest import DigestInput, build_digest
from squeeze_hunter.decision.source import PositionAction
from squeeze_hunter.monitor.alerts import Severity
from tests.fakes.alerts import RecordingAlerts
from tests.fakes.fake_source import (
    NOW,
    ROW_ABC,
    D,
    ScriptedSource,
    agent_output,
    agent_runtime,
)


def test_build_digest_lists_shortlist_entries_actions_rejections_and_spend():
    d = DigestInput(
        session=D,
        mode="agent",
        status="ok",
        run_id="live-20261214-abcd1234",
        shortlist=["ABC", "DEF", "GHI"],
        entries=[dict(ROW_ABC)],
        position_actions=[
            PositionAction(
                ticker="XYZ", action="exit", reason="thesis invalidated", run_id="r", session=D
            )
        ],
        rejected=[
            ("DEF", "research rejected: evidence_mismatch:value:c1.close"),
            ("GHI", "plan ineligible"),
        ],
        closed=[date(2026, 12, 11)],
        session_llm_usd=2.4,
        session_x_usd=0.2,
        month_usd=41.1,
        llm_cap_usd=9.0,
        x_cap_usd=5.0,
        monthly_cap_usd=350.0,
    )
    lines = build_digest(d).splitlines()
    assert (
        lines[0] == "squeeze-hunter agents 2026-12-14 [agent] status=ok run=live-20261214-abcd1234"
    )
    for expected in (
        "shortlist (3): ABC, DEF, GHI",
        "entry ABC w=3.50% conv=0.72 CAR: SI 38% of float, borrow fee rising",
        "action XYZ exit: thesis invalidated",
        "rejected DEF: research rejected: evidence_mismatch:value:c1.close",
        "rejected GHI: plan ineligible",
        "closed 2026-12-11: failed:interrupted",
    ):
        assert expected in lines
    assert lines[-1] == "spend session llm $2.40/$9.00 x $0.20/$5.00, month $41.10/$350.00"


def test_build_digest_truncates_long_rationale_and_handles_empty_run():
    d = DigestInput(
        session=D,
        mode="shadow",
        status="budget_exhausted",
        run_id=None,
        shortlist=[],
        entries=[dict(ROW_ABC, rationale="x" * 300)],
        position_actions=[],
        rejected=[],
        closed=[],
        session_llm_usd=0.0,
        session_x_usd=0.0,
        month_usd=0.0,
        llm_cap_usd=9.0,
        x_cap_usd=5.0,
        monthly_cap_usd=350.0,
    )
    lines = build_digest(d).splitlines()
    assert lines[0] == "squeeze-hunter agents 2026-12-14 [shadow] status=budget_exhausted run=-"
    assert "shortlist (0): -" in lines
    entry = next(line for line in lines if line.startswith("entry ABC"))
    assert entry.endswith(": " + "x" * 120)


async def test_agent_run_sends_digest_as_low_alert(tmp_path):
    async def record(session, ctx):
        assert rc.agent_stack is not None
        rid = rc.agent_stack.run_ids()
        rc.agent_stack.records.write(
            "agent_reports",
            session,
            [
                {
                    "report_id": "r1",
                    "run_id": rid,
                    "loop_id": "l1",
                    "ticker": "ABC",
                    "status": "accepted",
                    "reason": "",
                },
                {
                    "report_id": "r2",
                    "run_id": rid,
                    "loop_id": "l2",
                    "ticker": "DEF",
                    "status": "rejected",
                    "reason": "evidence_mismatch:value:c1.close",
                },
            ],
            dedup_keys=["report_id"],
        )
        rc.agent_stack.records.write(
            "agent_plan_drops",
            session,
            [
                {
                    "ticker": "GHI",
                    "reason": "ineligible",
                    "run_id": rid,
                    "session": session.isoformat(),
                }
            ],
            dedup_keys=["ticker", "run_id"],
        )

    rc = agent_runtime(tmp_path, ScriptedSource(output=agent_output([ROW_ABC]), on_enter=record))
    alerts = RecordingAlerts()
    rc.alerts = alerts
    await rc.agent_run(now=NOW)
    ((text, sev),) = [
        (t, s) for t, s in alerts.sent if t.startswith("squeeze-hunter agents 2026-12-14")
    ]
    assert sev is Severity.LOW
    assert rc.last_digest == text
    assert "shortlist (2): ABC, DEF" in text
    assert "rejected DEF: research rejected: evidence_mismatch:value:c1.close" in text
    assert "rejected GHI: plan ineligible" in text
