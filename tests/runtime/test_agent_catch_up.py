"""P5 final review: records written by a killed run or by another process
reach the daemon's book before the next open (findings A, C, D)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime

from squeeze_hunter.agents.run import SKIPPED_RECORDED
from squeeze_hunter.decision.source import PositionAction
from tests.fakes.fake_social import FakeRedditSource, make_post
from tests.fakes.fake_source import (
    NOW,
    D,
    FakeRecheck,
    ScriptedSource,
    agent_output,
    agent_runtime,
    agent_slot,
    position,
)

PREV = date(2026, 12, 11)  # Friday before D
D1 = date(2026, 12, 15)
AT_0745_D1 = datetime(2026, 12, 15, 12, 45, tzinfo=UTC)
AT_0730_D1 = datetime(2026, 12, 15, 12, 30, tzinfo=UTC)


def _started(rs, session, run_id):
    rs.write(
        "agent_runs",
        session,
        [{"run_id": run_id, "event": "started", "status": None, "ts": NOW}],
        dedup_keys=["run_id", "event"],
    )


def _review(rs, session, ticker, action, conviction, run_id, *, evidence_ok=True):
    rs.write(
        "agent_reviews",
        session,
        [
            {
                "run_id": run_id,
                "loop_id": f"{run_id}-loop",
                "ticker": ticker,
                "session": session.isoformat(),
                "action": action,
                "conviction": conviction,
                "evidence_ok": evidence_ok,
                "reason": "",
                "review_json": "{}",
            }
        ],
        dedup_keys=["ticker", "run_id"],
    )


def _exit_record(session, ticker, run_id, status="failed:interrupted"):
    return replace(
        agent_slot("ABC", session=session),
        status=status,
        rows=[],
        position_actions=[PositionAction(ticker, "exit", "review: broken", run_id, session)],
    )


async def test_recheck_closes_a_killed_session_and_applies_its_exit_before_the_open(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(), recheck=FakeRecheck())
    rc.lifecycle_state.positions["B"] = position("B", source="agent", score=0.7)
    rs = rc.agent_stack.records
    _started(rs, D, "live-20261214-dead")
    _review(rs, D, "B", "exit", 0.2, "live-20261214-dead")
    await rc.agent_recheck(now=AT_0745_D1)
    rec = rs.read_terminal_plan(D)
    assert rec is not None
    assert rec.status == "failed:interrupted"
    assert rc.lifecycle_state.positions["B"]["agent_action"]["action"] == "exit"


async def test_recheck_does_not_close_sessions_while_another_process_holds_the_lock(tmp_path):
    from squeeze_hunter.agents.run import RunLock

    rc = agent_runtime(tmp_path, ScriptedSource(), recheck=FakeRecheck())
    rs = rc.agent_stack.records
    _started(rs, D, "live-20261214-other")
    other = RunLock(tmp_path / "agent_runs" / "live.lock")
    assert other.try_acquire()
    try:
        await rc.agent_recheck(now=AT_0745_D1)
    finally:
        other.release()
    assert rs.read_terminal_plan(D) is None


async def test_daemon_applies_exits_of_a_session_another_process_closed(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(output=agent_output()))
    rc.lifecycle_state.positions["B"] = position("B", source="agent", score=0.7)
    rs = rc.agent_stack.records
    rs.write_terminal_plan(PREV, _exit_record(PREV, "B", "live-20261211-dead"))
    rs.write_terminal_plan(D, agent_slot("ABC", session=D))  # manual `agents run`
    res = await rc.agent_run(now=NOW)
    assert res is not None
    assert res.status == SKIPPED_RECORDED
    assert rc.lifecycle_state.positions["B"]["agent_action"]["action"] == "exit"


async def test_reviews_recorded_by_another_process_refresh_score_and_stamp(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(output=agent_output()))
    rc.lifecycle_state.positions["B"] = position("B", source="agent", score=0.7)
    rs = rc.agent_stack.records
    _review(rs, D, "B", "hold", 0.3, "live-20261214-cli")
    rs.write_terminal_plan(D, agent_slot("ABC", session=D))
    await rc.agent_run(now=NOW)
    meta = rc.lifecycle_state.positions["B"]
    assert meta["current_score"] == 0.3
    assert meta["last_review_session"] == D
    assert "agent_action" not in meta


async def test_unverified_risk_review_stamps_but_does_not_refresh_the_score(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(output=agent_output()))
    rc.lifecycle_state.positions["B"] = position("B", source="agent", score=0.7)
    rs = rc.agent_stack.records
    _review(rs, D, "B", "trim", 0.9, "live-20261214-cli", evidence_ok=False)
    rs.write_terminal_plan(D, agent_slot("ABC", session=D))
    await rc.agent_run(now=NOW)
    meta = rc.lifecycle_state.positions["B"]
    assert meta["current_score"] == 0.7
    assert meta["last_review_session"] == D


async def test_catch_up_skips_records_older_than_the_position(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(), recheck=FakeRecheck())
    rc.lifecycle_state.positions["B"] = position("B", source="agent", score=0.7) | {
        "report_id": "2026-12-11-B-r1"
    }
    rs = rc.agent_stack.records
    rs.write_terminal_plan(PREV, _exit_record(PREV, "B", "live-20261211-old"))
    _review(rs, PREV, "B", "hold", 0.1, "live-20261211-old")
    await rc.agent_recheck(now=AT_0745_D1)
    meta = rc.lifecycle_state.positions["B"]
    assert "agent_action" not in meta
    assert meta["current_score"] == 0.7


async def test_catch_up_is_off_in_shadow_mode(tmp_path):
    from tests.fakes.fake_source import agent_settings

    rc = agent_runtime(
        tmp_path, ScriptedSource(), recheck=FakeRecheck(), settings=agent_settings(source="factor")
    )
    rc.lifecycle_state.positions["B"] = position("B", source="agent", score=0.7)
    rs = rc.agent_stack.records
    rs.write_terminal_plan(PREV, _exit_record(PREV, "B", "live-20261211-dead"))
    _review(rs, PREV, "B", "hold", 0.1, "live-20261211-dead")
    await rc.agent_recheck(now=AT_0745_D1)
    meta = rc.lifecycle_state.positions["B"]
    assert "agent_action" not in meta
    assert meta["current_score"] == 0.7


async def test_social_premarket_reads_a_plan_recorded_by_another_process(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(), mode="sim")
    reddit = FakeRedditSource([[make_post(post_id="t3_a", text="$ABC overnight")]])
    rc.social_sources = (reddit, None)
    rc.agent_stack.records.write_terminal_plan(D, agent_slot("ABC", session=D))
    assert await rc.social_premarket_safe(AT_0730_D1) is True
    assert len(reddit.calls) == 1


async def test_restart_next_morning_applies_the_killed_session_exit(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(), mode="sim")
    rc.lifecycle_state.positions["B"] = position("B", source="agent", score=0.7)
    rs = rc.agent_stack.records
    _started(rs, D, "live-20261214-dead")
    _review(rs, D, "B", "exit", 0.2, "live-20261214-dead")
    await rc._catch_up_agent_records(D1)
    rec = rs.read_terminal_plan(D)
    assert rec is not None
    assert rec.status == "failed:interrupted"
    assert rc.lifecycle_state.positions["B"]["agent_action"]["action"] == "exit"


async def test_setup_does_not_close_today_session(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(), mode="sim")
    rs = rc.agent_stack.records
    _started(rs, D, "live-20261214-dead")
    await rc.setup(now=datetime(2026, 12, 15, 1, 0, tzinfo=UTC))  # D 20:00 ET
    assert rs.read_terminal_plan(D) is None
    await rc.setup(now=datetime(2026, 12, 15, 15, 0, tzinfo=UTC))  # D+1 10:00 ET
    rec = rs.read_terminal_plan(D)
    assert rec is not None
    assert rec.status == "failed:interrupted"
