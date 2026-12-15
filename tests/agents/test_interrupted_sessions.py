"""Interrupted agent sessions are closed before `decide` runs (P5 Task 4)."""

from __future__ import annotations

from datetime import UTC, date, datetime

from squeeze_hunter.agents.run import RunLock, close_interrupted_sessions, run_agent_session
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.decision.source import PlanSlot
from squeeze_hunter.records import RecordStore
from tests.fakes.fake_source import (
    ScriptedSource,
    agent_output,
    agent_settings,
    make_stack,
    source_ctx,
)


async def test_interrupted_session_is_closed_before_decide_runs(tmp_path):
    cache, s = ParquetCache(root=tmp_path), agent_settings()
    seen: dict[date, str | None] = {}

    async def look(session, ctx):  # what P4's _backfill_not_run would see
        for d in (date(2026, 11, 25), date(2026, 11, 27)):
            rec = stack.records.read_terminal_plan(d)
            seen[d] = rec.status if rec is not None else None

    stack = make_stack(cache, s, ScriptedSource(output=agent_output(), on_enter=look))
    rs = stack.records
    rs.write_terminal_plan(
        date(2026, 11, 24),
        PlanSlot(
            source="agent", session=date(2026, 11, 24), status="ok", score_threshold=0.6, rows=[]
        ),
    )
    rs.write(
        "agent_runs",
        date(2026, 11, 25),
        [
            {
                "run_id": "live-20261125-dead",
                "event": "started",
                "status": None,
                "ts": datetime(2026, 11, 25, 23, 0, tzinfo=UTC),
            }
        ],
        dedup_keys=["run_id", "event"],
    )
    rs.write(
        "agent_reviews",
        date(2026, 11, 25),
        [{"ticker": "B", "action": "trim", "reason": "r", "run_id": "live-20261125-dead"}],
        dedup_keys=["ticker", "run_id"],
    )
    res = await run_agent_session(
        stack,
        source_ctx(cache, s),
        session=date(2026, 11, 30),
        now=datetime(2026, 11, 30, 23, 0, tzinfo=UTC),
        backstop=datetime(2026, 12, 1, 2, 31, tzinfo=UTC),
        lock=RunLock(tmp_path / "agent_runs" / "live.lock"),
    )
    assert res.closed == [date(2026, 11, 25)]
    assert seen == {date(2026, 11, 25): "failed:interrupted", date(2026, 11, 27): None}
    closed = rs.read_terminal_plan(date(2026, 11, 25))
    assert closed is not None
    assert closed.rows == []
    assert [(a.ticker, a.action) for a in closed.position_actions] == [("B", "trim")]
    assert close_interrupted_sessions(rs, date(2026, 11, 30), s) == []  # idempotent


def test_first_ever_run_closes_nothing(tmp_path):
    rs = RecordStore(ParquetCache(root=tmp_path), "live")
    assert close_interrupted_sessions(rs, date(2026, 12, 14), agent_settings()) == []


def test_session_outside_lookback_window_is_left_alone(tmp_path):
    rs = RecordStore(ParquetCache(root=tmp_path), "live")
    rs.write(
        "agent_runs",
        date(2026, 10, 1),
        [{"run_id": "old", "event": "started", "status": None, "ts": "x"}],
        dedup_keys=["run_id", "event"],
    )
    assert close_interrupted_sessions(rs, date(2026, 12, 14), agent_settings()) == []
