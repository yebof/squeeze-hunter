"""Restart mid agent_run, graceful shutdown, interrupted actions (P5 Task 9)."""

from __future__ import annotations

import asyncio
import contextlib
from datetime import UTC, date, datetime

import pytest

from squeeze_hunter.agents.run import RunLock
from squeeze_hunter.store.state import JsonStateStore
from tests.fakes.fake_source import (
    NOW,
    D,
    ScriptedSource,
    agent_output,
    agent_runtime,
    agent_settings,
    agent_slot,
    position,
)

D1 = date(2026, 12, 15)


async def test_restart_mid_agent_run_leaves_no_plan_and_keeps_spend(tmp_path, monkeypatch):
    for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "SLACK_WEBHOOK_URL"):
        monkeypatch.delenv(k, raising=False)
    s, path = agent_settings(), tmp_path / "state.json"

    async def reserve_then_hang(session, ctx):  # a gpt-6.1-sol call in flight
        assert rc1.agent_stack is not None
        assert await rc1.agent_stack.ledger.reserve(
            kind="llm", namespace="live", session=session, stage="research", usd=2.5
        )

    src1 = ScriptedSource(block=True, on_enter=reserve_then_hang)
    rc1 = agent_runtime(tmp_path, src1, settings=s)
    rc1.state_store = JsonStateStore(path)
    rc1.plan_slots["agent"] = agent_slot("ABC", session=date(2026, 12, 11))
    rc1._persist()
    task = asyncio.create_task(rc1.agent_run_safe(now=NOW))
    await asyncio.wait_for(src1.entered.wait(), 1)
    # What a SIGKILL right now leaves on disk:
    assert rc1.agent_stack is not None
    assert rc1.agent_stack.records.read_terminal_plan(D) is None
    snap = JsonStateStore(path).load()
    assert snap is not None
    assert snap["plan_slots"]["agent"]["session"] == "2026-12-11"
    rc1._agent_lock.release()  # the kernel drops a killed process's flock
    # Restart at 20:00 ET with fresh objects over the same disk:
    rc2 = agent_runtime(tmp_path, ScriptedSource(output=agent_output()), settings=s, mode="sim")
    rc2.state_store = JsonStateStore(path)
    await rc2.setup(now=datetime(2026, 12, 15, 1, 0, tzinfo=UTC))
    assert rc2.agent_stack is not None
    assert rc2.plan_slots["agent"].session != D
    assert rc2.agent_stack.ledger.session_spent(D, "llm") == pytest.approx(2.5)
    await rc2.agent_run(now=datetime(2026, 12, 15, 23, 0, tzinfo=UTC))
    rec = rc2.agent_stack.records.read_terminal_plan(D)
    assert rec is not None
    assert rec.status == "failed:interrupted"
    assert rec.rows == []
    rec1 = rc2.agent_stack.records.read_terminal_plan(D1)
    assert rec1 is not None
    assert rec1.status == "ok"
    assert rc2.agent_stack.ledger.session_spent(D, "llm") == pytest.approx(2.5)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    rec = rc2.agent_stack.records.read_terminal_plan(D)
    assert rec is not None
    assert rec.status == "failed:interrupted"  # not overwritten


async def test_shutdown_cancels_agent_run_and_records_interrupted(tmp_path):
    src = ScriptedSource(block=True)
    rc = agent_runtime(tmp_path, src)
    task = asyncio.create_task(rc.agent_run_safe(now=NOW))
    await asyncio.wait_for(src.entered.wait(), 1)
    await rc.cancel_agent_jobs()
    assert task.cancelled()
    assert rc._agent_run_in_progress is False
    assert rc.agent_stack is not None
    rec = rc.agent_stack.records.read_terminal_plan(D)
    assert rec is not None
    assert rec.status == "failed:interrupted"
    assert RunLock(tmp_path / "agent_runs" / "live.lock").try_acquire()


async def test_cancel_agent_jobs_without_running_jobs_is_a_no_op(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(output=agent_output()))
    await rc.cancel_agent_jobs()


def _dead_session_with_exit(rc):
    rs = rc.agent_stack.records
    rs.write(
        "agent_runs",
        D,
        [{"run_id": "live-20261214-dead", "event": "started", "status": None, "ts": NOW}],
        dedup_keys=["run_id", "event"],
    )
    rs.write(
        "agent_reviews",
        D,
        [{"ticker": "B", "action": "exit", "reason": "broken", "run_id": "live-20261214-dead"}],
        dedup_keys=["ticker", "run_id"],
    )


async def test_interrupted_session_review_exit_reaches_the_book(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(output=agent_output()))
    rc.lifecycle_state.positions["B"] = position("B", source="agent", score=0.7)
    _dead_session_with_exit(rc)
    res = await rc.agent_run(now=datetime(2026, 12, 15, 23, 0, tzinfo=UTC))
    assert res is not None
    assert res.closed == [D]
    assert rc.lifecycle_state.positions["B"]["agent_action"]["action"] == "exit"


async def test_interrupted_session_exit_is_not_applied_in_shadow_mode(tmp_path):
    rc = agent_runtime(
        tmp_path, ScriptedSource(output=agent_output()), settings=agent_settings(source="factor")
    )
    rc.lifecycle_state.positions["B"] = position("B", source="agent", score=0.7)
    _dead_session_with_exit(rc)
    res = await rc.agent_run(now=datetime(2026, 12, 15, 23, 0, tzinfo=UTC))
    assert res is not None
    assert res.closed == [D]
    assert "agent_action" not in rc.lifecycle_state.positions["B"]
