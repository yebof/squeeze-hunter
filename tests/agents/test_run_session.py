"""The agent session runner: lock, markers, backstop, failure records (P5 Task 3)."""

from __future__ import annotations

import asyncio
import json
from datetime import timedelta

import numpy as np
import pytest

from squeeze_hunter.agents.run import (
    DEADLINE_GRACE,
    SKIPPED_BUSY,
    SKIPPED_RECORDED,
    RunLock,
    agent_deadline,
    plain_rows,
    run_agent_session,
)
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.decision.source import PlanSlot, PositionAction
from tests.fakes.fake_source import (
    LATE,
    NOW,
    ROW_ABC,
    D,
    ScriptedSource,
    agent_output,
    agent_settings,
    make_stack,
    source_ctx,
)


def _lock(tmp_path):
    return RunLock(tmp_path / "agent_runs" / "live.lock")


async def _run(stack, cache, s, tmp_path, backstop=LATE):
    return await run_agent_session(
        stack, source_ctx(cache, s), session=D, now=NOW, backstop=backstop, lock=_lock(tmp_path)
    )


async def test_run_session_writes_one_terminal_record_and_markers(tmp_path):
    cache, s = ParquetCache(root=tmp_path), agent_settings()
    stack = make_stack(cache, s, ScriptedSource(output=agent_output([ROW_ABC])))
    res = await _run(stack, cache, s, tmp_path)
    assert res.status == "ok"
    assert res.run_id is not None
    assert res.run_id.startswith("live-20261214-")
    plan = stack.records.read_terminal_plan(D)
    assert plan is not None
    assert [r["ticker"] for r in plan.rows] == ["ABC"]
    marks = stack.records.read("agent_runs", D)
    assert list(marks["event"]) == ["started", "finished"]
    assert set(marks["run_id"]) == {res.run_id}
    assert list(marks["status"])[-1] == "ok"
    assert agent_deadline(D, "21:30") + DEADLINE_GRACE == LATE


async def test_run_session_keeps_the_record_decide_wrote(tmp_path):
    cache, s = ParquetCache(root=tmp_path), agent_settings()
    kept = PlanSlot(
        source="agent",
        session=D,
        status="killswitch",
        score_threshold=0.6,
        rows=[],
        position_actions=[
            PositionAction(ticker="B", action="exit", reason="review", run_id="r", session=D)
        ],
    )

    async def writes_own(session, ctx):
        stack.records.write_terminal_plan(session, kept)

    stack = make_stack(
        cache, s, ScriptedSource(output=agent_output(status="killswitch"), on_enter=writes_own)
    )
    res = await _run(stack, cache, s, tmp_path)
    plan = stack.records.read_terminal_plan(D)
    assert res.status == "killswitch"
    assert plan is not None
    assert plan.position_actions == kept.position_actions


def test_slot_rows_are_plain_python_scalars():
    rows = plain_rows(
        [
            {
                **ROW_ABC,
                "horizon_sessions": np.int64(10),
                "target_weight": np.float64(0.035),
                "invalidation_price": np.nan,
            }
        ]
    )
    assert type(rows[0]["horizon_sessions"]) is int
    assert type(rows[0]["target_weight"]) is float
    assert rows[0]["invalidation_price"] is None
    assert json.loads(json.dumps(rows)) == rows  # no default=str needed


async def test_run_session_backstop_records_deadline_with_committed_review_actions(tmp_path):
    cache, s = ParquetCache(root=tmp_path), agent_settings()

    async def commit_exit(session, ctx):
        stack.records.write(
            "agent_reviews",
            session,
            [{"ticker": "B", "action": "exit", "reason": "broken", "run_id": stack.run_ids()}],
            dedup_keys=["ticker", "run_id"],
        )

    stack = make_stack(cache, s, ScriptedSource(block=True, on_enter=commit_exit))
    res = await _run(stack, cache, s, tmp_path, backstop=NOW + timedelta(milliseconds=50))
    plan = stack.records.read_terminal_plan(D)
    assert plan is not None
    assert res.status == plan.status == "deadline"
    assert plan.rows == []
    assert res.error is None
    assert [(a.ticker, a.action) for a in plan.position_actions] == [("B", "exit")]


async def test_run_session_error_records_failed_status_and_returns_the_error(tmp_path):
    cache, s = ParquetCache(root=tmp_path), agent_settings()
    stack = make_stack(cache, s, ScriptedSource(raises=KeyError("bug")))
    res = await _run(stack, cache, s, tmp_path)
    plan = stack.records.read_terminal_plan(D)
    assert plan is not None
    assert res.status == plan.status == "failed:KeyError"
    assert isinstance(res.error, KeyError)
    assert _lock(tmp_path).try_acquire()


async def test_run_session_cancel_records_interrupted_and_reraises(tmp_path):
    cache, s = ParquetCache(root=tmp_path), agent_settings()
    src = ScriptedSource(block=True)
    stack = make_stack(cache, s, src)
    task = asyncio.create_task(_run(stack, cache, s, tmp_path))
    await asyncio.wait_for(src.entered.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    plan = stack.records.read_terminal_plan(D)
    assert plan is not None
    assert plan.status == "failed:interrupted"
    assert _lock(tmp_path).try_acquire()


async def test_run_session_skips_when_lock_held_or_already_recorded(tmp_path):
    cache, s = ParquetCache(root=tmp_path), agent_settings()
    src = ScriptedSource(output=agent_output())
    stack = make_stack(cache, s, src)
    other = _lock(tmp_path)
    assert other.try_acquire()
    assert (await _run(stack, cache, s, tmp_path)).status == SKIPPED_BUSY
    assert src.calls == []
    assert stack.records.read("agent_runs", D).empty
    other.release()
    stack.records.write_terminal_plan(
        D, PlanSlot(source="agent", session=D, status="ok", score_threshold=0.6, rows=[])
    )
    assert (await _run(stack, cache, s, tmp_path)).status == SKIPPED_RECORDED
    assert src.calls == []


async def test_non_ok_output_carries_no_entries(tmp_path):
    cache, s = ParquetCache(root=tmp_path), agent_settings()
    stack = make_stack(
        cache, s, ScriptedSource(output=agent_output([ROW_ABC], status="budget_exhausted"))
    )
    await _run(stack, cache, s, tmp_path)
    plan = stack.records.read_terminal_plan(D)
    assert plan is not None
    assert plan.rows == []


async def test_precheck_failure_skips_decide_and_records_it(tmp_path):
    cache, s = ParquetCache(root=tmp_path), agent_settings()
    src = ScriptedSource(output=agent_output([ROW_ABC]))
    stack = make_stack(cache, s, src)
    res = await run_agent_session(
        stack,
        source_ctx(cache, s),
        session=D,
        now=NOW,
        backstop=LATE,
        lock=_lock(tmp_path),
        precheck_failure="failed:no_equity",
    )
    plan = stack.records.read_terminal_plan(D)
    assert src.calls == []
    assert res.status == "failed:no_equity"
    assert plan is not None
    assert plan.rows == []
