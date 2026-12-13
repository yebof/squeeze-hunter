"""RuntimeContext.agent_run / agent_run_safe (P5 Task 6)."""

from __future__ import annotations

import asyncio
import contextlib
from datetime import UTC, date, datetime

from squeeze_hunter.decision.source import PlanSlot
from tests.fakes.fake_source import (
    NOW,
    ROW_ABC,
    D,
    ScriptedSource,
    agent_output,
    agent_runtime,
)


async def test_agent_run_noops_on_non_trading_day_and_when_disabled(tmp_path):
    src = ScriptedSource(output=agent_output())
    rc = agent_runtime(tmp_path, src)
    assert await rc.agent_run(now=datetime(2026, 12, 12, 23, 0, tzinfo=UTC)) is None  # Saturday
    assert await rc.agent_run(now=datetime(2026, 12, 25, 23, 0, tzinfo=UTC)) is None  # Christmas
    rc.settings.agents.enabled = False
    assert await rc.agent_run(now=NOW) is None
    assert src.calls == []


async def test_agent_run_keys_records_to_et_session_in_winter(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(output=agent_output([ROW_ABC])))
    res = await rc.agent_run(now=datetime(2026, 12, 15, 1, 30, tzinfo=UTC))  # Mon 20:30 ET
    assert res is not None
    assert res.session == D
    assert rc.plan_slots["agent"].session == D
    assert rc.agent_stack is not None
    plan = rc.agent_stack.records.read_terminal_plan(D)
    assert plan is not None
    assert plan.status == "ok"
    assert rc.agent_stack.records.read_terminal_plan(date(2026, 12, 15)) is None


async def test_agent_run_leaves_the_factor_slot_alone(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(output=agent_output([ROW_ABC])))
    factor = PlanSlot(
        source="factor",
        session=D,
        status="ok",
        score_threshold=8.0,
        rows=[{"ticker": "GME", "score": 9.0, "setup_type": "CAR"}],
    )
    rc.plan_slots["factor"] = factor
    await rc.agent_run(now=NOW)
    assert rc.plan_slots["factor"] is factor
    assert rc.plan_slots["agent"].rows[0]["ticker"] == "ABC"


async def test_overlapping_agent_run_is_skipped(tmp_path):
    src = ScriptedSource(block=True)
    rc = agent_runtime(tmp_path, src)
    first = asyncio.create_task(rc.agent_run_safe(now=NOW))
    await asyncio.wait_for(src.entered.wait(), 1)
    assert await rc.agent_run(now=NOW) is None
    assert src.calls == [D]
    first.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await first


async def test_agent_run_safe_records_failure_and_returns_false(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(raises=KeyError("bug")))
    assert await rc.agent_run_safe(now=NOW) is False
    assert rc.agent_stack is not None
    plan = rc.agent_stack.records.read_terminal_plan(D)
    assert plan is not None
    assert plan.status == rc.plan_slots["agent"].status == "failed:KeyError"


async def test_agent_run_without_equity_records_failed_no_equity(tmp_path):
    src = ScriptedSource(output=agent_output())
    rc = agent_runtime(tmp_path, src)
    rc.telemetry.equity_history.clear()
    res = await rc.agent_run(now=NOW)
    assert res is not None
    assert res.status == "failed:no_equity"
    assert src.calls == []
