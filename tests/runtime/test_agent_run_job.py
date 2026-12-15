"""RuntimeContext.agent_run / agent_run_safe (P5 Task 6)."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import json
from datetime import UTC, date, datetime

import pytest

from squeeze_hunter.decision.source import PlanSlot
from squeeze_hunter.monitor.metrics import MetricsRegistry
from squeeze_hunter.runtime import RuntimeContext
from squeeze_hunter.store.state import JsonStateStore
from tests.fakes.fake_source import (
    NOW,
    ROW_ABC,
    D,
    ScriptedSource,
    agent_output,
    agent_runtime,
    agent_settings,
    position,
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


async def _mutate_b(session, ctx):  # a source that writes to the book whatever decision.source says
    ctx.book.positions["B"]["agent_action"] = {
        "action": "exit",
        "session": session.isoformat(),
        "run_id": "r",
    }
    ctx.book.positions["B"]["current_score"] = 0.1


async def test_shadow_mode_records_plan_but_applies_nothing(tmp_path):
    src = ScriptedSource(output=agent_output([ROW_ABC]), on_enter=_mutate_b)
    rc = agent_runtime(tmp_path, src, settings=agent_settings(source="factor"))
    rc.lifecycle_state.positions["B"] = position("B", source="agent", score=0.7)
    before = copy.deepcopy(rc.lifecycle_state.positions)
    res = await rc.agent_run(now=NOW)
    assert res is not None
    assert res.status == "ok"
    assert rc.lifecycle_state.positions == before
    assert src.contexts[0].book is not rc.lifecycle_state
    assert src.contexts[0].book.exit_sink is None
    assert rc.plan_slots["agent"].rows[0]["ticker"] == "ABC"
    assert rc.agent_stack is not None
    plan = rc.agent_stack.records.read_terminal_plan(D)
    assert plan is not None
    assert plan.status == "ok"


async def test_source_switch_with_open_positions_keeps_owners(tmp_path):
    s = agent_settings(source="agent")
    src = ScriptedSource(output=agent_output(), on_enter=_mutate_b)
    rc = agent_runtime(tmp_path, src, settings=s)
    rc.lifecycle_state.positions = {
        "A": position("A", source="factor", score=9.1),
        "B": position("B", source="agent", score=0.7),
        "C": position("C", source="adopted", score=0.0),
    }
    await rc.agent_run(now=NOW)
    assert src.contexts[0].book is rc.lifecycle_state
    assert rc.lifecycle_state.positions["B"]["current_score"] == 0.1
    s.decision.source = "factor"  # switch with A, B, C open
    rc.lifecycle_state.positions["B"]["current_score"] = 0.7
    await rc.agent_run(now=datetime(2026, 12, 15, 23, 0, tzinfo=UTC))
    assert src.contexts[1].book is not rc.lifecycle_state
    assert rc.lifecycle_state.positions["B"]["current_score"] == 0.7
    rc2 = RuntimeContext(cache=rc.cache, settings=s, tickers=["GME"], mode="paper")
    rc2._restore(json.loads(json.dumps(rc._snapshot(), default=str)))
    assert {t: m["source"] for t, m in rc2.lifecycle_state.positions.items()} == {
        "A": "factor",
        "B": "agent",
        "C": "adopted",
    }
    assert rc2.lifecycle_state.positions["A"]["current_score"] == 9.1


async def test_agent_run_updates_spend_and_success_metrics_and_survives_restart(tmp_path):
    async def spend(session, ctx):
        assert rc.agent_stack is not None
        res = await rc.agent_stack.ledger.reserve(
            kind="llm", namespace="live", session=session, stage="research", usd=3.0
        )
        assert res is not None
        await rc.agent_stack.ledger.settle(res, actual_usd=2.4, detail={})

    rc = agent_runtime(tmp_path, ScriptedSource(output=agent_output(), on_enter=spend))
    rc.metrics_registry = MetricsRegistry()
    await rc.agent_run(now=NOW)
    v = rc.metrics_registry.registry.get_sample_value
    assert v("sh_llm_spend_usd", {"period": "session"}) == pytest.approx(2.4)
    assert v("sh_llm_spend_usd", {"period": "month"}) == pytest.approx(2.4)
    assert v("sh_agent_run_last_success_timestamp") == NOW.timestamp()
    rc2 = RuntimeContext(cache=rc.cache, settings=rc.settings, tickers=["GME"], mode="paper")
    rc2._restore(json.loads(json.dumps(rc._snapshot(), default=str)))
    assert rc2.agent_last_success_at == NOW


async def test_failed_agent_run_does_not_mark_success(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(output=agent_output(status="budget_exhausted")))
    rc.metrics_registry = MetricsRegistry()
    await rc.agent_run(now=NOW)
    assert rc.agent_last_success_at is None
    assert rc.metrics_registry.registry.get_sample_value("sh_agent_run_last_success_timestamp") == 0


def test_restore_tolerates_a_malformed_agents_section(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(output=agent_output()))
    snap = json.loads(json.dumps(rc._snapshot(), default=str))
    snap["agents"] = {"last_success_at": "not-a-time", "budget_low_alerted_month": 7}
    rc._restore(snap)
    assert rc.agent_last_success_at is None
    assert rc.budget_low_alerted_month is None
    snap["agents"] = "junk"
    rc._restore(snap)
    assert rc.agent_last_success_at is None


async def test_setup_rearms_success_gauge_from_snapshot(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(output=agent_output()))
    await rc.agent_run(now=NOW)
    store = JsonStateStore(tmp_path / "state.json")
    store.save(rc._snapshot())
    fresh = RuntimeContext(
        cache=rc.cache, settings=rc.settings, tickers=[], mode="sim", state_store=store
    )
    await fresh.setup()
    assert fresh.metrics_registry is not None
    v = fresh.metrics_registry.registry.get_sample_value
    assert v("sh_agent_run_last_success_timestamp") == NOW.timestamp()
