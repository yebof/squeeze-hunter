"""Phase 2 Task 22: per-source plan slots replace last_candidates
(spec 2026-12-12 §6.1)."""

from __future__ import annotations

import dataclasses
import json
from datetime import UTC, date, datetime

import pytest

from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.decision.source import PlanSlot
from squeeze_hunter.runtime import RuntimeContext
from tests.execution.test_agent_exits import _agent_meta
from tests.fakes.scripted_source import agent_row
from tests.fakes.slots import factor_slot
from tests.runtime.test_auto_enter import _PREMARKET, _rc
from tests.runtime.test_daily_jobs import _seed, _settings_with_weights

AGENT_SLOT = PlanSlot(
    source="agent", session=date(2024, 5, 10), status="ok", score_threshold=0.6, rows=[agent_row()]
)


async def test_nightly_scan_leaves_agent_position_scores_alone(tmp_path) -> None:
    cache = ParquetCache(root=tmp_path)
    _seed(cache)
    rc = RuntimeContext(cache=cache, settings=_settings_with_weights(), tickers=["GME"], mode="sim")
    rc.lifecycle_state.positions["GME"] = _agent_meta(current_score=0.8)
    await rc.setup()
    await rc.nightly_scan(now=datetime(2024, 5, 13, 22, 0, tzinfo=UTC))
    assert rc.lifecycle_state.positions["GME"]["current_score"] == 0.8
    assert rc.plan_slots["factor"].session == date(2024, 5, 13)


async def test_factor_scan_after_agent_run_does_not_change_agent_slot(tmp_path) -> None:
    cache = ParquetCache(root=tmp_path)
    _seed(cache)
    rc = RuntimeContext(cache=cache, settings=_settings_with_weights(), tickers=["GME"], mode="sim")
    await rc.setup()
    rc.plan_slots["agent"] = AGENT_SLOT
    await rc.nightly_scan(now=datetime(2024, 5, 13, 22, 0, tzinfo=UTC))
    assert rc.plan_slots["agent"] is AGENT_SLOT
    assert rc.last_candidates is not None
    assert "GME" in set(rc.last_candidates["ticker"])


async def test_plan_uses_slot_threshold_and_agent_weight(tmp_path) -> None:
    rc = await _rc(tmp_path, auto_enter=True)
    slot = PlanSlot(
        source="agent",
        session=date(2026, 6, 9),
        status="ok",
        score_threshold=0.6,
        rows=[agent_row(conviction=0.7, weight=0.10) | {"recheck": "keep"}],
    )
    decisions = await rc.entries.plan(_PREMARKET, slot, kill_active=False, kill_reason=None)
    equity = await rc.broker.get_equity_usd()
    assert [(d.ticker, d.accepted, d.source) for d in decisions] == [("GME", True, "agent")]
    assert decisions[0].size_usd == pytest.approx(equity * 0.04)


async def test_stale_plan_slot_plans_nothing(tmp_path) -> None:
    rc = await _rc(tmp_path, auto_enter=True)
    rc.plan_slots["factor"] = dataclasses.replace(factor_slot(_PREMARKET), session=date(2026, 6, 8))
    await rc.premarket_verify(now=_PREMARKET)
    assert rc.planned_entries == []


async def test_failed_status_slot_plans_nothing(tmp_path) -> None:
    rc = await _rc(tmp_path, auto_enter=True)
    rc.plan_slots["factor"] = dataclasses.replace(
        factor_slot(_PREMARKET, rows=[]), status="killswitch"
    )
    await rc.premarket_verify(now=_PREMARKET)
    assert rc.planned_entries == []


async def test_premarket_reads_only_the_configured_source_slot(tmp_path) -> None:
    rc = await _rc(tmp_path, auto_enter=True)  # fresh factor slot already set
    rc.settings.agents.enabled = True
    rc.settings.decision.source = "agent"
    await rc.premarket_verify(now=_PREMARKET)
    assert rc.planned_entries == []


async def test_restart_between_scan_and_premarket_keeps_the_plan(tmp_path) -> None:
    rc = await _rc(tmp_path, auto_enter=True)
    rc.plan_slots["agent"] = AGENT_SLOT
    snap = json.loads(json.dumps(rc._snapshot(), default=str))
    fresh = RuntimeContext(cache=rc.cache, settings=rc.settings, tickers=["GME"], mode="sim")
    fresh._restore(snap)
    assert fresh.plan_slots == rc.plan_slots
    await fresh.setup()
    await fresh.premarket_verify(now=_PREMARKET)
    assert [d.ticker for d in fresh.planned_entries] == ["GME"]


async def test_restore_skips_malformed_plan_slot(tmp_path) -> None:
    rc = RuntimeContext(
        cache=ParquetCache(tmp_path), settings=Settings(), tickers=["GME"], mode="sim"
    )
    rc._restore(
        {
            "plan_slots": {
                "agent": {"source": "agent"},
                "factor": factor_slot(_PREMARKET).to_dict(),
            }
        }
    )
    assert list(rc.plan_slots) == ["factor"]
