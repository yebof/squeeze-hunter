"""Phase 4 Task 19: agent gap and invalidation checks at live fill time."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from squeeze_hunter.backtest.cost_model import StockCostModel
from squeeze_hunter.broker.simulator import SimulatorBroker
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.decision.source import PlanSlot
from squeeze_hunter.execution.decisions import EntryDecision
from squeeze_hunter.execution.entries import EntryPath
from squeeze_hunter.execution.lifecycle import LifecycleState
from squeeze_hunter.telemetry import PortfolioTelemetry
from tests.agents.fakes import seed_bars

NOW = datetime(2026, 12, 11, 14, 40, tzinfo=UTC)  # 09:40 ET
DECISION_SESSION = date(2026, 12, 10)


def agent_decision(
    ticker: str,
    *,
    size_usd: float,
    invalidation_price: float | None = 9.0,
    limit_price: float | None = None,
) -> EntryDecision:
    return EntryDecision(
        ticker,
        0.7,
        "CAR",
        True,
        None,
        size_usd,
        source="agent",
        run_id="r1",
        report_id="rep",
        invalidation_price=invalidation_price,
        horizon_sessions=10,
        target_weight=0.04,
        limit_price=limit_price,
    )


def entry_path(
    tmp_path: Path, *, ref: float, planned: list[EntryDecision], seed: bool = True
) -> EntryPath:
    cache = ParquetCache(tmp_path)
    if seed:
        seed_bars(cache, "GME", DECISION_SESSION, 30, close=10.0)
    broker = SimulatorBroker(initial_cash=100_000.0, cost_model=StockCostModel())
    broker.last_marks["GME"] = ref
    path = EntryPath(
        cache=cache,
        settings=Settings(),
        tickers=["GME"],
        book=LifecycleState(),
        telemetry=PortfolioTelemetry(),
        broker=broker,
    )
    path.planned = planned
    path.planned_session = NOW.date()
    return path


def _buys(path: EntryPath) -> list[Any]:
    assert isinstance(path.broker, SimulatorBroker)
    return [o for o in path.broker.order_history.values() if o.side == "buy"]


async def test_live_agent_entry_skipped_on_gap_up_beyond_15_percent(tmp_path: Path) -> None:
    path = entry_path(tmp_path, ref=11.6, planned=[agent_decision("GME", size_usd=4000.0)])
    await path.execute_planned(NOW, kill_active=False)
    assert _buys(path) == []
    assert path.pending.open() == []
    assert "GME" not in path.book.positions


async def test_live_agent_entry_at_exactly_15_percent_goes_ahead(tmp_path: Path) -> None:
    path = entry_path(tmp_path, ref=11.5, planned=[agent_decision("GME", size_usd=4000.0)])
    await path.execute_planned(NOW, kill_active=False)
    assert len(_buys(path)) == 1


async def test_live_agent_entry_skipped_at_or_below_invalidation(tmp_path: Path) -> None:
    path = entry_path(
        tmp_path, ref=9.0, planned=[agent_decision("GME", size_usd=4000.0, invalidation_price=9.0)]
    )
    await path.execute_planned(NOW, kill_active=False)
    assert _buys(path) == []


async def test_live_agent_entry_skipped_without_decision_close(tmp_path: Path) -> None:
    path = entry_path(
        tmp_path, ref=10.0, planned=[agent_decision("GME", size_usd=4000.0)], seed=False
    )
    await path.execute_planned(NOW, kill_active=False)
    assert _buys(path) == []


async def test_live_agent_limit_is_min_of_agent_limit_and_bps_above_ref(tmp_path: Path) -> None:
    path = entry_path(
        tmp_path, ref=10.0, planned=[agent_decision("GME", size_usd=4000.0, limit_price=10.02)]
    )
    await path.execute_planned(NOW, kill_active=False)
    (order,) = _buys(path)
    assert order.limit_price == 10.02
    assert order.qty == int(4000 // 10.02)


async def test_live_agent_limit_above_bps_cap_uses_the_bps_limit(tmp_path: Path) -> None:
    path = entry_path(
        tmp_path, ref=10.0, planned=[agent_decision("GME", size_usd=4000.0, limit_price=11.0)]
    )
    await path.execute_planned(NOW, kill_active=False)
    (order,) = _buys(path)
    assert order.limit_price == 10.05
    assert order.qty == int(4000 // 10.05)


async def test_live_factor_entry_unchanged_by_fill_time_checks(tmp_path: Path) -> None:
    factor = EntryDecision("GME", 9.0, "CAR", True, None, 4000.0)
    path = entry_path(tmp_path, ref=15.0, planned=[factor])
    await path.execute_planned(NOW, kill_active=False)
    (order,) = _buys(path)
    assert order.qty == int(4000 // 15.0)


async def test_premarket_plan_drops_agent_rows_without_recheck_stamp(tmp_path: Path) -> None:
    path = entry_path(tmp_path, ref=10.0, planned=[])
    seed_bars(path.cache, "AMC", DECISION_SESSION, 30, close=10.0)
    base = {
        "score": 0.7,
        "setup_type": "CAR",
        "target_weight": 0.04,
        "run_id": "r1",
        "report_id": "rep",
        "invalidation_price": 9.0,
        "horizon_sessions": 10,
        "decision_close": 10.0,
    }
    slot = PlanSlot(
        source="agent",
        session=DECISION_SESSION,
        status="ok",
        score_threshold=0.6,
        rows=[{**base, "ticker": "GME", "recheck": "keep"}, {**base, "ticker": "AMC"}],
    )
    decisions = await path.plan(
        datetime(2026, 12, 11, 12, 0, tzinfo=UTC), slot, kill_active=False, kill_reason=None
    )
    assert {d.ticker for d in decisions} == {"GME"}
