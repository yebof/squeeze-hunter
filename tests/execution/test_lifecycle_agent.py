"""Phase 2 Task 13: lifecycle trims, the live hold window and exit rows
(spec 2026-12-12 §6.3 items 2-3, §9)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest

from squeeze_hunter.broker.base import BrokerOrder, Quote
from squeeze_hunter.execution.exit_log import EXIT_COLUMNS
from squeeze_hunter.execution.lifecycle import LifecycleState, manage_positions
from tests.execution.test_agent_exits import _agent_meta, _factor_meta

EARLY = datetime(2026, 6, 10, 13, 32, tzinfo=UTC)  # 09:32 ET, inside the 5-minute hold
LATE = datetime(2026, 6, 10, 13, 36, tzinfo=UTC)
EXIT = {"action": "exit", "session": date(2026, 6, 9), "run_id": "run-2"}
TRIM = {"action": "trim", "session": date(2026, 6, 9), "run_id": "run-2"}


def _broker(price: float, *, status: str = "filled") -> MagicMock:
    broker = MagicMock()
    broker.fetch_quote = AsyncMock(
        return_value=Quote(ticker="GME", bid=price, ask=price, last=price, timestamp_ns=0)
    )
    n = {"i": 0}

    async def submit_sell(*, ticker, qty, limit_price, ts):
        n["i"] += 1
        filled = qty if status == "filled" else 0
        return BrokerOrder(
            broker_order_id=f"sell-{n['i']}",
            ticker=ticker,
            side="sell",
            qty=qty,
            limit_price=limit_price,
            status=status,
            filled_qty=filled,
            avg_fill_price=price if status == "filled" else None,
        )

    broker.submit_sell = AsyncMock(side_effect=submit_sell)
    return broker


async def test_lifecycle_holds_agent_action_until_entry_window() -> None:
    state = LifecycleState(positions={"GME": _agent_meta(agent_action=EXIT)})
    broker = _broker(100.0)
    await manage_positions(state, broker, EARLY)
    broker.submit_sell.assert_not_called()
    await manage_positions(state, broker, LATE)
    assert "GME" not in state.positions
    assert state.exits[-1]["reason"] == "agent_exit"


async def test_lifecycle_window_never_holds_a_stop() -> None:
    state = LifecycleState(positions={"GME": _agent_meta(agent_action=EXIT)})
    await manage_positions(state, _broker(87.0), EARLY)
    assert state.exits[-1]["reason"] == "hard_stop"


async def test_lifecycle_submits_agent_trim_and_consumes_it_on_fill() -> None:
    state = LifecycleState(positions={"GME": _agent_meta(agent_action=TRIM)})
    broker = _broker(100.0)
    await manage_positions(state, broker, LATE)
    meta = state.positions["GME"]
    assert (meta["qty"], meta["agent_trimmed"], "agent_action" in meta) == (50, True, False)
    row = state.exits[-1]
    assert (row["reason"], row["qty"], row["partial"], row["source"], row["run_id"]) == (
        "agent_trim",
        50,
        True,
        "agent",
        "run-1",
    )
    await manage_positions(state, broker, LATE + timedelta(minutes=1))
    assert broker.submit_sell.await_count == 1


async def test_lifecycle_pending_trim_reconciled_as_trim() -> None:
    state = LifecycleState(positions={"GME": _agent_meta(agent_action=TRIM)})
    broker = _broker(100.0, status="pending")
    await manage_positions(state, broker, LATE)
    meta = state.positions["GME"]
    assert (meta["pending_action"], meta["agent_trimmed"], meta["pending_limit"] > 0) == (
        "trim",
        False,
        True,
    )
    broker.get_position_qty = AsyncMock(return_value=50)
    broker.cancel_order = AsyncMock(return_value=True)
    await manage_positions(state, broker, LATE + timedelta(minutes=1))
    assert (meta["qty"], meta["agent_trimmed"], "agent_action" in meta) == (50, True, False)
    assert state.exits[-1]["reason"] == "reconciled_filled_trim"


async def test_lifecycle_exit_rows_carry_price_realized_and_source() -> None:
    sink: list[dict] = []
    state = LifecycleState(positions={"GME": _factor_meta()}, exit_sink=sink.append)
    await manage_positions(state, _broker(85.0), LATE)
    row = state.exits[-1]
    assert list(row) == EXIT_COLUMNS
    assert sink == [row]
    assert (row["side"], row["price"], row["reason"], row["partial"], row["source"]) == (
        "sell",
        85.0,
        "hard_stop",
        False,
        "factor",
    )
    assert row["realized"] == pytest.approx((85.0 - 100.0) * 100)


async def test_lifecycle_uses_agent_trailing_for_agent_positions() -> None:
    state = LifecycleState(positions={"GME": _agent_meta(peak_price=150.0)}, agent_trailing=0.10)
    await manage_positions(state, _broker(134.0), LATE)
    assert state.exits[-1]["reason"] == "trailing_stop"


async def test_lifecycle_books_fill_even_when_exit_log_write_fails() -> None:
    """Review C1: a failing exit sink must not leave a filled sell in the book,
    or the next tick sells the same lot again into a short."""

    def broken_sink(row: dict) -> None:
        raise OSError("disk full")

    state = LifecycleState(positions={"GME": _factor_meta()}, exit_sink=broken_sink)
    broker = _broker(85.0)
    await manage_positions(state, broker, LATE)
    assert "GME" not in state.positions
    await manage_positions(state, broker, LATE + timedelta(minutes=1))
    assert broker.submit_sell.await_count == 1


async def test_lifecycle_logs_partial_fill_of_pending_full_exit() -> None:
    """Review I3: a pending full exit that partly filled between ticks must
    leave a partial row, or the closed trade's realized P&L is understated."""
    sink: list[dict] = []
    state = LifecycleState(positions={"GME": _factor_meta()}, exit_sink=sink.append)
    broker = _broker(85.0, status="pending")
    await manage_positions(state, broker, LATE)  # hard stop -> pending sell of 100
    broker.get_position_qty = AsyncMock(return_value=40)  # 60 filled meanwhile
    broker.cancel_order = AsyncMock(return_value=True)
    await manage_positions(state, broker, LATE + timedelta(minutes=1))
    partial = [r for r in sink if r["reason"] == "reconciled_partial_exit"]
    assert len(partial) == 1
    assert (partial[0]["qty"], partial[0]["partial"]) == (60, True)
    assert partial[0]["price"] > 0
    assert state.positions["GME"]["qty"] == 40
