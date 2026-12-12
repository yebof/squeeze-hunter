"""Phase 2 Task 15: reconcile ownership and reconciled_flat (spec 2026-12-12 §6.1, §9)."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

from squeeze_hunter.broker.base import PositionSnapshot
from squeeze_hunter.execution.lifecycle import LifecycleState
from squeeze_hunter.execution.reconcile import reconcile_book
from squeeze_hunter.telemetry import PortfolioTelemetry
from tests.execution.test_agent_exits import _agent_meta

NOW = datetime(2026, 6, 10, 14, tzinfo=UTC)


def _broker(snapshots: list[PositionSnapshot]) -> MagicMock:
    broker = MagicMock()
    broker.get_positions = AsyncMock(return_value=snapshots)
    return broker


async def test_reconcile_marks_adopted_lots_source_adopted() -> None:
    book = LifecycleState()
    await reconcile_book(
        _broker([PositionSnapshot("AMC", 10, 5.0)]), book, PortfolioTelemetry(), full=True, now=NOW
    )
    meta = book.positions["AMC"]
    assert (meta["source"], meta["setup_type"], meta["entry_score"]) == ("adopted", "Mixed", 0.0)


async def test_reconcile_drop_records_reconciled_flat_exit() -> None:
    sink: list[dict] = []
    book = LifecycleState(positions={"GME": _agent_meta()}, exit_sink=sink.append)
    await reconcile_book(_broker([]), book, PortfolioTelemetry(), full=True, now=NOW)
    assert "GME" not in book.positions
    assert (sink[0]["reason"], sink[0]["qty"], sink[0]["source"], sink[0]["ts"]) == (
        "reconciled_flat",
        100,
        "agent",
        NOW,
    )
    assert math.isnan(sink[0]["price"])
    assert math.isnan(sink[0]["realized"])


async def test_reconcile_drops_phantom_even_when_exit_log_write_fails() -> None:
    """Review C1: the reconcile drop must not depend on the exit log."""

    def broken_sink(row: dict) -> None:
        raise OSError("disk full")

    book = LifecycleState(positions={"GME": _agent_meta()}, exit_sink=broken_sink)
    await reconcile_book(_broker([]), book, PortfolioTelemetry(), full=True, now=NOW)
    assert "GME" not in book.positions
