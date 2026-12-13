"""Phase 4 Task 23: EOD ingest rescales held agent positions after a split."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.execution.book import new_position_meta
from squeeze_hunter.ingest.eod import EodIngestReport
from squeeze_hunter.monitor.alerts import Severity
from squeeze_hunter.runtime import RuntimeContext

NOW = datetime(2026, 12, 10, 22, 0, tzinfo=UTC)  # 17:00 ET
SPLIT = date(2026, 12, 10)


def _agent(ticker: str, **over):
    m = new_position_meta(ticker=ticker, qty=1000, entry_price=1.0, score=0.7, setup_type="CAR")
    return (
        m
        | {
            "source": "agent",
            "run_id": "r0",
            "report_id": f"2026-12-01_{ticker}_r0",
            "agent_stop_price": 0.9,
        }
        | over
    )


async def _run(tmp_path: Path, positions: dict, splits_new: dict) -> RuntimeContext:
    rc = RuntimeContext(
        cache=ParquetCache(root=tmp_path), settings=Settings(), tickers=["GME"], mode="sim"
    )
    await rc.setup()
    rc.lifecycle_state.positions.update(positions)
    rc._notify = AsyncMock()  # type: ignore[method-assign]
    report = EodIngestReport(
        bars_updated={},
        bars_failed=[],
        finra="skipped:fresh",
        earnings="skipped:no_key",
        splits_new=splits_new,
    )
    with patch("squeeze_hunter.runtime.ingest_eod", AsyncMock(return_value=report)):
        await rc.ingest_eod(now=NOW)
    return rc


@pytest.mark.asyncio
async def test_ingest_split_rescales_held_agent_position_and_alerts_high(tmp_path: Path) -> None:
    gme = new_position_meta(ticker="GME", qty=50, entry_price=20.0, score=9.0, setup_type="CAR") | {
        "source": "factor"
    }
    gme_before = dict(gme)
    rc = await _run(
        tmp_path,
        {"ABCD": _agent("ABCD"), "GME": gme},
        {"ABCD": [(SPLIT, 0.1)], "GME": [(SPLIT, 0.1)]},
    )
    abcd = rc.lifecycle_state.positions["ABCD"]
    assert abcd["entry_price"] == pytest.approx(10.0)
    assert abcd["agent_stop_price"] == pytest.approx(9.0)
    assert abcd["qty"] == 100  # sim: no broker tracks the split
    assert rc.lifecycle_state.positions["GME"] == gme_before
    rc._notify.assert_awaited()
    text = rc._notify.await_args.args[0]
    assert "ABCD" in text
    assert "0.1" in text
    assert rc._notify.await_args.kwargs["severity"] is Severity.HIGH


@pytest.mark.asyncio
async def test_split_before_the_entry_is_not_applied(tmp_path: Path) -> None:
    rc = await _run(tmp_path, {"ABCD": _agent("ABCD")}, {"ABCD": [(date(2026, 11, 2), 0.5)]})
    assert rc.lifecycle_state.positions["ABCD"]["entry_price"] == pytest.approx(1.0)
    rc._notify.assert_not_awaited()


@pytest.mark.asyncio
async def test_split_on_a_position_without_entry_session_alerts_without_rescale(
    tmp_path: Path,
) -> None:
    meta = _agent("ABCD")
    del meta["report_id"]
    rc = await _run(tmp_path, {"ABCD": meta}, {"ABCD": [(SPLIT, 0.1)]})
    assert rc.lifecycle_state.positions["ABCD"]["entry_price"] == pytest.approx(1.0)
    assert rc._notify.await_args.kwargs["severity"] is Severity.HIGH
    assert "manual" in rc._notify.await_args.args[0]
