"""Phase 4 Task 23: EOD ingest rescales held agent positions after a split."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from squeeze_hunter.agents.reference import record_splits
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.execution.book import new_position_meta
from squeeze_hunter.ingest.eod import EodIngestReport
from squeeze_hunter.monitor.alerts import Severity
from squeeze_hunter.runtime import RuntimeContext
from tests.agents.fakes import seed_bars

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


async def _rc(tmp_path: Path, positions: dict) -> RuntimeContext:
    rc = RuntimeContext(
        cache=ParquetCache(root=tmp_path), settings=Settings(), tickers=["GME"], mode="sim"
    )
    await rc.setup()
    rc.lifecycle_state.positions.update(positions)
    rc._notify = AsyncMock()  # type: ignore[method-assign]
    # These positions have no cached bars; the bar-gap alert (P5 Task 13) has
    # its own test, so keep _notify to the split alerts here.
    rc.check_agent_bar_gaps = AsyncMock(return_value=[])  # type: ignore[method-assign]
    return rc


def _report(splits_new: dict) -> EodIngestReport:
    return EodIngestReport(
        bars_updated={},
        bars_failed=[],
        finra="skipped:fresh",
        earnings="skipped:no_key",
        splits_new=splits_new,
    )


async def _ingest(rc: RuntimeContext, splits: dict, *, report_splits: dict | None = None) -> None:
    for t, ss in splits.items():
        record_splits(rc.cache, t, ss, detected=SPLIT)
    rep = _report(splits if report_splits is None else report_splits)
    with patch("squeeze_hunter.runtime.ingest_eod", AsyncMock(return_value=rep)):
        await rc.ingest_eod(now=NOW)


@pytest.mark.asyncio
async def test_ingest_split_rescales_held_agent_position_and_alerts_high(tmp_path: Path) -> None:
    gme = new_position_meta(ticker="GME", qty=50, entry_price=20.0, score=9.0, setup_type="CAR") | {
        "source": "factor"
    }
    gme_before = dict(gme)
    rc = await _rc(tmp_path, {"ABCD": _agent("ABCD"), "GME": gme})
    await _ingest(rc, {"ABCD": [(SPLIT, 0.1)], "GME": [(SPLIT, 0.1)]})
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
    rc = await _rc(tmp_path, {"ABCD": _agent("ABCD")})
    await _ingest(rc, {"ABCD": [(date(2026, 11, 2), 0.5)]})
    assert rc.lifecycle_state.positions["ABCD"]["entry_price"] == pytest.approx(1.0)
    rc._notify.assert_not_awaited()


@pytest.mark.asyncio
async def test_split_on_a_position_without_entry_session_alerts_without_rescale(
    tmp_path: Path,
) -> None:
    meta = _agent("ABCD")
    del meta["report_id"]
    rc = await _rc(tmp_path, {"ABCD": meta})
    await _ingest(rc, {"ABCD": [(SPLIT, 0.1)]})
    assert rc.lifecycle_state.positions["ABCD"]["entry_price"] == pytest.approx(1.0)
    assert rc._notify.await_args.kwargs["severity"] is Severity.HIGH
    assert "manual" in rc._notify.await_args.args[0]


@pytest.mark.asyncio
async def test_split_is_applied_once_across_repeated_ingests(tmp_path: Path) -> None:
    rc = await _rc(tmp_path, {"ABCD": _agent("ABCD")})
    await _ingest(rc, {"ABCD": [(SPLIT, 0.1)]})
    await _ingest(rc, {}, report_splits={})
    assert rc.lifecycle_state.positions["ABCD"]["entry_price"] == pytest.approx(10.0)
    assert rc._notify.await_count == 1


@pytest.mark.asyncio
async def test_split_recorded_by_a_failed_ingest_is_still_applied(tmp_path: Path) -> None:
    # Review F9: the split was recorded, then ingest raised; the report was
    # lost and the next ingest never reported the split again.
    rc = await _rc(tmp_path, {"ABCD": _agent("ABCD")})
    record_splits(rc.cache, "ABCD", [(SPLIT, 0.1)], detected=SPLIT)
    with patch("squeeze_hunter.runtime.ingest_eod", AsyncMock(side_effect=RuntimeError("429"))):
        assert not await rc.ingest_eod_safe(now=NOW)
    assert rc.lifecycle_state.positions["ABCD"]["entry_price"] == pytest.approx(10.0)


@pytest.mark.asyncio
async def test_split_missing_from_the_report_is_healed_from_the_split_log(tmp_path: Path) -> None:
    rc = await _rc(tmp_path, {"ABCD": _agent("ABCD")})
    await _ingest(rc, {"ABCD": [(SPLIT, 0.1)]}, report_splits={})
    assert rc.lifecycle_state.positions["ABCD"]["entry_price"] == pytest.approx(10.0)


@pytest.mark.asyncio
async def test_reverse_split_peak_is_rebuilt_from_post_split_bars(tmp_path: Path) -> None:
    # Review F13: the ex-date ticks left a post-split peak (10.0) in meta.
    rc = await _rc(tmp_path, {"ABCD": _agent("ABCD", qty=100, peak_price=10.0)})
    seed_bars(rc.cache, "ABCD", SPLIT, 10, close=10.4)  # re-backfilled, new units
    await _ingest(rc, {"ABCD": [(SPLIT, 0.1)]})
    meta = rc.lifecycle_state.positions["ABCD"]
    assert meta["peak_price"] == pytest.approx(10.4)
    assert meta["entry_price"] == pytest.approx(10.0)
