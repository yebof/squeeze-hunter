"""Phase 2 Task 14: ExitLog keyed by ET trading session (spec 2026-12-12 §9)."""

from __future__ import annotations

from datetime import UTC, datetime

from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.execution.book import new_position_meta
from squeeze_hunter.execution.exit_log import EXIT_COLUMNS, ExitLog, exit_row
from squeeze_hunter.runtime import RuntimeContext


def _row(ts, reason="hard_stop", source="factor", partial=False):
    meta = new_position_meta(
        ticker="GME", qty=100, entry_price=100.0, score=9.0, setup_type="CAR"
    ) | {"source": source}
    return exit_row(meta, ts=ts, ticker="GME", qty=100, price=90.0, reason=reason, partial=partial)


def test_exit_log_keys_rows_by_et_session(tmp_path) -> None:
    log = ExitLog(ParquetCache(tmp_path), "live")
    log.record(_row(datetime(2026, 12, 1, 1, 30, tzinfo=UTC)))  # Mon 20:30 EST
    log.record(_row(datetime(2026, 12, 12, 15, 0, tzinfo=UTC)))  # Saturday
    names = sorted(p.name for p in (tmp_path / "exit_decisions").glob("*.parquet"))
    assert names == ["live__2026-11-30.parquet", "live__2026-12-11.parquet"]
    frame = ParquetCache(tmp_path).read_partition("exit_decisions", "live__2026-11-30")
    assert list(frame.columns) == EXIT_COLUMNS


def test_exit_log_read_closed_filters_full_exits_by_source(tmp_path) -> None:
    log = ExitLog(ParquetCache(tmp_path), "live")
    log.record(_row(datetime(2026, 6, 8, 15, tzinfo=UTC), "agent_exit", "agent"))
    log.record(_row(datetime(2026, 6, 9, 15, tzinfo=UTC), "agent_trim", "agent", partial=True))
    log.record(_row(datetime(2026, 6, 10, 15, tzinfo=UTC), "hard_stop", "factor"))
    ExitLog(ParquetCache(tmp_path), "sim-run1").record(
        _row(datetime(2026, 6, 10, 16, tzinfo=UTC), "agent_exit", "agent")
    )
    assert list(log.read_closed(10, source="agent")["reason"]) == ["agent_exit"]
    assert list(log.read_closed(10)["source"]) == ["factor", "agent"]
    assert len(log.read_closed(1)) == 1


async def test_runtime_routes_lifecycle_exits_to_exit_log(tmp_path) -> None:
    rc = RuntimeContext(
        cache=ParquetCache(tmp_path), settings=Settings(), tickers=["GME"], mode="sim"
    )
    rc.lifecycle_state.record_exit(_row(datetime(2026, 6, 10, 14, tzinfo=UTC)))
    assert len(rc.exit_log.read_closed(10)) == 1


def test_read_closed_drops_reconciled_flat_duplicate_of_a_priced_exit(tmp_path) -> None:
    """Review I2: an emergency flatten followed by the daemon's reconcile (the
    next session after a restart) logs the same lot twice; the closed-trade
    history keeps only the priced exit."""
    log = ExitLog(ParquetCache(tmp_path), "live")
    log.record(_row(datetime(2026, 6, 10, 15, tzinfo=UTC), "manual_flatten", "agent"))
    log.record(_row(datetime(2026, 6, 11, 13, tzinfo=UTC), "reconciled_flat", "agent"))
    log.record(_row(datetime(2026, 6, 16, 13, tzinfo=UTC), "reconciled_flat", "agent"))
    closed = log.read_closed(10)
    assert list(closed["reason"]) == ["reconciled_flat", "manual_flatten"]
    assert closed.iloc[0]["ts"].date().isoformat() == "2026-06-16"
