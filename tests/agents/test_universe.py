"""Phase 4 Task 4: the append-only dynamic universe log."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from squeeze_hunter.agents.universe import DynamicUniverse, sessions_after
from squeeze_hunter.data.cache import ParquetCache


def test_dynamic_ticker_active_for_ttl_sessions_across_thanksgiving(tmp_path: Path) -> None:
    u = DynamicUniverse(ParquetCache(root=tmp_path))
    u.record("ABCD", "admitted", date(2026, 11, 20), "r1")
    assert sessions_after(date(2026, 11, 20), date(2026, 12, 4)) == 9  # 11-26 is a holiday
    assert "ABCD" in u.active(date(2026, 12, 4), held=set(), ttl_sessions=10)
    assert "ABCD" not in u.active(date(2026, 12, 7), held=set(), ttl_sessions=10)
    assert "ABCD" in u.active(date(2026, 12, 7), held={"ABCD"}, ttl_sessions=10)


def test_events_after_the_session_are_invisible(tmp_path: Path) -> None:
    u = DynamicUniverse(ParquetCache(root=tmp_path))
    u.record("ABCD", "admitted", date(2026, 12, 10), "r1")
    assert u.active(date(2026, 12, 9), held=set(), ttl_sessions=10) == frozenset()


def test_ingest_set_keeps_bars_current_time_stop_plus_five_after_last_active(
    tmp_path: Path,
) -> None:
    u = DynamicUniverse(ParquetCache(root=tmp_path))
    u.record("ABCD", "admitted", date(2026, 10, 1), "r1")
    # active through 2026-10-14 (9 sessions after); kept 26 sessions after that
    assert "ABCD" in u.ingest_set(date(2026, 11, 19), held=set(), ttl_sessions=10, keep_sessions=26)
    assert "ABCD" not in u.ingest_set(
        date(2026, 11, 20), held=set(), ttl_sessions=10, keep_sessions=26
    )


def test_ingest_set_counts_from_the_last_held_event(tmp_path: Path) -> None:
    u = DynamicUniverse(ParquetCache(root=tmp_path))
    u.record("ABCD", "admitted", date(2026, 10, 1), "r1")
    u.record("ABCD", "held", date(2026, 11, 2), "r2")
    assert "ABCD" in u.ingest_set(date(2026, 11, 20), held=set(), ttl_sessions=10, keep_sessions=26)


def test_log_is_append_only_and_expire_writes_once(tmp_path: Path) -> None:
    u = DynamicUniverse(ParquetCache(root=tmp_path))
    u.record("ABCD", "admitted", date(2026, 11, 20), "r1")
    first = u.events().iloc[0].to_dict()
    assert u.expire(date(2026, 12, 7), held=set(), ttl_sessions=10, run_id="r2") == ["ABCD"]
    assert u.expire(date(2026, 12, 8), held=set(), ttl_sessions=10, run_id="r3") == []
    ev = u.events()
    assert list(ev["event"]) == ["admitted", "expired"]
    assert ev.iloc[0].to_dict() == first


def test_rerecording_the_same_event_keeps_the_first_row(tmp_path: Path) -> None:
    """Pre-flight ruling (T4): append_partition keeps the last duplicate, so
    record() must skip an existing (ticker, event, session) to stay append-only."""
    u = DynamicUniverse(ParquetCache(root=tmp_path))
    u.record("ABCD", "held", date(2026, 12, 7), "r1")
    first = u.events().iloc[0].to_dict()
    u.record("ABCD", "held", date(2026, 12, 7), "r2")
    ev = u.events()
    assert len(ev) == 1
    assert ev.iloc[0].to_dict() == first
