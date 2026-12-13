"""Phase 4 Task 3: session-dated market cap, float and split snapshots."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from squeeze_hunter.agents.reference import (
    float_shares,
    known_splits,
    market_cap,
    record_splits,
    refresh_reference,
    session_close,
)
from squeeze_hunter.data.cache import ParquetCache
from tests.agents.fakes import FakeShareCounts, seed_bars

S = date(2026, 12, 11)
NOW = datetime(2026, 12, 11, 22, 0, tzinfo=UTC)


async def test_market_cap_snapshot_is_shares_outstanding_times_session_close(
    tmp_path: Path,
) -> None:
    cache = ParquetCache(root=tmp_path)
    seed_bars(cache, "ABCD", S, 40, close=12.5)
    rep = await refresh_reference(
        ["ABCD", "NOPE"],
        S,
        cache,
        FakeShareCounts({"ABCD": (40_000_000, 30_000_000)}),
        now=NOW,
    )
    assert rep.written == ["ABCD"]
    assert rep.failed == {"NOPE": "no_bar_for_session"}
    assert market_cap(cache, "ABCD", S) == pytest.approx(500_000_000.0)
    assert float_shares(cache, "ABCD", S) == 30_000_000
    assert session_close(cache, "ABCD", S) == pytest.approx(12.5)
    assert market_cap(cache, "ABCD", date(2026, 12, 10)) is None  # never carried over


async def test_reference_lookup_failure_is_isolated_per_ticker(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    for t in ("AAAA", "BBBB", "CCCC"):
        seed_bars(cache, t, S, 5)
    src = FakeShareCounts(
        {"BBBB": (10_000_000, None), "CCCC": (None, 5_000_000)},
        fail={"AAAA": ConnectionError("down")},
    )
    rep = await refresh_reference(["AAAA", "BBBB", "CCCC"], S, cache, src, now=NOW)
    assert rep.failed == {"AAAA": "ConnectionError", "CCCC": "no_shares_outstanding"}
    assert rep.written == ["BBBB"]
    assert float_shares(cache, "BBBB", S) is None
    assert market_cap(cache, "CCCC", S) is None


def test_record_splits_returns_only_new_ones(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    assert record_splits(cache, "ABCD", [(date(2025, 1, 2), 4.0)], detected=S) == [
        (date(2025, 1, 2), 4.0)
    ]
    assert record_splits(cache, "ABCD", [(date(2025, 1, 2), 4.0)], detected=S) == []
    assert known_splits(cache, "ABCD") == [(date(2025, 1, 2), 4.0)]
    assert known_splits(cache, "OTHER") == []
