"""P6 — per-dataset freshness stamps next to the parquet cache."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from squeeze_hunter.ingest.freshness import (
    dataset_age_days,
    dataset_session_lag,
    read_freshness,
    record_freshness,
)


def test_record_and_age(tmp_path: Path) -> None:
    now = datetime(2026, 6, 10, 22, 0, tzinfo=UTC)
    record_freshness(tmp_path, "bars", as_of=now - timedelta(days=2), rows=18, now=now)
    record_freshness(tmp_path, "short_interest", as_of=now - timedelta(days=30), rows=400, now=now)
    stamps = read_freshness(tmp_path)
    assert stamps["bars"]["rows"] == 18
    assert dataset_age_days(tmp_path, "bars", now) == pytest.approx(2.0)
    assert dataset_age_days(tmp_path, "short_interest", now) == pytest.approx(30.0)
    assert dataset_age_days(tmp_path, "earnings", now) is None


def test_missing_or_corrupt_file_reads_as_empty(tmp_path: Path) -> None:
    assert read_freshness(tmp_path) == {}
    (tmp_path / "_freshness.json").write_text("{nope")
    assert read_freshness(tmp_path) == {}


@pytest.mark.parametrize(
    ("newest", "now", "lag"),
    [
        (
            datetime(2026, 12, 4, 5, tzinfo=UTC),
            datetime(2026, 12, 7, 13, tzinfo=UTC),
            0,
        ),  # Mon, Fri bar
        (
            datetime(2026, 11, 25, 5, tzinfo=UTC),
            datetime(2026, 11, 27, 13, tzinfo=UTC),
            0,
        ),  # Thanksgiving
        (
            datetime(2026, 12, 4, tzinfo=UTC),
            datetime(2026, 12, 7, 13, tzinfo=UTC),
            0,
        ),  # UTC-midnight
        (datetime(2026, 6, 5, 4, tzinfo=UTC), datetime(2026, 6, 8, 12, tzinfo=UTC), 0),  # EDT stamp
        (
            datetime(2026, 12, 7, 5, tzinfo=UTC),
            datetime(2026, 12, 8, 3, tzinfo=UTC),
            0,
        ),  # Mon 22:00 ET
        (
            datetime(2026, 12, 7, 5, tzinfo=UTC),
            datetime(2026, 12, 9, 13, tzinfo=UTC),
            1,
        ),  # Tue missing
        (
            datetime(2026, 12, 3, 5, tzinfo=UTC),
            datetime(2026, 12, 7, 13, tzinfo=UTC),
            1,
        ),  # Fri missing
        (
            datetime(2026, 11, 25, 5, tzinfo=UTC),
            datetime(2026, 11, 30, 13, tzinfo=UTC),
            1,
        ),  # half day
    ],
)
def test_dataset_session_lag_counts_nyse_sessions(
    tmp_path: Path, newest: datetime, now: datetime, lag: int
) -> None:
    record_freshness(tmp_path, "bars", as_of=newest, rows=1, now=newest)
    assert dataset_session_lag(tmp_path, "bars", now) == lag
    assert dataset_session_lag(tmp_path, "earnings", now) is None
