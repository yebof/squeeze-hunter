"""Phase 3 Task 4: the point-in-time social archive (Review Focus P3-a)."""

from __future__ import annotations

import subprocess
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.social.archive import SocialArchive
from tests.fakes.fake_social import make_post

D = date(2026, 12, 11)
FAR = datetime(2030, 1, 1, tzinfo=UTC)


def _at(h: int, m: int = 0) -> datetime:
    return datetime(2026, 12, 11, h, m, tzinfo=UTC)


def test_archive_round_trips_posts_by_session(tmp_path):
    a = SocialArchive(ParquetCache(root=tmp_path))
    p1 = make_post(post_id="t3_a", created_at=datetime(2026, 12, 11, 19, tzinfo=UTC))
    p2 = make_post(post_id="t3_b", platform="x", source="x", title=None)
    assert a.append(D, [p2, p1]) == 2
    assert a.append(D, [p1]) == 0
    assert a.read(D, D, cutoff=FAR, fetched_by=None) == [p1, p2]


def test_archive_read_applies_cutoff_and_fetched_by_before_dedup(tmp_path):
    a = SocialArchive(ParquetCache(root=tmp_path))
    d2 = date(2026, 12, 14)
    a.append(
        D,
        [
            make_post(post_id="t3_a", fetched_at=datetime(2026, 12, 11, 22, 31, tzinfo=UTC)),
            make_post(post_id="t3_r", fetched_by="run-1"),
        ],
    )
    a.append(
        d2,
        [
            make_post(
                post_id="t3_a", fetched_at=datetime(2026, 12, 14, 22, 31, tzinfo=UTC), score=99
            )
        ],
    )
    early = a.read(D, d2, cutoff=datetime(2026, 12, 11, 23, tzinfo=UTC))
    assert [(p.post_id, p.score) for p in early] == [("t3_a", 10)]
    assert [p.post_id for p in a.read(D, d2, cutoff=FAR)] == ["t3_a"]  # deduped across partitions
    assert {p.post_id for p in a.read(D, d2, cutoff=FAR, fetched_by=None)} == {"t3_a", "t3_r"}


def test_archive_dedup_keeps_ingest_row_and_earliest_fetch(tmp_path):
    a = SocialArchive(ParquetCache(root=tmp_path))
    a.append(D, [make_post(fetched_by="premarket", fetched_at=_at(12, 30), score=1)])
    a.append(D, [make_post(fetched_by="ingest", fetched_at=_at(22, 31), score=50)])
    a.append(D, [make_post(fetched_by="ingest", fetched_at=_at(23, 59), score=99)])  # re-run
    a.append(
        D, [make_post(fetched_by="run-1", fetched_at=_at(23, 30), score=70)]
    )  # candidate check
    (only,) = a.read(D, D, cutoff=FAR, fetched_by=None)
    assert (only.fetched_by, only.fetched_at, only.score) == ("ingest", _at(22, 31), 50)
    assert len(a.read(D, D, cutoff=_at(23, 0))) == 1  # still visible to an 18:00 ET read


def test_archive_append_failure_leaves_previous_partition_intact(tmp_path):
    cache = ParquetCache(root=tmp_path)
    SocialArchive(cache).append(D, [make_post(post_id="t3_a")])

    def boom(table, where):
        Path(where).write_bytes(b"partial")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        SocialArchive(cache, write_table=boom).append(D, [make_post(post_id="t3_b")])
    assert [p.post_id for p in SocialArchive(cache).read(D, D, cutoff=FAR)] == ["t3_a"]
    assert [f.name for f in (tmp_path / "social_posts").iterdir()] == ["2026-12-11.parquet"]


def test_for_ticker_matches_labels_or_cashtags_within_cutoff(tmp_path):
    cache = ParquetCache(root=tmp_path)
    cache.write_partition(
        "social_labels",
        "live__2026-12-11",
        pd.DataFrame([{"platform": "reddit", "post_id": "t3_a", "ticker": "GME"}]),
    )
    a = SocialArchive(cache)
    a.append(
        D,
        [
            make_post(post_id="t3_a", text="the stock", score=5),
            make_post(post_id="t3_b", text="$gme moon", score=9),
            make_post(post_id="t3_c", text="AMC only"),
            make_post(
                post_id="t3_d", text="$GME", fetched_at=datetime(2026, 12, 12, 2, tzinfo=UTC)
            ),
        ],
    )
    cut = datetime(2026, 12, 11, 23, tzinfo=UTC)
    assert [p.post_id for p in a.for_ticker("GME", D, cut, 10, since_session=D)] == [
        "t3_b",
        "t3_a",
    ]
    assert [p.post_id for p in a.for_ticker("GME", D, cut, 1, since_session=D)] == ["t3_b"]
    with pytest.raises(ValueError, match="ticker"):
        a.for_ticker("../x", D, cut, 10, since_session=D)


def test_social_archive_path_is_git_ignored():
    root = Path(__file__).resolve().parents[2]
    r = subprocess.run(
        ["git", "check-ignore", "--no-index", "-q", "data/parquet/social_posts/2026-12-11.parquet"],
        cwd=root,
        check=False,
    )
    assert r.returncode == 0
