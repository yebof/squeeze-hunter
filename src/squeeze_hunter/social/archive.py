"""The point-in-time social archive (spec 2026-12-12 §5.1).

`social_posts/{session}` holds one row per (platform, post_id): an `ingest`
row beats any other, and among rows of one kind the earliest fetch wins, so
a later premarket fetch, candidate check or ingest re-run never hides or
post-dates what the 17:30 ingest saw. Reads apply the cutoff and the
`fetched_by` filter first and then the same rule across partitions."""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.social.schema import SocialPost
from squeeze_hunter.social.tickers import TICKER_RE, extract_candidates
from squeeze_hunter.trading_calendar import is_trading_day

DOMAIN = "social_posts"
LABELS_DOMAIN = "social_labels"
_COLUMNS = list(SocialPost.model_fields)
_TS = ("created_at", "fetched_at")


def _utc(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in _TS:
        df[col] = pd.to_datetime(df[col], utc=True)
    return df


def _dedup(df: pd.DataFrame) -> pd.DataFrame:
    """Ingest rows first, then the earliest fetch, one row per post."""
    ranked = df.assign(_rank=(df["fetched_by"] != "ingest").astype(int))
    ranked = ranked.sort_values(["_rank", "fetched_at"], kind="mergesort")
    return ranked.drop_duplicates(["platform", "post_id"], keep="first").drop(columns="_rank")


def _plain(v: Any) -> Any:
    if isinstance(v, pd.Timestamp):
        return v.to_pydatetime()
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        v = v.item()
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return v


def _sessions(since: date, until: date) -> list[date]:
    out, d = [], since
    while d <= until:
        if is_trading_day(d):
            out.append(d)
        d += timedelta(days=1)
    return out


@dataclass
class SocialArchive:
    cache: ParquetCache
    # Tests inject a failing writer to prove the swap is atomic.
    write_table: Callable[[pa.Table, Path], None] = pq.write_table

    def append(self, session: date, posts: list[SocialPost]) -> int:
        """Merge `posts` into the session partition; returns rows new to it.
        Synchronous on purpose: the read-merge-write stays atomic within the
        event loop."""
        if not posts:
            return 0
        key = session.isoformat()
        new = _utc(pd.DataFrame([p.model_dump() for p in posts], columns=_COLUMNS))
        existing = self.cache.read_partition(DOMAIN, key)
        before = 0
        if not existing.empty:
            existing = _utc(existing)
            before = len(_dedup(existing))
            merged = pd.concat([existing, new], ignore_index=True)
        else:
            merged = new
        merged = _dedup(merged)[_COLUMNS].reset_index(drop=True)
        path = self.cache.path_for(DOMAIN, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        try:
            self.write_table(pa.Table.from_pandas(merged, preserve_index=False), tmp)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        return len(merged) - before

    def _frame(
        self,
        since_session: date,
        until_session: date,
        cutoff: datetime,
        fetched_by: AbstractSet[str] | None,
    ) -> pd.DataFrame:
        frames = []
        for d in _sessions(since_session, until_session):
            df = self.cache.read_partition(DOMAIN, d.isoformat())
            if not df.empty:
                frames.append(_utc(df))
        if not frames:
            return pd.DataFrame(columns=_COLUMNS)
        df = pd.concat(frames, ignore_index=True)
        df = df[df["fetched_at"] <= pd.Timestamp(cutoff)]
        if fetched_by is not None:
            df = df[df["fetched_by"].isin(list(fetched_by))]
        if df.empty:
            return pd.DataFrame(columns=_COLUMNS)
        return _dedup(df).sort_values("created_at", kind="mergesort")

    @staticmethod
    def _posts(df: pd.DataFrame) -> list[SocialPost]:
        return [
            SocialPost.model_validate({k: _plain(v) for k, v in rec.items()})
            for rec in df[_COLUMNS].to_dict("records")
        ]

    def read(
        self,
        since_session: date,
        until_session: date,
        *,
        cutoff: datetime,
        fetched_by: AbstractSet[str] | None = frozenset({"ingest"}),
    ) -> list[SocialPost]:
        return self._posts(self._frame(since_session, until_session, cutoff, fetched_by))

    def for_ticker(
        self,
        ticker: str,
        until_session: date,
        cutoff: datetime,
        limit: int,
        *,
        since_session: date,
        namespace: str = "live",
        fetched_by: AbstractSet[str] | None = frozenset({"ingest"}),
    ) -> list[SocialPost]:
        """Posts labelled with `ticker` by triage, or carrying it as a cashtag
        (untriaged candidate-check posts), best scored first."""
        if not TICKER_RE.fullmatch(ticker):
            raise ValueError(f"invalid ticker {ticker!r}")
        labelled: set[tuple[str, str]] = set()
        for d in _sessions(since_session, until_session):
            labels = self.cache.read_partition(LABELS_DOMAIN, f"{namespace}__{d.isoformat()}")
            if labels.empty:
                continue
            hit = labels[labels["ticker"] == ticker]
            labelled.update(
                zip(hit["platform"].astype(str), hit["post_id"].astype(str), strict=True)
            )
        matched = []
        for post in self.read(since_session, until_session, cutoff=cutoff, fetched_by=fetched_by):
            text = f"{post.title or ''} {post.text}"
            if (post.platform, post.post_id) in labelled or extract_candidates(
                text, blocklist=frozenset()
            ).get(ticker) is True:
                matched.append(post)
        matched.sort(key=lambda p: (p.score, p.created_at), reverse=True)
        return matched[:limit]
