"""Session-dated reference snapshots for agent tickers (spec 2026-12-12 §5.5):
market cap (= shares outstanding x that session's close), float shares and
recorded splits. Lookups read the exact session's snapshot only and never carry
a value over from another day, so a missing snapshot fails closed."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Protocol

import pandas as pd

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.errors import DATA_FETCH_ERRORS

DOMAIN = "reference"
SPLITS_KEY = "splits"
_FETCH_ERRORS = DATA_FETCH_ERRORS


class ShareCountSource(Protocol):
    async def get_share_counts(self, ticker: str) -> tuple[int | None, int | None]: ...


@dataclass(frozen=True)
class ReferenceReport:
    written: list[str]
    failed: dict[str, str]


def _market_cap_key(session: date) -> str:
    return f"market_cap__{session.isoformat()}"


def _float_key(session: date) -> str:
    return f"float__{session.isoformat()}"


def session_close(cache: ParquetCache, ticker: str, session: date) -> float | None:
    """Close of the cached bar stamped on `session` (bars are stamped at
    exchange midnight, so the UTC date is the session)."""
    df = cache.read_partition("bars", ticker)
    if df.empty or "ts" not in df.columns:
        return None
    ts = pd.to_datetime(df["ts"], utc=True)
    hit = df.loc[ts.dt.date == session, "close"]
    if hit.empty:
        return None
    value = float(hit.iloc[-1])
    return value if math.isfinite(value) and value > 0 else None


def _snapshot_value(cache: ParquetCache, key: str, ticker: str, column: str) -> float | None:
    df = cache.read_partition(DOMAIN, key)
    if df.empty or column not in df.columns:
        return None
    hit = df.loc[df["ticker"] == ticker, column]
    if hit.empty or pd.isna(hit.iloc[-1]):
        return None
    value = float(hit.iloc[-1])
    return value if math.isfinite(value) and value > 0 else None


def is_backfilled(cache: ParquetCache, key: str) -> bool:
    """A reference snapshot written by `agents backfill-reference` (every row
    flagged). Real snapshots carry False or no column at all."""
    df = cache.read_partition(DOMAIN, key)
    if df.empty or "backfilled" not in df.columns:
        return False
    return bool(df["backfilled"].fillna(False).astype(bool).all())


def market_cap(cache: ParquetCache, ticker: str, session: date) -> float | None:
    return _snapshot_value(cache, _market_cap_key(session), ticker, "market_cap")


def float_shares(cache: ParquetCache, ticker: str, session: date) -> int | None:
    value = _snapshot_value(cache, _float_key(session), ticker, "float_shares")
    return None if value is None else int(value)


async def refresh_reference(
    tickers: Iterable[str],
    session: date,
    cache: ParquetCache,
    source: ShareCountSource,
    *,
    now: datetime,
) -> ReferenceReport:
    """Write the session's market-cap and float snapshot for `tickers`. A
    failure for one ticker is recorded and never stops the others."""
    fetched_at = now.astimezone(UTC)
    written: list[str] = []
    failed: dict[str, str] = {}
    caps: list[dict[str, object]] = []
    floats: list[dict[str, object]] = []
    for ticker in dict.fromkeys(tickers):
        close = session_close(cache, ticker, session)
        if close is None:
            failed[ticker] = "no_bar_for_session"
            continue
        try:
            shares_out, float_n = await source.get_share_counts(ticker)
        except _FETCH_ERRORS as exc:
            failed[ticker] = type(exc).__name__
            continue
        if not shares_out or shares_out <= 0:
            failed[ticker] = "no_shares_outstanding"
            continue
        caps.append(
            {
                "ticker": ticker,
                "session": session,
                "shares_outstanding": int(shares_out),
                "close": close,
                "market_cap": float(shares_out) * close,
                "fetched_at": fetched_at,
                "backfilled": False,
            }
        )
        if float_n and float_n > 0:
            floats.append(
                {
                    "ticker": ticker,
                    "session": session,
                    "float_shares": int(float_n),
                    "fetched_at": fetched_at,
                }
            )
        written.append(ticker)
    if caps:
        cache.append_partition(
            DOMAIN, _market_cap_key(session), pd.DataFrame(caps), dedup_keys=["ticker"]
        )
    if floats:
        cache.append_partition(
            DOMAIN, _float_key(session), pd.DataFrame(floats), dedup_keys=["ticker"]
        )
    return ReferenceReport(written=written, failed=failed)


def _as_date(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def known_splits(cache: ParquetCache, ticker: str) -> list[tuple[date, float]]:
    df = cache.read_partition(DOMAIN, SPLITS_KEY)
    if df.empty:
        return []
    rows = df[df["ticker"] == ticker]
    out = [(_as_date(d), float(r)) for d, r in zip(rows["split_date"], rows["ratio"], strict=True)]
    return sorted(out)


def record_splits(
    cache: ParquetCache,
    ticker: str,
    splits: list[tuple[date, float]],
    *,
    detected: date,
) -> list[tuple[date, float]]:
    """Append the splits not already recorded for `ticker` and return them."""
    seen = {d for d, _ in known_splits(cache, ticker)}
    new: list[tuple[date, float]] = []
    for d, ratio in sorted(splits):
        if d not in seen:
            new.append((d, float(ratio)))
            seen.add(d)
    if new:
        frame = pd.DataFrame(
            [
                {"ticker": ticker, "split_date": d, "ratio": r, "detected_session": detected}
                for d, r in new
            ]
        )
        cache.append_partition(DOMAIN, SPLITS_KEY, frame, dedup_keys=["ticker", "split_date"])
    return new
