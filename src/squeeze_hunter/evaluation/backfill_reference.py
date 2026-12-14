"""Backfilled reference snapshots for the simulation window (P6 Task 14).

Dated market-cap and symbol snapshots start when the agent layer deploys,
so eligibility rejects every ticker in earlier sessions. This fills the gap
for the static universe only: market cap from as-reported shares
outstanding times the cached close (adjusted back across later splits), and
the earliest real symbol list for earlier sessions. The cached closes are
checked against a fresh Yahoo fetch first: a ticker whose cache is still in
pre-split units gets no market cap (fail closed) until its bars are
re-ingested. Every backfilled row is
flagged, real snapshot dates are never touched, and the simulation report
states the survivorship caveat."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from typing import Protocol

import pandas as pd

from squeeze_hunter.agents.reference import DOMAIN, is_backfilled, known_splits, session_close
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.errors import DATA_FETCH_ERRORS
from squeeze_hunter.data.schema import Bar
from squeeze_hunter.evaluation.sim_env import partition_date
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.trading_calendar import trading_sessions

log = get_logger("evaluation.backfill_reference")

_MC = "market_cap__"
_SYM = "symbols__"
_SHARES_LOOKBACK = timedelta(days=400)


class HistoricalSharesSource(Protocol):
    async def shares_history(
        self, ticker: str, start: date, end: date
    ) -> list[tuple[date, int]]: ...

    async def get_split_ratios(self, ticker: str) -> list[tuple[date, float]]: ...

    async def fetch_bars(
        self, ticker: str, start: datetime, end: datetime, resolution: str = "1d"
    ) -> list[Bar]: ...


class RealSnapshotOverlapError(ValueError):
    """The requested window reaches a real reference snapshot date."""


@dataclass(frozen=True)
class BackfillReport:
    written_sessions: int
    missing: dict[str, str] = field(default_factory=dict)
    symbols_source: date | None = None  # the real symbols snapshot copied, if any


def _dated_keys(cache: ParquetCache, prefix: str) -> dict[date, str]:
    out: dict[date, str] = {}
    for key in cache.list_partitions(DOMAIN):
        d = partition_date(key)
        if key.startswith(prefix) and d is not None:
            out[d] = key
    return out


def earliest_real(cache: ParquetCache, prefix: str) -> date | None:
    days = [d for d, k in _dated_keys(cache, prefix).items() if not is_backfilled(cache, k)]
    return min(days) if days else None


def _cached_closes(cache: ParquetCache, ticker: str) -> dict[date, float]:
    df = cache.read_partition("bars", ticker)
    if df.empty or "ts" not in df.columns:
        return {}
    days = pd.to_datetime(df["ts"], utc=True).dt.date
    return dict(zip(days, df["close"].astype(float), strict=True))


def _stale_units(
    cached: dict[date, float],
    sessions: Sequence[date],
    fresh: list[Bar],
    tolerance: float,
) -> str | None:
    """None when every cached close (the window and the lookback before it,
    which the sim also reads) matches Yahoo's current one; otherwise why the
    ticker is left out. A mismatch means the cache predates a split, so its
    closes and the split list do not share units. A window session Yahoo no
    longer has cannot be verified."""
    now_close = {b.ts.astimezone(UTC).date(): float(b.close) for b in fresh}
    window = set(sessions)
    for d, c0 in sorted(cached.items()):
        c1 = now_close.get(d)
        if c1 is None or not (math.isfinite(c1) and c1 > 0):
            if d in window:
                return "bars_unverified"
            continue
        if not (math.isfinite(c0) and c0 > 0):
            continue
        if abs(c1 / c0 - 1.0) > tolerance:
            log.warning(
                "backfill_reference_stale_units", session=d.isoformat(), cached=c0, current=c1
            )
            return "bars_stale_units"
    return None


def _market_cap(
    shares: list[tuple[date, int]],
    splits: list[tuple[date, float]],
    close_adj: float,
    session: date,
) -> tuple[int, float] | None:
    """(as-reported shares, real market cap) on `session`, or None. Cached
    closes are adjusted for every split; share counts are not, so the cap is
    shares(s) x close_adj(D) x every split ratio dated after s."""
    seen = [(d, n) for d, n in shares if d <= session]
    if not seen:
        return None
    s, n = max(seen)
    factor = 1.0
    for d, ratio in splits:
        if d > s:
            factor *= ratio
    return n, float(n) * close_adj * factor


async def backfill_reference(
    cache: ParquetCache,
    tickers: list[str],
    start: date,
    end: date,
    source: HistoricalSharesSource,
    *,
    tolerance: float,
    now: datetime | None = None,
) -> BackfillReport:
    real_mc = earliest_real(cache, _MC)
    real_sym = earliest_real(cache, _SYM)
    firsts = [d for d in (real_mc, real_sym) if d is not None]
    if firsts and end >= min(firsts):
        raise RealSnapshotOverlapError(
            f"backfill must end before the earliest real reference snapshot {min(firsts)}"
        )
    sessions = [
        d.date()
        for d in trading_sessions(
            datetime.combine(start, time(0), tzinfo=UTC), datetime.combine(end, time(0), tzinfo=UTC)
        )
    ]
    fetched_at = (now or datetime.now(UTC)).astimezone(UTC)
    missing: dict[str, str] = {}
    shares: dict[str, list[tuple[date, int]]] = {}
    splits: dict[str, list[tuple[date, float]]] = {}
    for t in tickers:
        try:
            shares[t] = await source.shares_history(t, start - _SHARES_LOOKBACK, end)
            fetched = await source.get_split_ratios(t)
        except DATA_FETCH_ERRORS as exc:
            log.warning("backfill_reference_fetch_failed", ticker=t, err=repr(exc))
            missing[t] = "fetch_error"
            continue
        splits[t] = sorted(set(fetched) | set(known_splits(cache, t)))
        cached = {d: c for d, c in _cached_closes(cache, t).items() if d <= end}
        first = min(cached, default=start)
        try:
            fresh = await source.fetch_bars(
                t,
                datetime.combine(min(first, start), time(0), tzinfo=UTC),
                datetime.combine(end + timedelta(days=1), time(0), tzinfo=UTC),
            )
        except DATA_FETCH_ERRORS as exc:
            log.warning("backfill_reference_fetch_failed", ticker=t, err=repr(exc))
            missing[t] = "fetch_error"
            del shares[t]
            continue
        stale = _stale_units(cached, sessions, fresh, tolerance)
        if stale is not None:
            log.warning("backfill_reference_ticker_left_out", ticker=t, reason=stale)
            missing[t] = stale
            del shares[t]

    sym_src = None
    sym_rows = pd.DataFrame()
    if real_sym is not None:
        snap = cache.read_partition(DOMAIN, f"{_SYM}{real_sym.isoformat()}")
        sym_rows = snap[snap["ticker"].isin(tickers)].copy()
        sym_rows["backfilled"] = True
        sym_src = real_sym

    written = 0
    for d in sessions:
        key = _dated_keys(cache, _MC).get(d)
        if key is not None and not is_backfilled(cache, key):
            continue  # a real snapshot is never touched
        # A backfilled session keeps its rows; a rerun adds the tickers it
        # lacks (e.g. one left out until its bars were re-ingested).
        present = (
            set() if key is None else set(cache.read_partition(DOMAIN, key)["ticker"].astype(str))
        )
        rows = []
        for t in tickers:
            if t not in shares or t in present:
                continue
            close = session_close(cache, t, d)
            if close is None:
                missing.setdefault(t, "no_bar")
                continue
            cap = _market_cap(shares[t], splits[t], close, d)
            if cap is None:
                missing.setdefault(t, "no_shares")
                continue
            rows.append(
                {
                    "ticker": t,
                    "session": d,
                    "shares_outstanding": cap[0],
                    "close": close,
                    "market_cap": cap[1],
                    "fetched_at": fetched_at,
                    "backfilled": True,
                }
            )
        if rows:
            cache.append_partition(
                DOMAIN, f"{_MC}{d.isoformat()}", pd.DataFrame(rows), dedup_keys=["ticker"]
            )
            written += 1
        if not sym_rows.empty and not any(k <= d for k in _dated_keys(cache, _SYM)):
            cache.write_partition(DOMAIN, f"{_SYM}{d.isoformat()}", sym_rows)
    log.info(
        "backfill_reference_done",
        sessions=len(sessions),
        written=written,
        missing=len(missing),
        symbols_source=None if sym_src is None else sym_src.isoformat(),
    )
    return BackfillReport(written_sessions=written, missing=missing, symbols_source=sym_src)


def reference_note(cache: ParquetCache, sessions: Sequence[date]) -> str | None:
    """The simulation report line, when any session used a backfilled
    market-cap or symbol snapshot."""
    mc = _dated_keys(cache, _MC)
    sym = _dated_keys(cache, _SYM)
    k = 0
    for s in sessions:
        used_sym = max((d for d in sym if d <= s), default=None)
        if (s in mc and is_backfilled(cache, mc[s])) or (
            used_sym is not None and is_backfilled(cache, sym[used_sym])
        ):
            k += 1
    if not k:
        return None
    first = earliest_real(cache, _SYM)
    return (
        f"Reference snapshots: {k}/{len(sessions)} sessions backfilled (shares x close; "
        f"symbol list from {'none' if first is None else first.isoformat()}, "
        "survivorship caveat; float not backfilled)"
    )
