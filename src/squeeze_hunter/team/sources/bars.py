"""Daily bars for the pool, held names and names still being scored
(spec 2026-12-22 §5.1).

Yahoo adjusts a stock's whole history when it splits, so every table must be
in one unit: a changed close in the overlap replaces the whole table."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Protocol

import pandas as pd
import yfinance as yf
from yfinance.exceptions import YFRateLimitError

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.errors import DATA_FETCH_ERRORS
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.trading_calendar import NY

log = get_logger("team.bars")

DOMAIN = "bars"
COLUMNS = ["session", "open", "high", "low", "close", "volume", "split"]
FIRST = date(2017, 6, 1)
_OVERLAP = 10  # sessions fetched again to notice a re-adjusted history
_TOLERANCE = 0.01
_THROTTLE_WAITS_S = (60, 120, 240)


class BarSource(Protocol):
    async def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame: ...


def _history(ticker: str, start: date, end: date) -> pd.DataFrame:
    """Synchronous yfinance call, top-level so tests can replace it."""
    t = yf.Ticker(ticker)
    raw = t.history(
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        auto_adjust=False,
        actions=True,
        raise_errors=True,
    )
    # The public `history_metadata` would send a second request for every name.
    answer = getattr(t._price_history, "_history_metadata", None)
    return with_official_close(raw, answer or {})


def with_official_close(raw: pd.DataFrame, quote: Mapping[str, Any]) -> pd.DataFrame:
    """On some evenings Yahoo leaves the close out of the newest row for hours
    while the quote in the same answer has it. Only finished sessions are asked
    for, so a quote of that day is its close."""
    price, at = quote.get("regularMarketPrice"), quote.get("regularMarketTime")
    if raw.empty or not price or not at or pd.notna(raw["Close"].iloc[-1]):
        return raw
    day = pd.Timestamp(at, unit="s", tz="UTC").tz_convert(NY).date()
    last = raw.iloc[-1]
    # Yahoo rounds the row and the quote differently.
    if raw.index[-1].date() != day or not 0.999 * last["Low"] <= price <= 1.001 * last["High"]:
        return raw
    out = raw.copy()
    out.loc[out.index[-1], "Close"] = float(price)
    return out


@dataclass
class YahooBars:
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    pause_s: float = 0.25

    async def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        """Split-adjusted bars in [start, end]. Waits out throttling a few
        times, then raises it."""
        for wait in (*_THROTTLE_WAITS_S, None):
            try:
                raw = await asyncio.to_thread(_history, ticker, start, end)
            except YFRateLimitError:
                if wait is None:
                    raise
                log.warning("team_bars_throttled", ticker=ticker, wait_s=wait)
                await self.sleep(wait)
                continue
            await self.sleep(self.pause_s)
            return _table(raw)
        raise AssertionError("unreachable")


def _table(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame(columns=COLUMNS)
    raw = raw[raw["Close"].notna()]
    days = pd.DatetimeIndex(raw.index)  # midnight New York of each session
    return pd.DataFrame(
        {
            "session": [d.date() for d in days],
            "open": raw["Open"].to_numpy(float),
            "high": raw["High"].to_numpy(float),
            "low": raw["Low"].to_numpy(float),
            "close": raw["Close"].to_numpy(float),
            "volume": raw["Volume"].to_numpy(float),
            "split": raw["Stock Splits"].fillna(0.0).to_numpy(float),
        }
    )


@dataclass
class BarReport:
    updated: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)  # no bar for the wanted session
    refetched: list[str] = field(default_factory=list)  # history was re-adjusted


def read_bars(cache: ParquetCache, ticker: str) -> pd.DataFrame:
    df = cache.read_partition(DOMAIN, ticker)
    return df if not df.empty else pd.DataFrame(columns=COLUMNS)


async def _update(cache: ParquetCache, source: BarSource, ticker: str, through: date) -> bool:
    """Bring one table up to date; True when its history was replaced."""
    old = read_bars(cache, ticker)
    if old.empty:
        new = await source.fetch(ticker, FIRST, through)
        if not new.empty:
            cache.write_partition(DOMAIN, ticker, new)
        return False
    start = old["session"].iloc[-min(_OVERLAP, len(old))]
    new = await source.fetch(ticker, start, through)
    if new.empty:
        return False
    both = old.merge(new, on="session", suffixes=("_old", "_new"))
    moved = (both["close_new"] / both["close_old"] - 1).abs() > _TOLERANCE
    if both.empty or bool(moved.any()):
        full = await source.fetch(ticker, FIRST, through)
        # A much shorter answer is a bad answer, not a new truth.
        if len(full) < 0.95 * len(old):
            raise ValueError(f"{ticker}: history changed but the refetch is shorter")
        cache.write_partition(DOMAIN, ticker, _with_forgotten(old, full, rescale=True))
        return True
    cache.write_partition(DOMAIN, ticker, _with_forgotten(old, new, rescale=False))
    return False


def _with_forgotten(old: pd.DataFrame, new: pd.DataFrame, *, rescale: bool) -> pd.DataFrame:
    """`new` plus the stored sessions it leaves out. Yahoo sometimes forgets a
    day, and the book is replayed from these rows."""
    kept = old[~old["session"].isin(new["session"])].copy()
    if rescale and not kept.empty:
        both = old.merge(new, on="session", suffixes=("_old", "_new"))
        if both.empty:
            return new
        for i, day in kept["session"].items():
            near = both.iloc[(both["session"] - day).abs().argmin()]
            unit = near["close_new"] / near["close_old"]
            kept.loc[i, ["open", "high", "low", "close"]] *= unit
            kept.loc[i, "volume"] /= unit
    return pd.concat([kept, new], ignore_index=True).sort_values("session", ignore_index=True)


def _is_current(cache: ParquetCache, ticker: str, through: date) -> bool:
    stored = read_bars(cache, ticker)
    return not stored.empty and stored["session"].iloc[-1] >= through


async def refresh_bars(
    cache: ParquetCache, source: BarSource, tickers: Iterable[str], through: date
) -> BarReport:
    report = BarReport()
    names = list(dict.fromkeys(tickers))
    for i, ticker in enumerate(names):
        if _is_current(cache, ticker, through):
            continue
        try:
            replaced = await _update(cache, source, ticker, through)
        except YFRateLimitError:
            log.warning("team_bars_stopped", after=i, of=len(names))
            report.missing += [t for t in names[i:] if not _is_current(cache, t, through)]
            break
        except DATA_FETCH_ERRORS as e:
            log.warning("team_bars_failed", ticker=ticker, err=repr(e))
            report.missing.append(ticker)
            continue
        if replaced:
            report.refetched.append(ticker)
        ok = _is_current(cache, ticker, through)
        (report.updated if ok else report.missing).append(ticker)
    return report
