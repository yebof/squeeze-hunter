"""Daily bars for the pool, held names and names still being scored
(spec 2026-12-22 §5.1).

Yahoo adjusts a stock's whole history when it splits, so every table must be
in one unit: a changed close in the overlap replaces the whole table."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Protocol

import pandas as pd
import yfinance as yf
from yfinance.exceptions import YFRateLimitError

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.errors import DATA_FETCH_ERRORS
from squeeze_hunter.logging_setup import get_logger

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
    return yf.Ticker(ticker).history(
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        auto_adjust=False,
        actions=True,
        raise_errors=True,
    )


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
        # A shorter answer than what is stored is a bad answer, not a new truth.
        if len(full) >= len(old):
            cache.write_partition(DOMAIN, ticker, full)
            return True
        raise ValueError(f"{ticker}: history changed but the refetch is shorter")
    merged = pd.concat([old[old["session"] < start], new], ignore_index=True)
    cache.write_partition(DOMAIN, ticker, merged)
    return False


async def refresh_bars(
    cache: ParquetCache, source: BarSource, tickers: Iterable[str], through: date
) -> BarReport:
    report = BarReport()
    names = list(dict.fromkeys(tickers))
    for i, ticker in enumerate(names):
        stored = read_bars(cache, ticker)
        if not stored.empty and stored["session"].iloc[-1] >= through:
            continue
        try:
            replaced = await _update(cache, source, ticker, through)
        except YFRateLimitError:
            log.warning("team_bars_stopped", after=i, of=len(names))
            report.missing += names[i:]
            break
        except DATA_FETCH_ERRORS as e:
            log.warning("team_bars_failed", ticker=ticker, err=repr(e))
            report.missing.append(ticker)
            continue
        if replaced:
            report.refetched.append(ticker)
        fresh = read_bars(cache, ticker)
        ok = not fresh.empty and fresh["session"].iloc[-1] >= through
        (report.updated if ok else report.missing).append(ticker)
    return report
