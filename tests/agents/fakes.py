"""Shared fakes and seeders for the Phase 4 agent tests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time

import numpy as np
import pandas as pd

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.schema import Bar, OptionChain, OptionQuote, ShortInterest
from squeeze_hunter.trading_calendar import nyse_holidays_dt64


def _sessions_ending(last_session: date, n: int) -> list[date]:
    out: list[date] = []
    d = np.datetime64(last_session, "D")
    hol = nyse_holidays_dt64()
    d = np.busday_offset(d, 0, roll="backward", holidays=hol)
    for _ in range(n):
        out.append(pd.Timestamp(d).date())
        d = np.busday_offset(d, -1, roll="backward", holidays=hol)
    return out[::-1]


def seed_bars(
    cache: ParquetCache,
    ticker: str,
    last_session: date,
    n: int,
    *,
    close: float | Sequence[float] = 10.0,
    volume: int = 1_000_000,
) -> list[date]:
    """Write `n` daily bars on the `n` NYSE sessions ending at `last_session`,
    stamped at 05:00 UTC (exchange midnight)."""
    sessions = _sessions_ending(last_session, n)
    closes = [float(close)] * n if isinstance(close, int | float) else [float(c) for c in close]
    if len(closes) != n:
        raise ValueError("close sequence must have n values")
    rows = [
        {
            "ticker": ticker,
            "ts": datetime.combine(s, time(5, 0), tzinfo=UTC),
            "open": c,
            "high": c * 1.01,
            "low": c * 0.99,
            "close": c,
            "volume": volume,
        }
        for s, c in zip(sessions, closes, strict=True)
    ]
    cache.append_partition("bars", ticker, pd.DataFrame(rows), dedup_keys=["ticker", "ts"])
    return sessions


@dataclass
class FakeShareCounts:
    counts: dict[str, tuple[int | None, int | None]]
    fail: dict[str, Exception] = field(default_factory=dict)
    calls: list[str] = field(default_factory=list)

    async def get_share_counts(self, ticker: str) -> tuple[int | None, int | None]:
        self.calls.append(ticker)
        if ticker in self.fail:
            raise self.fail[ticker]
        return self.counts.get(ticker, (None, None))


def bars_for(ticker: str, last_session: date, n: int, *, close: float = 10.0) -> list[Bar]:
    """`n` daily Bar objects on the NYSE sessions ending at `last_session`."""
    return [
        Bar(
            ticker=ticker,
            ts=datetime.combine(s, time(5, 0), tzinfo=UTC),
            open=close,
            high=close * 1.01,
            low=close * 0.99,
            close=close,
            volume=1_000_000,
        )
        for s in _sessions_ending(last_session, n)
    ]


def si_row(ticker: str, settlement: date, si_shares: int, adv: int) -> ShortInterest:
    return ShortInterest(
        ticker=ticker,
        settlement_date=settlement,
        si_shares=si_shares,
        si_pct_float=0.0,
        avg_daily_volume_20d=adv,
    )


def chain(ticker: str, *, spot: float, expiry: date = date(2027, 1, 15)) -> OptionChain:
    quotes = [
        OptionQuote(
            strike=spot * k,
            expiry=expiry,
            right=right,
            open_interest=oi,
            volume=oi // 10,
            implied_vol=0.9,
            bid=0.5,
            ask=0.6,
        )
        for k, right, oi in ((1.0, "C", 1200), (1.2, "C", 800), (0.9, "P", 400))
    ]
    return OptionChain(
        underlying=ticker, as_of=datetime(2026, 12, 11, 21, tzinfo=UTC), spot=spot, quotes=quotes
    )


@dataclass
class FakeBars:
    bars: dict[str, list[Bar]]
    fail: dict[str, Exception] = field(default_factory=dict)
    calls: list[tuple[str, datetime, datetime]] = field(default_factory=list)

    async def fetch_bars(
        self, ticker: str, start: datetime, end: datetime, resolution: str = "1d"
    ) -> list[Bar]:
        self.calls.append((ticker, start, end))
        if ticker in self.fail:
            raise self.fail[ticker]
        return list(self.bars.get(ticker, []))


@dataclass
class FakeFinra:
    rows: dict[str, list[ShortInterest]]
    fail: Exception | None = None
    calls: list[tuple[list[str], date | None]] = field(default_factory=list)

    async def fetch_short_interest_bulk(
        self, tickers: list[str], since: date | None = None
    ) -> dict[str, list[ShortInterest]]:
        self.calls.append((list(tickers), since))
        if self.fail is not None:
            raise self.fail
        return {t: list(self.rows.get(t, [])) for t in tickers}


@dataclass
class FakeOptions:
    chains: dict[str, OptionChain]
    fail: dict[str, Exception] = field(default_factory=dict)
    calls: list[str] = field(default_factory=list)

    async def fetch_option_chain(self, ticker: str, expiry: date | None = None) -> OptionChain:
        self.calls.append(ticker)
        if ticker in self.fail:
            raise self.fail[ticker]
        return self.chains.get(
            ticker,
            OptionChain(underlying=ticker, as_of=datetime(2026, 12, 11, tzinfo=UTC), spot=0.0),
        )


@dataclass
class FakeSplits:
    splits: dict[str, list[tuple[date, float]]]
    fail: dict[str, Exception] = field(default_factory=dict)
    calls: list[str] = field(default_factory=list)

    async def get_split_ratios(self, ticker: str) -> list[tuple[date, float]]:
        self.calls.append(ticker)
        if ticker in self.fail:
            raise self.fail[ticker]
        return list(self.splits.get(ticker, []))
