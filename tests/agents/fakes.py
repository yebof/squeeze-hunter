"""Shared fakes and seeders for the Phase 4 agent tests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time

import numpy as np
import pandas as pd

from squeeze_hunter.data.cache import ParquetCache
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
