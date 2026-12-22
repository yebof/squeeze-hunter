"""Builders shared by the agent-team tests."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta

import pandas as pd

from squeeze_hunter.trading_calendar import trading_sessions

START = date(2024, 1, 2)


def sessions(n: int, start: date = START) -> list[date]:
    """`n` NYSE sessions from `start`."""
    lo = datetime(start.year, start.month, start.day, tzinfo=UTC)
    return [t.date() for t in trading_sessions(lo, lo + timedelta(days=2 * n + 15))][:n]


def make_bars(
    closes: Sequence[float],
    *,
    opens: Sequence[float] | None = None,
    lows: Sequence[float] | None = None,
    volumes: Sequence[float] | None = None,
    splits: Sequence[float] | None = None,
    start: date = START,
) -> pd.DataFrame:
    """One bar per session; open and low default to the close, volume to 1M."""
    n = len(closes)
    o = list(opens or closes)
    lo = list(lows or [min(a, b) for a, b in zip(o, closes, strict=True)])
    return pd.DataFrame(
        {
            "session": sessions(n, start),
            "open": [float(x) for x in o],
            "high": [float(max(a, b)) for a, b in zip(o, closes, strict=True)],
            "low": [float(x) for x in lo],
            "close": [float(x) for x in closes],
            "volume": [float(x) for x in (volumes or [1_000_000] * n)],
            "split": [float(x) for x in (splits or [0.0] * n)],
        }
    )
