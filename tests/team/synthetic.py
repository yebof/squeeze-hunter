"""A made-up market of 12 stocks with breakouts, crashes, splits and a
delisting. `study_expected.json` holds what the base-rate study's own code
says about it, so the port is checked without any real price data."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from tests.team.helpers import sessions

N = 700
DAYS = sessions(N, date(2021, 1, 4))


def synthetic_market() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """(bars by ticker, short interest rows: ticker, settlement, si_pct, days_to_cover)."""
    rng = np.random.default_rng(7)
    bars: dict[str, pd.DataFrame] = {}
    for i in range(12):
        n = N if i != 11 else 420  # the last one stops trading
        r = rng.normal(0.0004, 0.03, n)
        v = rng.lognormal(14, 0.3, n)
        for at in rng.integers(80, n - 5, 5):
            r[at] += rng.uniform(0.1, 0.5)
            v[at] *= rng.uniform(3, 8)
            r[at + 1 : at + 40] += rng.normal(0.004, 0.02)
        close = 12 * np.exp(np.cumsum(r))
        opened = close * np.exp(rng.normal(0, 0.012, n))
        low = np.minimum(opened, close) * np.exp(-np.abs(rng.normal(0, 0.015, n)))
        split = np.zeros(n)
        if i in (3, 7):
            split[350] = 4.0 if i == 3 else 0.1
        bars[f"S{i:02d}"] = pd.DataFrame(
            {
                "session": DAYS[:n],
                "open": opened,
                "high": np.maximum(opened, close),
                "low": low,
                "close": close,
                "volume": np.round(v),
                "split": split,
            }
        )
    months = sorted({(d.year, d.month) for d in DAYS})
    rows = [
        {
            "ticker": t,
            "settlement": max(d for d in DAYS if (d.year, d.month) == (y, m) and d.day <= 15),
            "si_pct": float(rng.uniform(0.08, 0.35)),
            "days_to_cover": float(rng.uniform(1, 12)),
        }
        for t in bars
        for y, m in months
    ]
    return bars, pd.DataFrame(rows)
