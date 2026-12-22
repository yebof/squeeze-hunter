"""Script-computed numbers about one stock's bars (spec 2026-12-22 §5.2).
Every column on a row uses only that session and earlier ones."""

from __future__ import annotations

import numpy as np
import pandas as pd

from squeeze_hunter.config import TeamBreakoutCfg

DOLLAR_VOLUME_SESSIONS = 20
VOLUME_SESSIONS = 20
MOMENTUM_SESSIONS = 20
VOLATILITY_SESSIONS = 60
REPORT_SESSIONS = 10  # FINRA averages volume over one half-month report period


def later_splits(bars: pd.DataFrame) -> pd.Series:
    """The product of every split after each session: adjusted close times this
    is the price people saw, adjusted volume divided by it the shares traded."""
    split = bars["split"].where(bars["split"] > 0, 1.0)
    return split[::-1].cumprod()[::-1].shift(-1, fill_value=1.0)


def features(bars: pd.DataFrame, cfg: TeamBreakoutCfg) -> pd.DataFrame:
    """One row per session, indexed by session."""
    c, v = bars["close"].astype(float), bars["volume"].astype(float)
    high = c.shift(1).rolling(cfg.high_sessions).max()
    usual = v.shift(1).rolling(VOLUME_SESSIONS).mean()
    ratio = (v / usual).where(usual > 0)
    unsplit = later_splits(bars)
    out = pd.DataFrame(
        {
            "close": c,
            "volume": v,
            "as_traded_close": c * unsplit,
            "traded_shares_10": (v / unsplit).rolling(REPORT_SESSIONS).mean(),
            "dollar_volume_20": (c * v).rolling(DOLLAR_VOLUME_SESSIONS).median(),
            "high_60": high,
            "volume_ratio": ratio,
            "near_high": c / high,
            "momentum_20": c / c.shift(MOMENTUM_SESSIONS) - 1,
            "volatility_60": np.log(c / c.shift(1)).rolling(VOLATILITY_SESSIONS).std(),
            # NaN compares as False, so a short history is never a breakout.
            "breakout_raw": (c > high) & (ratio >= cfg.volume_multiple),
        }
    )
    return out.set_index(pd.Index(bars["session"], name="session"))
