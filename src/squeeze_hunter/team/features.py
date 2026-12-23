"""Script-computed numbers about one stock's bars (spec 2026-12-22 §5.2).
Every column on a row uses only that session and earlier ones."""

from __future__ import annotations

import numpy as np
import pandas as pd

from squeeze_hunter.config import TeamBreakoutCfg
from squeeze_hunter.team.exits import traded

DOLLAR_VOLUME_SESSIONS = 20
VOLUME_SESSIONS = 20
VOLATILITY_SESSIONS = 60
REPORT_SESSIONS = 10  # FINRA averages volume over one half-month report period


def later_splits(bars: pd.DataFrame) -> pd.Series:
    """The product of every split after each session: adjusted close times this
    is the price people saw, adjusted volume divided by it the shares traded."""
    split = bars["split"].where(bars["split"] > 0, 1.0)
    return split[::-1].cumprod()[::-1].shift(-1, fill_value=1.0)


def features(bars: pd.DataFrame, cfg: TeamBreakoutCfg) -> pd.DataFrame:
    """One row per session, indexed by session. A day without trading enters no
    high and no average of prices or volumes; its own row repeats what was known
    before it."""
    real = traded(bars)

    def known(figure: pd.Series) -> pd.Series:
        return figure.reindex(bars.index).ffill()

    c = bars["close"].astype(float)
    v = real["volume"].astype(float).reindex(bars.index, fill_value=0.0)
    then, sold = real["close"].astype(float), real["volume"].astype(float)
    high = known(then.rolling(cfg.high_sessions).max()).shift(1)
    usual = known(sold.rolling(VOLUME_SESSIONS).mean()).shift(1)
    ratio = v / usual
    # Nothing was sold on such a day: a long halt takes a stock out of the pool.
    dollars = (then * sold).reindex(bars.index, fill_value=0.0)
    volatility = np.log(then / then.shift(1)).rolling(VOLATILITY_SESSIONS).std()
    unsplit = later_splits(bars)
    out = pd.DataFrame(
        {
            "close": c,
            "volume": v,
            "as_traded_close": c * unsplit,
            # FINRA's average, its counterpart, counts days without trading too.
            "traded_shares_10": (v / unsplit).rolling(REPORT_SESSIONS).mean(),
            "dollar_volume_20": dollars.rolling(DOLLAR_VOLUME_SESSIONS).median(),
            "high_60": high,
            "volume_ratio": ratio,
            "near_high": c / high,
            "volatility_60": known(volatility),
            # NaN compares as False, so a short history is never a breakout. Nor is
            # a day without trading: its volume is 0.
            "breakout_raw": (c > high) & (ratio >= cfg.volume_multiple),
        }
    )
    return out.set_index(pd.Index(bars["session"], name="session"))
