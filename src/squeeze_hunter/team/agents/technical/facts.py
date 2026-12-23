"""Numbers about one breakout, computed by script (spec 2026-12-22 §5.3)."""

from __future__ import annotations

import math
from datetime import date

import pandas as pd

from squeeze_hunter.team.exits import traded

Facts = dict[str, float | int | None]
_WEEKS = 26


def _number(value: float) -> float | None:
    return round(float(value), 4) if math.isfinite(value) else None


def technical_facts(bars: pd.DataFrame, session: date, breakout_session: date | None) -> Facts:
    """Numbers about the move as of `session`; None where history is short. A
    day without trading counts as time gone by, but is in no return or average."""
    seen = bars[bars["session"] <= session]
    b = traded(seen).reset_index(drop=True)
    c, v = b["close"].astype(float), b["volume"].astype(float)
    last = float(c.iloc[-1]) if len(c) else math.nan  # it may never have traded
    usual = v.shift(1).rolling(20).mean()
    ratio = (v / usual).where(usual > 0)

    def back(n: int) -> float | None:
        return _number(last / float(c.iloc[-1 - n]) - 1) if len(c) > n else None

    year = c.tail(252)
    span = float(year.max() - year.min())
    recent = b.tail(20)
    up = recent["close"].diff() > 0
    volume = float(recent["volume"].sum())
    since: int | None = None
    at_breakout: float | None = None
    day_return: float | None = None
    after: float | None = None
    if breakout_session is not None:
        i = int(b.index[b["session"] == breakout_session][0])
        since = int((seen["session"] > breakout_session).sum())
        at_breakout = _number(float(ratio.iloc[i]))
        day_return = _number(float(c.iloc[i] / c.iloc[i - 1] - 1)) if i else None
        later = ratio.iloc[i + 1 : i + 6]
        after = _number(float(later.mean())) if len(later) else None
    high_60 = c.iloc[-61:-1].max() if len(c) > 60 else math.nan
    return {
        "sessions_since_breakout": since,
        "breakout_volume_ratio": at_breakout,
        "breakout_day_return": day_return,
        "volume_ratio_since": after,
        "close_to_60_day_high": _number(last / float(high_60)),
        "return_5": back(5),
        "return_20": back(20),
        "return_60": back(60),
        "above_average_20": _number(last / float(c.tail(20).mean()) - 1) if len(c) >= 20 else None,
        "daily_volatility_60": _number(float((c / c.shift(1) - 1).tail(60).std())),
        "range_position_252": _number((last - float(year.min())) / span) if span > 0 else None,
        "up_volume_share_20": _number(float(recent["volume"][up].sum()) / volume)
        if volume > 0
        else None,
    }


def weekly_closes(bars: pd.DataFrame, session: date) -> list[float]:
    """Every fifth close of the last half year, the newest being 100: the shape
    of the chart without its price."""
    real = traded(bars)
    c = real.loc[real["session"] <= session, "close"].astype(float).to_numpy()
    picked = c[::-1][::5][:_WEEKS][::-1]
    return [round(float(x / picked[-1] * 100), 1) for x in picked]
