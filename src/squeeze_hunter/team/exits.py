"""When a position is sold by script, and whether it doubled before that
(spec 2026-12-22 §1, §5.4).

One implementation serves the study, the paper book and the scoreboard, all
on `traded` days. The peak uses closes of earlier sessions only, so a day never
trails its own close, and a gap through a level fills at the open."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd

from squeeze_hunter.config import TeamExitCfg
from squeeze_hunter.trading_calendar import nyse_holidays_dt64

Reason = Literal["stop", "trail", "time"]


def traded(bars: pd.DataFrame) -> pd.DataFrame:
    """The days on which somebody could trade. During a halt Yahoo repeats the
    last close with volume 0, and now and then a price is missing or 0."""
    prices = bars[["open", "low", "close"]].astype(float)
    good = (np.isfinite(prices) & (prices > 0)).all(axis=1)
    return bars[good & (bars["volume"].astype(float) > 0)]


def rounded(level: float) -> float:
    """`level` with room for rounding, so that a price equal to it touches it:
    2.30 * (1 - 0.3) is a little less than 1.61."""
    return level * (1 + 1e-9)


@dataclass(frozen=True)
class ExitResult:
    session: date
    price: float
    reason: Reason
    sessions: int


@dataclass
class ExitTracker:
    """Follows one position session by session, entry day included."""

    entry_price: float
    rules: TeamExitCfg
    peak: float = field(init=False)
    sessions: int = field(default=0, init=False)  # days without a bar count too

    def __post_init__(self) -> None:
        self.peak = self.entry_price

    def level(self) -> tuple[float, Reason]:
        """The price that would sell the position on the next session."""
        stop = self.entry_price * (1 - self.rules.stop)
        if self.peak > self.entry_price * (1 + self.rules.trail_arm):
            trail = self.peak * (1 - self.rules.trail)
            if trail > stop:
                return trail, "trail"
        return stop, "stop"

    def step(self, opened: float, low: float, close: float) -> tuple[float, Reason] | None:
        level, reason = self.level()
        self.sessions += 1
        if low <= rounded(level):
            return min(opened, level), reason
        self.peak = max(self.peak, close)
        if self.sessions >= self.rules.max_sessions:
            return close, "time"
        return None


def run_exit(bars: pd.DataFrame, entry: date, rules: TeamExitCfg) -> ExitResult | None:
    """The scripted exit of a position bought at the open of `entry`; None
    while it is still open. After its last session it is sold on the first day
    that has a bar."""
    held = bars[bars["session"] >= entry]
    if held.empty:
        return None
    tracker = ExitTracker(float(held["open"].iloc[0]), rules)
    days = held["session"].to_numpy(dtype="datetime64[D]")
    before = np.busday_count(np.datetime64(entry), days, holidays=nyse_holidays_dt64())
    for n, day, o, lo, c in zip(
        before, held["session"], held["open"], held["low"], held["close"], strict=True
    ):
        tracker.sessions = int(n)
        hit = tracker.step(float(o), float(lo), float(c))
        if hit is not None:
            return ExitResult(day, hit[0], hit[1], tracker.sessions)
    return None


def best_multiple(held: pd.DataFrame, stop: float) -> float:
    """The best close over the first open, up to the session on which the stock
    first trades `stop` below that open. What it does later no longer matters:
    the position is gone. A day's low counts before its close, as in the exits."""
    opened = float(held["open"].iloc[0])
    touched = (held["low"].astype(float) <= rounded(opened * (1 - stop))).to_numpy()
    closes = held["close"].astype(float).to_numpy()
    before = closes[: int(touched.argmax())] if touched.any() else closes
    return float(before.max()) / opened if len(before) else 1 - stop


def fate(held: pd.DataFrame, stop: float) -> tuple[Literal["doubled", "stopped", "open"], date]:
    """What happened first to a stock bought at the first open, and when."""
    opened = float(held["open"].iloc[0])
    for day, low, close in zip(held["session"], held["low"], held["close"], strict=True):
        if low <= rounded(opened * (1 - stop)):
            return "stopped", day
        if close >= 2 * opened:
            return "doubled", day
    return "open", held["session"].iloc[-1]


def net_return(entry_price: float, exit_price: float, cost_round_trip: float) -> float:
    return exit_price / entry_price - 1 - cost_round_trip
