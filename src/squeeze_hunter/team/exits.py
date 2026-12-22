"""When a position is sold by script, and whether it doubled before that
(spec 2026-12-22 §1, §5.4).

One implementation serves the study, the paper book and the scoreboard. The
peak uses closes of earlier sessions only, so a day never trails its own
close, and a gap through a level fills at the open."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import pandas as pd

from squeeze_hunter.config import TeamExitCfg

Reason = Literal["stop", "trail", "time"]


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
    sessions: int = field(default=0, init=False)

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
        if low <= level:
            return min(opened, level), reason
        self.peak = max(self.peak, close)
        if self.sessions >= self.rules.max_sessions:
            return close, "time"
        return None


def run_exit(bars: pd.DataFrame, entry: date, rules: TeamExitCfg) -> ExitResult | None:
    """The scripted exit of a position bought at the open of `entry`; None
    while it is still open."""
    held = bars[bars["session"] >= entry].head(rules.max_sessions)
    if held.empty:
        return None
    tracker = ExitTracker(float(held["open"].iloc[0]), rules)
    for day, o, lo, c in zip(
        held["session"], held["open"], held["low"], held["close"], strict=True
    ):
        hit = tracker.step(float(o), float(lo), float(c))
        if hit is not None:
            return ExitResult(day, hit[0], hit[1], tracker.sessions)
    return None


def best_multiple(held: pd.DataFrame, stop: float) -> float:
    """The best close over the first open, up to the session on which the stock
    first trades `stop` below that open. What it does later no longer matters:
    the position is gone. A day's low counts before its close, as in the exits."""
    opened = float(held["open"].iloc[0])
    touched = (held["low"].astype(float) <= opened * (1 - stop)).to_numpy()
    closes = held["close"].astype(float).to_numpy()
    before = closes[: int(touched.argmax())] if touched.any() else closes
    return float(before.max()) / opened if len(before) else 1 - stop


def fate(held: pd.DataFrame, stop: float) -> tuple[Literal["doubled", "stopped", "open"], date]:
    """What happened first to a stock bought at the first open, and when."""
    opened = float(held["open"].iloc[0])
    for day, low, close in zip(held["session"], held["low"], held["close"], strict=True):
        if low <= opened * (1 - stop):
            return "stopped", day
        if close >= 2 * opened:
            return "doubled", day
    return "open", held["session"].iloc[-1]


def net_return(entry_price: float, exit_price: float, cost_round_trip: float) -> float:
    return exit_price / entry_price - 1 - cost_round_trip
