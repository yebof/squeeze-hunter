"""Is a changed radar better? (spec 2026-12-22 §5.6)

Pure functions: a test on history whose bar rises with every trial, and the
rules for adopting, confirming and undoing a version."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.book import Delisting
from squeeze_hunter.team.limits import sessions_between
from squeeze_hunter.team.radar import RadarCfg, score
from squeeze_hunter.team.score import Rate, TooEarly, episodes, rate

_DRAWS = 5000
_ALPHA = 0.05
_HORIZON = 126
Action = Literal["none", "wait", "adopt", "confirm", "roll_back"]


@dataclass(frozen=True)
class TestResult:
    __test__ = False  # not a pytest class

    passed: bool
    years_better: int
    years: int
    p_value: float  # the worse of: all years, all but the best year
    alpha: float
    x2_old: float
    x2_new: float
    n_old: int
    n_new: int


def _picks(history: pd.DataFrame, cfg: RadarCfg) -> pd.DataFrame:
    """The version's best names each week, one episode per name at a time."""
    last: dict[str, date] = {}
    out = []
    by_day = {d: g for d, g in history.groupby("session")}
    days: list[date] = sorted(set(history["session"]))
    for day in days:
        pool = by_day[day]
        best = pool.assign(score=score(pool, cfg)).sort_values(
            ["score", "ticker"], ascending=[False, True]
        )
        for t, doubled in zip(
            best["ticker"].head(cfg.names), best["doubled"].head(cfg.names), strict=True
        ):
            if t in last and sessions_between(last[t], day) <= _HORIZON:
                continue
            last[t] = day
            out.append((day.year, day.month, bool(doubled)))
    return pd.DataFrame(out, columns=["year", "month", "doubled"])


def _p_value(both: pd.DataFrame, seed: int) -> float:
    """One-sided permutation of the version label inside months."""
    y = both["doubled"].to_numpy(float)
    label = both["new"].to_numpy(bool)
    month = (both["year"] * 12 + both["month"]).to_numpy()
    rng = np.random.default_rng(seed)
    observed, totals = 0.0, np.zeros(_DRAWS)
    for m in np.unique(month):
        g = np.flatnonzero(month == m)
        # With the month's mean removed only the choice inside it counts.
        centred = y[g] - y[g].mean()
        k = int(label[g].sum())
        if 0 < k < len(g):
            observed += centred[label[g]].sum()
            order = rng.random((_DRAWS, len(g))).argsort(axis=1)[:, :k]
            totals += centred[order].sum(axis=1)
    return float((1 + (totals >= observed - 1e-12).sum()) / (_DRAWS + 1))


def history_test(
    old: RadarCfg, new: RadarCfg, history: pd.DataFrame, *, trials_12m: int, seed: int = 0
) -> TestResult:
    """Do the names `new` ranks highest double more often than `old`'s in the
    same months? It must hold in two thirds of the years and also without the
    best year: 2020 alone could otherwise carry almost any change."""
    a, b = _picks(history, old), _picks(history, new)
    both = pd.concat([a.assign(new=False), b.assign(new=True)], ignore_index=True)
    by_year = both.groupby(["year", "new"])["doubled"].mean().unstack().dropna()
    alpha = _ALPHA / max(1, trials_12m)
    better, p_value = 0, 1.0
    if not by_year.empty:
        gain = by_year[True] - by_year[False]
        better = int((gain > 0).sum())
        rest = both[both["year"] != gain.idxmax()]
        p_value = max(_p_value(both, seed), _p_value(rest, seed))
    return TestResult(
        passed=bool(len(by_year) and better >= len(by_year) * 2 / 3 and p_value < alpha),
        years_better=better,
        years=len(by_year),
        p_value=p_value,
        alpha=alpha,
        x2_old=float(a["doubled"].mean()) if len(a) else 0.0,
        x2_new=float(b["doubled"].mean()) if len(b) else 0.0,
        n_old=len(a),
        n_new=len(b),
    )


def next_action(
    *,
    on_trial: bool,
    queued: bool,
    mode: str,
    owner_allowed: bool,
    new: Rate | TooEarly,
    old: Rate | TooEarly,
) -> Action:
    if on_trial:
        if isinstance(new, TooEarly) or isinstance(old, TooEarly):
            return "wait"
        return "roll_back" if new.x2 < old.x2 else "confirm"
    if not queued:
        return "none"
    return "adopt" if mode == "auto" or owner_allowed else "wait"


def version_rates(
    shadow: pd.DataFrame,
    new: int,
    old: int,
    since: date,
    bars: Mapping[str, pd.DataFrame],
    delisted: Mapping[str, Delisting],
    cfg: TeamCfg,
    through: date,
) -> tuple[Rate | TooEarly, Rate | TooEarly]:
    """2x rates of both versions' nightly lists since the new one took over.
    `shadow` has session, version, ticker."""

    def one(version: int) -> Rate | TooEarly:
        if shadow.empty:
            return rate([], cfg)
        mine = shadow[(shadow["version"] == version) & (shadow["session"] >= since)]
        seen = mine[["session", "ticker"]].assign(kind="other")
        return rate(episodes(seen, bars, delisted, cfg, through), cfg)

    return one(new), one(old)
