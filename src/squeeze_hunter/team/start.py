"""Where a breakout starts, from numbers alone (spec 2026-12-22 reasoning §2, §5).

A score of four facts, fitted on past breakouts; what pure luck would give at
this volatility; and the past breakouts most like this one. Nothing here is
asked of a model: scripts did better on numbers (AUC 0.63 against 0.53-0.57)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from squeeze_hunter.team.score import wilson

FACTS = ("daily_volatility_60", "breakout_day_return", "si_pct", "as_traded_close")
_SHRINK = 40  # cases of the average mixed into every quarter
_MIN_CASES = 200
_ALIKE = 60
_WINDOW_DAYS = 200  # calendar days: 126 sessions and a margin
_WALKS = 20_000


# ------------------------------------------------------------------- the score
@dataclass(frozen=True)
class StartModel:
    base: float
    cases: int
    through: str  # the last breakout it was fitted on
    edges: dict[str, list[float]]
    weights: dict[str, list[float]]  # log-odds of each quarter against the base

    def probability(self, facts: Mapping[str, Any]) -> float | None:
        """None when one of the four facts is unknown."""
        score = _logit(self.base)
        for name in FACTS:
            value = facts.get(name)
            if value is None or not math.isfinite(value):
                return None
            score += self.weights[name][int(np.digitize(value, self.edges[name]))]
        return round(1 / (1 + math.exp(-score)), 3)


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def fit(cases: pd.DataFrame) -> StartModel:
    """`cases` holds FACTS, `session` and `doubled`."""
    known = cases.dropna(subset=list(FACTS))
    if len(known) < _MIN_CASES:
        raise ValueError(f"{len(known)} cases are too few for a start score")
    base = float(known["doubled"].mean())
    edges, weights = {}, {}
    for name in FACTS:
        x = known[name].astype(float)
        edges[name] = [float(q) for q in np.quantile(x, [0.25, 0.5, 0.75])]
        quarter = np.digitize(x, edges[name])
        rates = [
            (known["doubled"][quarter == k].sum() + _SHRINK * base)
            / ((quarter == k).sum() + _SHRINK)
            for k in range(4)
        ]
        weights[name] = [round(_logit(float(r)) - _logit(base), 4) for r in rates]
    return StartModel(round(base, 4), len(known), max(known["session"]).isoformat(), edges, weights)


def save_model(model: StartModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(model), indent=1) + "\n", encoding="utf-8")


def load_model(root: Path) -> StartModel:
    """The one fitted here, else the one that came with the code."""
    own = root / "start_model.json"
    text = (
        own.read_text(encoding="utf-8")
        if own.exists()
        else (files(__package__) / "start_model.json").read_text(encoding="utf-8")
    )
    return StartModel(**json.loads(text))


# ------------------------------------------------------------------- pure luck
@cache
def _walks(sessions: int) -> np.ndarray:
    return np.random.default_rng(0).standard_normal((_WALKS, sessions)).cumsum(axis=1)


def chance_by_luck(volatility: float | None, *, sessions: int, stop: float) -> float | None:
    """How often a price without direction doubles before it falls to the stop."""
    if volatility is None or not volatility > 0:
        return None
    steps = np.arange(1, sessions + 1)
    path = _walks(sessions) * volatility - steps * volatility**2 / 2
    up, down = path >= math.log(2), path <= math.log(1 - stop)
    first_up = np.where(up.any(axis=1), up.argmax(axis=1), sessions)
    first_down = np.where(down.any(axis=1), down.argmax(axis=1), sessions)
    return round(float((first_up < first_down).mean()), 3)


# ------------------------------------------------------------ cases like this
def similar_cases(
    library: pd.DataFrame, facts: Mapping[str, Any], session: date
) -> dict[str, Any] | None:
    """The finished breakouts closest in the four facts, all of them over
    before `session`; None with too few or an unknown fact."""
    if library.empty or any(facts.get(k) is None for k in FACTS):
        return None
    done = library[library["session"] < session - timedelta(days=_WINDOW_DAYS)]
    done = done.dropna(subset=list(FACTS))
    if len(done) < _MIN_CASES:
        return None
    distance = pd.Series(0.0, index=done.index)
    for name in FACTS:
        x = _spread(done[name].astype(float), name)
        here = _spread(pd.Series([float(facts[name])]), name).iloc[0]
        distance += ((x - here) / x.std()) ** 2
    near = done.loc[distance.nsmallest(_ALIKE).index]
    share = float(near["doubled"].mean())
    low, high = wilson(share, len(near))
    return {
        "cases": len(near),
        "succeeded": round(share, 3),
        "range_90": [round(low, 3), round(high, 3)],
        "mean_return": round(float(near["scripted"].mean()), 3),
        "median_return": round(float(near["scripted"].median()), 3),
        "all_breakouts_succeeded": round(float(done["doubled"].mean()), 3),
    }


def _spread(x: pd.Series, name: str) -> pd.Series:
    moved = x.clip(lower=0) + 1 if name == "breakout_day_return" else x
    return pd.Series(np.log(moved), index=x.index)
