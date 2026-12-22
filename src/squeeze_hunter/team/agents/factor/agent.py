"""The factor manager: reads what each radar column was worth and proposes at
most one new weight (spec 2026-12-22 §5.6)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from typing import Any, Literal, get_args

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from squeeze_hunter.team.agents.call import (
    AgentDeps,
    Packet,
    Text,
    call_agent,
    load_team_prompt,
)
from squeeze_hunter.team.radar import RadarCfg, RadarColumn

MAX_WEIGHT = 5


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    change: Literal["none", "weight"]
    column: RadarColumn | None
    new_weight: float | None = Field(ge=0, le=MAX_WEIGHT)
    hypothesis: Text
    cites: list[str]


class Change(BaseModel):
    """A proposal that really changes something."""

    model_config = ConfigDict(extra="forbid")

    column: RadarColumn
    new_weight: float
    hypothesis: str
    weights: dict[RadarColumn, float]


def _fifths(x: pd.Series, doubled: pd.Series, week: pd.Series) -> pd.Series:
    """2x rate by fifth of the column's rank inside each week's pool."""
    rank = x.groupby(week).rank(pct=True)
    fifth = np.ceil(rank * 5).clip(1, 5)
    return doubled.groupby(fifth).mean()


def column_report(history: pd.DataFrame, radar: RadarCfg, today: date) -> dict[str, Any]:
    out: dict[str, Any] = {}
    y = history["doubled"].astype(float)
    year = history["session"].map(lambda d: d.year)
    recent = history["session"] >= max(history["session"]) - timedelta(days=365)
    for column in get_args(RadarColumn):
        x = history[column].astype(float)
        out[f"{column}.weight"] = radar.weights.get(column, 0)
        for fifth, value in _fifths(x, y, history["session"]).items():
            out[f"{column}.fifth_{int(float(str(fifth)))}"] = round(float(value), 3)
        won = total = 0
        for k in sorted(set(year)):
            f = _fifths(x[year == k], y[year == k], history["session"][year == k])
            if 1 in f.index and 5 in f.index:
                total += 1
                won += bool(f[5] > f[1])
        out[f"{column}.years_top_beats_bottom"] = f"{won} of {total}"
        last = _fifths(x[recent], y[recent], history["session"][recent])
        for k in (1, 5):
            if k in last.index:
                out[f"{column}.last_year_fifth_{k}"] = round(float(last[k]), 3)
    out["pool.double_rate"] = round(float(y.mean()), 3)
    out["pool.weeks"] = int(history["session"].nunique())
    out["today"] = today.isoformat()
    return out


async def propose_change(
    deps: AgentDeps,
    history: pd.DataFrame,
    radar: RadarCfg,
    scores: Mapping[str, str],
    trials: Sequence[str],
) -> Change | None:
    facts = column_report(history, radar, deps.session) | dict(scores)
    facts["earlier_trials"] = list(trials)
    report, _ = await call_agent(
        deps, load_team_prompt("factor"), Packet("factor", facts), Proposal
    )
    if report is None or report.change == "none":
        return None
    if report.column is None or report.new_weight is None:
        return None
    weights = {**radar.weights, report.column: report.new_weight}
    if report.new_weight == radar.weights.get(report.column, 0) or not any(weights.values()):
        return None
    return Change(
        column=report.column,
        new_weight=report.new_weight,
        hypothesis=report.hypothesis,
        weights=weights,
    )
