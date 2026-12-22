"""The technical agent: one call over script-computed numbers, no raw bars."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from squeeze_hunter.team.agents.call import (
    AgentDeps,
    Card,
    Packet,
    Text,
    call_agent,
    load_team_prompt,
)
from squeeze_hunter.team.score import BASE_RATE

Facts = dict[str, float | int | None]


class TechnicalView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticker: str
    setup: Literal["strong", "fair", "weak"]
    timing: Literal["now", "wait"]
    extended: bool
    reason: Text
    p_double: float = Field(ge=0, le=1)
    cites: list[str]


class TechnicalReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    names: list[TechnicalView]


def _number(value: float) -> float | None:
    return round(float(value), 4) if math.isfinite(value) else None


def technical_facts(bars: pd.DataFrame, session: date, breakout_session: date | None) -> Facts:
    """Numbers about the move as of `session`; None where history is short."""
    b = bars[bars["session"] <= session].reset_index(drop=True)
    c, v = b["close"].astype(float), b["volume"].astype(float)
    last = float(c.iloc[-1])
    usual = v.shift(1).rolling(20).mean()
    ratio = (v / usual).where(usual > 0)

    def back(n: int) -> float | None:
        return _number(last / float(c.iloc[-1 - n]) - 1) if len(c) > n else None

    year = c.tail(252)
    span = float(year.max() - year.min())
    recent = b.tail(20)
    up = recent["close"].diff() > 0
    traded = float(recent["volume"].sum())
    since: int | None = None
    at_breakout: float | None = None
    day_return: float | None = None
    after: float | None = None
    if breakout_session is not None:
        i = int(b.index[b["session"] == breakout_session][0])
        since = len(b) - 1 - i
        at_breakout = _number(float(ratio.iloc[i]))
        day_return = _number(float(c.iloc[i] / c.iloc[i - 1] - 1)) if i else None
        later = ratio.iloc[i + 1 : i + 6]
        after = _number(float(later.mean())) if len(later) else None
    high_60 = c.shift(1).rolling(60).max().iloc[-1]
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
        "up_volume_share_20": _number(float(recent["volume"][up].sum()) / traded)
        if traded > 0
        else None,
    }


async def technical_cards(deps: AgentDeps, facts: Mapping[str, Facts]) -> dict[str, Card]:
    """Every name gets a card; one the answer leaves out is `failed`."""
    if not facts:
        return {}
    keyed: dict[str, Any] = {"base_rate": BASE_RATE}
    for t, values in facts.items():
        keyed |= {f"{t}.{k}": v for k, v in values.items()}
    report, status = await call_agent(
        deps, load_team_prompt("technical"), Packet("technical", keyed), TechnicalReport
    )
    if report is None:
        return {t: Card("technical", t, status) for t in facts}
    out: dict[str, Card] = {}
    for view in report.names:
        if view.ticker in facts and view.ticker not in out:
            payload = view.model_dump(exclude={"ticker", "p_double", "cites"})
            out[view.ticker] = Card(
                "technical", view.ticker, "ok", view.p_double, payload, view.cites
            )
    return {t: out.get(t, Card("technical", t, "failed")) for t in facts}
