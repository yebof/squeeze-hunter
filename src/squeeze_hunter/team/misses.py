"""What became of the breakouts that were not bought, and what stopped them
(spec 2026-12-22 reasoning §7).

A list of missed winners alone always argues for buying more. So every figure
stands beside the losers that the same step kept out."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

import numpy as np
import pandas as pd

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.book import Delisting
from squeeze_hunter.team.exits import fate
from squeeze_hunter.team.limits import sessions_between
from squeeze_hunter.team.score import Episode, episodes

Fate = Literal["missed", "dodged", "faded", "open"]  # of a stock that was not bought
NOT_JUDGED, NOT_FILLED = "not_judged", "not_filled"


@dataclass(frozen=True)
class Case:
    """One breakout, from the first evening it was seen."""

    ticker: str
    session: date
    bought: bool
    doubled: bool  # before the stop; may be true while the window still runs
    stopped_out: bool
    finished: bool  # its 126 sessions are over
    multiple: float
    scripted_return: float
    decided_on: date | None  # the day it doubled or fell to the stop
    stopped_by: list[str] = field(default_factory=list)
    evidence: dict[str, Any] | None = None  # as judged on that evening

    @property
    def fate(self) -> Fate:
        if self.doubled:
            return "missed"
        if self.stopped_out:
            return "dodged"
        return "faded" if self.finished else "open"


@dataclass(frozen=True)
class StepRecord:
    """What one step kept out, right or wrong."""

    missed: int
    dodged: int
    finished: int
    success: float | None  # of the finished ones
    mean_return: float | None


@dataclass(frozen=True)
class Reflection:
    cases: list[Case]
    caught: int  # of the breakouts that succeeded so far, the ones bought
    succeeded: int
    outside: dict[str, int]  # why other pool stocks that doubled were no candidates
    steps: dict[str, StepRecord]
    alone: dict[str, StepRecord]  # stopped by nothing but this step


def _first_day(judged: pd.DataFrame, ticker: str, day: date, sessions: int) -> pd.Series | None:
    """The manager's card for this breakout: the first one that bought, else
    the first one."""
    if judged.empty:
        return None
    mine = judged[judged["ticker"] == ticker]
    near = mine[
        [0 <= sessions_between(day, d) <= sessions if d >= day else False for d in mine["session"]]
    ]
    if near.empty:
        return None
    buys = near[near["action"] == "buy"]
    return (buys if not buys.empty else near).sort_values("session").iloc[0]


def build_cases(
    breakouts: pd.DataFrame,
    judged: pd.DataFrame,
    rules: Mapping[date, Mapping[str, list[str]]],
    blocked: Mapping[date, Mapping[str, list[str]]],
    filled: Iterable[tuple[date, str]],
    bars: Mapping[str, pd.DataFrame],
    delisted: Mapping[str, Delisting],
    cfg: TeamCfg,
    through: date,
) -> list[Case]:
    """`breakouts`: session and ticker of every evening a breakout was seen.
    `judged`: the manager's cards with session, ticker, action, stopped_by and
    evidence. `rules` and `blocked`: hard rules by evening."""
    bought = set(filled)
    out: list[Case] = []
    for e in episodes(breakouts, bars, delisted, cfg, through):
        if e.status == "no_entry":
            continue
        card = _first_day(judged, e.ticker, e.session, cfg.breakout.valid_sessions)
        day = e.session if card is None else card["session"]
        held = (day, e.ticker) in bought
        ending, when = (
            _ending(e, bars[e.ticker], cfg) if e.entry_session <= through else ("open", None)
        )
        stopped: list[str] = []
        if not held:
            if card is None:
                stopped = rules.get(e.session, {}).get(e.ticker) or [NOT_JUDGED]
            elif card["action"] == "buy":
                stopped = blocked.get(day, {}).get(e.ticker) or [NOT_FILLED]
            else:
                stopped = list(card["stopped_by"] or [NOT_JUDGED])
        out.append(
            Case(
                ticker=e.ticker,
                session=e.session,
                bought=held,
                doubled=e.doubled,
                stopped_out=ending == "stopped",
                finished=e.status == "counted",
                multiple=round(e.multiple, 2),
                scripted_return=round(e.scripted_return, 3),
                decided_on=when if ending != "open" else None,
                stopped_by=stopped,
                evidence=None if card is None else card["evidence"],
            )
        )
    return out


def _ending(e: Episode, bars: pd.DataFrame, cfg: TeamCfg) -> tuple[str, date | None]:
    window = bars[bars["session"] >= e.entry_session].head(cfg.score.horizon)
    return fate(window, cfg.exits.stop) if not window.empty else ("open", None)


def _record(cases: Sequence[Case]) -> StepRecord:
    done = [c for c in cases if c.finished]
    return StepRecord(
        missed=sum(c.doubled for c in cases),
        dodged=sum(c.stopped_out for c in cases),
        finished=len(done),
        success=round(sum(c.doubled for c in done) / len(done), 3) if done else None,
        mean_return=round(float(np.mean([c.scripted_return for c in done])), 3) if done else None,
    )


def outside_winners(
    radar: pd.DataFrame,
    seen: Iterable[str],
    bars: Mapping[str, pd.DataFrame],
    delisted: Mapping[str, Delisting],
    cfg: TeamCfg,
    through: date,
) -> dict[str, int]:
    """Pool stocks that doubled without ever showing a breakout, by reason."""
    if radar.empty:
        return {}
    quiet = radar[(radar["reason"] == "pool") & ~radar["ticker"].isin(set(seen))]
    out = {"short_interest_low": 0, "no_breakout": 0}
    for e in episodes(quiet[["session", "ticker"]], bars, delisted, cfg, through):
        if e.doubled:
            row = quiet[(quiet["ticker"] == e.ticker) & (quiet["session"] == e.session)].iloc[0]
            low = row["si_pct"] < cfg.breakout.min_si_pct
            out["short_interest_low" if low else "no_breakout"] += 1
    return {k: n for k, n in out.items() if n}


def reflect(cases: list[Case], outside: dict[str, int]) -> Reflection:
    passed = [c for c in cases if not c.bought]
    codes = sorted({code for c in passed for code in c.stopped_by})
    won = [c for c in cases if c.doubled]
    return Reflection(
        cases=cases,
        caught=sum(c.bought for c in won),
        succeeded=len(won),
        outside=outside,
        steps={k: _record([c for c in passed if k in c.stopped_by]) for k in codes},
        alone={
            k: r
            for k in codes
            if (r := _record([c for c in passed if c.stopped_by == [k]])) != _record([])
        },
    )
