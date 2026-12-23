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
from squeeze_hunter.team.exits import fate, traded
from squeeze_hunter.team.limits import sessions_between
from squeeze_hunter.team.score import Episode, episodes, evaluate, window_end

Fate = Literal["missed", "dodged", "faded", "open"]  # of a stock that was not bought
NOT_JUDGED, NOT_FILLED, OWNER = "not_judged", "not_filled", "owner"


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
    bought_on: date | None = None  # may be long after `session`
    seen_doubled_on: date | None = None  # counted from `session`, whatever we paid later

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
    caught: int  # the ones bought that doubled from our own price
    succeeded: int  # doubled from the first sighting or our own price; not the owner's
    outside: dict[str, int]  # why other pool stocks that doubled were no candidates
    steps: dict[str, StepRecord]
    alone: dict[str, StepRecord]  # stopped by nothing but this step


def _near(judged: pd.DataFrame, ticker: str, day: date, sessions: int) -> pd.DataFrame:
    """The manager's cards within the life of this breakout, oldest first."""
    mine = judged[judged["ticker"] == ticker] if not judged.empty else judged
    keep = [d >= day and sessions_between(day, d) <= sessions for d in mine["session"]]
    return mine[pd.Series(keep, index=mine.index, dtype=bool)].sort_values("session")


def _purchase(
    e: Episode, fills: Sequence[tuple[date, str]], decided: date | None, sessions: int
) -> date | None:
    """The first evening on which this stock was bought, before it had doubled
    or fallen to the stop: a purchase afterwards caught nothing."""
    days = [
        d
        for d, t in fills
        if t == e.ticker
        and d >= e.session
        and (d < decided if decided is not None else sessions_between(e.session, d) <= sessions)
    ]
    return min(days, default=None)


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
    *,
    cancelled: Iterable[tuple[date, str]] = (),
) -> list[Case]:
    """`breakouts`: session and ticker of every evening a breakout was seen.
    `judged`: the manager's cards with session, ticker, action, stopped_by and
    evidence. `rules` and `blocked`: hard rules by evening. `cancelled`: buys
    the owner stopped. A stock is one case in 126 sessions, as everywhere."""
    fills, dropped = list(filled), set(cancelled)
    out: list[Case] = []
    for seen in episodes(breakouts, bars, delisted, cfg, through):
        if seen.status == "no_entry":
            continue
        ending, when = _ending(seen, bars, cfg, through)
        doubled_on = when if ending == "doubled" else None
        day = _purchase(seen, fills, when if ending != "open" else None, cfg.score.horizon)
        e, cards = seen, _near(judged, seen.ticker, seen.session, cfg.breakout.valid_sessions)
        if ending != "open" and when is not None:  # what was said afterwards decided nothing
            cards = cards[cards["session"] < when]
        if day is not None:  # what became of our own entry is what counts
            gone = delisted.get(seen.ticker)
            e = evaluate(seen.ticker, day, "seen", bars[seen.ticker], gone, cfg, through)
            ending, when = _ending(e, bars, cfg, through)
            cards = judged[(judged["ticker"] == e.ticker) & (judged["session"] == day)]
        buys = cards[cards["action"] == "buy"]
        card = None if cards.empty else (cards if buys.empty else buys).iloc[0]
        out.append(
            Case(
                ticker=seen.ticker,
                session=seen.session,
                bought=day is not None,
                doubled=e.doubled,
                stopped_out=ending == "stopped",
                finished=e.status == "counted",
                multiple=round(e.multiple, 2),
                scripted_return=round(e.scripted_return, 3),
                decided_on=when if ending != "open" else None,
                stopped_by=[]
                if day is not None
                else _stopped_by(seen, card, rules, blocked, dropped),
                evidence=None if card is None else card["evidence"],
                bought_on=day,
                seen_doubled_on=doubled_on,
            )
        )
    return out


def _stopped_by(
    e: Episode,
    card: pd.Series | None,
    rules: Mapping[date, Mapping[str, list[str]]],
    blocked: Mapping[date, Mapping[str, list[str]]],
    cancelled: set[tuple[date, str]],
) -> list[str]:
    if card is None:
        return rules.get(e.session, {}).get(e.ticker) or [NOT_JUDGED]
    if card["action"] == "buy":
        if (card["session"], e.ticker) in cancelled:
            return [OWNER]
        return blocked.get(card["session"], {}).get(e.ticker) or [NOT_FILLED]
    return list(card["stopped_by"] or [NOT_JUDGED])


def _ending(
    e: Episode, bars: Mapping[str, pd.DataFrame], cfg: TeamCfg, through: date
) -> tuple[str, date | None]:
    if e.entry_session > through:
        return "open", None
    known = traded(bars[e.ticker])
    end = min(window_end(e.entry_session, cfg), through)
    window = known[(known["session"] >= e.entry_session) & (known["session"] <= end)]
    return fate(window, cfg.exits.stop) if len(window) else ("open", None)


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
    # What the owner cancelled is not the team's miss.
    won = [c for c in cases if (c.doubled or c.seen_doubled_on) and OWNER not in c.stopped_by]
    return Reflection(
        cases=cases,
        caught=sum(c.bought and c.doubled for c in won),
        succeeded=len(won),
        outside=outside,
        steps={k: _record([c for c in passed if k in c.stopped_by]) for k in codes},
        alone={
            k: _record(own) for k in codes if (own := [c for c in passed if c.stopped_by == [k]])
        },
    )
