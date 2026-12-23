"""Puts the scores side by side (spec 2026-12-22 §5.5): all breakouts, what
each agent picked and passed over, what was bought, and the paper books."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.book import Book, BookState, Delisting, Order, replay
from squeeze_hunter.team.limits import LimitContext, choose, sessions_between
from squeeze_hunter.team.method import STEPS
from squeeze_hunter.team.score import Episode, Gap, Rate, TooEarly, controls, episodes, gap, rate
from squeeze_hunter.trading_calendar import next_session

Group = list[Episode]
# Steps whose script knows two verdicts only (`method.py`): the side on which
# their neutral cases stand, so that two groups can be compared.
NEUTRAL_AS = {"fuel": "against", "pressure": "against", "supply": "for"}


@dataclass(frozen=True)
class ScoreInputs:
    radar: pd.DataFrame  # every stored radar row, with its session
    cards: pd.DataFrame  # as in `TeamStore.opinions`
    orders: Sequence[Order]
    bars: Mapping[str, pd.DataFrame]
    delisted: Mapping[str, Delisting]
    cfg: TeamCfg
    through: date
    vetoed: frozenset[tuple[date, str]] = frozenset()  # buys the owner cancelled


@dataclass(frozen=True)
class AgentRow:
    picked: Rate | TooEarly
    passed: Rate | TooEarly
    controls: Rate | TooEarly  # names like the picked ones, without a breakout
    gap: Gap | None  # picked against passed over, inside the same months


@dataclass(frozen=True)
class BookRecord:
    total_return: float
    worst_drawdown: float
    without_best: float
    trades: int
    open: int


@dataclass(frozen=True)
class Scoreboard:
    through: date
    breakouts: Rate | TooEarly
    breakout_controls: Rate | TooEarly
    agents: dict[str, AgentRow]
    steps: dict[str, AgentRow]  # the manager's cases by each step, see `NEUTRAL_AS`
    overridden: Rate | TooEarly  # skipped by the manager although the rule said buy
    portfolio: Rate | TooEarly
    portfolio_controls: Rate | TooEarly
    owner_vetoes: Rate | TooEarly
    book: BookRecord
    book_scripted: BookRecord  # the same buys without the agents' and the owner's sales
    all_breakouts: BookRecord


def _breakouts(radar: pd.DataFrame) -> pd.DataFrame:
    """Every evening on which a stock that was not held showed a breakout."""
    if radar.empty:
        return pd.DataFrame(columns=["session", "ticker"])
    hit = radar["breakout_session"].notna() & (radar["reason"] != "held")
    return radar.loc[hit, ["session", "ticker"]].reset_index(drop=True)


# -------------------------------------------------------------------- agents
def _opinions(x: ScoreInputs) -> pd.DataFrame:
    """Every opinion about a breakout, on its own evening. An agent is measured
    from the day it spoke, not from the day the radar first saw the stock. Where
    it did not speak, a script's verdict stands on the card: not its opinion."""
    cards = x.cards[x.cards["status"] == "ok"]
    cards = cards[cards["verdict"].notna() | cards["action"].isin(["buy", "skip"])]
    return cards.merge(_breakouts(x.radar), on=["session", "ticker"], how="inner")


def _split(rows: pd.DataFrame, values: list[Any], x: ScoreInputs) -> tuple[Group, Group]:
    """(cases with `for`, cases with `against`) by the first verdict given in
    each episode. A neutral verdict is no opinion and starts none."""
    clear = [v in ("for", "against") for v in values]
    rows = rows[pd.Series(clear, index=rows.index, dtype=bool)]
    values = [v for v, keep in zip(values, clear, strict=True) if keep]
    said = {(str(t), d): v for t, d, v in zip(rows["ticker"], rows["session"], values, strict=True)}
    eps = episodes(rows, x.bars, x.delisted, x.cfg, x.through)
    good = [e for e in eps if said[e.ticker, e.session] == "for"]
    return good, [e for e in eps if said[e.ticker, e.session] == "against"]


def _manager(
    rows: pd.DataFrame, x: ScoreInputs, unfilled: Set[tuple[date, str]]
) -> tuple[Group, Group]:
    """(bought, skipped) by what it did, whatever number it wrote. A name that
    was skipped first and bought within the life of the breakout was bought. A
    wish the limits refused still counts, an order that found no fill does not."""
    filled = [
        (d, str(t)) not in unfilled for t, d in zip(rows["ticker"], rows["session"], strict=True)
    ]
    rows = rows[pd.Series(filled, index=rows.index, dtype=bool)]
    buys = rows[rows["action"] == "buy"]
    days: dict[str, list[date]] = {}
    for t, d in zip(buys["ticker"], buys["session"], strict=True):
        days.setdefault(str(t), []).append(d)

    def bought(ticker: str, day: date) -> bool:
        return any(
            -x.cfg.score.horizon <= sessions_between(day, d) <= x.cfg.breakout.valid_sessions
            for d in days.get(ticker, [])
        )

    left = [
        a == "skip" and not bought(str(t), d)
        for t, d, a in zip(rows["ticker"], rows["session"], rows["action"], strict=True)
    ]
    skips = rows[pd.Series(left, index=rows.index, dtype=bool)]
    return (
        episodes(buys, x.bars, x.delisted, x.cfg, x.through),
        episodes(skips, x.bars, x.delisted, x.cfg, x.through),
    )


def _beside(group: list[Episode], x: ScoreInputs) -> Rate | TooEarly:
    """The same rate for names of the same month that are alike but quiet."""
    if x.radar.empty:
        return rate([], x.cfg)
    return rate(controls(group, x.radar, x.bars, x.delisted, x.cfg, x.through), x.cfg)


def _row(picked: Group, passed: Group, x: ScoreInputs) -> AgentRow:
    return AgentRow(
        rate(picked, x.cfg), rate(passed, x.cfg), _beside(picked, x), gap(picked, passed, x.cfg)
    )


def _step_rows(x: ScoreInputs) -> tuple[dict[str, AgentRow], Rate | TooEarly]:
    """Whether each step is worth its place, and the manager's own doubts."""
    rows = _opinions(x)
    rows = rows[(rows["agent"] == "portfolio") & rows["steps"].notna()]
    out: dict[str, AgentRow] = {}
    for step in STEPS:
        said = [s.get(step) for s in rows["steps"]]
        sides = [NEUTRAL_AS.get(step, v) if v == "neutral" else v for v in said]
        out[step] = _row(*_split(rows, sides, x), x)
    doubted = rows[(rows["rule_action"] == "buy") & (rows["action"] == "skip")]
    return out, rate(episodes(doubted, x.bars, x.delisted, x.cfg, x.through), x.cfg)


def _agent_rows(x: ScoreInputs, unfilled: Set[tuple[date, str]]) -> dict[str, AgentRow]:
    out: dict[str, AgentRow] = {}
    for agent, rows in _opinions(x).groupby("agent", sort=True):
        picked, passed = (
            _manager(rows, x, unfilled)
            if agent == "portfolio"
            else _split(rows, list(rows["verdict"]), x)
        )
        out[str(agent)] = _row(picked, passed, x)
    return out


# --------------------------------------------------------------------- books
def book_record(state: BookState, cfg: TeamCfg) -> BookRecord:
    start = cfg.start_equity
    gains = [t.net_return * t.dollars for t in state.closed]
    half_cost = cfg.book.cost_round_trip / 2
    gains += [
        h.proceeds + h.value - h.dollars - h.dollars * (2 - h.share_left) * half_cost
        for h in state.holdings.values()
    ]
    curve = pd.concat([pd.Series([start]), state.curve])
    return BookRecord(
        total_return=state.equity / start - 1,
        worst_drawdown=float((curve / curve.cummax() - 1).min()),
        without_best=(state.equity - max([0.0, *gains])) / start - 1,
        trades=len(state.closed),
        open=len(state.holdings),
    )


def baseline_book(
    radar: pd.DataFrame,
    bars: Mapping[str, pd.DataFrame],
    delisted: Mapping[str, Delisting],
    cfg: TeamCfg,
    through: date,
) -> BookState:
    """Every breakout that passes the same limits, sold by the same exits,
    without any agent."""
    book = Book(bars, cfg, delisted)
    if radar.empty:
        return book.state(through)
    by_day = dict(iter(radar.groupby("session")))
    # A held name that left the pool has no industry on its later rows.
    known = radar[radar["sic"].notna()]
    sic_of = {str(t): int(s) for t, s in zip(known["ticker"], known["sic"], strict=True)}
    day: date = min(by_day)
    while day < through:
        tonight = by_day.get(day)
        orders: list[Order] = []
        if tonight is not None:
            hits = tonight[tonight["breakout_session"].notna()]
            offered = hits[hits["last_offering"].notna()]
            ctx = LimitContext(
                session=day,
                state=book.state(day),
                sic_of=sic_of,
                last_offering=dict(zip(offered["ticker"], offered["last_offering"], strict=True)),
                cfg=cfg,
            )
            orders, _ = choose([str(t) for t in hits["ticker"]], hits, ctx)
        day = next_session(day)
        book.advance(day, orders)
    return book.state(through)


# --------------------------------------------------------------------- board
def scoreboard(x: ScoreInputs) -> Scoreboard:
    cfg = x.cfg
    state = replay(x.orders, x.bars, cfg, x.through, delisted=x.delisted)
    unfilled = state.unfilled
    buys = [o for o in x.orders if o.action == "buy"]

    def chosen(choices: Iterable[tuple[date, str]]) -> list[Episode]:
        """Episodes that start on the day of the choice, at its price."""
        seen = pd.DataFrame(sorted(set(choices)), columns=["session", "ticker"])
        return episodes(seen, x.bars, x.delisted, cfg, x.through)

    breakouts = episodes(_breakouts(x.radar), x.bars, x.delisted, cfg, x.through)
    bought = chosen((o.session, o.ticker) for o in buys if (o.session, o.ticker) not in unfilled)
    steps, overridden = _step_rows(x)
    scripted = replay(buys, x.bars, cfg, x.through, delisted=x.delisted)
    return Scoreboard(
        through=x.through,
        breakouts=rate(breakouts, cfg),
        breakout_controls=_beside(breakouts, x),
        agents=_agent_rows(x, unfilled),
        steps=steps,
        overridden=overridden,
        portfolio=rate(bought, cfg),
        portfolio_controls=_beside(bought, x),
        owner_vetoes=rate(chosen(x.vetoed), cfg),
        book=book_record(state, cfg),
        book_scripted=book_record(scripted, cfg),
        all_breakouts=book_record(baseline_book(x.radar, x.bars, x.delisted, cfg, x.through), cfg),
    )
