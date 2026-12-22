"""Puts the scores side by side (spec 2026-12-22 §5.5): the radar, each agent,
what was bought, two baselines without any agent, and the paper book."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.book import Book, BookState, Delisting, Order, replay
from squeeze_hunter.team.limits import LimitContext, choose
from squeeze_hunter.team.score import Episode, Rate, TooEarly, controls, episodes, rate
from squeeze_hunter.trading_calendar import next_session

BASE_RATE = 0.15  # 2x rate of a breakout in the study (spec §2)
PICK_AT = 0.20  # an analyst's `p_double` from here on counts as a pick
_SEEN = ("breakout", "heat", "score", "stored")


@dataclass(frozen=True)
class ScoreInputs:
    radar: pd.DataFrame  # every stored radar row, with its session
    cards: pd.DataFrame  # session, agent, ticker, p_double
    orders: Sequence[Order]
    bars: Mapping[str, pd.DataFrame]
    delisted: Mapping[str, Delisting]
    cfg: TeamCfg
    through: date
    vetoed: frozenset[tuple[date, str]] = frozenset()  # buys the owner cancelled


@dataclass(frozen=True)
class AgentRow:
    picked: Rate | TooEarly
    rest: Rate | TooEarly
    brier: float | None  # lower is better
    brier_base: float | None  # the same for always saying 15%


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
    top_scores: Rate | TooEarly
    agents: dict[str, AgentRow]
    portfolio: Rate | TooEarly
    portfolio_controls: Rate | TooEarly
    owner_vetoes: Rate | TooEarly
    book: BookRecord
    book_old_exits: BookRecord
    all_breakouts: BookRecord
    random_breakout: BookRecord


def sightings(radar: pd.DataFrame) -> pd.DataFrame:
    if radar.empty:
        return pd.DataFrame(columns=["session", "ticker", "kind"])
    r = radar[radar["reason"].isin(_SEEN)]
    kind = np.where(r["breakout_session"].notna(), "breakout", "other")
    return r[["session", "ticker"]].assign(kind=kind).reset_index(drop=True)


# -------------------------------------------------------------------- agents
def _card_rows(x: ScoreInputs) -> pd.DataFrame:
    """Every opinion as a sighting of its own evening. An agent is measured
    from the day it spoke, not from the day the radar first saw the stock."""
    cards = x.cards.dropna(subset=["p_double"])
    if cards.empty or x.radar.empty:
        return pd.DataFrame(columns=["session", "ticker", "kind", "agent", "p_double"])
    nights = x.radar[["session", "ticker", "breakout_session", "reason"]]
    rows = cards.merge(nights, on=["session", "ticker"], how="inner")
    rows = rows[rows["reason"] != "held"]  # an opinion on a holding is no pick
    return rows.assign(kind=np.where(rows["breakout_session"].notna(), "breakout", "other"))


def _agent_rows(x: ScoreInputs) -> dict[str, AgentRow]:
    """`name` holds its breakouts, `name_early` the names without one."""
    out: dict[str, AgentRow] = {}
    for agent, rows in _card_rows(x).groupby("agent", sort=True):
        said = {
            (str(t), d): float(p)
            for t, d, p in zip(rows["ticker"], rows["session"], rows["p_double"], strict=True)
        }
        eps = episodes(rows[["session", "ticker", "kind"]], x.bars, x.delisted, x.cfg, x.through)
        for kind, name in (("breakout", str(agent)), ("other", f"{agent}_early")):
            mine = [(e, said[e.ticker, e.session]) for e in eps if e.kind == kind]
            if mine:
                out[name] = _agent_row(mine, x.cfg)
    return out


def _agent_row(said: list[tuple[Episode, float]], cfg: TeamCfg) -> AgentRow:
    done = [(float(e.doubled), p) for e, p in said if e.status == "counted"]
    return AgentRow(
        picked=rate([e for e, p in said if p >= PICK_AT], cfg),
        rest=rate([e for e, p in said if p < PICK_AT], cfg),
        brier=sum((p - y) ** 2 for y, p in done) / len(done) if done else None,
        brier_base=sum((BASE_RATE - y) ** 2 for y, _ in done) / len(done) if done else None,
    )


# --------------------------------------------------------------------- books
def book_record(state: BookState, cfg: TeamCfg) -> BookRecord:
    start = cfg.start_equity
    gains = [t.net_return * t.dollars for t in state.closed]
    gains += [
        h.value - h.dollars * h.share_left - h.dollars * cfg.book.cost_round_trip / 2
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
    *,
    pick: Literal["all", "random"],
    seed: int = 0,
) -> BookState:
    """What the same limits and exits do without any agent."""
    book = Book(bars, cfg, delisted)
    if radar.empty:
        return book.state(through)
    rng = np.random.default_rng(seed)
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
            wanted = [str(t) for t in hits["ticker"]]
            if pick == "random":
                wanted = [str(t) for t in rng.permutation(sorted(wanted))]
            orders, _ = choose(wanted, hits, ctx)
            if pick == "random":
                orders = orders[:1]
        day = next_session(day)
        book.advance(day, orders)
    return book.state(through)


# --------------------------------------------------------------------- board
def scoreboard(x: ScoreInputs) -> Scoreboard:
    cfg = x.cfg
    eps = episodes(sightings(x.radar), x.bars, x.delisted, cfg, x.through)
    breakouts = [e for e in eps if e.kind == "breakout"]

    def chosen(choices: Iterable[tuple[date, str]]) -> list[Episode]:
        """Episodes that start on the day of the choice, at its price."""
        seen = pd.DataFrame(sorted(set(choices)), columns=["session", "ticker"])
        return episodes(seen.assign(kind="breakout"), x.bars, x.delisted, cfg, x.through)

    bought = chosen((o.session, o.ticker) for o in x.orders if o.action == "buy")

    def beside(group: list[Episode]) -> Rate | TooEarly:
        if x.radar.empty:
            return rate([], cfg)
        return rate(controls(group, x.radar, x.bars, x.delisted, cfg, x.through), cfg)

    def baseline(pick: Literal["all", "random"]) -> BookRecord:
        state = baseline_book(x.radar, x.bars, x.delisted, cfg, x.through, pick=pick)
        return book_record(state, cfg)

    old = cfg.model_copy(update={"exits": cfg.old_exits})
    return Scoreboard(
        through=x.through,
        breakouts=rate(breakouts, cfg),
        breakout_controls=beside(breakouts),
        top_scores=rate([e for e in eps if e.kind == "other"], cfg),
        agents=_agent_rows(x),
        portfolio=rate(bought, cfg),
        portfolio_controls=beside(bought),
        owner_vetoes=rate(chosen(x.vetoed), cfg),
        book=book_record(replay(x.orders, x.bars, cfg, x.through, delisted=x.delisted), cfg),
        book_old_exits=book_record(
            replay(x.orders, x.bars, old, x.through, delisted=x.delisted), cfg
        ),
        all_breakouts=baseline("all"),
        random_breakout=baseline("random"),
    )
