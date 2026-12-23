"""The paper book, recomputed from stored orders and current bars
(spec 2026-12-22 §5.4).

Nothing about a position is stored except its order. Prices come from bars
that are always in today's split units, so a split needs no repair."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Literal

import pandas as pd

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.exits import ExitTracker, rounded, traded
from squeeze_hunter.trading_calendar import next_session, previous_session, trading_sessions

DELISTED_PAYOUT = 0.5  # of the last price, when nothing better is known
_FAILED_SALES = ("not_held", "already_trimmed")  # skips that only a sale can have


@dataclass(frozen=True)
class Delisting:
    day: date
    payout: float = DELISTED_PAYOUT  # 1.0 for a completed takeover or a new ticker


@dataclass(frozen=True)
class Order:
    session: date  # the decision session; the fill is at the next session's open
    ticker: str
    action: Literal["buy", "trim", "exit"]
    reason: str


@dataclass(frozen=True)
class Holding:
    ticker: str
    entry_session: date
    entry_price: float
    dollars: float  # invested at entry
    share_left: float
    last_price: float
    value: float
    sessions: int
    stop_level: float
    frozen: bool  # no bar on the last session
    sale_pending: Literal["trim", "exit"] | None = None  # at the next open that trades
    proceeds: float = 0.0  # from selling half, before costs


@dataclass(frozen=True)
class ClosedTrade:
    ticker: str
    entry_session: date
    exit_session: date
    reason: str
    net_return: float
    peak_multiple: float
    dollars: float


@dataclass(frozen=True)
class BookState:
    session: date
    equity: float
    cash: float
    holdings: dict[str, Holding]
    closed: list[ClosedTrade]
    skipped: list[tuple[date, str, str]]
    high_water: float
    paused_until: date | None
    curve: pd.Series  # equity by session

    @property
    def unfilled(self) -> set[tuple[date, str]]:
        """(evening, ticker) of the buys that were not carried out."""
        return {(day, t) for day, t, why in self.skipped if why not in _FAILED_SALES}

    def is_paused(self, session: date) -> bool:
        return self.paused_until is not None and session < self.paused_until


@dataclass
class _Position:
    ticker: str
    entry_session: date
    dollars: float
    tracker: ExitTracker
    last_price: float
    share_left: float = 1.0
    proceeds: float = 0.0  # gross, from a trim
    trimmed: bool = False
    frozen: bool = False

    @property
    def value(self) -> float:
        return self.dollars * self.share_left * self.last_price / self.tracker.entry_price


Bar = tuple[float, float, float]  # open, low, close


def _sale(o: Order | None) -> Literal["trim", "exit"] | None:
    return None if o is None or o.action == "buy" else o.action


@dataclass
class Book:
    """Advances one session at a time, so a caller can decide with the state."""

    bars: Mapping[str, pd.DataFrame]
    cfg: TeamCfg
    delisted: Mapping[str, Delisting] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.cash = self.cfg.start_equity
        self.high_water = self.cfg.start_equity
        self.paused_until: date | None = None
        self.positions: dict[str, _Position] = {}
        self.closed: list[ClosedTrade] = []
        self.skipped: list[tuple[date, str, str]] = []
        self.curve: dict[date, float] = {}
        self.pending: dict[str, Order] = {}  # sales that found no bar
        self._by_day: dict[str, dict[date, Bar]] = {}

    # ------------------------------------------------------------- one session
    def advance(self, session: date, orders: Iterable[Order]) -> None:
        """`orders` were decided on the session before `session`."""
        waiting, self.pending = self.pending, {}
        todo = [o for t, o in waiting.items() if t in self.positions] + list(orders)
        for o in (o for o in todo if o.action != "buy"):
            self._sell(o, session)
        budget = self.equity * self.cfg.book.position_weight
        for o in (o for o in todo if o.action == "buy"):
            self._buy(o, session, budget)
        for p in list(self.positions.values()):
            self._scripted_exit(p, session)
        self._mark(session)

    @property
    def equity(self) -> float:
        return self.cash + sum(p.value for p in self.positions.values())

    def _bar(self, ticker: str, session: date) -> Bar | None:
        if ticker not in self._by_day:
            df = self.bars.get(ticker)
            columns = ["session", "open", "low", "close"]
            rows = [] if df is None else traded(df)[columns].itertuples(index=False)
            self._by_day[ticker] = {d: (float(o), float(lo), float(c)) for d, o, lo, c in rows}
        return self._by_day[ticker].get(session)

    @property
    def _half_cost(self) -> float:
        return self.cfg.book.cost_round_trip / 2

    # ------------------------------------------------------------------ orders
    def _buy(self, order: Order, session: date, budget: float) -> None:
        bar, decided = self._bar(order.ticker, session), self._bar(order.ticker, order.session)
        dollars = min(budget, self.cash / (1 + self._half_cost))
        skip = None
        if order.ticker in self.positions:
            skip = "already_held"
        elif bar is None or decided is None:
            skip = "no_bar"
        elif bar[0] > rounded(decided[2] * (1 + self.cfg.book.max_gap_up)):
            skip = "gap_up"
        elif dollars <= 0:
            skip = "no_cash"
        if skip is not None or bar is None:
            self.skipped.append((order.session, order.ticker, skip or "no_bar"))
            return
        self.cash -= dollars * (1 + self._half_cost)
        self.positions[order.ticker] = _Position(
            order.ticker, session, dollars, ExitTracker(bar[0], self.cfg.exits), bar[0]
        )

    def _sell(self, order: Order, session: date) -> None:
        p = self.positions.get(order.ticker)
        bar = self._bar(order.ticker, session)
        if p is None:
            self.skipped.append((order.session, order.ticker, "not_held"))
        elif order.action == "trim" and p.trimmed:
            self.skipped.append((order.session, order.ticker, "already_trimmed"))
        elif bar is None:  # a halted stock is sold when it trades, all of it if both wait
            waiting = self.pending.get(order.ticker)
            if waiting is None or waiting.action == "trim":
                self.pending[order.ticker] = order
        elif order.action == "exit":
            self._close(p, session, bar[0], order.reason)
        else:
            half = p.share_left / 2
            gross = p.dollars * half * bar[0] / p.tracker.entry_price
            self.cash += gross - p.dollars * half * self._half_cost
            p.proceeds += gross
            p.share_left -= half
            p.trimmed = True

    def _scripted_exit(self, p: _Position, session: date) -> None:
        bar = self._bar(p.ticker, session)
        p.frozen = bar is None
        if bar is None:
            gone = self.delisted.get(p.ticker)
            if gone is not None and session >= gone.day:
                self._close(p, session, p.last_price * gone.payout, "delisted")
            p.tracker.sessions += 1
            return
        hit = p.tracker.step(*bar)
        p.last_price = bar[2]
        if hit is not None:
            self._close(p, session, hit[0], hit[1])

    def _close(self, p: _Position, session: date, price: float, reason: str) -> None:
        gross = p.dollars * p.share_left * price / p.tracker.entry_price
        self.cash += gross - p.dollars * p.share_left * self._half_cost
        self.closed.append(
            ClosedTrade(
                ticker=p.ticker,
                entry_session=p.entry_session,
                exit_session=session,
                reason=reason,
                net_return=(p.proceeds + gross) / p.dollars - 1 - self.cfg.book.cost_round_trip,
                peak_multiple=max(p.tracker.peak, price) / p.tracker.entry_price,
                dollars=p.dollars,
            )
        )
        del self.positions[p.ticker]

    # ------------------------------------------------------------------- marks
    def _mark(self, session: date) -> None:
        equity = self.equity
        self.curve[session] = equity
        if self.paused_until is not None:
            if session < self.paused_until:
                return
            self.paused_until, self.high_water = None, equity
        self.high_water = max(self.high_water, equity)
        if equity <= self.high_water * (1 - self.cfg.book.drawdown_pause):
            until = session
            for _ in range(self.cfg.book.pause_sessions):
                until = next_session(until)
            self.paused_until = until

    def state(self, session: date) -> BookState:
        return BookState(
            session=session,
            equity=self.equity,
            cash=self.cash,
            holdings={
                t: Holding(
                    ticker=t,
                    entry_session=p.entry_session,
                    entry_price=p.tracker.entry_price,
                    dollars=p.dollars,
                    share_left=p.share_left,
                    last_price=p.last_price,
                    value=p.value,
                    sessions=p.tracker.sessions,
                    stop_level=p.tracker.level()[0],
                    frozen=p.frozen,
                    sale_pending=_sale(self.pending.get(t)),
                    proceeds=p.proceeds,
                )
                for t, p in self.positions.items()
            },
            closed=list(self.closed),
            skipped=list(self.skipped),
            high_water=self.high_water,
            paused_until=self.paused_until,
            curve=pd.Series(self.curve, dtype=float, name="equity"),
        )


def replay(
    orders: Iterable[Order],
    bars: Mapping[str, pd.DataFrame],
    cfg: TeamCfg,
    through: date,
    *,
    delisted: Mapping[str, Delisting],
) -> BookState:
    """The book after `through`, from all orders decided before it."""
    book = Book(bars, cfg, delisted)
    by_session: dict[date, list[Order]] = {}
    for o in orders:
        by_session.setdefault(o.session, []).append(o)
    if by_session:
        first = next_session(min(by_session))
        lo = datetime(first.year, first.month, first.day, tzinfo=UTC)
        hi = datetime(through.year, through.month, through.day, tzinfo=UTC)
        for ts in trading_sessions(lo, hi):
            day = ts.date()
            book.advance(day, by_session.get(previous_session(day), []))
    return book.state(through)
