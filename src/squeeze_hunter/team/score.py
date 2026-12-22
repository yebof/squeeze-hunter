"""Did it double? (spec 2026-12-22 §1, §5.5)

An episode is one stock's 126 sessions after it was first seen. It counts
only when they are over, even if the stock doubled in the first week: early
winners would otherwise show a success rate near 100% for months."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd

from squeeze_hunter.config import TeamCfg, TeamExitCfg
from squeeze_hunter.team.book import Delisting
from squeeze_hunter.team.exits import net_return, run_exit
from squeeze_hunter.team.limits import sessions_between
from squeeze_hunter.trading_calendar import next_session, nyse_holidays_dt64

Kind = Literal["breakout", "other", "control"]
Status = Literal["running", "counted", "no_entry"]
_DRAWS = 2000
_GAP_ALLOWED = 5  # sessions the bars may stop before the window's end


@dataclass(frozen=True)
class Episode:
    ticker: str
    session: date  # when it was seen; the entry is the next session's open
    kind: Kind
    entry_session: date
    status: Status
    multiple: float  # best close so far / entry open; 0 without an entry
    wide_return: float  # net, under the scripted exits; marked to the last close while running
    old_return: float

    @property
    def doubled(self) -> bool:
        return self.multiple >= 2

    @property
    def tripled(self) -> bool:
        return self.multiple >= 3

    @property
    def fivefold(self) -> bool:
        return self.multiple >= 5


@dataclass(frozen=True)
class TooEarly:
    n: int
    running: int
    doubled_so_far: int


@dataclass(frozen=True)
class Rate:
    n: int
    running: int
    doubled_so_far: int  # among the running ones
    x2: float
    x3: float
    x5: float
    low: float  # 90% interval of x2, resampling whole months
    high: float


# ------------------------------------------------------------------ episodes
def _outcome(
    window: pd.DataFrame, entry: date, rules: TeamExitCfg, cost: float, payout: float
) -> float:
    """`payout`: what is left of the last price of a name that is gone."""
    opened = float(window["open"].iloc[0])
    hit = run_exit(window, entry, rules)
    if hit is not None:
        return net_return(opened, hit.price, cost)
    last = float(window["close"].iloc[-1])
    return net_return(opened, last * payout, cost)


def evaluate(
    ticker: str,
    session: date,
    kind: Kind,
    bars: pd.DataFrame | None,
    delisting: Delisting | None,
    cfg: TeamCfg,
    through: date,
) -> Episode:
    entry = next_session(session)

    def result(
        status: Status, multiple: float = 0.0, wide: float = 0.0, old: float = 0.0
    ) -> Episode:
        return Episode(ticker, session, kind, entry, status, multiple, wide, old)

    if entry > through:
        return result("running")
    known = pd.DataFrame(columns=["session"]) if bars is None else bars
    end = _end(entry, cfg)
    window = known[(known["session"] >= entry) & (known["session"] <= min(end, through))]
    if window.empty or window["session"].iloc[0] != entry:
        return result("no_entry")
    last = window["session"].iloc[-1]
    gone = delisting is not None and last < delisting.day <= through
    payout = delisting.payout if delisting is not None and gone else 1.0
    over = through >= end
    # Bars that stop early without a confirmed delisting prove nothing yet.
    complete = gone or sessions_between(last, end) <= _GAP_ALLOWED
    cost = cfg.book.cost_round_trip
    return result(
        "counted" if over and complete else "running",
        float(window["close"].max()) / float(window["open"].iloc[0]),
        _outcome(window, entry, cfg.exits, cost, payout),
        _outcome(window, entry, cfg.old_exits, cost, payout),
    )


def _end(entry: date, cfg: TeamCfg) -> date:
    """The last session of the window that starts at `entry`."""
    out = np.busday_offset(
        np.datetime64(entry), cfg.score.horizon - 1, holidays=nyse_holidays_dt64()
    )
    return out.astype("datetime64[D]").astype(object)


def episodes(
    sightings: pd.DataFrame,
    bars: Mapping[str, pd.DataFrame],
    delisted: Mapping[str, Delisting],
    cfg: TeamCfg,
    through: date,
) -> list[Episode]:
    """`sightings` has session, ticker, kind. Per stock and kind a new episode
    opens only after the last one's window, and no `other` episode opens inside
    a breakout's: it would count one stock twice. The reverse stays: a breakout
    after an `other` sighting is news."""
    out: list[Episode] = []
    seen = sightings[sightings["session"] <= through].sort_values("session")
    for ticker, group in seen.groupby("ticker", sort=True):
        name = str(ticker)
        last: dict[Kind, date] = {}

        def inside(kind: Kind, day: date, last: dict[Kind, date] = last) -> bool:
            before = last.get(kind)
            return before is not None and sessions_between(before, day) <= cfg.score.horizon

        for day, raw in zip(group["session"], group["kind"], strict=True):
            kind = _kind(raw)
            if inside(kind, day) or inside("breakout", day):
                continue
            last[kind] = day
            out.append(evaluate(name, day, kind, bars.get(name), delisted.get(name), cfg, through))
    return sorted(out, key=lambda e: (e.ticker, e.kind, e.session))


def _kind(value: object) -> Kind:
    if value == "breakout":
        return "breakout"
    if value == "other":
        return "other"
    raise ValueError(f"unknown sighting kind {value!r}")


def controls(
    eps: Iterable[Episode],
    pools: pd.DataFrame,
    bars: Mapping[str, pd.DataFrame],
    delisted: Mapping[str, Delisting],
    cfg: TeamCfg,
    through: date,
    n: int | None = None,
) -> list[Episode]:
    """For each episode the `n` pool names of the same calendar month without
    a breakout that are closest in volatility and price."""
    n = cfg.score.controls if n is None else n
    month = pools["session"].map(lambda d: (d.year, d.month))
    quiet = pools["breakout_session"].isna()
    out: list[Episode] = []
    for ep in eps:
        me = pools[(pools["ticker"] == ep.ticker) & (pools["session"] == ep.session)]
        near = pools[
            (month == (ep.session.year, ep.session.month)) & quiet & (pools["ticker"] != ep.ticker)
        ]
        if me.empty or near.empty:
            continue
        near = near.drop_duplicates("ticker")
        distance = sum(
            np.abs(np.log(near[c].astype(float) / float(me[c].iloc[0])))
            for c in ("volatility_60", "as_traded_close")
        )
        picked = near.assign(distance=distance).nsmallest(n, "distance")
        out += [
            evaluate(str(t), d, "control", bars.get(str(t)), delisted.get(str(t)), cfg, through)
            for t, d in zip(picked["ticker"], picked["session"], strict=True)
        ]
    return out


# --------------------------------------------------------------------- rates
def rate(eps: Sequence[Episode], cfg: TeamCfg, *, seed: int = 0) -> Rate | TooEarly:
    done = [e for e in eps if e.status == "counted"]
    running = [e for e in eps if e.status == "running"]
    so_far = sum(e.doubled for e in running)
    if len(done) < cfg.score.min_episodes:
        return TooEarly(len(done), len(running), so_far)

    def share(test: Callable[[Episode], bool]) -> float:
        return sum(map(test, done)) / len(done)

    # Stocks seen in one month rise and fall together, so months are drawn.
    months: dict[tuple[int, int], list[int]] = {}
    for e in done:
        months.setdefault((e.session.year, e.session.month), []).append(int(e.doubled))
    wins = np.array([sum(v) for v in months.values()])
    sizes = np.array([len(v) for v in months.values()])
    draws = np.random.default_rng(seed).integers(0, len(wins), (_DRAWS, len(wins)))
    x2 = wins[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    low, high = np.percentile(x2, [5, 95])
    return Rate(
        n=len(done),
        running=len(running),
        doubled_so_far=so_far,
        x2=share(lambda e: e.doubled),
        x3=share(lambda e: e.tripled),
        x5=share(lambda e: e.fivefold),
        low=float(low),
        high=float(high),
    )
