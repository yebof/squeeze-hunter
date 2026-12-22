"""Did it double? (spec 2026-12-22 §1, §5.5)

Success is a close at twice the entry before the stock has traded at the stop.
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
from scipy.stats import t as student

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.book import Delisting
from squeeze_hunter.team.exits import best_multiple, net_return, run_exit, traded
from squeeze_hunter.team.limits import sessions_between
from squeeze_hunter.trading_calendar import next_session, nyse_holidays_dt64

# How often a breakout succeeded in the study (spec §2); 0.11 without 2020.
BASE_RATE = 0.14
Kind = Literal["seen", "control"]
Status = Literal["running", "counted", "no_entry"]
_DRAWS = 2000
_GAP_ALLOWED = 5  # sessions the bars may stop before the window's end
_MIN_MONTHS = 6  # months with both sides before a gap says anything
_Z90 = 1.645


@dataclass(frozen=True)
class Episode:
    ticker: str
    session: date  # when it was seen; the entry is the next session's open
    kind: Kind
    entry_session: date
    status: Status
    multiple: float  # `best_multiple` so far; 0 without an entry
    scripted_return: float  # net, under the exits; marked to the last close while running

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
    mean_return: float  # of the same episodes under the scripted exits
    median_return: float


@dataclass(frozen=True)
class Gap:
    """How much more often the picked names succeeded than the ones passed over
    in the same months."""

    points: float
    low: float  # 90% interval, resampling whole months
    high: float


# ------------------------------------------------------------------ episodes
def _outcome(held: pd.DataFrame, entry: date, cfg: TeamCfg, payout: float) -> float:
    """`payout`: what is left of the last price of a name that is gone."""
    opened, cost = float(held["open"].iloc[0]), cfg.book.cost_round_trip
    hit = run_exit(held, entry, cfg.exits)
    if hit is not None:
        return net_return(opened, hit.price, cost)
    last = float(held["close"].iloc[-1])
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

    def result(status: Status, multiple: float = 0.0, scripted: float = 0.0) -> Episode:
        return Episode(ticker, session, kind, entry, status, multiple, scripted)

    if entry > through:
        return result("running")
    known = pd.DataFrame(columns=["session"]) if bars is None else traded(bars)
    held = known[(known["session"] >= entry) & (known["session"] <= through)]
    if held.empty or held["session"].iloc[0] != entry:
        return result("no_entry")
    end = window_end(entry, cfg)
    # A stock delisted after its window was still there at the window's end.
    until = held["session"].iloc[-1]
    gone = delisting is not None and until < min(end, delisting.day) and delisting.day <= through
    payout = delisting.payout if delisting is not None and gone else 1.0
    over = through >= end
    # Bars that stop early without a confirmed delisting prove nothing yet.
    complete = gone or sessions_between(until, end) <= _GAP_ALLOWED
    return result(
        "counted" if over and complete else "running",
        best_multiple(held[held["session"] <= end], cfg.exits.stop),
        # A stock halted at the window's end is sold after it, as in the book.
        _outcome(held, entry, cfg, payout),
    )


def window_end(entry: date, cfg: TeamCfg) -> date:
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
    """`sightings` has session and ticker. A stock's next episode opens only
    after the window of the last one."""
    out: list[Episode] = []
    seen = sightings[sightings["session"] <= through].sort_values("session")
    for ticker, days in seen.groupby("ticker", sort=True)["session"]:
        name, last = str(ticker), None
        for day in days:
            if last is not None and sessions_between(last, day) <= cfg.score.horizon:
                continue
            e = evaluate(name, day, "seen", bars.get(name), delisted.get(name), cfg, through)
            out.append(e)
            if e.status != "no_entry":  # a day without a bar starts nothing
                last = day
    return out


def _pairs(rows: pd.DataFrame) -> Iterable[tuple[str, date]]:
    return zip(rows["ticker"], rows["session"], strict=True)


def _moved(marked: Sequence[date], day: date, cfg: TeamCfg) -> bool:
    """A breakout before `day`. A later one is not looked at: leaving out names
    for what they did afterwards would make the comparison too easy."""
    return any(d <= day and sessions_between(d, day) <= cfg.score.horizon for d in marked)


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
    a breakout that are closest in volatility and price. A stock that broke out
    in the 126 sessions before is no quiet name, nor is one that did so today
    with too little short interest to be marked."""
    n = cfg.score.controls if n is None else n
    month = pools["session"].map(lambda d: (d.year, d.month))
    hits = pools[pools["breakout_session"].notna()]
    marked = {str(t): list(days) for t, days in hits.groupby("ticker")["session"]}
    quiet = pools["breakout_session"].isna() & ~(
        (pools["near_high"] > 1) & (pools["volume_ratio"] >= cfg.breakout.volume_multiple)
    )
    out: list[Episode] = []
    for ep in eps:
        me = pools[(pools["ticker"] == ep.ticker) & (pools["session"] == ep.session)]
        near = pools[
            (month == (ep.session.year, ep.session.month)) & quiet & (pools["ticker"] != ep.ticker)
        ]
        if me.empty or near.empty:
            continue
        near = near.drop_duplicates("ticker")
        near = near[[not _moved(marked.get(str(k), []), d, cfg) for k, d in _pairs(near)]]
        if near.empty:
            continue
        distance = sum(
            np.abs(np.log(near[c].astype(float) / float(me[c].iloc[0])))
            for c in ("volatility_60", "as_traded_close")
        )
        picked = near.assign(distance=distance).nsmallest(n, "distance")
        out += [
            evaluate(str(k), d, "control", bars.get(str(k)), delisted.get(str(k)), cfg, through)
            for k, d in zip(picked["ticker"], picked["session"], strict=True)
        ]
    return out


# --------------------------------------------------------------------- rates
def _by_month(eps: Iterable[Episode]) -> dict[tuple[int, int], list[int]]:
    """Stocks seen in one month rise and fall together, so months are drawn."""
    out: dict[tuple[int, int], list[int]] = {}
    for e in eps:
        out.setdefault((e.session.year, e.session.month), []).append(int(e.doubled))
    return out


def _interval(top: np.ndarray, bottom: np.ndarray, seed: int) -> tuple[float, float]:
    """90% interval of sum(top) / sum(bottom) over resampled months, widened
    for the few months there are: resampling alone is too sure of itself."""
    months, middle = len(top), top.sum() / bottom.sum()
    if months < 2:
        return float(middle), float(middle)
    draws = np.random.default_rng(seed).integers(0, months, (_DRAWS, months))
    low, high = np.percentile(top[draws].sum(axis=1) / bottom[draws].sum(axis=1), [5, 95])
    wider = float(student.ppf(0.95, months - 1)) / _Z90 * np.sqrt(months / (months - 1))
    return float(middle - (middle - low) * wider), float(middle + (high - middle) * wider)


def wilson(share: float, n: int) -> tuple[float, float]:
    """90% interval of a share of `n` cases; not empty at 0% or 100%."""
    z2 = _Z90**2
    middle = (share + z2 / (2 * n)) / (1 + z2 / n)
    half = _Z90 / (1 + z2 / n) * np.sqrt(share * (1 - share) / n + z2 / (4 * n * n))
    return float(middle - half), float(middle + half)


def rate(eps: Sequence[Episode], cfg: TeamCfg, *, seed: int = 0) -> Rate | TooEarly:
    done = [e for e in eps if e.status == "counted"]
    running = [e for e in eps if e.status == "running"]
    so_far = sum(e.doubled for e in running)
    if len(done) < cfg.score.min_episodes:
        return TooEarly(len(done), len(running), so_far)

    def share(test: Callable[[Episode], bool]) -> float:
        return sum(map(test, done)) / len(done)

    months = list(_by_month(done).values())
    by_month = _interval(
        np.array([sum(v) for v in months]), np.array([len(v) for v in months]), seed
    )
    x2 = share(lambda e: e.doubled)
    by_case = wilson(x2, len(done))
    returns = [e.scripted_return for e in done]
    return Rate(
        n=len(done),
        running=len(running),
        doubled_so_far=so_far,
        x2=x2,
        x3=share(lambda e: e.tripled),
        x5=share(lambda e: e.fivefold),
        low=max(0.0, min(by_month[0], by_case[0])),
        high=min(1.0, max(by_month[1], by_case[1])),
        mean_return=float(np.mean(returns)),
        median_return=float(np.median(returns)),
    )


def gap(
    picked: Sequence[Episode], passed: Sequence[Episode], cfg: TeamCfg, *, seed: int = 0
) -> Gap | None:
    """None while the months with both sides hold too few cases or are too few."""
    a = [e for e in picked if e.status == "counted"]
    b = [e for e in passed if e.status == "counted"]
    one, two = _by_month(a), _by_month(b)
    both = sorted(set(one) & set(two))
    cases = min(sum(len(side[m]) for m in both) for side in (one, two))
    if len(both) < _MIN_MONTHS or cases < cfg.score.min_episodes:
        return None
    # The usual weight of a stratum: a month counts by its smaller side.
    weight = np.array(
        [len(one[m]) * len(two[m]) / (len(one[m]) + len(two[m])) for m in both], dtype=float
    )
    diff = np.array([np.mean(one[m]) - np.mean(two[m]) for m in both])
    low, high = _interval(weight * diff, weight, seed)
    return Gap(float((weight * diff).sum() / weight.sum()), low, high)
