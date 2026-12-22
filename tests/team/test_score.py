"""Episodes, rates and matched names (spec 2026-12-22 §5.5)."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.book import Delisting
from squeeze_hunter.team.score import Episode, Rate, TooEarly, controls, episodes, gap, rate
from tests.team.helpers import make_bars, sessions

CFG = TeamCfg()
D = sessions(400)


def seen(*rows: tuple[int, str]) -> pd.DataFrame:
    return pd.DataFrame([(D[i], t) for i, t in rows], columns=["session", "ticker"])


def one(closes: list[float], through: int, **kw: Any) -> Episode:
    bars = {"X": make_bars([closes[0], *closes], opens=kw.pop("opens", None))}
    return episodes(seen((0, "X")), bars, kw.get("delisted", {}), CFG, D[through])[0]


def test_early_winner_is_running_not_counted() -> None:
    e = one([10, 25] + [25] * 48, 50)
    assert (e.status, e.doubled) == ("running", True)
    assert rate([e], CFG) == TooEarly(n=0, running=1, doubled_so_far=1)


def test_an_episode_counts_on_its_126th_session() -> None:
    closes = [10.0] * 300
    assert one(closes, 125).status == "running"
    e = one(closes, 126)
    assert (e.status, e.entry_session, e.doubled) == ("counted", D[1], False)


def test_a_double_after_the_window_does_not_count() -> None:
    e = one([10.0] * 126 + [30.0] * 50, 170)
    assert (e.status, e.multiple) == ("counted", 1.0)


def test_double_is_measured_on_closes_from_the_entry_open() -> None:
    b = make_bars([10, 12, 19.9, 15], opens=[10, 10, 25, 15])  # traded at 25, best close 19.9
    e = episodes(seen((0, "X")), {"X": b}, {}, CFG, D[3])[0]
    assert (e.multiple, e.doubled) == (pytest.approx(1.99), False)


def test_levels_and_the_scripted_return_are_recorded() -> None:
    e = one([10, 9, 52] + [52] * 130, 131)
    assert (e.doubled, e.tripled, e.fivefold) == (True, True, True)
    assert e.scripted_return == pytest.approx(4.19)


def test_a_double_after_the_stop_is_a_failure() -> None:
    e = one([10, 6.5, 52] + [52] * 130, 131)
    assert (e.doubled, e.multiple) == (False, pytest.approx(1.0))
    assert e.scripted_return == pytest.approx(-0.36)


def test_second_breakout_inside_126_sessions_is_not_a_new_episode() -> None:
    bars = {"X": make_bars([10.0] * 400)}
    s = seen((0, "X"), (60, "X"), (126, "X"), (127, "X"))
    assert [e.session for e in episodes(s, bars, {}, CFG, D[399])] == [D[0], D[127]]


def test_delisted_loser_is_counted_at_half_its_last_price() -> None:
    b = make_bars([10.0] * 20 + [8.0])
    e = episodes(seen((0, "X")), {"X": b}, {"X": Delisting(D[22])}, CFG, D[130])[0]
    assert (e.status, e.scripted_return) == ("counted", pytest.approx(0.4 - 1 - 0.01))


def test_a_takeover_pays_the_last_price() -> None:
    b = make_bars([10.0] * 20 + [14.8])
    gone = {"X": Delisting(D[21], payout=1.0)}
    e = episodes(seen((0, "X")), {"X": b}, gone, CFG, D[130])[0]
    assert (e.status, e.scripted_return) == ("counted", pytest.approx(0.47))


def test_missing_bars_without_a_delisting_keep_the_episode_open() -> None:
    b = make_bars([10.0] * 20)
    assert episodes(seen((0, "X")), {"X": b}, {}, CFG, D[200])[0].status == "running"


def test_no_bar_on_the_entry_day_is_no_episode_result() -> None:
    b = make_bars([10.0] * 200).drop(index=1)
    assert episodes(seen((0, "X")), {"X": b}, {}, CFG, D[199])[0].status == "no_entry"


def test_an_episode_seen_tonight_is_running_without_an_entry_yet() -> None:
    e = episodes(seen((5, "X")), {"X": make_bars([10.0] * 6)}, {}, CFG, D[5])[0]
    assert (e.status, e.doubled) == ("running", False)


# --------------------------------------------------------------------- rates
def counted(i: int, multiple: float, gain: float = 0.0, day: int | None = None) -> Episode:
    day = i * 5 if day is None else day
    return Episode(
        ticker=f"T{i}",
        session=D[day],
        kind="seen",
        entry_session=D[day + 1],
        status="counted",
        multiple=multiple,
        scripted_return=gain,
    )


def test_rate_needs_thirty_counted_episodes() -> None:
    eps = [counted(i, 2.5 if i < 6 else 1.0) for i in range(30)]
    assert rate(eps[:29], CFG) == TooEarly(n=29, running=0, doubled_so_far=0)
    r = rate(eps, CFG)
    assert isinstance(r, Rate)
    assert (r.n, r.x2, r.x3) == (30, 0.2, 0.0)
    assert 0 <= r.low < 0.2 < r.high <= 1
    assert rate(eps, CFG) == r  # same seed, same interval


def test_a_rate_never_comes_without_the_money() -> None:
    # Logic review 2026-12-22: wild stocks double more often and earn less.
    r = rate([counted(i, 1.0, gain=1.0 if i < 3 else -0.3) for i in range(30)], CFG)
    assert isinstance(r, Rate)
    assert r.mean_return == pytest.approx((3 * 1.0 - 27 * 0.3) / 30)
    assert r.median_return == pytest.approx(-0.3)


def test_no_success_so_far_is_not_proof_of_none() -> None:
    # Review finding: 35 failures printed "0% (0%-0%)".
    r = rate([counted(i, 1.0) for i in range(35)], CFG)
    assert isinstance(r, Rate)
    assert (r.x2, r.low) == (0.0, 0.0)
    assert 0.05 < r.high < 0.10


def monthly(successes: list[int], n: int) -> list[Episode]:
    """`n` episodes in each month, the given number of them successes."""
    return [
        counted(i, 2.5 if i < k else 1.0, day=m * 21)
        for m, k in enumerate(successes)
        for i in range(n)
    ]


def test_the_gap_compares_names_of_the_same_month_only() -> None:
    # In good months everything doubles, in bad ones nothing; one side has more of the good.
    good, bad = [5, 0] * 5, [1, 0] * 5
    picked = [e for m, k in enumerate(good) for e in monthly_at(m, k, 5 if k else 1)]
    passed = [e for m, k in enumerate(bad) for e in monthly_at(m, k, 1 if k else 5)]
    g = gap(picked, passed, CFG)
    assert g is not None
    assert (g.points, g.low, g.high) == (0.0, 0.0, 0.0)  # luck of the month, not skill


def monthly_at(month: int, successes: int, n: int) -> list[Episode]:
    return [counted(i, 2.5 if i < successes else 1.0, day=month * 21) for i in range(n)]


def test_the_gap_shows_better_choices() -> None:
    g = gap(monthly([3, 2, 3, 2, 3, 2, 3, 2, 3, 2], 5), monthly([0, 1] * 5, 5), CFG)
    assert g is not None
    assert g.points == pytest.approx(0.4)
    assert 0.2 < g.low < g.points < g.high < 0.6


@pytest.mark.parametrize(("months", "n"), [(5, 10), (6, 4)])
def test_the_gap_waits_for_enough_months_and_cases(months: int, n: int) -> None:
    # Review finding: one month with one stock a side showed "+100 points", for sure.
    assert gap(monthly([1] * months, n), monthly([0] * months, n), CFG) is None
    alone = monthly([1] * 6, 10)
    elsewhere = [counted(i, 1.0, day=300) for i in range(40)]
    assert gap(alone, elsewhere, CFG) is None


def test_the_gaps_interval_is_right_nine_times_in_ten() -> None:
    # Review finding: it was wrong in 18% of cases with 30 a side in 10 months.
    rng = np.random.default_rng(3)
    wrong = 0
    for _ in range(300):
        a = monthly(rng.binomial(3, 0.14, 10).tolist(), 3)
        b = monthly(rng.binomial(3, 0.14, 10).tolist(), 3)
        g = gap(a, b, CFG)
        assert g is not None
        wrong += not g.low <= 0 <= g.high
    assert wrong / 300 < 0.13


def test_controls_are_the_nearest_quiet_names_of_the_month() -> None:
    pools = pd.DataFrame(
        [
            (D[0], "X", 0.05, 10.0, D[0]),
            (D[0], "NEAR", 0.05, 11.0, None),
            (D[2], "NEAR2", 0.06, 10.0, None),
            (D[0], "WILD", 0.50, 10.0, None),
            (D[0], "ALSO", 0.05, 10.0, D[0]),  # a breakout itself
            (D[40], "LATER", 0.05, 10.0, None),  # another month
        ],
        columns=["session", "ticker", "volatility_60", "as_traded_close", "breakout_session"],
    ).assign(near_high=0.9, volume_ratio=1.0)
    bars = {t: make_bars([10.0] * 200) for t in ("X", "NEAR", "NEAR2", "WILD", "ALSO", "LATER")}
    ep = episodes(seen((0, "X")), bars, {}, CFG, D[199])
    got = controls(ep, pools, bars, {}, CFG, D[199], n=2)
    assert sorted(e.ticker for e in got) == ["NEAR", "NEAR2"]
    assert {e.status for e in got} == {"counted"}


def test_entry_dates_are_plain_dates() -> None:
    assert isinstance(one([10.0] * 5, 3).entry_session, date)


def test_a_stock_that_broke_out_before_is_no_quiet_name() -> None:
    # Review finding: a breakout's own aftermath was its neighbour's comparison.
    columns = [
        "session",
        "ticker",
        "volatility_60",
        "as_traded_close",
        "breakout_session",
        "near_high",
        "volume_ratio",
    ]
    pools = pd.DataFrame(
        [
            (D[10], "X", 0.05, 10.0, D[10], 1.1, 4.0),
            (D[2], "AFTER", 0.05, 10.0, D[2], 1.1, 4.0),
            (D[10], "AFTER", 0.05, 10.0, None, 1.0, 1.0),
            (D[10], "LIGHT", 0.05, 10.0, None, 1.1, 9.0),  # breaks out with 12% short interest
            (D[10], "LATER", 0.05, 11.0, None, 0.9, 1.0),
            (D[15], "LATER", 0.05, 11.0, D[15], 1.1, 4.0),  # nobody knew that on day 10
        ],
        columns=columns,
    )
    bars = {t: make_bars([10.0] * 200) for t in ("X", "AFTER", "LIGHT", "LATER")}
    ep = episodes(seen((10, "X")), bars, {}, CFG, D[199])
    assert [e.ticker for e in controls(ep, pools, bars, {}, CFG, D[199])] == ["LATER"]


def test_a_delisting_after_the_window_changes_nothing() -> None:
    # Review finding: with one bar missing it halved the return of a finished episode.
    b = make_bars([10.0] * 250).drop(index=60)
    e = episodes(seen((0, "X")), {"X": b}, {"X": Delisting(D[251])}, CFG, D[300])[0]
    assert (e.status, e.scripted_return) == ("counted", pytest.approx(-0.01))


def test_a_day_without_an_entry_does_not_hide_the_next_one() -> None:
    # Review finding: a purchase two evenings later was in no row.
    b = make_bars([10.0] * 200).drop(index=1)
    got = episodes(seen((0, "X"), (2, "X")), {"X": b}, {}, CFG, D[199])
    assert [(e.session, e.status) for e in got] == [(D[0], "no_entry"), (D[2], "counted")]
