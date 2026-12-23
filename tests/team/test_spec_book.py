"""The promises about money (spec 2026-12-22 §5.4, §5.5 and the daily run):
exits, the paper book, the score, the limits, the clock and splits. Expected
values are worked out by hand; `Book` and score must also agree with each other."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

from squeeze_hunter.config import TeamBreakoutCfg, TeamCfg
from squeeze_hunter.team.book import BookState, Delisting, Order, replay
from squeeze_hunter.team.clock import session_for
from squeeze_hunter.team.exits import ExitResult, best_multiple, fate, run_exit
from squeeze_hunter.team.features import features
from squeeze_hunter.team.limits import LimitContext, blocks, choose
from squeeze_hunter.team.pipeline import run_team
from squeeze_hunter.team.score import (
    Episode,
    Rate,
    TooEarly,
    controls,
    episodes,
    evaluate,
    gap,
    rate,
    wilson,
)
from squeeze_hunter.team.scoreboard import baseline_book, book_record, scoreboard
from squeeze_hunter.team.store import TeamStore
from tests.team.helpers import make_bars, sessions
from tests.team.synthetic import synthetic_market
from tests.team.test_collect import Bars, breakout_bars
from tests.team.test_limits import context, radar, row
from tests.team.test_pipeline import EVENING, World
from tests.team.test_score import monthly, monthly_at
from tests.team.test_scoreboard import flat, inputs, radar_row, said

CFG = TeamCfg()
D = sessions(400)


def buy(ticker: str = "X", day: int = 0) -> Order:
    return Order(D[day], ticker, "buy", "breakout")


def run(
    orders: Sequence[Order],
    bars: dict[str, pd.DataFrame],
    through: int,
    *,
    cfg: TeamCfg = CFG,
    delisted: dict[str, Delisting] | None = None,
) -> BookState:
    return replay(orders, bars, cfg, D[through], delisted=delisted or {})


def book_cfg(**over: Any) -> TeamCfg:
    return CFG.model_copy(update={"book": CFG.book.model_copy(update=over)})


# ------------------------------------------------------------------ the clock
@pytest.mark.parametrize(
    ("now", "session", "can_buy"),
    [
        ("2026-12-21T22:59", date(2026, 12, 18), False),  # 17:59 New York
        ("2026-12-21T23:00", date(2026, 12, 21), True),  # 18:00 sharp
        ("2026-12-22T12:59", date(2026, 12, 21), True),  # 07:59
        ("2026-12-22T13:00", date(2026, 12, 21), False),  # 08:00 sharp
        ("2026-07-01T22:00", date(2026, 7, 1), True),  # 18:00 in summer time
        ("2026-03-09T11:59", date(2026, 3, 6), True),  # 07:59, first Monday of summer time
        ("2026-03-09T12:00", date(2026, 3, 6), False),
        ("2026-11-27T01:00", date(2026, 11, 25), True),  # Thanksgiving evening
        ("2026-11-27T22:00", date(2026, 11, 25), False),  # 17:00 after the half day
    ],
)
def test_the_run_belongs_to_the_last_completed_session(
    now: str, session: date, can_buy: bool
) -> None:
    at = datetime.fromisoformat(now).replace(tzinfo=UTC)
    assert session_for(at) == (session, can_buy)


# ---------------------------------------------------------------------- exits
def test_a_winner_is_sold_forty_percent_below_its_best_close() -> None:
    closes, opens = [30.0, 25.0, 24.0], [10.0, 29.0, 24.0]
    dip = make_bars(closes, opens=opens, lows=[10, 18.01, 20])
    assert run_exit(dip, D[0], CFG.exits) is None
    hit = make_bars(closes, opens=opens, lows=[10, 18.0, 20])
    assert run_exit(hit, D[0], CFG.exits) == ExitResult(D[1], 18.0, "trail", 2)


def test_the_trail_stays_at_the_highest_close_while_the_price_falls() -> None:
    b = make_bars([10, 20, 14, 13, 12.5], opens=[10, 10, 19, 14, 13], lows=[10, 10, 14, 12.1, 11])
    assert run_exit(b, D[0], CFG.exits) == ExitResult(D[4], 12.0, "trail", 5)


def test_a_price_seen_only_during_the_day_does_not_arm_the_trail() -> None:
    b = make_bars([10, 14, 7.5], opens=[10, 40, 14])  # opened at 40, closed at 14
    assert run_exit(b, D[0], CFG.exits) is None


def test_a_gap_through_the_trail_fills_at_the_open() -> None:
    b = make_bars([20, 9], opens=[10, 9.5], lows=[10, 8])
    assert run_exit(b, D[0], CFG.exits) == ExitResult(D[1], 9.5, "trail", 2)


def test_the_stop_comes_before_the_time_limit_on_the_last_session() -> None:
    b = make_bars([10.0] * 126, lows=[10.0] * 125 + [6.0])
    assert run_exit(b, D[0], CFG.exits) == ExitResult(D[125], 7.0, "stop", 126)


@pytest.mark.parametrize(
    ("closes", "lows", "expected"),
    [
        ([10, 20, 5], [10, 10, 5], ("doubled", 1)),  # exactly 2x, then a crash
        ([10, 19.99, 7.01], [10, 10, 7.01], ("open", 2)),
        ([10, 25, 30], [10, 7.0, 25], ("stopped", 1)),  # the low of the day comes first
        ([10, 6, 40], [10, 6, 6], ("stopped", 1)),
        ([21, 9, 9], [6.9, 9, 9], ("stopped", 0)),
    ],
)
def test_what_happened_first_decides(
    closes: list[float], lows: list[float], expected: tuple[str, int]
) -> None:
    b = make_bars(closes, opens=[10, *closes[1:]], lows=lows)
    assert fate(b, 0.30) == (expected[0], D[expected[1]])


def test_success_means_the_same_to_the_score_and_the_reflection() -> None:
    bars, _ = synthetic_market()
    seen = {"doubled": 0, "stopped": 0, "open": 0}
    for b in bars.values():
        for i in range(0, len(b) - 126, 25):
            window = b.iloc[i : i + 126]
            how, _ = fate(window, 0.30)
            assert (best_multiple(window, 0.30) >= 2) == (how == "doubled")
            seen[how] += 1
    assert min(seen.values()) > 5  # the made-up market shows every ending


def test_trading_exactly_thirty_percent_lower_is_a_stop_at_every_price() -> None:
    for cents in (200, 230, 260, 300, 500, 1000):
        low = cents * 7 // 10 / 100  # 2.30 -> 1.61
        b = make_bars([cents / 100, 5 * cents / 100], opens=[cents / 100] * 2, lows=[low, low])
        assert fate(b, 0.30) == ("stopped", D[0]), cents


def test_a_low_exactly_forty_percent_below_the_best_close_is_the_trail_at_every_price() -> None:
    for cents in range(200, 1000, 5):
        best, low = 2 * cents / 100, 2 * cents * 6 // 10 / 100
        b = make_bars([best, best], opens=[cents / 100, best], lows=[cents / 100, low])
        hit = run_exit(b, D[0], CFG.exits)
        assert hit is not None, cents
        assert (hit.reason, hit.price) == ("trail", pytest.approx(low)), cents


# ------------------------------------------------------------- buying: the book
def test_every_buy_of_a_morning_gets_two_percent_of_last_nights_equity() -> None:
    bars = {
        "X": make_bars([10, 20, 20], opens=[10, 10, 12]),
        "Y": make_bars([10, 10, 10]),
        "Z": make_bars([50, 50, 40], opens=[50, 50, 50]),
    }
    s = run([buy("X"), buy("Y", 1), buy("Z", 1)], bars, 2)
    # 100,000 - 2,010 paid + 4,000 of X at last night's close = 101,990.
    assert s.holdings["Y"].dollars == pytest.approx(2039.80)
    assert s.holdings["Z"].dollars == pytest.approx(2039.80)
    assert s.holdings["Z"].entry_price == 50  # its own open, never the close


def test_orders_are_filled_and_judged_at_the_open_not_at_the_low() -> None:
    # 20% higher at the open, only 10% higher at the low: too late to buy.
    late = make_bars([10, 11.5], opens=[10, 12], lows=[10, 11])
    assert run([buy()], {"X": late}, 1).skipped == [(D[0], "X", "gap_up")]
    b = make_bars([10, 10, 19], opens=[10, 10, 20], lows=[10, 9, 15])
    s = run([buy(), Order(D[1], "X", "trim", "blow_off")], {"X": b}, 2)
    assert (s.holdings["X"].entry_price, s.holdings["X"].proceeds) == (10, 2000)


def test_a_buy_before_thanksgiving_fills_on_friday() -> None:
    b = make_bars([10, 10.5, 10.5], start=date(2026, 11, 25))
    order = Order(date(2026, 11, 25), "X", "buy", "breakout")
    s = replay([order], {"X": b}, CFG, date(2026, 11, 27), delisted={})
    assert s.holdings["X"].entry_session == date(2026, 11, 27)


def test_tonights_order_changes_nothing_before_the_next_open() -> None:
    bars = flat("X", "Y", n=6)
    s = run([buy("Y"), buy(day=3)], bars, 3)
    assert (list(s.holdings), s.skipped) == (["Y"], [])
    assert run([buy("Y"), buy(day=3)], bars, 4).holdings["X"].entry_session == D[4]


def test_the_cash_never_goes_below_zero() -> None:
    names = [f"N{i:02d}" for i in range(12)]
    bars = {n: make_bars([10.0, 10.0]) for n in names}
    s = run([buy(n) for n in names], bars, 1, cfg=book_cfg(position_weight=0.1))
    # Nine at 10,050 each leave 9,550: the tenth gets that, the rest nothing.
    assert s.cash == pytest.approx(0, abs=1e-6)
    assert s.skipped == [(D[0], n, "no_cash") for n in ("N10", "N11")]
    assert s.holdings["N09"].dollars == pytest.approx(9550 / 1.005)
    assert sum(h.dollars for h in s.holdings.values()) == pytest.approx(99_502.49, abs=0.01)


def test_an_open_exactly_fifteen_percent_higher_is_bought_at_every_price() -> None:
    for before, opened in ((10.0, 11.5), (2.6, 2.99), (3.0, 3.45), (4.6, 5.29)):
        s = run([buy()], {"X": make_bars([before, opened])}, 1)
        assert "X" in s.holdings, before


@pytest.mark.parametrize("opened", [math.nan, 0.0])
def test_a_bar_without_an_open_buys_nothing_and_spoils_nothing(opened: float) -> None:
    b = make_bars([10, 10, 10])
    b.loc[1, "open"] = opened
    s = run([buy()], {"X": b}, 2)
    assert s.skipped == [(D[0], "X", "no_bar")]
    assert s.equity == 100_000


def test_a_stop_on_a_bar_without_an_open_keeps_the_book_readable() -> None:
    b = make_bars([10, 10, 6, 6, 6])
    b.loc[2, "open"] = math.nan
    s = run([buy()], {"X": b}, 4)
    assert math.isfinite(s.equity)
    assert [t.reason for t in s.closed] == ["stop"]


def test_a_low_of_zero_is_a_data_error_and_no_stop() -> None:
    # Yahoo has such rows: a normal open and close, and a low of 0.
    b = make_bars([10, 10, 10, 10], lows=[10, 10, 0, 10])
    s = run([buy()], {"X": b}, 3)
    assert (s.closed, list(s.holdings)) == ([], ["X"])


def test_nothing_is_bought_on_a_day_on_which_nobody_traded() -> None:
    # During a halt Yahoo repeats the last close with volume 0.
    # Halted before the news, twice the price after it: a gain nobody could have had.
    b = make_bars([10, 10, 21], opens=[10, 10, 21], volumes=[1e6, 0, 1e6])
    s = run([buy()], {"X": b}, 2)
    assert (s.skipped, s.equity) == ([(D[0], "X", "no_bar")], 100_000)
    assert evaluate("X", D[0], "seen", b, None, CFG, D[2]).status == "no_entry"


def test_a_halted_stock_is_sold_when_it_trades_again() -> None:
    b = make_bars([10, 10, 10, 10, 5], opens=[10, 10, 10, 10, 4], volumes=[1e6, 1e6, 0, 0, 1e6])
    s = run([buy(), Order(D[1], "X", "exit", "offering_filed")], {"X": b}, 4)
    assert [(t.reason, t.exit_session) for t in s.closed] == [("offering_filed", D[4])]
    assert s.closed[0].net_return == pytest.approx(0.4 - 1 - 0.01)


# ------------------------------------------------------------ selling: the book
def test_a_halted_stock_that_reopens_below_the_stop_fills_at_its_open() -> None:
    b = make_bars([10, 10, 9, 9, 4.5], opens=[10, 10, 9, 9, 4]).drop(index=[2, 3])
    s = run([buy()], {"X": b}, 4)
    assert (s.closed[0].reason, s.closed[0].exit_session) == ("stop", D[4])
    assert s.closed[0].net_return == pytest.approx(0.4 - 1 - 0.01)
    assert s.equity == pytest.approx(100_000 - 0.61 * 2000)


def test_a_trimmed_winner_is_paid_for_both_halves() -> None:
    # Half sold at the open of 20; the rest falls from 30 to the trail at 18.
    b = make_bars([10, 10, 30, 17], opens=[10, 10, 20, 29])
    s = run([buy(), Order(D[1], "X", "trim", "blow_off")], {"X": b}, 3)
    t = s.closed[0]
    assert (t.reason, t.exit_session, t.peak_multiple) == ("trail", D[3], 3.0)
    assert t.net_return == pytest.approx(0.5 * 2 + 0.5 * 1.8 - 1 - 0.01)
    assert s.equity == pytest.approx(100_000 + 0.89 * 2000)


def test_half_a_sale_waits_for_trading_like_a_whole_one() -> None:
    # Owner's decision of 2026-12-23: it was dropped, and asked about anew.
    b = make_bars([10, 10, 9, 9, 12, 12], opens=[10, 10, 9, 9, 14, 12]).drop(index=[2, 3])
    orders = [buy(), Order(D[1], "X", "trim", "blow_off")]
    waiting = run(orders, {"X": b}, 3)
    assert waiting.holdings["X"].sale_pending == "trim"
    assert (waiting.holdings["X"].share_left, waiting.skipped) == (1.0, [])
    h = run(orders, {"X": b}, 5).holdings["X"]
    assert (h.share_left, h.sale_pending) == (0.5, None)  # once
    assert h.proceeds == pytest.approx(0.5 * 2000 * 1.4)


@pytest.mark.parametrize("first", ["trim", "exit"])
def test_a_whole_sale_outweighs_half_a_one_while_both_wait(first: str) -> None:
    b = make_bars([10, 10, 9, 9, 12], opens=[10, 10, 9, 9, 14]).drop(index=[2, 3])
    second = "exit" if first == "trim" else "trim"
    orders = [
        buy(),
        Order(D[1], "X", first, "blow_off"),  # type: ignore[arg-type]
        Order(D[2], "X", second, "owner"),  # type: ignore[arg-type]
    ]
    assert run(orders, {"X": b}, 3).holdings["X"].sale_pending == "exit"
    s = run(orders, {"X": b}, 4)
    assert (s.holdings, len(s.closed)) == ({}, 1)
    assert s.closed[0].net_return == pytest.approx(0.4 - 0.01)


def test_a_second_half_does_not_wait() -> None:
    b = make_bars([10, 10, 14, 14, 14], opens=[10, 10, 14, 14, 14]).drop(index=[3])
    orders = [buy(), Order(D[1], "X", "trim", "blow_off"), Order(D[2], "X", "trim", "blow_off")]
    s = run(orders, {"X": b}, 4)
    assert s.holdings["X"].share_left == 0.5
    assert run(orders, {"X": b}, 3).holdings["X"].sale_pending is None
    assert s.skipped == [(D[2], "X", "already_trimmed")]


def test_an_agents_sale_at_the_open_comes_before_the_days_stop() -> None:
    b = make_bars([10, 10, 5], opens=[10, 10, 9], lows=[10, 10, 5])
    s = run([buy(), Order(D[1], "X", "exit", "offering_filed")], {"X": b}, 2)
    assert s.closed[0].reason == "offering_filed"
    assert s.closed[0].net_return == pytest.approx(-0.11)
    assert len(s.closed) == 1


def test_a_waiting_sale_of_a_stock_that_never_trades_again_ends_with_the_delisting() -> None:
    b = make_bars([10.0] * 2)
    orders = [buy(), Order(D[1], "X", "exit", "owner")]
    s = run(orders, {"X": b}, 6, delisted={"X": Delisting(D[4])})
    assert [(t.reason, t.exit_session) for t in s.closed] == [("delisted", D[4])]
    assert s.equity == pytest.approx(100_000 - 0.51 * 2000)


def test_a_stock_is_not_closed_as_delisted_while_it_still_trades() -> None:
    # The notice comes days before the last trade.
    b = make_bars([10.0, 10, 9, 8.5, 8])
    s = run([buy()], {"X": b}, 6, delisted={"X": Delisting(D[2])})
    assert [(t.reason, t.exit_session) for t in s.closed] == [("delisted", D[5])]
    assert s.closed[0].net_return == pytest.approx(0.5 * 0.8 - 1 - 0.01)


def test_the_money_is_what_the_trades_say() -> None:
    """No cent appears or is lost between the cash, the trades and the holdings,
    with halves, agents' sales and a delisting among them."""
    bars, _ = synthetic_market()
    days = sessions(700, date(2021, 1, 4))
    orders = []
    for i, t in zip(range(100, 690, 12), sorted(bars) * 5, strict=False):
        orders.append(Order(days[i], t, "buy", "breakout"))
        if i % 24 == 4:
            orders.append(Order(days[i + 5], t, "trim", "blow_off"))
        if i % 36 == 4:
            orders.append(Order(days[i + 9], t, "exit", "offering_filed"))
    s = replay(orders, bars, CFG, days[-1], delisted={"S11": Delisting(days[422])})
    assert {t.reason for t in s.closed} >= {"stop", "trail", "offering_filed", "delisted"}
    assert any(h.share_left == 0.5 for h in s.holdings.values())
    earned = sum(t.net_return * t.dollars for t in s.closed)
    for h in s.holdings.values():
        # 0.5% of the purchase, and 0.5% of the half that was sold.
        paid = h.dollars * (0.005 if h.share_left == 1 else 0.0075)
        earned += h.value + h.proceeds - h.dollars - paid
    assert s.equity == pytest.approx(100_000 + earned)
    assert abs(earned) > 100


@pytest.mark.parametrize("ratio", [4.0, 0.1])
@pytest.mark.parametrize("at", [1, 2, 4])
def test_a_split_on_any_day_changes_no_trade(ratio: float, at: int) -> None:
    """On the day of the fill, while held, and after the sale of half."""
    path, opens = [10, 11, 13, 17, 16, 9], [10, 10.5, 11, 14, 17, 12]
    orders = [buy(), Order(D[2], "X", "trim", "blow_off")]
    plain = run(orders, {"X": make_bars(path, opens=opens)}, 5)
    split = [0.0] * 6
    split[at] = ratio
    adjusted = make_bars([p / ratio for p in path], opens=[p / ratio for p in opens], splits=split)
    after = run(orders, {"X": adjusted}, 5)
    assert after.equity == pytest.approx(plain.equity)
    assert [t.reason for t in after.closed] == ["trail"]
    assert after.closed[0].net_return == pytest.approx(plain.closed[0].net_return)


def test_yesterdays_book_does_not_depend_on_tomorrow() -> None:
    """Replayed every night: what was reported once is reported again."""
    bars, _ = synthetic_market()
    days = sessions(700, date(2021, 1, 4))
    orders = [
        Order(days[i], t, "buy", "breakout")
        for i, t in zip(range(100, 640, 15), sorted(bars) * 3, strict=False)
    ]
    full = replay(orders, bars, CFG, days[-1], delisted={})
    assert len(full.closed) > 10
    for cut in (150, 333, 512):
        then = replay(orders, bars, CFG, days[cut], delisted={})
        pd.testing.assert_series_equal(then.curve, full.curve.loc[: days[cut]])
        assert then.closed == [t for t in full.closed if t.exit_session <= days[cut]]


# --------------------------------------------------------------- drawdown pause
def deep_book(last: float, more: Sequence[float] = ()) -> BookState:
    """Ten positions of 10% without costs, bought at 10 and falling to `last`."""
    names = [f"N{i}" for i in range(10)]
    start = date(2026, 11, 18)
    days = sessions(3 + len(more), start)
    bars = {n: make_bars([10, 10, last, *more], start=start) for n in names}
    orders = [Order(start, n, "buy", "breakout") for n in names]
    cfg = book_cfg(position_weight=0.1, cost_round_trip=0.0)
    return replay(orders, bars, cfg, days[-1], delisted={})


def test_the_pause_starts_at_exactly_twenty_percent_and_lasts_twenty_sessions() -> None:
    assert deep_book(8.01).paused_until is None
    s = deep_book(8.0)
    assert s.equity == pytest.approx(80_000)
    # Friday 2026-11-20 plus twenty sessions, Thanksgiving left out.
    assert s.paused_until == date(2026, 12, 21)
    evenings = sessions(30, date(2026, 11, 20))
    assert sum(s.is_paused(d) for d in evenings) == 20


def test_stops_work_during_a_pause_and_a_deeper_fall_does_not_prolong_it() -> None:
    s = deep_book(8.0, [7.5, 6.9])
    assert {t.reason for t in s.closed} == {"stop"}
    assert s.paused_until == date(2026, 12, 21)


# -------------------------------------------------------------------- limits
def test_ten_sessions_after_an_offering_skip_the_holiday() -> None:
    """Counted by hand back from Tuesday 2026-12-01; Thanksgiving is no session."""

    def why(filed: date) -> list[str]:
        base = context(offering=filed)
        ctx = LimitContext(date(2026, 12, 1), base.state, {}, base.last_offering, CFG)
        return blocks(row(), ctx)

    assert why(date(2026, 11, 17)) == ["offering_filed"]
    assert why(date(2026, 11, 16)) == []
    assert why(date(2026, 12, 1)) == ["offering_filed"]


def test_an_industry_is_the_first_two_digits() -> None:
    near = context({f"H{i}": 5699 for i in range(4)})  # one below 57xx
    assert blocks(row(sic=5700), near) == []
    same = context({f"H{i}": 5799 for i in range(4)})
    assert blocks(row(sic=5700), same) == ["industry_full"]


def test_the_last_place_goes_to_the_first_name_asked_for() -> None:
    ctx = context({f"H{i}": 2000 + 100 * i for i in range(14)})
    orders, blocked = choose(["B", "A"], radar("A", "B"), ctx)
    assert [o.ticker for o in orders] == ["B"]
    assert blocked == {"A": ["book_full"]}


def test_a_refused_or_repeated_wish_uses_none_of_the_three_places() -> None:
    rows = radar(*"ABCDE")
    rows.loc[0, "si_pct"] = 0.1499
    orders, blocked = choose(["A", "B", "B", "C", "D", "E"], rows, context())
    assert [o.ticker for o in orders] == ["B", "C", "D"]
    assert blocked == {"A": ["short_interest_low"], "E": ["daily_limit"]}


# ----------------------------------------------- episodes: the same as the book
def test_the_book_and_the_score_agree_on_every_trade() -> None:
    """One exit function: the same purchase earns the same in both."""
    bars, _ = synthetic_market()
    days = sessions(700, date(2021, 1, 4))
    seen: set[str] = set()
    for t, b in bars.items():
        for i in range(5, len(b) - 130, 41):
            s = replay([Order(days[i], t, "buy", "x")], bars, CFG, days[i + 126], delisted={})
            e = evaluate(t, days[i], "seen", b, None, CFG, days[i + 126])
            if not s.closed:  # it opened too high and was not bought
                assert s.skipped[0][2] == "gap_up"
                continue
            assert e.status == "counted"
            assert s.closed[0].net_return == pytest.approx(e.scripted_return)
            seen.add(s.closed[0].reason)
    assert seen == {"stop", "trail", "time"}


def test_the_window_ends_on_its_126th_session_by_the_real_calendar() -> None:
    """Bought on Friday 2026-01-02. The sessions of 2026 by month: 20, 19, 22,
    21, 20 and 21 to the end of June; July 1, 2 and 6 make 126."""
    b = make_bars([10.0] * 126 + [20.0, 40.0], start=date(2025, 12, 31))
    seen = date(2025, 12, 31)
    assert evaluate("X", seen, "seen", b, None, CFG, date(2026, 7, 2)).status == "running"
    e = evaluate("X", seen, "seen", b, None, CFG, date(2026, 7, 6))
    assert (e.entry_session, e.status) == (date(2026, 1, 2), "counted")
    # The double on the very last session still counts, the 4x a day later does not.
    assert e.multiple == 2.0
    assert e.doubled
    assert e.scripted_return == pytest.approx(0.99)
    assert evaluate("X", seen, "seen", b, None, CFG, date(2026, 7, 7)) == e


def test_a_day_without_a_bar_does_not_prolong_the_126_sessions() -> None:
    b = make_bars([10.0] * 127 + [15.0] * 10).drop(index=60)
    e = episodes(pd.DataFrame({"session": [D[0]], "ticker": ["X"]}), {"X": b}, {}, CFG, D[130])[0]
    assert (e.status, e.scripted_return) == ("counted", pytest.approx(-0.01))
    s = run([buy()], {"X": b}, 130)
    assert (s.closed[0].reason, s.closed[0].exit_session) == ("time", D[126])
    assert s.closed[0].net_return == pytest.approx(e.scripted_return)


@pytest.mark.parametrize("halted", [3, 20])
def test_a_halt_at_the_window_end_sells_the_same_in_book_and_score(halted: int) -> None:
    """Halted from two sessions before the 126th on; it reopens at 6 below the stop."""
    n = 125 + halted
    b = make_bars([10.0] * n + [6.0] * 5, volumes=[1e6] * 125 + [0.0] * halted + [1e6] * 5)
    s = run([buy()], {"X": b}, n + 2)
    e = evaluate("X", D[0], "seen", b, None, CFG, D[n + 2])
    assert [(t.reason, t.exit_session) for t in s.closed] == [("stop", D[n])]
    assert (e.status, e.multiple) == ("counted", 1.0)
    assert s.closed[0].net_return == pytest.approx(e.scripted_return) == pytest.approx(-0.41)


def test_a_stock_halted_until_it_is_delisted_pays_the_same_in_book_and_score() -> None:
    b = make_bars([10.0] * 30, volumes=[1e6] * 11 + [0.0] * 19)
    gone = Delisting(D[20])
    s = run([buy()], {"X": b}, 130, delisted={"X": gone})
    e = evaluate("X", D[0], "seen", b, gone, CFG, D[130])
    assert [(t.reason, t.exit_session) for t in s.closed] == [("delisted", D[20])]
    assert e.status == "counted"
    assert s.closed[0].net_return == pytest.approx(e.scripted_return) == pytest.approx(-0.51)


def test_the_day_of_the_purchase_is_the_first_day_of_the_episode() -> None:
    b = make_bars([10, 20], opens=[10, 10])
    e = evaluate("X", D[0], "seen", b, None, CFG, D[1])
    assert (e.status, e.doubled) == ("running", True)
    assert evaluate("X", D[0], "seen", b, None, CFG, D[0]).multiple == 0


def test_a_stock_that_doubled_and_was_then_delisted_is_a_success_after_126_sessions() -> None:
    b = make_bars([10.0] * 5 + [20.0] * 5)
    gone = Delisting(D[12])
    early = evaluate("X", D[0], "seen", b, gone, CFG, D[125])
    assert (early.status, early.doubled) == ("running", True)
    e = evaluate("X", D[0], "seen", b, gone, CFG, D[126])
    assert (e.status, e.doubled) == ("counted", True)
    assert e.scripted_return == pytest.approx(0.5 * 2 - 1 - 0.01)


def test_a_delisting_still_ahead_is_not_used() -> None:
    b = make_bars([10.0] * 11)
    e = evaluate("X", D[0], "seen", b, Delisting(D[12]), CFG, D[11])
    assert (e.status, e.scripted_return) == ("running", pytest.approx(-0.01))
    e = evaluate("X", D[0], "seen", b, Delisting(D[12]), CFG, D[12])
    assert (e.status, e.scripted_return) == ("running", pytest.approx(-0.51))


def test_a_stock_delisted_right_after_its_window_keeps_its_price() -> None:
    # The last bar is the last day of the window; one before it is missing.
    b = make_bars([10.0] * 127).drop(index=60)
    e = evaluate("X", D[0], "seen", b, Delisting(D[127]), CFG, D[130])
    assert (e.status, e.scripted_return) == ("counted", pytest.approx(-0.01))


# ---------------------------------------------------------------------- rates
def ended(i: int, multiple: float, status: str = "counted") -> Episode:
    day = i * 5
    return Episode(f"T{i}", D[day], "seen", D[day + 1], status, multiple, 0.0)  # type: ignore[arg-type]


def test_the_levels_count_from_exactly_2x_3x_and_5x() -> None:
    levels = [1.99] * 18 + [2.0] * 6 + [3.0] * 3 + [5.0] * 3
    done = [ended(i, m) for i, m in enumerate(levels)]
    r = rate([*done, ended(31, 9.0, "running"), ended(32, 9.0, "no_entry")], CFG)
    assert isinstance(r, Rate)
    assert (r.n, r.running, r.doubled_so_far) == (30, 1, 1)
    assert (r.x2, r.x3, r.x5) == (0.4, 0.2, 0.1)


def test_a_share_has_the_known_interval() -> None:
    for won, n in ((0, 35), (6, 30), (30, 30), (14, 100)):
        known = binomtest(won, n).proportion_ci(0.90, method="wilson")
        assert wilson(won / n, n) == (
            pytest.approx(known.low, abs=1e-4),
            pytest.approx(known.high, abs=1e-4),
        )


def test_six_months_and_thirty_cases_give_the_gap_a_students_interval() -> None:
    # The months differ by 0, 20, ... 100 points: 50 on average with a spread of
    # 37.4, so half the 90% interval is 2.015 * 37.4 / sqrt(6) = 30.8 points.
    g = gap(monthly([0, 1, 2, 3, 4, 5], 5), monthly([0] * 6, 5), CFG)
    assert g is not None
    assert g.points == pytest.approx(0.5)
    assert g.high - g.points == pytest.approx(0.308, rel=0.1)
    assert g.points - g.low == pytest.approx(0.308, rel=0.1)


def test_a_month_with_a_single_pick_weighs_less_in_the_gap() -> None:
    lucky, usual = (0, 2, 4), (1, 3, 5)
    picked = [e for m in lucky for e in monthly_at(m, 1, 1)]
    picked += [e for m in usual for e in monthly_at(m, 0, 9)]
    passed = [e for m in range(6) for e in monthly_at(m, 0, 9)]
    g = gap(picked, passed, CFG)
    assert g is not None
    # 1 against 9 weighs 0.9, 9 against 9 weighs 4.5: 3 * 0.9 of 3 * 5.4.
    assert g.points == pytest.approx(1 / 6)


# ------------------------------------------------------------- comparison names
def pool(*rows: tuple[date, str, float, float, date | None]) -> pd.DataFrame:
    names = ["session", "ticker", "volatility_60", "as_traded_close", "breakout_session"]
    return pd.DataFrame(rows, columns=names).assign(near_high=0.9, volume_ratio=1.0)


def beside(pools: pd.DataFrame, day: date, bars: dict[str, pd.DataFrame]) -> list[str]:
    ep = Episode("X", day, "seen", day, "counted", 1.0, 0.0)
    return [e.ticker for e in controls([ep], pools, bars, {}, CFG, D[399])]


def test_the_three_nearest_by_volatility_and_price_are_taken() -> None:
    rows = [
        (D[0], "CHEAP", 0.05, 5.0, None),  # half the price: distance log 2
        (D[0], "X", 0.05, 10.0, D[0]),
        (D[0], "DEAR", 0.05, 19.0, None),  # 1.9 times: a little nearer
        (D[0], "WILD", 0.08, 10.0, None),  # 1.6 times the volatility: nearer still
        (D[0], "TWIN", 0.05, 10.1, None),
        (D[0], "BOTH", 0.08, 19.0, None),  # both differences are added
    ]
    assert beside(pool(*rows), D[0], flat(*"X")) == ["TWIN", "WILD", "DEAR"]


@pytest.mark.parametrize(
    ("near_high", "volume_ratio", "kept"),
    [(1.1, 2.9, ["Q"]), (1.0, 9.0, ["Q"]), (1.01, 3.0, [])],
)
def test_only_a_new_high_on_triple_volume_makes_a_name_unquiet(
    near_high: float, volume_ratio: float, kept: list[str]
) -> None:
    rows = pool((D[0], "Q", 0.05, 10.0, None), (D[0], "X", 0.05, 10.0, D[0]))
    assert beside(rows.assign(near_high=near_high, volume_ratio=volume_ratio), D[0], {}) == kept


def test_the_same_month_of_another_year_is_another_month() -> None:
    year = date(2025, 1, 2)
    rows = [(D[0], "X", 0.05, 10.0, D[0]), (year, "OLD", 0.05, 10.0, None)]
    assert beside(pool(*rows), D[0], {}) == []


@pytest.mark.parametrize(("broke_out", "kept"), [(73, []), (72, ["Q"])])
def test_a_quiet_name_had_no_breakout_in_the_126_sessions_before(
    broke_out: int, kept: list[str]
) -> None:
    rows = [
        (D[broke_out], "Q", 0.05, 10.0, D[broke_out]),
        (D[199], "X", 0.05, 10.0, D[199]),
        (D[199], "Q", 0.05, 10.0, None),
    ]
    assert beside(pool(*rows), D[199], {}) == kept


# ------------------------------------------------------------------ scoreboard
def test_a_later_wish_that_found_no_fill_leaves_the_name_skipped() -> None:
    bars = {"X": make_bars([10.0] * 3 + [13.0] * 397)}  # 30% higher on the third open
    rows = [radar_row(d, "X") for d in (0, 2)]
    cards = [said(0, "portfolio", "X", None, "skip"), said(2, "portfolio", "X", None, "buy")]
    b = scoreboard(inputs(rows, bars, cards=cards, orders=[buy(day=2)]))
    a = b.agents["portfolio"]
    assert (a.picked, a.passed, b.portfolio) == (
        TooEarly(0, 0, 0),
        TooEarly(1, 0, 0),
        TooEarly(0, 0, 0),
    )


@pytest.mark.parametrize(("skipped_on", "passed"), [(126, 0), (127, 1)])
def test_a_skip_is_an_opinion_again_once_the_purchase_has_run_out(
    skipped_on: int, passed: int
) -> None:
    days = (0, skipped_on)
    cards = [said(d, "portfolio", "X", None, a) for d, a in zip(days, ("buy", "skip"), strict=True)]
    x = inputs([radar_row(d, "X") for d in days], flat("X"), cards=cards, through=D[399])
    row_of = scoreboard(x).agents["portfolio"]
    assert (row_of.picked, row_of.passed) == (TooEarly(1, 0, 0), TooEarly(passed, 0, 0))


def test_the_first_real_opinion_counts_after_a_neutral_evening() -> None:
    # A name without posts gets a neutral social card; the posts come a day later.
    rows = [radar_row(d, "X") for d in (0, 1)]
    cards = [said(0, "social", "X", "neutral"), said(1, "social", "X", "for")]
    b = scoreboard(inputs(rows, flat("X"), cards=cards))
    assert b.agents["social"].picked == TooEarly(1, 0, 0)


def test_a_failed_sale_does_not_hide_a_filled_purchase() -> None:
    # The owner closes X during the day on which its stop has already sold it;
    # that evening it is bought again.
    orders = [Order(D[0], "X", "exit", "owner"), buy()]
    b = scoreboard(inputs([radar_row(0, "X")], flat("X"), orders=orders))
    assert b.book.trades + b.book.open == 1
    assert b.portfolio == TooEarly(1, 0, 0)


def test_purchases_stand_beside_quiet_names_and_vetoes_are_scored_apart() -> None:
    names = [f"T{i}" for i in range(31)]
    rows = [radar_row(0, t) for t in names] + [radar_row(0, "QUIET", "pool")]
    up = {t: make_bars([10.0] * 5 + [30.0] * 395) for t in names}
    x = inputs(rows, up | flat("QUIET"), orders=[buy(t) for t in names])
    b = scoreboard(replace(x, vetoed=frozenset({(D[0], "T30"), (D[0], "GONE")})))
    assert isinstance(b.portfolio, Rate)
    assert isinstance(b.portfolio_controls, Rate)
    assert isinstance(b.breakout_controls, Rate)
    assert (b.portfolio.n, b.portfolio.x2, b.portfolio_controls.x2) == (31, 1.0, 0.0)
    assert b.breakout_controls.x2 == 0.0
    assert b.owner_vetoes == TooEarly(1, 0, 0)  # GONE never had a price


def test_the_book_of_every_breakout_keeps_the_limits() -> None:
    names = list("ABCDE")
    rows = [radar_row(d, t) for d in (0, 1) for t in names]
    s = baseline_book(pd.DataFrame(rows), flat(*names), {}, CFG, D[2])
    bought = {t: h.entry_session for t, h in s.holdings.items()}
    assert (s.curve.index[0], s.curve.index[-1]) == (D[1], D[2])
    assert bought == {"A": D[1], "B": D[1], "C": D[1], "D": D[2], "E": D[2]}
    # Four of one industry are the most, whatever the evening.
    alike = [r | {"sic": 5700 + i} for i, r in enumerate(rows)]
    assert set(baseline_book(pd.DataFrame(alike), flat(*names), {}, CFG, D[3]).holdings) == set(
        "ABCD"
    )


def test_the_record_of_a_book_by_hand() -> None:
    bars = {"X": make_bars([10, 10, 30, 20, 20], opens=[10, 10, 11, 29, 20])}
    r = book_record(run([buy()], bars, 4), CFG)
    # 97,990 cash and 2,000 / 6,000 / 4,000 in X: 99,990, 103,990, 101,990.
    assert r.total_return == pytest.approx(0.0199)
    assert r.worst_drawdown == pytest.approx(101_990 / 103_990 - 1)
    assert r.without_best == pytest.approx(0.0, abs=1e-9)
    # The best trade is taken out the same way once it is sold: at 18, for +79%.
    sold = {"X": make_bars([10, 10, 30, 17], opens=[10, 10, 11, 29])}
    r = book_record(run([buy()], sold, 3), CFG)
    assert (r.trades, r.total_return) == (1, pytest.approx(0.0158))
    assert r.without_best == pytest.approx(0.0, abs=1e-9)
    lost = book_record(run([buy()], {"X": make_bars([10, 10, 5])}, 2), CFG)
    # Measured from the money at the start; a loss is not "the best trade".
    assert lost.worst_drawdown == pytest.approx(-0.0102)
    assert lost.without_best == pytest.approx(lost.total_return) == pytest.approx(-0.0102)


# --------------------------------------------------------------------- splits
def test_two_splits_are_undone_one_after_the_other() -> None:
    """4:1 on the third session, 1:10 on the fifth. In today's units the first
    price of 100 is 100 / 4 * 10 = 250."""
    b = make_bars(
        [250, 250, 260, 260, 27, 27],
        volumes=[400, 400, 800, 800, 90, 90],
        splits=[0, float("nan"), 4.0, 0, 0.1, 0],
    )
    got = features(b, TeamBreakoutCfg()).as_traded_close.tolist()
    assert got == pytest.approx([100, 100, 26, 26, 27, 27])


def test_finras_volume_is_compared_with_the_shares_traded_on_the_day() -> None:
    b = make_bars([10.0] * 11, volumes=[4000.0] * 10 + [1000.0], splits=[0.0] * 10 + [4.0])
    f = features(b, TeamBreakoutCfg())
    assert f.traded_shares_10.iloc[9] == 1000  # 4000 of today's shares were 1000 then
    assert f.traded_shares_10.iloc[10] == 1000


def test_the_windows_hold_yesterday_and_nothing_older_than_they_say() -> None:
    # The 61st session back closed at 50, the 21st back traded a million shares.
    closes = [50.0] + [10.0] * 59 + [12.0, 12.5]
    volumes = [100.0] * 40 + [1e6] + [100.0] * 19 + [300.0, 331.0]
    now = features(make_bars(closes, volumes=volumes), TeamBreakoutCfg()).iloc[-1]
    assert now.high_60 == 12.0
    assert now.volume_ratio == pytest.approx(331 / 110)
    assert now.breakout_raw
    rising = make_bars([1.0] * 30, volumes=list(range(1, 31)))
    # The middle of 11 to 30, today included.
    assert features(rising, TeamBreakoutCfg()).dollar_volume_20.iloc[-1] == 20.5


def test_volatility_is_the_spread_of_daily_log_returns() -> None:
    closes = [10.0, 20.0] * 30 + [10.0]  # thirty times up by log 2, thirty times down
    v = features(make_bars(closes), TeamBreakoutCfg()).volatility_60
    assert v.iloc[60] == pytest.approx(math.log(2) * math.sqrt(60 / 59))
    assert math.isnan(v.iloc[59])


def test_a_row_knows_nothing_of_later_sessions() -> None:
    bars, _ = synthetic_market()
    full = features(bars["S03"], TeamBreakoutCfg())  # splits on session 350
    later = ["as_traded_close", "traded_shares_10"]  # they undo later splits on purpose
    for n in (61, 200, 349, 500):
        cut = features(bars["S03"].iloc[:n], TeamBreakoutCfg())
        columns = full.columns if n > 350 else full.columns.drop(later)
        pd.testing.assert_series_equal(cut[columns].iloc[-1], full[columns].iloc[n - 1])
    assert full.breakout_raw.any()


# ------------------------------------------------------------------ whole runs
async def test_a_split_after_the_purchase_leaves_the_stored_book_right(tmp_path: Path) -> None:
    """Yahoo rewrites the history in new units; the stored order holds no price."""
    old = breakout_bars()  # closes 11 from 2026-12-02 on; bought on Dec 3
    new = old.assign(**{c: old[c] / 5 for c in ("open", "high", "low", "close")})
    new = new.assign(volume=old["volume"] * 5, split=np.where(new.index == 87, 5.0, 0.0))
    friday = datetime(2026, 12, 5, 0, 5, tzinfo=UTC)
    books = []
    for name, now in (("plain", old), ("split", new)):
        w = World(tmp_path / name, bars=Bars({"NA": old.iloc[:86], "NB": old.iloc[:86]}))
        await run_team(EVENING, w.deps())
        w.sources.bars = Bars({"NA": now, "NB": now})
        await run_team(friday, w.deps())
        books.append(w.store.last_state())
        assert [h["ticker"] for h in books[-1]["holdings"]] == ["NA"]
    plain, split = books
    assert plain["equity"] == split["equity"] == 99_990.0  # half of the 1% cost
    assert split["holdings"][0]["entry_price"] == pytest.approx(2.2)
    assert split["holdings"][0]["value"] == pytest.approx(plain["holdings"][0]["value"])


def test_the_stored_trades_follow_the_replayed_book(tmp_path: Path) -> None:
    store = TeamStore(tmp_path)
    wrong = make_bars([10, 10, 10], lows=[10, 10, 1])
    store.write_state(run([buy()], {"X": wrong}, 2))
    assert store.exits().ticker.tolist() == ["X"]
    store.write_state(run([buy()], {"X": make_bars([10, 10, 10])}, 2))
    assert [h["ticker"] for h in store.last_state()["holdings"]] == ["X"]
    assert store.exits().empty
