"""The paper book (spec 2026-12-22 §5.4)."""

from __future__ import annotations

import pandas as pd
import pytest

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.book import BookState, Delisting, Order, replay
from tests.team.helpers import make_bars, sessions

CFG = TeamCfg()
D = sessions(200)


def buy(ticker: str = "X", day: int = 0) -> Order:
    return Order(D[day], ticker, "buy", "breakout")


def run(
    orders: list[Order],
    bars: dict[str, pd.DataFrame],
    through: int,
    delisted: dict[str, Delisting] | None = None,
) -> BookState:
    return replay(orders, bars, CFG, D[through], delisted=delisted or {})


def test_buy_fills_at_the_next_open_with_two_percent() -> None:
    s = run([buy()], {"X": make_bars([10, 11], opens=[10, 10.5])}, 1)
    h = s.holdings["X"]
    assert (h.entry_session, h.entry_price, h.dollars) == (D[1], 10.5, 2000.0)
    assert h.value == pytest.approx(2000 * 11 / 10.5)
    assert s.cash == pytest.approx(100_000 - 2000 - 10)  # half of the 1% cost
    assert s.equity == pytest.approx(s.cash + h.value)


def test_no_order_leaves_the_start_equity() -> None:
    s = run([], {}, 5)
    assert (s.equity, s.holdings, s.closed) == (100_000, {}, [])


@pytest.mark.parametrize(("opened", "bought"), [(11.5, True), (11.51, False)])
def test_gap_over_fifteen_percent_is_skipped(opened: float, bought: bool) -> None:
    s = run([buy()], {"X": make_bars([10, 12], opens=[10, opened])}, 1)
    assert ("X" in s.holdings) == bought
    assert s.skipped == ([] if bought else [(D[0], "X", "gap_up")])


def test_no_bar_the_next_day_is_skipped_not_delayed() -> None:
    b = make_bars([10, 10, 10]).drop(index=1)
    s = run([buy()], {"X": b}, 2)
    assert (s.holdings, s.skipped) == ({}, [(D[0], "X", "no_bar")])


def test_a_stop_books_the_study_return() -> None:
    s = run([buy()], {"X": make_bars([10, 10, 5], lows=[10, 10, 5], opens=[10, 10, 8])}, 2)
    t = s.closed[0]
    assert (t.reason, t.exit_session, t.net_return) == ("stop", D[2], pytest.approx(-0.31))
    assert s.equity == pytest.approx(100_000 - 0.31 * 2000)


def test_replay_is_unchanged_by_a_split() -> None:
    path = [10, 11, 13, 17, 16, 18]
    now = make_bars([p / 4 for p in path], splits=[0, 0, 0, 0, 4.0, 0])
    a = run([buy()], {"X": make_bars(path)}, 5)
    b = run([buy()], {"X": now}, 5)
    pd.testing.assert_series_equal(a.curve, b.curve)


def test_agent_exit_fills_at_the_next_open() -> None:
    orders = [buy(), Order(D[2], "X", "exit", "offering_filed")]
    s = run(orders, {"X": make_bars([10, 10, 12, 13], opens=[10, 10, 10, 12.5])}, 3)
    t = s.closed[0]
    assert (t.reason, t.exit_session) == ("offering_filed", D[3])
    assert t.net_return == pytest.approx(0.24)


def test_trim_sells_half_and_only_once() -> None:
    orders = [buy(), Order(D[1], "X", "trim", "blow_off"), Order(D[2], "X", "trim", "blow_off")]
    s = run(orders, {"X": make_bars([10, 10, 20, 20])}, 3)
    assert s.holdings["X"].share_left == 0.5
    assert s.skipped == [(D[2], "X", "already_trimmed")]
    # 2000 invested; half sold at 20, half still worth 2000.
    assert s.equity == pytest.approx(100_000 + 2000 - 10 - 5)


def test_missing_bars_freeze_a_holding() -> None:
    b = make_bars([10, 10, 9, 1, 1]).iloc[:3]
    s = run([buy()], {"X": b}, 4)
    h = s.holdings["X"]
    assert (h.frozen, h.last_price, h.value) == (True, 9.0, pytest.approx(1800))
    assert s.closed == []


def test_confirmed_delisting_closes_at_half_price() -> None:
    b = make_bars([10, 10, 9, 9, 9]).iloc[:3]
    s = run([buy()], {"X": b}, 4, delisted={"X": Delisting(D[3])})
    t = s.closed[0]
    assert (t.reason, t.exit_session) == ("delisted", D[3])
    assert t.net_return == pytest.approx(0.45 - 1 - 0.01)


def test_a_cash_takeover_pays_the_last_price() -> None:
    b = make_bars([10, 10, 14.8, 14.8]).iloc[:3]
    s = run([buy()], {"X": b}, 3, delisted={"X": Delisting(D[3], payout=1.0)})
    assert s.closed[0].net_return == pytest.approx(0.47)


def test_a_sale_waits_for_the_next_bar() -> None:
    # Review finding: a halted stock's sale was dropped for good.
    b = make_bars([10, 10, 9, 9, 8], opens=[10, 10, 9, 9, 8.5]).drop(index=[2, 3])
    orders = [buy(), Order(D[1], "X", "exit", "owner")]
    waiting = run(orders, {"X": b}, 3)
    assert waiting.holdings["X"].sale_pending == "exit"
    s = run(orders, {"X": b}, 4)
    assert (s.closed[0].reason, s.closed[0].exit_session) == ("owner", D[4])
    assert s.closed[0].net_return == pytest.approx(-0.16)


def test_winner_is_not_cut_and_can_outgrow_its_two_percent() -> None:
    path = [10, 10, *[10 * 1.2**i for i in range(1, 14)]]
    s = run([buy()], {"X": make_bars(path)}, len(path) - 1)
    h = s.holdings["X"]
    assert h.value / s.equity == pytest.approx(0.179, abs=0.01)
    assert h.stop_level == pytest.approx(h.last_price * 0.6)


def test_a_second_buy_of_a_held_name_is_skipped() -> None:
    s = run([buy(), buy(day=1)], {"X": make_bars([10, 10, 10])}, 2)
    assert s.skipped == [(D[1], "X", "already_held")]


def test_drawdown_pause_ends_and_the_mark_restarts() -> None:
    names = [f"N{i}" for i in range(15)]
    # Each doubles sixteenfold and then opens far lower: a deep drop of the whole book.
    path = [10, 10, *[10 * 1.5**i for i in range(1, 8)], *[40.0] * 40]
    bars = {n: make_bars(path) for n in names}
    s = run([buy(n) for n in names], bars, 9)
    assert s.paused_until == D[29]
    assert s.is_paused(D[28])
    assert not s.is_paused(D[29])
    later = run([buy(n) for n in names], bars, 29)
    assert later.paused_until is None
    assert later.high_water == pytest.approx(later.curve.loc[D[29]])
    assert run([buy(n) for n in names], bars, 35).paused_until is None  # it does not trip again
