"""The scoreboard, the paper book's record and the two baselines (spec §5.5)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.book import Order, replay
from squeeze_hunter.team.score import Rate, TooEarly, episodes
from squeeze_hunter.team.scoreboard import (
    ScoreInputs,
    baseline_book,
    book_record,
    scoreboard,
    sightings,
)
from tests.team.helpers import make_bars, sessions

CFG = TeamCfg()
D = sessions(400)


def radar_row(day: int, ticker: str, reason: str = "breakout", **over: Any) -> dict[str, Any]:
    row = {
        "session": D[day],
        "ticker": ticker,
        "reason": reason,
        "sic": 0,
        "si_pct": 0.2,
        "si_age_days": 20,
        "volume": 1e6,
        "volatility_60": 0.05,
        "as_traded_close": 10.0,
        "breakout_session": D[day] if reason == "breakout" else None,
        "last_offering": None,
    }
    return row | over


def inputs(radar: list[dict[str, Any]], bars: dict[str, pd.DataFrame], **kw: Any) -> ScoreInputs:
    cards = kw.pop("cards", [])
    return ScoreInputs(
        radar=pd.DataFrame(radar),
        cards=pd.DataFrame(cards, columns=["session", "agent", "ticker", "p_double"]),
        orders=kw.pop("orders", []),
        bars=bars,
        delisted={},
        cfg=CFG,
        through=kw.pop("through", D[200]),
    )


def test_pool_and_held_rows_are_not_sightings() -> None:
    r = pd.DataFrame(
        [
            radar_row(0, "B"),
            radar_row(0, "S", "score"),
            radar_row(0, "T", "stored"),
            radar_row(0, "P", "pool"),
            radar_row(0, "H", "held"),
        ]
    )
    got = sightings(r)
    assert dict(zip(got.ticker, got.kind, strict=True)) == {
        "B": "breakout",
        "S": "other",
        "T": "other",
    }


def test_a_heat_pick_with_a_breakout_is_a_breakout_sighting() -> None:
    r = pd.DataFrame([radar_row(0, "B", "heat", breakout_session=D[0])])
    assert sightings(r).kind.tolist() == ["breakout"]


def test_an_analysts_picks_are_compared_with_its_other_names() -> None:
    names = [f"T{i}" for i in range(4)]
    doubles = {
        n: make_bars([10.0] * 5 + [20.0 if i < 2 else 10.0] * 200) for i, n in enumerate(names)
    }
    cards = [(D[0], "technical", n, p) for n, p in zip(names, (0.4, 0.1, 0.2, 0.1), strict=True)]
    b = scoreboard(inputs([radar_row(0, n) for n in names], doubles, cards=cards))
    row = b.agents["technical"]
    assert (row.picked, row.rest) == (TooEarly(2, 0, 0), TooEarly(2, 0, 0))
    assert row.brier == pytest.approx(((0.6**2) + (0.9**2) + (0.2**2) + (0.1**2)) / 4)
    assert row.brier_base == pytest.approx((2 * 0.85**2 + 2 * 0.15**2) / 4)


def test_an_agent_gets_no_credit_for_a_rise_before_its_card() -> None:
    # Review finding: seen at 10 on day 0, at 25 from day 61, first card on day 100.
    bars = {f"T{i}": make_bars([10.0] * 61 + [25.0] * 339) for i in range(40)}
    radar = [radar_row(0, t, "stored") for t in bars]
    radar += [radar_row(100, t, "score") for t in bars]
    cards = [(D[100], "technical", t, 0.5) for t in bars]
    b = scoreboard(inputs(radar, bars, cards=cards, through=D[399]))
    row = b.agents["technical_early"].picked  # no breakout: an early opinion
    assert isinstance(row, Rate)
    assert (row.n, row.x2) == (40, 0.0)


def test_one_stock_counts_once_in_an_agents_row() -> None:
    # Review finding: a breakout and, six days later, the same name by score.
    bars = {f"T{i}": make_bars([10.0] * 5 + [30.0] * 395) for i in range(15)}
    radar = [radar_row(0, t) for t in bars] + [radar_row(6, t, "stored") for t in bars]
    cards = [(D[d], "technical", t, 0.5) for d in (0, 6) for t in bars]
    b = scoreboard(inputs(radar, bars, cards=cards, through=D[399]))
    assert b.agents["technical"].picked == TooEarly(15, 0, 0)
    assert "technical_early" not in b.agents
    assert b.top_scores == TooEarly(0, 0, 0)


def test_a_buy_on_a_second_breakout_is_scored_from_its_own_day() -> None:
    # Review finding: such buys were in no row at all.
    bars = {"X": make_bars([10.0] * 30 + [30.0] * 370)}
    radar = [radar_row(0, "X"), radar_row(30, "X")]
    b = scoreboard(
        inputs(radar, bars, orders=[Order(D[30], "X", "buy", "breakout")], through=D[399])
    )
    assert b.breakouts == TooEarly(1, 0, 0)
    assert b.portfolio == TooEarly(1, 0, 0)
    seen = pd.DataFrame({"session": [D[30]], "ticker": ["X"], "kind": ["breakout"]})
    assert not episodes(seen, bars, {}, CFG, D[399])[0].doubled  # bought at 30, not at 10


def test_portfolio_row_holds_only_what_was_bought() -> None:
    bars = {n: make_bars([10.0] * 200) for n in ("A", "B")}
    b = scoreboard(
        inputs(
            [radar_row(0, "A"), radar_row(0, "B"), radar_row(2, "A")],
            bars,
            orders=[Order(D[2], "A", "buy", "breakout")],
            through=D[150],
        )
    )
    assert b.portfolio == TooEarly(n=1, running=0, doubled_so_far=0)
    assert b.breakouts == TooEarly(n=2, running=0, doubled_so_far=0)


def test_an_empty_archive_gives_an_empty_board() -> None:
    b = scoreboard(inputs([], {}))
    assert (b.breakouts, b.agents, b.book.trades) == (TooEarly(0, 0, 0), {}, 0)


def test_baseline_buys_every_breakout_that_passes_and_no_other() -> None:
    radar = pd.DataFrame(
        [
            radar_row(0, "GOOD"),
            radar_row(0, "LOW", si_pct=0.14),
            radar_row(0, "OFFER", last_offering=D[0]),
            radar_row(0, "SCORE", "score"),
        ]
    )
    bars = {t: make_bars([10.0] * 10) for t in ("GOOD", "LOW", "OFFER", "SCORE")}
    s = baseline_book(radar, bars, {}, CFG, D[5], pick="all")
    assert set(s.holdings) == {"GOOD"}


def test_random_baseline_buys_one_a_day_and_is_repeatable() -> None:
    names = [f"T{i}" for i in range(8)]
    radar = pd.DataFrame([radar_row(d, n) for d in range(3) for n in names])
    bars = {t: make_bars([10.0] * 10) for t in names}
    a = baseline_book(radar, bars, {}, CFG, D[5], pick="random")
    assert len(a.holdings) == 3
    assert set(a.holdings) == set(baseline_book(radar, bars, {}, CFG, D[5], pick="random").holdings)


def test_book_record_shows_the_result_without_its_best_trade() -> None:
    bars = {
        "WIN": make_bars([10, 10, 50, 50, 50, 50], opens=[10, 10, 50, 50, 50, 50]),
        "LOSE": make_bars([10, 10, 5, 5, 5, 5]),
    }
    orders = [Order(D[0], t, "buy", "breakout") for t in bars]
    r = book_record(replay(orders, bars, CFG, D[5], delisted={}), CFG)
    # WIN is open at 5x: +8000 - 10 cost. LOSE stops at -50%: -1000 - 20 cost.
    assert r.total_return == pytest.approx(0.0697)
    assert r.without_best == pytest.approx(-0.0102)
    assert (r.trades, r.open) == (1, 1)
    assert r.worst_drawdown <= 0


def test_old_exits_are_replayed_on_the_same_buys() -> None:
    bars = {"X": make_bars([10, 10, 8.5, 60, 60], opens=[10, 10, 8.5, 8.5, 60])}
    b = scoreboard(
        inputs(
            [radar_row(0, "X")], bars, orders=[Order(D[0], "X", "buy", "breakout")], through=D[4]
        )
    )
    assert b.book.total_return > 0.09
    assert b.book_old_exits.total_return == pytest.approx(-0.0032)
