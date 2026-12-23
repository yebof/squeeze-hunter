"""The scoreboard and the paper books (spec 2026-12-22 §5.5)."""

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
        "near_high": 0.9,
        "volume_ratio": 1.0,
        "breakout_session": D[day] if reason == "breakout" else None,
        "last_offering": None,
    }
    return row | over


def inputs(radar: list[dict[str, Any]], bars: dict[str, pd.DataFrame], **kw: Any) -> ScoreInputs:
    told = kw.pop("cards", [])
    names = ["session", "agent", "ticker", "verdict", "action", "steps", "rule_action", "status"]
    cards = pd.DataFrame([dict(zip(names, c, strict=True)) for c in told], columns=names)
    return ScoreInputs(
        radar=pd.DataFrame(radar),
        cards=cards,
        orders=kw.pop("orders", []),
        bars=bars,
        delisted={},
        cfg=CFG,
        through=kw.pop("through", D[200]),
    )


def said(
    day: int, agent: str, ticker: str, verdict: str | None, action: str | None = None, **more: Any
) -> tuple[Any, ...]:
    steps, status = more.get("steps"), more.get("status", "ok")
    return (D[day], agent, ticker, verdict, action, steps, more.get("rule_action"), status)


def flat(*names: str, n: int = 400) -> dict[str, pd.DataFrame]:
    return {t: make_bars([10.0] * n) for t in names}


def test_only_breakouts_that_were_not_held_are_counted() -> None:
    rows = [
        radar_row(0, "B"),
        radar_row(0, "P", "pool"),
        radar_row(0, "S", "score"),  # a reason of the first evening
        radar_row(0, "H", "held", breakout_session=D[0]),
    ]
    b = scoreboard(inputs(rows, flat("B", "P", "S", "H")))
    assert b.breakouts == TooEarly(1, 0, 0)


def test_an_analysts_picks_are_compared_with_the_names_it_passed_over() -> None:
    names = [f"T{i}" for i in range(4)]
    doubles = {
        n: make_bars([10.0] * 5 + [20.0 if i < 2 else 10.0] * 200) for i, n in enumerate(names)
    }
    cards = [
        said(0, "technical", n, v)
        for n, v in zip(names, ("for", "against", "for", "against"), strict=True)
    ]
    b = scoreboard(inputs([radar_row(0, n) for n in names], doubles, cards=cards))
    row = b.agents["technical"]
    assert (row.picked, row.passed, row.gap) == (TooEarly(2, 0, 0), TooEarly(2, 0, 0), None)


def test_the_manager_is_judged_by_what_it_did_not_by_its_number() -> None:
    # Logic review 2026-12-22: RARE was bought at 19% and filed as "disliked".
    cards = [said(0, "portfolio", "RARE", None, "buy"), said(0, "portfolio", "RLAY", None, "skip")]
    rows = [radar_row(0, "RARE"), radar_row(0, "RLAY")]
    row = scoreboard(inputs(rows, flat("RARE", "RLAY"), cards=cards)).agents["portfolio"]
    assert (row.picked, row.passed) == (TooEarly(1, 0, 0), TooEarly(1, 0, 0))


@pytest.mark.parametrize(("bought_on", "skipped"), [(2, 0), (5, 0), (6, 1)])
def test_a_name_skipped_first_and_bought_later_was_bought(bought_on: int, skipped: int) -> None:
    rows = [radar_row(d, "X") for d in (0, 1, bought_on)]
    cards = [said(d, "portfolio", "X", None, "skip") for d in (0, 1) if d < bought_on]
    if bought_on == 6:  # a new breakout after the first one ran out
        cards = cards[:1]
    cards.append(said(bought_on, "portfolio", "X", None, "buy"))
    row = scoreboard(inputs(rows, flat("X"), cards=cards)).agents["portfolio"]
    assert (row.picked, row.passed) == (TooEarly(1, 0, 0), TooEarly(skipped, 0, 0))


def test_a_skip_after_the_purchase_is_not_a_second_opinion() -> None:
    rows = [radar_row(0, "X"), radar_row(60, "X")]
    cards = [said(0, "portfolio", "X", None, "buy"), said(60, "portfolio", "X", None, "skip")]
    row = scoreboard(inputs(rows, flat("X"), cards=cards, through=D[399])).agents["portfolio"]
    assert row.passed == TooEarly(0, 0, 0)


def test_an_opinion_without_a_breakout_is_not_scored() -> None:
    rows = [radar_row(0, "Q", "score")]
    b = scoreboard(inputs(rows, flat("Q"), cards=[said(0, "technical", "Q", "for")]))
    assert b.agents == {}


def test_an_agent_gets_no_credit_for_a_rise_before_its_card() -> None:
    # Review finding: seen at 10 on day 0, at 25 from day 61, first card on day 100.
    bars = {f"T{i}": make_bars([10.0] * 61 + [25.0] * 339) for i in range(40)}
    radar = [radar_row(d, t) for d in (0, 100) for t in bars]
    cards = [said(100, "technical", t, "for") for t in bars]
    row = scoreboard(inputs(radar, bars, cards=cards, through=D[399])).agents["technical"].picked
    assert isinstance(row, Rate)
    assert (row.n, row.x2) == (40, 0.0)


def test_one_stock_counts_once_in_an_agents_row() -> None:
    bars = {f"T{i}": make_bars([10.0] * 5 + [30.0] * 395) for i in range(15)}
    radar = [radar_row(d, t) for d in (0, 6) for t in bars]
    cards = [said(d, "technical", t, "for") for d in (0, 6) for t in bars]
    b = scoreboard(inputs(radar, bars, cards=cards, through=D[399]))
    assert b.agents["technical"].picked == TooEarly(15, 0, 0)


def test_picks_stand_beside_names_that_are_alike() -> None:
    names = [f"T{i}" for i in range(30)]
    rows = [radar_row(0, t) for t in names] + [radar_row(0, "QUIET", "pool")]
    bars = {t: make_bars([10.0] * 5 + [30.0] * 395) for t in names} | flat("QUIET")
    cards = [said(0, "technical", t, "for") for t in names]
    row = scoreboard(inputs(rows, bars, cards=cards)).agents["technical"]
    assert isinstance(row.picked, Rate)
    assert isinstance(row.controls, Rate)
    assert (row.picked.x2, row.controls.x2) == (1.0, 0.0)


def test_a_buy_that_never_filled_is_not_a_buy() -> None:
    # Logic review 2026-12-22: the headline row counted orders, not purchases.
    opens = [10.0, 12.0, *[25.0] * 398]  # 20% above the decision close
    bars = {"GAP": make_bars([10.0, 12.0, *[25.0] * 398], opens=opens)} | flat("OK")
    orders = [Order(D[0], t, "buy", "breakout") for t in ("GAP", "OK")]
    b = scoreboard(inputs([radar_row(0, "GAP"), radar_row(0, "OK")], bars, orders=orders))
    assert b.portfolio == TooEarly(1, 0, 0)
    assert b.book.trades + b.book.open == 1


def test_an_order_without_a_fill_is_no_choice_of_the_manager() -> None:
    bars = {"GAP": make_bars([10.0, 13.0, *[13.0] * 398])} | flat("FULL")
    rows = [radar_row(d, t) for d in (0, 2) for t in ("GAP", "FULL")]
    cards = [said(0, "portfolio", t, None, "buy") for t in ("GAP", "FULL")]
    cards.append(said(2, "portfolio", "GAP", None, "buy"))
    orders = [Order(D[d], "GAP", "buy", "breakout") for d in (0, 2)]  # none for FULL: no place
    b = scoreboard(inputs(rows, bars, cards=cards, orders=orders))
    # GAP counts from the evening it was really bought, FULL as the wish it was.
    assert b.agents["portfolio"].picked == TooEarly(2, 0, 0)
    assert b.portfolio == TooEarly(1, 0, 0)


def test_a_buy_on_a_second_breakout_is_scored_from_its_own_day() -> None:
    # Review finding: such buys were in no row at all.
    bars = {"X": make_bars([10.0] * 30 + [30.0] * 370)}
    radar = [radar_row(0, "X"), radar_row(30, "X")]
    b = scoreboard(
        inputs(radar, bars, orders=[Order(D[30], "X", "buy", "breakout")], through=D[399])
    )
    assert b.breakouts == TooEarly(1, 0, 0)
    assert b.portfolio == TooEarly(1, 0, 0)
    seen = pd.DataFrame({"session": [D[30]], "ticker": ["X"]})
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
            radar_row(0, "QUIET", "pool"),
        ]
    )
    bars = {t: make_bars([10.0] * 10) for t in ("GOOD", "LOW", "OFFER", "QUIET")}
    s = baseline_book(radar, bars, {}, CFG, D[5])
    assert set(s.holdings) == {"GOOD"}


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


def test_a_halved_winner_is_taken_out_whole() -> None:
    # Review finding: the money from the sold half stayed in "without the best trade".
    bars = {"X": make_bars([10, 10, 50, 50, 50], opens=[10, 10, 50, 50, 50])}
    orders = [Order(D[0], "X", "buy", "breakout"), Order(D[2], "X", "trim", "blow_off")]
    r = book_record(replay(orders, bars, CFG, D[4], delisted={}), CFG)
    assert r.total_return == pytest.approx(0.07985)
    assert r.without_best == pytest.approx(0.0, abs=1e-9)


def test_the_scripted_book_ignores_every_sale_by_an_agent() -> None:
    bars = {"X": make_bars([10, 10, 10, 60, 60], opens=[10, 10, 10, 60, 60])}
    orders = [Order(D[0], "X", "buy", "breakout"), Order(D[1], "X", "exit", "shorts_covered")]
    b = scoreboard(inputs([radar_row(0, "X")], bars, orders=orders, through=D[4]))
    assert b.book.total_return == pytest.approx(-0.0002)
    assert b.book_scripted.total_return > 0.09


def test_a_neutral_verdict_is_no_opinion() -> None:
    names = ("A", "B")
    cards = [said(0, "technical", "A", "neutral"), said(0, "technical", "B", "for")]
    row = scoreboard(inputs([radar_row(0, n) for n in names], flat(*names), cards=cards))
    assert row.agents["technical"].picked == TooEarly(1, 0, 0)
    assert row.agents["technical"].passed == TooEarly(0, 0, 0)


def test_every_step_of_the_chain_is_scored_on_its_own() -> None:
    names = ("A", "B", "C")
    steps = [{"ignition": "for"}, {"ignition": "against"}, {"ignition": "neutral"}]
    cards = [
        said(0, "portfolio", n, None, "skip", steps=s, rule_action="buy" if n == "A" else "skip")
        for n, s in zip(names, steps, strict=True)
    ]
    b = scoreboard(inputs([radar_row(0, n) for n in names], flat(*names), cards=cards))
    assert b.steps["ignition"].picked == TooEarly(1, 0, 0)
    assert b.steps["ignition"].passed == TooEarly(1, 0, 0)
    assert b.steps["supply"].picked == TooEarly(0, 0, 0)
    assert b.overridden == TooEarly(1, 0, 0)  # the rule said buy, the manager did not


def test_a_verdict_no_agent_gave_is_not_scored_as_its_opinion() -> None:
    # Audit 2026-12-23: with Reddit offline a script's `for` filled the social row.
    names = ("A", "B")
    cards = [
        said(0, "social", "A", "for", status="no_data"),
        said(1, "social", "A", "for"),
        said(0, "catalyst", "B", "against", status="no_data"),
    ]
    radar = [radar_row(0, "A"), radar_row(1, "A"), radar_row(0, "B")]
    b = scoreboard(inputs(radar, flat(*names), cards=cards, through=D[60]))
    assert set(b.agents) == {"social"}
    assert b.agents["social"].picked == TooEarly(0, 1, 0)


def test_steps_with_two_verdicts_compare_the_two_groups_that_exist() -> None:
    # Audit 2026-12-23: `supply` is never `for`, so it never got a comparison.
    verdicts = {
        "A": {"fuel": "for", "pressure": "neutral", "supply": "neutral", "room": "neutral"},
        "B": {"fuel": "neutral", "pressure": "for", "supply": "against", "room": "for"},
        "C": {"fuel": "against", "pressure": "neutral", "supply": "neutral", "room": "against"},
    }
    cards = [said(0, "portfolio", t, None, "skip", steps=v) for t, v in verdicts.items()]
    b = scoreboard(inputs([radar_row(0, t) for t in verdicts], flat(*verdicts), cards=cards))
    sizes = {k: (r.picked.n, r.passed.n) for k, r in b.steps.items()}
    assert (sizes["fuel"], sizes["pressure"], sizes["supply"]) == ((1, 2), (1, 2), (2, 1))
    assert sizes["room"] == (1, 1)  # it knows all three: neutral stays out
