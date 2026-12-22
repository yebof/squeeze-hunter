"""Hard buy limits (spec 2026-12-22 §5.4)."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from typing import Any

import pandas as pd
import pytest

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.book import BookState, Holding
from squeeze_hunter.team.limits import (
    BLOCK_CODES,
    LimitContext,
    blocks,
    candidates,
    choose,
    free_places,
)
from tests.team.helpers import sessions

CFG = TeamCfg()
D = sessions(60)
TODAY = D[40]


def row(**over: Any) -> pd.Series:
    base = {
        "ticker": "X",
        "sic": 5734,
        "si_pct": 0.15,
        "si_age_days": 50,
        "volume": 1e6,
        "breakout_session": D[36],
    }
    return pd.Series(base | over)


def state(names: dict[str, int] | None = None, paused_until: date | None = None) -> BookState:
    held = {
        t: Holding(t, D[1], 10.0, 2000.0, 1.0, 10.0, 2000.0, 5, 7.0, False) for t in names or {}
    }
    return BookState(TODAY, 1e5, 5e4, held, [], [], 1e5, paused_until, pd.Series(dtype=float))


def context(
    held: dict[str, int] | None = None,
    offering: date | None = None,
    paused_until: date | None = None,
) -> LimitContext:
    held = held or {}
    return LimitContext(
        session=TODAY,
        state=state(held, paused_until),
        sic_of=held,
        last_offering={"X": offering} if offering else {},
        cfg=CFG,
    )


def test_a_clean_breakout_is_not_blocked() -> None:
    assert blocks(row(), context()) == []


@pytest.mark.parametrize(
    ("r", "ctx", "code"),
    [
        (row(breakout_session=None), context(), "no_breakout"),
        (row(si_pct=0.149), context(), "short_interest_low"),
        (row(si_age_days=51), context(), "short_interest_stale"),
        (row(volume=0.0), context(), "not_traded"),
        (row(), context(offering=D[31]), "offering_filed"),  # the tenth session back
        (row(), context({"X": 1}), "already_held"),
        (row(), context({f"H{i}": i * 100 + 1000 for i in range(15)}), "book_full"),
        (row(), context({f"H{i}": 5700 + i for i in range(4)}), "industry_full"),
        (row(), context(paused_until=D[41]), "paused"),
    ],
)
def test_each_limit_blocks_alone(r: pd.Series, ctx: LimitContext, code: str) -> None:
    assert blocks(r, ctx) == [code]
    assert code in BLOCK_CODES


def test_an_offering_eleven_sessions_ago_does_not_block() -> None:
    assert blocks(row(), context(offering=D[30])) == []


def test_missing_numbers_block_instead_of_passing() -> None:
    nan = float("nan")
    assert blocks(row(si_pct=nan, volume=nan, si_age_days=nan), context()) == [
        "short_interest_low",
        "short_interest_stale",
        "not_traded",
    ]


def test_companies_without_an_industry_code_do_not_share_one() -> None:
    assert blocks(row(sic=0), context({f"H{i}": 0 for i in range(5)})) == []


def test_every_reason_is_reported() -> None:
    assert blocks(row(si_pct=0.1, breakout_session=None), context()) == [
        "no_breakout",
        "short_interest_low",
    ]


def radar(*names: str, sic: int | None = None) -> pd.DataFrame:
    return pd.DataFrame(
        [row(ticker=t, sic=sic if sic is not None else 1000 + 100 * i) for i, t in enumerate(names)]
    )


def test_only_three_new_positions_a_day_in_the_order_asked() -> None:
    orders, blocked = choose(["D", "C", "B", "A"], radar(*"ABCD"), context())
    assert [(o.ticker, o.action, o.session) for o in orders] == [
        ("D", "buy", TODAY),
        ("C", "buy", TODAY),
        ("B", "buy", TODAY),
    ]
    assert blocked == {"A": ["daily_limit"]}


def test_a_vetoed_name_takes_no_place() -> None:
    # Stored, so that the veto can be scored; cancelled later, so it costs no slot.
    ctx = replace(context(), vetoed=frozenset({"A"}))
    orders, blocked = choose(list("ABCD"), radar(*"ABCD"), ctx)
    assert [o.ticker for o in orders] == ["A", "B", "C", "D"]
    assert blocked == {}


def test_todays_own_buys_count_towards_the_limits() -> None:
    ctx = context({f"H{i}": 5700 + i for i in range(3)})
    orders, blocked = choose(["A", "B"], radar("A", "B", sic=5734), ctx)
    assert [o.ticker for o in orders] == ["A"]
    assert blocked == {"B": ["industry_full"]}


def test_a_name_that_is_not_on_the_radar_cannot_be_bought() -> None:
    orders, blocked = choose(["ZZZ"], radar("A"), context())
    assert (orders, blocked) == ([], {"ZZZ": ["not_on_radar"]})


# ------------------------------------------------------------- who is judged
def test_only_breakouts_that_could_be_bought_are_judged() -> None:
    # Logic review 2026-12-22: 8 of the first 10 names could never be bought.
    rows = pd.DataFrame(
        [
            row(ticker="GOOD"),
            row(ticker="QUIET", breakout_session=None),
            row(ticker="X"),  # filed an offering
            row(ticker="HELD"),
        ]
    )
    assert candidates(rows, context({"HELD": 1}, offering=D[39])) == ["GOOD"]


def test_a_full_or_paused_book_still_judges_breakouts() -> None:
    full = context({f"H{i}": i * 100 + 1000 for i in range(15)})
    assert candidates(radar("A"), full) == ["A"]
    assert candidates(radar("A"), context(paused_until=D[41])) == ["A"]


def test_at_most_ten_names_are_judged_in_radar_order() -> None:
    names = [f"T{i:02d}" for i in range(14)]
    assert candidates(radar(*names), context()) == names[:10]


@pytest.mark.parametrize(("held", "places"), [(0, 3), (12, 3), (13, 2), (15, 0)])
def test_free_places_are_what_can_be_bought_tonight(held: int, places: int) -> None:
    assert free_places(context({f"H{i}": 1000 + 100 * i for i in range(held)})) == places


def test_a_paused_book_has_no_free_place() -> None:
    assert free_places(context(paused_until=D[41])) == 0
