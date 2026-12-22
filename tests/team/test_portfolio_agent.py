"""The portfolio manager behind the hard limits (spec 2026-12-22 §5.3, §5.4)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.agents.call import Card
from squeeze_hunter.team.agents.portfolio.agent import Decision, DecisionInput, decide
from squeeze_hunter.team.book import BookState, Holding
from squeeze_hunter.team.fuel import fuel_sheet, holding_sheet
from squeeze_hunter.team.limits import LimitContext
from tests.fakes.fake_llm import FakeLLMClient
from tests.team.agent_helpers import make_deps, reply, sent
from tests.team.helpers import sessions
from tests.team.test_sec import filings

CFG = TeamCfg()
D = sessions(60, date(2026, 9, 21))
TODAY = D[-1]


def radar(**breakout: date | None) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ticker": t,
                "sic": 1000 * (i + 1),
                "si_pct": 0.2,
                "si_change": 0.01,
                "si_age_days": 20,
                "days_to_cover": 3.0,
                "volume": 1e6,
                "breakout_session": b,
            }
            for i, (t, b) in enumerate(breakout.items())
        ]
    )


def holding(ticker: str, last: float = 10.0) -> Holding:
    return Holding(ticker, D[10], 10.0, 2000.0, 1.0, last, 200.0 * last, 50, 7.0, False)


def tech(ticker: str, status: Any = "ok") -> Card:
    return Card("technical", ticker, status, 0.2 if status == "ok" else None, {"setup": "fair"})


def world(
    names: dict[str, date | None],
    held: dict[str, dict[str, Any]] | None = None,
    *,
    technical: dict[str, Card] | None = None,
    fuel: dict[str, Any] | None = None,
    last: float = 10.0,
) -> DecisionInput:
    r = radar(**names)
    held = held or {}
    state = BookState(
        TODAY,
        1e5,
        5e4,
        {t: holding(t, last) for t in held},
        [],
        [],
        1e5,
        None,
        pd.Series(dtype=float),
    )
    everything = [*names, *held]
    return DecisionInput(
        radar=r,
        social={t: Card("social", t, "no_data") for t in everything},
        technical=technical if technical is not None else {t: tech(t) for t in everything},
        fuel=fuel if fuel is not None else {t: {"si_pct": 0.2, "offerings_90d": 0} for t in names},
        holdings=held,
        base_rate=dict.fromkeys(everything, 0.15),
        scores={"scoreboard.technical": "too early to judge"},
        limits=LimitContext(TODAY, state, {}, {}, CFG),
    )


def name(ticker: str, action: str = "buy", p: float = 0.3, **over: Any) -> dict[str, Any]:
    base = {
        "ticker": ticker,
        "action": action,
        "p_double": p,
        "reason": "r",
        "counter_argument": "could dilute",
        "wrong_if": "w",
        "cites": [],
    }
    return base | over


def held(ticker: str, action: str = "exit", code: str = "none") -> dict[str, Any]:
    return {"ticker": ticker, "action": action, "code": code, "reason": "r", "cites": []}


async def run(
    tmp_path: Path, x: DecisionInput, names: Any = (), holdings: Any = ()
) -> tuple[Decision, FakeLLMClient]:
    client = FakeLLMClient([reply({"names": list(names), "holdings": list(holdings)})])
    return await decide(make_deps(tmp_path, client, TODAY), x), client


async def test_a_clean_buy_becomes_an_order_ranked_by_probability(tmp_path: Path) -> None:
    x = world({"AA": TODAY, "BB": TODAY})
    d, _ = await run(tmp_path, x, [name("AA", p=0.2), name("BB", p=0.4)])
    assert [(o.ticker, o.action) for o in d.orders] == [("BB", "buy"), ("AA", "buy")]
    assert d.status == "ok"
    assert {c.ticker: c.p_double for c in d.cards} == {"AA": 0.2, "BB": 0.4}


async def test_the_agent_cannot_buy_past_a_limit(tmp_path: Path) -> None:
    d, _ = await run(tmp_path, world({"X": None}), [name("X")])
    assert d.orders == []
    assert d.blocked == {"X": ["no_breakout"]}


async def test_a_name_it_was_not_shown_cannot_be_bought(tmp_path: Path) -> None:
    d, _ = await run(tmp_path, world({"X": TODAY}), [name("X", "skip"), name("ZZZ")])
    assert d.orders == []
    assert [c.ticker for c in d.cards] == ["X"]


async def test_missing_technical_card_blocks_but_missing_social_does_not(tmp_path: Path) -> None:
    x = world({"AA": TODAY, "BB": TODAY}, technical={"AA": tech("AA"), "BB": tech("BB", "failed")})
    d, _ = await run(tmp_path, x, [name("AA"), name("BB")])
    assert [o.ticker for o in d.orders] == ["AA"]
    assert d.blocked == {"BB": ["no_technical_card"]}


async def test_unknown_offerings_block_a_buy(tmp_path: Path) -> None:
    x = world({"X": TODAY}, fuel={"X": {"si_pct": 0.2, "offerings_90d": None}})
    d, _ = await run(tmp_path, x, [name("X")])
    assert d.blocked == {"X": ["no_fuel_sheet"]}


async def test_a_buy_needs_a_counter_argument(tmp_path: Path) -> None:
    d, _ = await run(tmp_path, world({"X": TODAY}), [name("X", counter_argument="  ")])
    assert d.blocked == {"X": ["no_counter_argument"]}


FACTS = {"si_pct_at_entry": 0.3, "si_pct_now": 0.3, "offerings_since_entry": 0, "multiple": 0.8}


@pytest.mark.parametrize(
    ("action", "code", "facts", "order"),
    [
        ("exit", "none", {}, None),  # a price drop is not a reason
        ("exit", "offering_filed", {}, None),  # no such filing
        ("exit", "offering_filed", {"offerings_since_entry": 1}, "exit"),
        ("exit", "shorts_covered", {"si_pct_now": 0.25}, None),
        ("exit", "shorts_covered", {"si_pct_now": 0.2}, "exit"),
        ("exit", "story_broken", {}, "exit"),
        ("exit", "blow_off", {"multiple": 2.0}, "trim"),  # a blow-off sells half at most
        ("trim", "blow_off", {"multiple": 1.4}, None),
        ("trim", "blow_off", {"multiple": 2.0, "half_sold": True}, None),  # only once
        ("exit", "story_broken", {"half_sold": True}, "exit"),
        ("hold", "story_broken", {}, None),
    ],
)
async def test_selling_needs_a_true_reason(
    tmp_path: Path, action: str, code: str, facts: dict[str, Any], order: str | None
) -> None:
    x = world({}, {"H": FACTS | facts})
    d, _ = await run(tmp_path, x, holdings=[held("H", action, code)])
    assert [o.action for o in d.orders] == ([order] if order else [])
    if order:
        assert d.orders[0].reason == code


async def test_rules_that_stop_a_name_are_reported_even_if_it_was_not_wanted(
    tmp_path: Path,
) -> None:
    d, _ = await run(tmp_path, world({"X": None, "Y": TODAY}), [name("X", "skip"), name("Y")])
    assert d.rules == {"X": ["no_breakout"]}
    client = FakeLLMClient([TimeoutError()])
    d = await decide(make_deps(tmp_path, client, TODAY), world({"X": None}))
    assert d.rules == {"X": ["no_breakout"]}


async def test_a_long_text_is_cut_not_refused(tmp_path: Path) -> None:
    long = name("X", counter_argument="x" * 5000, reason="y" * 5000)
    d, _ = await run(tmp_path, world({"X": TODAY}), [long])
    assert d.status == "ok"
    assert len(d.cards[0].payload["counter_argument"]) <= 800


async def test_a_holding_left_out_is_held(tmp_path: Path) -> None:
    d, _ = await run(tmp_path, world({}, {"H": FACTS}))
    assert d.orders == []


async def test_failed_manager_means_no_orders(tmp_path: Path) -> None:
    client = FakeLLMClient([TimeoutError()])
    d = await decide(make_deps(tmp_path, client, TODAY), world({"X": TODAY}, {"H": FACTS}))
    assert (d.status, d.orders) == ("failed", [])
    assert {c.status for c in d.cards} == {"failed"}


async def test_nothing_to_decide_costs_no_call(tmp_path: Path) -> None:
    client = FakeLLMClient([])
    d = await decide(make_deps(tmp_path, client, TODAY), world({}))
    assert (d.status, d.orders) == ("ok", [])


async def test_the_packet_holds_views_blocks_scores_and_holdings(tmp_path: Path) -> None:
    _, client = await run(tmp_path, world({"X": None}, {"H": FACTS}), [name("X", "skip")])
    f = sent(client.requests[0])["facts"]
    assert f["scoreboard.technical"] == "too early to judge"
    assert f["X.blocked"] == ["no_breakout"]
    assert f["X.technical.setup"] == "fair"
    assert f["X.social.status"] == "no_data"
    assert f["H.held.si_pct_at_entry"] == 0.3
    assert (f["candidates"], f["holdings"]) == (["X"], ["H"])


# --------------------------------------------------------------------- sheets
def test_fuel_sheet_counts_offerings_of_ninety_days() -> None:
    f = filings(
        ("424B5", "2026-12-01T15:00:00Z"),
        ("S-3", "2026-08-01T15:00:00Z"),
        ("8-K", "2026-12-01T15:00:00Z"),
    )
    s = fuel_sheet(radar(X=TODAY).iloc[0], f, date(2026, 12, 15), date(2027, 1, 20))
    assert (s["offerings_90d"], s["next_earnings"], s["si_pct"]) == (1, "2027-01-20", 0.2)
    assert s["si_change"] == 0.01


def test_unknown_filings_are_unknown_not_zero() -> None:
    assert fuel_sheet(radar(X=TODAY).iloc[0], None, TODAY, None)["offerings_90d"] is None


@pytest.mark.parametrize("at", ["2026-10-02T23:30:00Z", "2026-10-05T13:00:00Z"])
def test_an_offering_the_purchase_could_not_see_counts(at: str) -> None:
    # Decided on Friday Oct 2, bought on Monday Oct 5; filed in between.
    h = Holding("H", date(2026, 10, 5), 10.0, 2000.0, 1.0, 10.0, 2000.0, 5, 7.0, False)
    s = holding_sheet(h, filings(("424B5", at)), 0.3, 0.3, date(2026, 10, 9))
    assert s["offerings_since_entry"] == 1


def test_holding_sheet_counts_offerings_since_entry_only() -> None:
    f = filings(("424B5", "2026-09-25T15:00:00Z"), ("424B5", "2026-12-10T15:00:00Z"))
    s = holding_sheet(holding("H", 25.0), f, 0.3, 0.1, date(2026, 12, 15))
    assert (s["offerings_since_entry"], s["multiple"], s["sessions_held"]) == (1, 2.5, 50)
    assert (s["si_pct_at_entry"], s["si_pct_now"]) == (0.3, 0.1)
