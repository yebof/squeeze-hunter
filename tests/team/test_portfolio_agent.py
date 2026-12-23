"""The portfolio manager behind the hard limits (spec 2026-12-22 §5.3, §5.4)."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from squeeze_hunter.config import TeamCfg, TeamMethodCfg, TeamSaleCfg
from squeeze_hunter.llm.client import LLMResponse, Usage
from squeeze_hunter.team.agents.call import Card, load_team_prompt
from squeeze_hunter.team.agents.portfolio.agent import Decision, DecisionInput, decide
from squeeze_hunter.team.book import BookState, Holding
from squeeze_hunter.team.desk import Desk
from squeeze_hunter.team.fuel import (
    Answered,
    ShortPosition,
    fuel_sheet,
    holding_sheet,
    recent_filings,
)
from squeeze_hunter.team.limits import LimitContext
from squeeze_hunter.team.method import STEPS
from tests.fakes.fake_llm import FakeLLMClient
from tests.team.agent_helpers import Dutiful, duty, make_deps, reply, sent, step
from tests.team.helpers import make_bars, sessions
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
                "average_shares": False,
                "volume": 1e6,
                "breakout_session": b,
            }
            for i, (t, b) in enumerate(breakout.items())
        ]
    )


def holding(ticker: str, last: float = 10.0) -> Holding:
    return Holding(ticker, D[10], 10.0, 2000.0, 1.0, last, 200.0 * last, 50, 7.0, False)


LIVELY = {"daily_volatility_60": 0.045, "breakout_day_return": 0.2, "above_average_20": 0.2}


def tech(ticker: str, status: Any = "ok") -> Card:
    payload = {"setup": "strong", "steps": {"shape": "neutral"}, "numbers": LIVELY, "stricter": {}}
    return Card("technical", ticker, status, None, payload if status == "ok" else {})


def news(ticker: str, status: Any = "ok", **over: Any) -> Card:
    payload = {
        "cause": "trial",
        "short_thesis": "weakened",
        "lasting": "yes",
        "supply": "no",
        "capped": False,
        "summary": "s",
        "shorts_believed": "b",
    }
    return Card("catalyst", ticker, status, None, payload | over if status == "ok" else {})


def desk(names: Any, **start: float) -> Desk:
    money = {"known": True, "months_of_cash": 45.0, "cash_flow_positive": False, "offerings_90d": 0}
    short = {"si_pct": 0.21, "shorts_loss_now": 0.1, "borrow_fee_pct": 0.4}
    return Desk(
        {
            "start_probability": {t: {"start_probability": start.get(t, 0.19)} for t in names},
            "short_pressure": {t: dict(short) for t in names},
            "cash_and_dilution": {t: dict(money) for t in names},
        }
    )


def world(
    names: dict[str, date | None],
    held: dict[str, dict[str, Any]] | None = None,
    *,
    technical: dict[str, Card] | None = None,
    fuel: dict[str, Any] | None = None,
    last: float = 10.0,
    **more: Any,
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
        candidates=r,
        catalyst=more.pop("catalyst", {t: news(t) for t in names}),
        social={t: Card("social", t, "no_data") for t in everything},
        technical=technical if technical is not None else {t: tech(t) for t in everything},
        fuel=fuel if fuel is not None else {t: {"si_pct": 0.2, "offerings_90d": 0} for t in names},
        holdings=held,
        limits=LimitContext(TODAY, state, {}, {}, CFG),
        desk=more.pop("desk", desk(names)),
        **more,
    )


def name(ticker: str, action: str = "buy", **over: Any) -> dict[str, Any]:
    """A manager that agrees with the script; `over` may make a step stricter."""
    base: dict[str, Any] = {
        "ticker": ticker,
        **{s: step("for") for s in STEPS},
        "premortem": "p",
        "route": "rerating",
        "action": action,
        "reason": "r",
        "counter_argument": "could dilute",
        "cites": [],
    }
    return base | {k: step(v) if k in STEPS else v for k, v in over.items()}


def held(ticker: str, action: str = "exit", code: str = "none") -> dict[str, Any]:
    chain = {"owned_for": "o", "pressure_left": "p", "given_up": "g"}
    return {"ticker": ticker, **chain, "action": action, "code": code, "reason": "r", "cites": []}


async def run(
    tmp_path: Path, x: DecisionInput, names: Any = (), holdings: Any = ()
) -> tuple[Decision, Dutiful]:
    client = Dutiful([reply({"names": list(names), "holdings": list(holdings)})])
    return await decide(make_deps(tmp_path, client, TODAY), x), client


async def test_a_clean_buy_becomes_an_order_ranked_by_probability(tmp_path: Path) -> None:
    x = world({"AA": TODAY, "BB": TODAY}, desk=desk(["AA", "BB"], AA=0.2, BB=0.25))
    d, _ = await run(tmp_path, x, [name("AA"), name("BB")])
    assert [(o.ticker, o.action) for o in d.orders] == [("BB", "buy"), ("AA", "buy")]
    assert d.status == "ok"
    # Four steps for (fuel, news, supply, room), three points each.
    assert {c.ticker: c.p_double for c in d.cards} == {"AA": 0.29, "BB": 0.34}
    assert d.cards[0].payload["route"] == "rerating"


# --------------------------------------------------- the script has the last word
async def test_the_manager_cannot_be_kinder_than_the_script(tmp_path: Path) -> None:
    x = world({"X": TODAY}, catalyst={"X": news("X", cause="unexplained")})
    d, _ = await run(tmp_path, x, [name("X")])  # says `for` on every step
    p = d.cards[0].payload
    assert d.orders == []
    assert (p["steps"]["ignition"], p["route"], p["stopped_by"]) == (
        "against",
        "none",
        ["no_route"],
    )
    assert (p["action"], p["rule_action"]) == ("skip", "skip")


async def test_the_manager_can_be_stricter_and_that_is_kept_apart(tmp_path: Path) -> None:
    x = world({"X": TODAY, "Y": TODAY})
    d, _ = await run(tmp_path, x, [name("X", supply="against", room="against"), name("Y", "skip")])
    a, b = (c.payload for c in d.cards)
    assert d.orders == []
    assert a["stopped_by"] == ["supply", "room"]
    assert b["stopped_by"] == ["manager"]
    assert (a["rule_action"], b["rule_action"]) == ("buy", "buy")
    assert a["evidence"]["stricter"] == {"supply": "against", "room": "against"}


async def test_an_outage_of_the_reason_agent_opens_no_route(tmp_path: Path) -> None:
    x = world({"X": TODAY}, catalyst={"X": news("X", "failed")})
    d, _ = await run(tmp_path, x, [name("X")])
    assert d.cards[0].payload["stopped_by"] == ["reason_unknown"]


async def test_ten_candidates_and_a_curious_manager_still_get_a_decision(tmp_path: Path) -> None:
    # Review finding: forty compulsory calls did not fit under a cap of 24, and
    # sums used up what was left.
    names = [f"T{i}" for i in range(10)]
    answer = reply({"names": [name(t) for t in names], "holdings": []})

    class Curious(Dutiful):
        async def create(self, request: Any) -> Any:
            turn = sum(m["role"] == "assistant" for m in request.messages)
            sums = [
                {
                    "type": "tool_use",
                    "id": f"c{i}",
                    "name": "calculate",
                    "input": {"expression": "1+1"},
                }
                for i in range(12)
            ]
            if turn == 0:
                return LLMResponse(sums, "tool_use", Usage(100, 50), request.model, None)
            if turn == 1:
                plain = replace(request, messages=request.messages[:1])
                return duty(plain)
            return answer

    d = await decide(make_deps(tmp_path, Curious([]), TODAY), world(dict.fromkeys(names, TODAY)))
    assert (d.status, len(d.orders)) == ("ok", 3)


async def test_a_loosened_route_rule_lets_a_stock_be_bought(tmp_path: Path) -> None:
    # Review finding: the change was adopted and could never lead to a purchase.
    x = world({"X": TODAY}, catalyst={"X": news("X", cause="unexplained")})
    client = Dutiful([reply({"names": [name("X", route="none")], "holdings": []})] * 2)
    strict = make_deps(tmp_path / "a", client, TODAY)
    loose = make_deps(tmp_path / "b", client, TODAY, method=TeamMethodCfg(need_route=False))
    assert (await decide(strict, x)).orders == []
    assert [o.ticker for o in (await decide(loose, x)).orders] == ["X"]
    assert sent(client.requests[1])["facts"]["limits.need_route"] is False


def test_prompts_do_not_repeat_a_limit_that_can_change() -> None:
    manager, chart = load_team_prompt("portfolio"), load_team_prompt("technical")
    for name_ in ("fuel_si", "fuel_loss", "scarce_fee_pct", "cash_low_months"):
        assert f"limits.{name_}" in manager
    for name_ in ("volatility_calm", "volatility_wild", "day_quiet", "day_wild", "extended"):
        assert f"`{name_}`" in chart


async def test_a_signed_offer_is_not_bought(tmp_path: Path) -> None:
    offer = news("X", cause="deal", short_thesis="broken", capped=True)
    d, client = await run(
        tmp_path, world({"X": TODAY}, catalyst={"X": offer}), [name("X", room="against")]
    )
    p = d.cards[0].payload
    assert (d.orders, p["action"], p["rule_action"]) == ([], "skip", "skip")
    assert p["stopped_by"] == ["capped"]
    assert _sums(client)[0]["stopped_by"] == ["capped"]  # the tool says the same


async def test_scarce_shares_are_a_route_without_news(tmp_path: Path) -> None:
    tight = desk(["X"])
    tight.results["short_pressure"]["X"]["borrow_fee_pct"] = 65.8
    x = world({"X": TODAY}, catalyst={"X": news("X", cause="unexplained")}, desk=tight)
    d, _ = await run(tmp_path, x, [name("X", route="squeeze")])
    assert [o.ticker for o in d.orders] == ["X"]
    assert d.cards[0].payload["route"] == "squeeze"


async def test_without_a_start_score_nothing_is_bought(tmp_path: Path) -> None:
    d, _ = await run(tmp_path, world({"X": TODAY}, desk=Desk()), [name("X")])
    assert d.cards[0].payload["stopped_by"] == ["no_start"]
    assert (d.orders, d.cards[0].p_double) == ([], None)


def _sums(client: Dutiful) -> list[dict[str, Any]]:
    """What `add_up` answered."""
    told = [
        json.loads(b["content"])
        for m in client.all[-1].messages
        if m["role"] == "user" and isinstance(m["content"], list)
        for b in m["content"]
    ]
    return [t for t in told if "route" in t]


async def test_the_manager_adds_up_with_the_tool(tmp_path: Path) -> None:
    _, client = await run(tmp_path, world({"X": TODAY}), [name("X")])
    sums = _sums(client)
    assert sums == [
        {
            "probability": 0.19,
            "route": "rerating",
            "action": "buy",
            "stopped_by": [],
            "call_id": sums[0]["call_id"],
        }
    ]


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


FACTS: dict[str, Any] = {"multiple": 0.8, "half_sold": False, "open_reasons": []}


@pytest.mark.parametrize(
    ("action", "code", "facts", "order"),
    [
        ("exit", "none", {}, None),  # a price drop is not a reason
        ("exit", "offering_filed", {}, None),  # no script confirmed it
        ("exit", "offering_filed", {"open_reasons": ["shorts_covered"]}, None),  # another one
        ("exit", "offering_filed", {"open_reasons": ["offering_filed"]}, "exit"),
        ("exit", "shorts_covered", {"open_reasons": ["shorts_covered"]}, "exit"),
        ("exit", "blow_off", {"open_reasons": ["blow_off"]}, "trim"),  # half at most
        ("trim", "shorts_covered", {"open_reasons": ["shorts_covered"], "half_sold": True}, None),
        ("hold", "offering_filed", {"open_reasons": ["offering_filed"]}, None),
    ],
)
async def test_selling_needs_a_reason_a_script_confirmed(
    tmp_path: Path, action: str, code: str, facts: dict[str, Any], order: str | None
) -> None:
    x = world({}, {"H": FACTS | facts})
    d, _ = await run(tmp_path, x, holdings=[held("H", action, code)])
    assert [o.action for o in d.orders] == ([order] if order else [])
    if order:
        assert d.orders[0].reason == code


async def test_a_reason_nobody_can_check_is_not_an_answer(tmp_path: Path) -> None:
    # Logic review 2026-12-22: "the story is broken" could sell a big winner.
    x = world({}, {"H": FACTS | {"open_reasons": ["offering_filed"]}})
    d, _ = await run(tmp_path, x, holdings=[held("H", "exit", "story_broken")])
    assert (d.status, d.orders) == ("rejected", [])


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


async def test_the_packet_holds_verdicts_views_and_places_but_no_scoreboard(
    tmp_path: Path,
) -> None:
    x = world({"X": TODAY}, {"H": FACTS}, lessons=["[supply] look at notes"])
    _, client = await run(tmp_path, x, [name("X", "skip")])
    f = sent(client.requests[0])["facts"]
    assert (f["candidates"], f["holdings"], f["free_places"]) == (["X"], ["H"], 3)
    assert (f["X.verdict.ignition"], f["X.verdict.demand"]) == ("for", "neutral")
    assert (f["X.technical.setup"], f["X.catalyst.short_thesis"]) == ("strong", "weakened")
    assert f["X.social.status"] == "no_data"
    assert f["H.held.multiple"] == 0.8
    assert f["lessons"] == ["[supply] look at notes"]
    assert not any("scoreboard" in k or "numbers" in k for k in f)


# --------------------------------------------------------------------- sheets
def sheet(**over: Any) -> dict[str, Any]:
    args: dict[str, Any] = {"filings": filings(), "session": date(2026, 12, 15)} | over
    return fuel_sheet(radar(X=TODAY).iloc[0], args.pop("filings"), args.pop("session"), **args)


def test_a_fact_sheet_counts_offerings_of_ninety_days() -> None:
    f = filings(
        ("424B5", "2026-12-01T15:00:00Z"),
        ("S-3", "2026-08-01T15:00:00Z"),
        ("8-K", "2026-12-01T15:00:00Z"),
    )
    s = sheet(filings=f, next_earnings=date(2027, 1, 20))
    assert (s["offerings_90d"], s["next_earnings"], s["si_pct"]) == (1, "2027-01-20", 0.2)
    assert s["si_change"] == 0.01


def test_what_is_unknown_is_null_and_not_zero() -> None:
    s = sheet(filings=None)
    unknown = ("offerings_90d", "borrow_fee_pct", "shares_to_borrow", "mentions_24h")
    assert [s[k] for k in unknown] == [None] * 4


def test_a_fact_sheet_carries_the_move_and_the_borrow_fee() -> None:
    s = sheet(
        move={"breakout_day_return": 0.12},
        borrow={"borrow_fee_pct": 65.8, "shares_to_borrow": 25_000},
        mentions=7,
    )
    assert (s["breakout_day_return"], s["borrow_fee_pct"], s["mentions_24h"]) == (0.12, 65.8, 7)
    assert s["share_count"] == "cover page"
    assert "days_to_cover" not in s  # it does not work as a signal (spec §2)


def test_filings_around_a_breakout_are_put_into_words() -> None:
    f = filings(
        ("8-K", "2026-12-10T15:00:00Z"),
        ("4", "2026-12-10T15:00:00Z"),  # says nothing by its kind alone
        ("SCHEDULE 13D/A", "2026-12-11T15:00:00Z"),
        ("424B5", "2026-12-14T15:00:00Z"),
        ("S-3ASR", "2026-12-14T15:00:00Z"),
        ("8-K", "2026-12-16T15:00:00Z"),  # not known yet
        ("10-Q", "2026-11-01T15:00:00Z"),  # too old
    )
    f.loc[0, "items"] = "2.02,9.01"
    assert recent_filings(f, date(2026, 12, 5), date(2026, 12, 15)) == [
        "2026-12-14 424B5: shares being sold",
        "2026-12-14 S-3ASR: registers a share sale",
        "2026-12-11 SCHEDULE 13D/A: holder above 5% who may seek influence",
        "2026-12-10 8-K: results",
    ]
    assert recent_filings(None, date(2026, 12, 5), date(2026, 12, 15)) is None
    assert recent_filings(pd.DataFrame(), date(2026, 12, 5), date(2026, 12, 15)) == []


S = date(2026, 12, 15)


def held_sheet(h: Holding | None = None, **over: Any) -> dict[str, Any]:
    args: dict[str, Any] = {"filings": filings(), "bars": None, "rules": CFG.sales} | over
    return holding_sheet(
        h or holding("H"), args.pop("filings"), args.pop("bars"), args.pop("session", S), **args
    )


@pytest.mark.parametrize("at", ["2026-10-02T23:30:00Z", "2026-10-05T13:00:00Z"])
def test_an_offering_the_purchase_could_not_see_counts(at: str) -> None:
    # Decided on Friday Oct 2, bought on Monday Oct 5; filed in between.
    h = Holding("H", date(2026, 10, 5), 10.0, 2000.0, 1.0, 10.0, 2000.0, 5, 7.0, False)
    s = held_sheet(h, filings=filings(("424B5", at)), session=date(2026, 10, 9))
    assert (s["offering_priced_on"], s["open_reasons"]) == ("2026-10-05", ["offering_filed"])


def test_only_a_priced_offering_after_the_purchase_opens_a_sale() -> None:
    f = filings(
        ("424B5", "2026-09-25T15:00:00Z"),  # before the purchase
        ("S-3", "2026-12-10T15:00:00Z"),  # only a permission to sell later
        ("424B3", "2026-12-10T15:00:00Z"),
    )
    s = held_sheet(filings=f)
    assert (s["offering_priced_on"], s["open_reasons"]) == (None, [])


SETTLED = date(2026, 11, 30)


@pytest.mark.parametrize(("left", "covered"), [(0.7, True), (0.71, False)])
def test_shorts_covered_needs_thirty_percent_fewer_shares_short(left: float, covered: bool) -> None:
    s = held_sheet(short=ShortPosition(left, SETTLED))
    assert s["open_reasons"] == (["shorts_covered"] if covered else [])
    assert held_sheet()["open_reasons"] == []  # unknown is no reason


def test_one_fact_is_put_to_the_manager_once() -> None:
    # Review finding: one old filing was asked about on 25 evenings in a row.
    f = filings(("424B5", "2026-12-10T15:00:00Z"))
    short = ShortPosition(0.5, SETTLED)

    def asked(answered: Answered) -> list[str]:
        return held_sheet(filings=f, short=short, answered=answered)["open_reasons"]

    older = Answered(date(2026, 12, 9), date(2026, 11, 13))
    assert asked(older) == ["offering_filed", "shorts_covered"]
    assert asked(Answered(date(2026, 12, 10), SETTLED)) == []
    # An answer about one fact does not close another one.
    assert asked(Answered(settlement=SETTLED)) == ["offering_filed"]
    assert asked(Answered(offering=date(2026, 12, 10))) == ["shorts_covered"]


def test_the_facts_about_a_holding_follow_the_config() -> None:
    # Review of 2026-12-23: they were constants in the code.
    own = TeamSaleCfg(
        covered_share=0.4, blow_off_multiple=1.9, blow_off_rise=0.6, blow_off_sessions=4
    )

    def asked(**over: Any) -> list[str]:
        return held_sheet(rules=own, **over)["open_reasons"]

    assert asked(short=ShortPosition(0.61, SETTLED)) == []
    assert asked(short=ShortPosition(0.6, SETTLED)) == ["shorts_covered"]
    assert asked(h=winner(18.9), bars=rising(20.0)) == []
    assert asked(h=winner(19.0), bars=rising(19.0)) == []  # +58%
    assert asked(h=winner(19.2), bars=rising(19.2)) == ["blow_off"]
    assert (
        held_sheet(
            rules=own, bars=make_bars([8.0, 10.0, 12.0, 12.0, 12.0, 15.0], start=date(2026, 12, 8))
        )["recent_rise"]
        == 0.5
    )
    four = Answered(blow_off=date(2026, 12, 9))
    assert asked(h=winner(19.2), bars=rising(19.2), answered=four) == ["blow_off"]


def rising(last: float) -> pd.DataFrame:
    return make_bars([10.0] * 4 + [12.0] * 5 + [last], start=date(2026, 12, 2))


def winner(last: float = 18.0, share_left: float = 1.0) -> Holding:
    return Holding("H", D[10], 10.0, 2000.0, share_left, last, 200.0 * last, 50, 7.0, False)


@pytest.mark.parametrize(
    ("last", "share_left", "opened"),
    [
        (18.0, 1.0, True),  # +50% in five sessions, 1.8x the entry
        (17.9, 1.0, False),
        (18.0, 0.5, False),  # halved before
    ],
)
def test_a_blow_off_is_a_fast_rise_of_a_winner(
    last: float, share_left: float, opened: bool
) -> None:
    # Logic review 2026-12-22: 1.5x the entry alone let an agent cut any winner.
    s = held_sheet(winner(last, share_left), bars=rising(last))
    assert s["open_reasons"] == (["blow_off"] if opened else [])


@pytest.mark.parametrize(("day", "asked"), [(8, True), (9, False)])
def test_a_blow_off_is_asked_about_again_after_five_sessions(day: int, asked: bool) -> None:
    s = held_sheet(winner(), bars=rising(18.0), answered=Answered(blow_off=date(2026, 12, day)))
    assert s["open_reasons"] == (["blow_off"] if asked else [])


def test_an_old_bar_never_opens_a_blow_off() -> None:
    s = held_sheet(winner(), bars=rising(18.0).iloc[:-1])
    assert (s["recent_rise"], s["open_reasons"]) == (None, [])


def test_a_foreign_companys_report_is_not_silence() -> None:
    f = filings(("6-K", "2026-12-10T15:00:00Z"))
    told = recent_filings(f, date(2026, 12, 5), S)
    assert told == ["2026-12-10 6-K: report of a foreign company, content not shown"]


async def test_the_answer_about_a_holding_is_kept_without_a_probability(tmp_path: Path) -> None:
    seen = {"open_reasons": ["offering_filed"], "offering_priced_on": "2026-12-10"}
    d, _ = await run(tmp_path, world({}, {"H": FACTS | seen}), holdings=[held("H", "hold")])
    card = d.cards[0]
    assert (card.ticker, card.payload["action"], card.p_double) == ("H", "hold", None)
    assert card.payload["shown"] == seen | {"short_shares_as_of": None}
