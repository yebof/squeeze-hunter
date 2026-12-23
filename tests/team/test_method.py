"""The rule that turns verdicts into a decision (spec 2026-12-22 reasoning §4)."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any

import pytest

from squeeze_hunter.config import TeamMethodCfg
from squeeze_hunter.team.method import (
    STEPS,
    Evidence,
    conclude,
    demand,
    fuel,
    ignition,
    replay,
    scripted_steps,
    setup_of,
    stricter,
    supply,
    technical_steps,
)

M = TeamMethodCfg()


def steps(**over: str) -> dict[str, Any]:
    return dict.fromkeys(STEPS, "neutral") | over


# ------------------------------------------------------------- single verdicts
@pytest.mark.parametrize(
    ("facts", "name", "verdict"),
    [
        ({"daily_volatility_60": 0.0299}, "volatility", "against"),
        ({"daily_volatility_60": 0.03}, "volatility", "for"),
        ({"daily_volatility_60": 0.065}, "volatility", "neutral"),
        ({"daily_volatility_60": 0.08}, "volatility", "against"),
        ({"breakout_day_return": 0.0899}, "breakout_day", "against"),
        ({"breakout_day_return": 0.09}, "breakout_day", "for"),
        ({"breakout_day_return": 0.27}, "breakout_day", "neutral"),
        ({"above_average_20": 0.39}, "extension", "neutral"),
        ({"above_average_20": 0.40}, "extension", "against"),
        ({"volume_ratio_since": 1.5, "close_to_60_day_high": 1.0}, "follow_through", "for"),
        ({"volume_ratio_since": 0.9, "close_to_60_day_high": 1.1}, "follow_through", "against"),
        ({"volume_ratio_since": 2.0, "close_to_60_day_high": 0.96}, "follow_through", "against"),
        ({"volume_ratio_since": None, "close_to_60_day_high": 0.9}, "follow_through", "neutral"),
        ({}, "volatility", "neutral"),
        ({"daily_volatility_60": None}, "volatility", "neutral"),
    ],
)
def test_chart_limits(facts: dict[str, Any], name: str, verdict: str) -> None:
    assert technical_steps(facts, M)[name] == verdict


@pytest.mark.parametrize(
    ("verdicts", "setup"),
    [
        (("for", "for", "neutral"), "strong"),
        (("for", "for", "against"), "fair"),
        (("for", "neutral", "neutral"), "fair"),
        (("for", "against", "against"), "weak"),
    ],
)
def test_the_setup_follows_from_the_verdicts(verdicts: tuple[Any, ...], setup: str) -> None:
    assert setup_of(dict(enumerate(verdicts))) == setup  # type: ignore[arg-type]


def test_fuel_is_much_short_interest_or_a_painful_loss() -> None:
    assert (fuel(0.19, None, M), fuel(0.18, 0.3, M)) == ("for", "for")
    assert (fuel(0.18, 0.29, M), fuel(None, None, M)) == ("neutral", "neutral")


def why(**over: Any) -> dict[str, Any]:
    base = {"cause": "trial", "short_thesis": "weakened", "lasting": "yes"}
    return base | {"supply": "no", "capped": False} | over


@pytest.mark.parametrize(
    ("reason", "verdict"),
    [
        (why(), "for"),
        (why(lasting="unclear"), "neutral"),
        (why(short_thesis="broken", lasting="no"), "against"),
        (why(short_thesis="untouched"), "against"),
        (why(cause="unexplained"), "against"),
        (None, "neutral"),
    ],
)
def test_news_must_hurt_the_short_thesis_and_last(reason: Any, verdict: str) -> None:
    assert ignition(reason) == verdict


def test_a_crowd_counts_only_while_it_grows_by_itself() -> None:
    def talk(stage: str, origin: str = "organic") -> dict[str, Any]:
        return {"stage": stage, "origin": origin}

    assert demand(talk("spreading"), None, M) == "for"
    assert demand(talk("spreading", "coordinated"), 9.0, M) == "against"
    assert demand(talk("euphoric"), 9.0, M) == "against"
    assert demand(None, 3.0, M) == "for"
    assert demand(None, None, M) == "neutral"


@pytest.mark.parametrize(
    ("money", "sign", "verdict"),
    [
        ({"months_of_cash": 11.9, "offerings_90d": 0}, "no", "against"),
        ({"months_of_cash": 12.0, "offerings_90d": 0}, "no", "neutral"),
        ({"months_of_cash": 45.0, "offerings_90d": 0}, "yes", "against"),
        ({"months_of_cash": 45.0, "offerings_90d": 1}, "no", "against"),
        # Money in the bank is no reason to double: past breakouts of companies
        # with positive cash flow succeeded less often (8% against 18%).
        ({"cash_flow_positive": True, "months_of_cash": None, "offerings_90d": 0}, "no", "neutral"),
        ({"known": False}, "unclear", "neutral"),
    ],
)
def test_supply_looks_at_cash_and_offerings(
    money: dict[str, Any], sign: str | None, verdict: str
) -> None:
    assert supply(money, sign, M) == verdict


# ------------------------------------------------------------------- the rule
def test_a_buy_needs_a_route_few_objections_and_a_chance() -> None:
    c = conclude(0.14, steps(ignition="for"), reason_known=True, capped=False, m=M)
    assert (c.buy, c.route, c.probability, c.stopped_by) == (True, "rerating", 0.17, [])


@pytest.mark.parametrize(
    ("start", "over", "known", "stopped"),
    [
        (None, {}, True, ["no_start"]),
        (0.30, {"ignition": "against"}, True, ["no_route"]),
        (0.30, {}, False, ["reason_unknown"]),  # nobody looked for a reason
        (0.30, {"supply": "against", "room": "against"}, True, ["supply", "room"]),
        (0.09, {}, True, ["low_probability"]),
        (0.12, {"supply": "against"}, True, ["low_probability"]),
    ],
)
def test_what_stopped_a_stock_is_named(
    start: float | None, over: dict[str, str], known: bool, stopped: list[str]
) -> None:
    c = conclude(start, steps(**over), reason_known=known, capped=False, m=M)
    assert (c.buy, c.stopped_by) == (False, stopped)


def test_scarce_shares_open_the_squeeze_route_without_news() -> None:
    c = conclude(
        0.2, steps(pressure="for", ignition="against"), reason_known=False, capped=False, m=M
    )
    assert (c.buy, c.route) == (True, "squeeze")


def test_a_price_capped_by_a_deal_is_never_bought() -> None:
    # Review of 2026-12-23: the signed offer opened the route that let it be bought.
    e = Evidence(start=0.3, si_pct=0.25, fee_pct=20.0)
    offer = why(cause="deal", short_thesis="broken")
    assert replay(replace(e, reason=offer), M).buy
    c = replay(replace(e, reason=offer | {"capped": True}), M)
    assert (c.buy, c.stopped_by) == (False, ["capped"])
    assert scripted_steps(replace(e, reason=offer | {"capped": True}), M)["room"] == "against"
    del offer["capped"]  # an evening that did not store the answer
    assert replay(replace(e, reason=offer), M).buy


def test_the_stricter_verdict_wins() -> None:
    assert stricter("for", "against") == stricter("against", "neutral") == "against"
    assert stricter("for", "neutral") == "neutral"


# ------------------------------------------------------------------- replay
def test_an_old_evening_can_be_replayed_under_another_limit() -> None:
    e = Evidence(
        start=0.09,
        si_pct=0.17,
        reason=why(lasting="unclear"),
        chart={"daily_volatility_60": 0.04, "breakout_day_return": 0.08},
    )
    assert replay(e, M).stopped_by == ["low_probability"]
    assert replay(e, M.model_copy(update={"min_probability": 0.08})).buy
    assert replay(e, M.model_copy(update={"fuel_si": 0.16})).probability == 0.12


def test_an_agents_own_doubt_survives_a_looser_limit() -> None:
    chart = {"daily_volatility_60": 0.02, "breakout_day_return": 0.05}
    e = Evidence(start=0.2, reason=why(), chart=chart, chart_stricter={"volatility": "against"})
    loose = M.model_copy(update={"volatility_calm": 0.01, "day_quiet": 0.01})
    assert scripted_steps(e, M)["room"] == "against"
    assert scripted_steps(e, loose)["room"] == "neutral"  # one doubt is left
    doubted = replace(e, stricter={"supply": "against", "fuel": "against"})
    assert replay(doubted, loose).stopped_by == ["fuel", "supply"]


def test_evidence_survives_storage() -> None:
    e = Evidence(start=0.2, reason=why(), chart={"above_average_20": 0.1}, shape="for")
    assert Evidence(**asdict(e)) == e
