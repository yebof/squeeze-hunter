"""What the designs promise about the agents, their chains, tools and skills
(spec 2026-12-22 reasoning §4-6 and §8-9), where no other test would notice."""

from __future__ import annotations

import itertools
import json
import math
import re
from collections.abc import Iterator
from dataclasses import asdict, replace
from datetime import UTC, date, datetime, timedelta
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

import httpx
import openai
import pandas as pd
import pytest
from pydantic import BaseModel

from squeeze_hunter.config import (
    TeamAgentsCfg,
    TeamCfg,
    TeamExitCfg,
    TeamMethodCfg,
    TeamSaleCfg,
    TeamScoreCfg,
)
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.llm.client import LLMRequest, LLMResponse, Usage
from squeeze_hunter.team.agents.call import (
    PROMPT_STAGES,
    Card,
    Packet,
    load_team_prompt,
    request_for,
)
from squeeze_hunter.team.agents.catalyst.agent import CatalystReport, catalyst_cards
from squeeze_hunter.team.agents.portfolio.agent import (
    HoldingDecision,
    NameDecision,
    PlanReport,
    decide,
    evidence_for,
)
from squeeze_hunter.team.agents.reviewer.agent import MissReview, ReviewReport, review_misses
from squeeze_hunter.team.agents.social.agent import SocialReport, social_cards
from squeeze_hunter.team.agents.technical.agent import (
    TechnicalReport,
    technical_cards,
)
from squeeze_hunter.team.agents.technical.facts import technical_facts, weekly_closes
from squeeze_hunter.team.desk import (
    Desk,
    build_desk,
    fee_history,
    industry_move,
    money_results,
    price_on,
    share_growth,
    short_pressure,
)
from squeeze_hunter.team.method import (
    STEPS,
    Evidence,
    chart_setup,
    conclude,
    demand,
    fuel,
    pressure,
    replay,
    scripted_steps,
    supply,
    technical_steps,
)
from squeeze_hunter.team.misses import Case, Reflection, StepRecord
from squeeze_hunter.team.patient import PatientClient
from squeeze_hunter.team.sources.borrow import DOMAIN as BORROW
from squeeze_hunter.team.sources.heat import DOMAIN as HEAT
from squeeze_hunter.team.start import FACTS, StartModel, fit, similar_cases
from squeeze_hunter.team.toolbox import SKILL_OF, SKILLS, Toolbox, load_skill
from tests.fakes.fake_llm import FakeLLMClient
from tests.team import test_catalyst_agent as catalyst
from tests.team import test_portfolio_agent as portfolio
from tests.team import test_social_agent as social
from tests.team.agent_helpers import SESSION, Dutiful, make_deps, reply, sent
from tests.team.helpers import make_bars, sessions

M = TeamMethodCfg()
CFG = TeamCfg()
NAN = float("nan")
TODAY = portfolio.TODAY
FOR_ALL: dict[str, Any] = dict.fromkeys(STEPS, "neutral")


# ------------------------------------------------------- one turn of a model
def uses(*calls: tuple[str, dict[str, Any]]) -> LLMResponse:
    blocks = [
        {"type": "tool_use", "id": f"u{i}", "name": n, "input": a} for i, (n, a) in enumerate(calls)
    ]
    return LLMResponse(blocks, "tool_use", Usage(100, 50), "gpt-6.2-sol", None)


def told(request: LLMRequest) -> list[dict[str, Any]]:
    """The tool results the last turn of `request` carries."""
    return [json.loads(b["content"]) for b in request.messages[-1]["content"]]


CASH = ("cash_and_dilution", {"ticker": "AAA"})
INDUSTRY = ("industry_move", {"ticker": "AAA"})
SKILL = ("read_skill", {"name": "drug_trial"})
SUM = ("calculate", {"expression": "1 + 1"})


async def ask_reason(tmp_path: Path, script: list[Any], **team: Any) -> tuple[Card, FakeLLMClient]:
    client = FakeLLMClient(script)
    cards = await catalyst_cards(make_deps(tmp_path, client, **team), catalyst.inputs())
    return cards["AAA"], client


# ---------------------------------------------------- tools: budget and duty
async def test_ten_calls_of_its_own_come_on_top_of_the_compulsory_ones(tmp_path: Path) -> None:
    # A compulsory call is free once: made again it is one of the ten.
    turn = uses(CASH, INDUSTRY, SKILL, *[SUM] * 8, CASH, SKILL, SUM)
    card, client = await ask_reason(tmp_path, [turn, catalyst.report()])
    assert card.status == "ok"
    results = told(client.requests[1])
    assert ["error" in r for r in results] == [False] * 13 + [True]
    assert "limit" in results[-1]["error"]
    assert [r.tool_choice for r in client.requests] == ["auto", "none"]


async def test_a_spent_budget_of_calls_does_not_close_the_compulsory_tools(tmp_path: Path) -> None:
    script = [uses(*[SUM] * 10), uses(SUM), uses(CASH, INDUSTRY, SKILL), catalyst.report()]
    card, client = await ask_reason(tmp_path, script)
    assert card.status == "ok"
    assert ["error" in r for r in told(client.requests[2])] == [True]
    assert [r.tool_choice for r in client.requests] == ["auto", "auto", "auto", "none"]


async def test_an_answer_sent_back_may_be_mended_and_the_second_one_counts(tmp_path: Path) -> None:
    script = [
        uses(CASH, INDUSTRY),
        catalyst.report(cause="earnings", summary="first"),  # no skill was read
        uses(SKILL),
        catalyst.report(summary="second"),
    ]
    card, client = await ask_reason(tmp_path, script)
    assert (card.status, card.payload["summary"], card.payload["cause"]) == (
        "ok",
        "second",
        "trial",
    )
    reminder = client.requests[2].messages[-1]["content"]
    assert "read_skill" in reminder
    assert "industry_move" not in reminder  # it was called


@pytest.mark.parametrize("calls", [(CASH, INDUSTRY), (CASH, SKILL), (INDUSTRY, SKILL)])
async def test_each_compulsory_tool_of_the_reason_agent_is_required(
    tmp_path: Path, calls: tuple[Any, ...]
) -> None:
    script = [uses(*calls), catalyst.report(), catalyst.report()]
    card, client = await ask_reason(tmp_path, script)
    assert (card.status, len(client.requests)) == ("rejected", 3)


@pytest.mark.parametrize("left_out", ["start_probability", "short_pressure", "cash_and_dilution"])
async def test_the_manager_must_look_at_every_candidate(tmp_path: Path, left_out: str) -> None:
    every = ("start_probability", "short_pressure", "cash_and_dilution")
    calls = [
        (tool, {"ticker": t}) for tool in every for t in ("X", "Y") if (tool, t) != (left_out, "Y")
    ]
    sums = [("add_up", {"ticker": t} | FOR_ALL) for t in ("X", "Y")]
    answer = reply({"names": [portfolio.name("X"), portfolio.name("Y")], "holdings": []})
    client = FakeLLMClient([uses(*calls, *sums), answer, answer])
    x = portfolio.world({"X": TODAY, "Y": TODAY})
    d = await decide(make_deps(tmp_path, client, TODAY), x)
    assert (d.status, d.orders) == ("rejected", [])
    reminder = client.requests[-1].messages[-1]["content"]
    assert f"{left_out} for Y" in reminder
    assert "for X" not in reminder


async def test_adding_up_wrongly_does_not_count_as_adding_up(tmp_path: Path) -> None:
    first = [(t, {"ticker": "X"}) for t in portfolio_must()[:3]]
    wrong = ("add_up", {"ticker": "X"} | FOR_ALL | {"fuel": "strong"})
    answer = reply({"names": [portfolio.name("X")], "holdings": []})
    client = FakeLLMClient([uses(*first, wrong), answer, answer])
    d = await decide(make_deps(tmp_path, client, TODAY), portfolio.world({"X": TODAY}))
    assert (d.status, d.orders) == ("rejected", [])


def portfolio_must() -> tuple[str, ...]:
    return ("start_probability", "short_pressure", "cash_and_dilution", "add_up")


async def test_a_model_that_only_calls_tools_ends_as_a_failed_card(tmp_path: Path) -> None:
    # Failed, not rejected: §9. And it ends: every turn costs money.
    card, client = await ask_reason(tmp_path, [uses(SUM)] * 40)
    assert card.status == "failed"
    assert len(client.requests) == 16


async def test_money_that_runs_out_between_two_turns_fails_the_card(tmp_path: Path) -> None:
    # One call reserves about $0.05-0.06; the first turn then really costs $0.09.
    dear = replace(uses(CASH, INDUSTRY, SKILL), usage=Usage(0, 9000))
    card, client = await ask_reason(tmp_path, [dear, catalyst.report()], usd_per_session=0.1)
    assert (card.status, len(client.requests)) == ("failed", 1)


async def test_every_tool_call_is_stored_with_its_result(tmp_path: Path) -> None:
    deps = make_deps(tmp_path, FakeLLMClient([uses(CASH, INDUSTRY, SKILL, SUM), catalyst.report()]))
    await catalyst_cards(deps, catalyst.inputs())
    rows = deps.records.read("agent_tool_calls", SESSION)
    assert rows["name"].tolist() == [c[0] for c in (CASH, INDUSTRY, SKILL, SUM)]
    assert json.loads(rows["result_json"].iloc[3])["result"] == 2.0


async def test_the_skill_that_was_read_is_the_one_of_the_cause(tmp_path: Path) -> None:
    other = ("read_skill", {"name": "earnings"})
    answer = catalyst.report(cause="deal", capped=True)
    card, _ = await ask_reason(tmp_path, [uses(CASH, INDUSTRY, other), answer, answer])
    assert card.status == "rejected"


async def test_an_answer_with_the_wrong_page_may_be_mended(tmp_path: Path) -> None:
    other, right = (("read_skill", {"name": n}) for n in ("earnings", "deal"))
    deal = {"cause": "deal", "capped": True}
    script = [
        uses(CASH, INDUSTRY, other, *[SUM] * 10),
        catalyst.report(**deal, summary="first"),
        uses(right),
        catalyst.report(**deal, summary="second"),
    ]
    card, client = await ask_reason(tmp_path, script)
    assert (card.status, card.payload["summary"]) == ("ok", "second")
    # The talk goes on where it was: the figures of its tools are still there.
    back = client.requests[2].messages
    assert back[: len(client.requests[1].messages)] == client.requests[1].messages
    assert "`deal`" in back[-1]["content"]
    assert "Skill: mergers" in told(client.requests[3])[0]["skill"]
    # Naming a cause whose page was read already is mended too.
    script = [uses(CASH, INDUSTRY, other), script[1], catalyst.report(cause="earnings")]
    card, _ = await ask_reason(tmp_path / "b", script)
    assert (card.status, card.payload["cause"]) == ("ok", "earnings")


def test_every_cause_has_a_page_and_the_prompt_names_it() -> None:
    assert set(SKILL_OF) == set(get_args(CatalystReport.model_fields["cause"].annotation))
    assert set(SKILL_OF.values()) <= set(SKILLS)
    assert "cause `holder`" in load_skill(SKILL_OF["holder"])
    # Its answer opens or closes the rerating route, so it needs a yardstick.
    page = load_skill(SKILL_OF["sector"]).split("(cause `sector`)")[1]
    assert all(f"- {v}:" in page for v in ("broken", "weakened", "untouched"))
    assert "insiders" not in load_skill(SKILL_OF["unexplained"])  # their filings are not shown
    line = next(p for p in load_team_prompt("catalyst").splitlines() if "`read_skill`" in p)
    for cause, page in SKILL_OF.items():
        named = rf"`{page}` for [a-z ]*\b{cause}\b" if cause != page else rf"`{page}`"
        assert re.search(named, line), cause


def test_no_skill_repeats_a_limit_that_can_change() -> None:
    # The months of cash are the only limit a page speaks about.
    assert not re.search(r"\d+ months of cash", " ".join(map(load_skill, SKILLS)))


async def test_a_busy_relay_costs_one_reservation_and_nothing_for_the_refusals(
    tmp_path: Path,
) -> None:
    request = httpx.Request("POST", "https://x")
    busy = openai.RateLimitError("busy", response=httpx.Response(429, request=request), body=None)
    slept: list[float] = []

    async def sleep(s: float) -> None:
        slept.append(s)

    inner = FakeLLMClient([uses(CASH, INDUSTRY, SKILL), busy, busy, catalyst.report()])
    deps = make_deps(tmp_path, PatientClient(inner, sleep=sleep))
    cards = await catalyst_cards(deps, catalyst.inputs())
    assert cards["AAA"].status == "ok"
    assert slept == [10, 20]
    calls = deps.records.read("agent_calls", SESSION)
    assert calls["status"].tolist() == ["ok", "ok"]
    # Two answers of 100 tokens in at $2 and 50 out at $10 a million.
    assert deps.ledger.session_spent(SESSION, "llm", "team") == pytest.approx(2 * 0.0007)


# ------------------------------------------------- chains: order and wording
@pytest.mark.parametrize(
    ("stage", "report", "part", "order"),
    [
        (
            "catalyst",
            CatalystReport,
            None,
            "timeline cause shorts_believed short_thesis lasting supply_reason supply capped",
        ),
        (
            "technical",
            TechnicalReport,
            "TechnicalView",
            "volatility breakout_day follow_through extension shape reason",
        ),
        ("social", SocialReport, None, "timing breadth argument stage origin summary"),
        (
            "portfolio",
            PlanReport,
            "NameDecision",
            "fuel pressure ignition demand supply room premortem route action",
        ),
        (
            "portfolio",
            PlanReport,
            "HoldingDecision",
            "owned_for pressure_left given_up action code",
        ),
        ("portfolio", PlanReport, "Step", "why verdict"),
        ("reviewer", ReviewReport, "MissReview", "known decided_by price kind"),
        ("reviewer", ReviewReport, None, "misses change"),
    ],
)
def test_the_answer_asks_for_the_steps_before_the_conclusion(
    tmp_path: Path, stage: Any, report: type[BaseModel], part: str | None, order: str
) -> None:
    deps = make_deps(tmp_path, FakeLLMClient([]))
    schema = request_for(deps, "p", Packet(stage, {"X.a": 1}), report).output_schema
    assert schema is not None
    props = list((schema["$defs"][part] if part else schema)["properties"])
    chain = order.split()
    assert [p for p in props if p in chain] == chain


def _choices(node: Any) -> Iterator[str]:
    if get_origin(node) is Literal:
        yield from (v for v in get_args(node) if isinstance(v, str))
        return
    for sub in get_args(node):
        yield from _choices(sub)


def answer_values(model: type[BaseModel], *skip: str) -> set[str]:
    return {
        v for n, f in model.model_fields.items() if n not in skip for v in _choices(f.annotation)
    }


@pytest.mark.parametrize(
    ("stage", "model", "field_out"),
    [
        ("catalyst", CatalystReport, ""),
        ("social", SocialReport, ""),
        ("portfolio", NameDecision, ""),
        ("portfolio", HoldingDecision, ""),
        ("reviewer", MissReview, ""),
        ("reviewer", ReviewReport, "limit"),
    ],
)
def test_a_prompt_explains_every_answer_the_format_allows(
    stage: Any, model: type[BaseModel], field_out: str
) -> None:
    text = load_team_prompt(stage)
    values = answer_values(model, field_out)
    assert values
    assert {v for v in values if not re.search(rf"\b{v}\b", text)} == set()


LOOSE = TeamMethodCfg(
    min_probability=0.07,
    max_against=2,
    need_route=False,
    fuel_si=0.16,
    fuel_loss=0.21,
    scarce_fee_pct=7,
    mention_jump=2.2,
    cash_low_months=8,
    volatility_calm=0.021,
    volatility_lively=0.071,
    volatility_wild=0.093,
    day_quiet=0.071,
    day_wild=0.31,
    follow_strong=1.31,
    follow_weak=0.81,
    follow_floor=0.93,
    extended=0.51,
)
OTHER = {
    "exits": TeamExitCfg(stop=0.27, trail=0.37, trail_arm=0.57, max_sessions=117),
    "sales": TeamSaleCfg(
        covered_share=0.33, blow_off_multiple=1.7, blow_off_rise=0.43, blow_off_sessions=6
    ),
    "score": TeamScoreCfg(horizon=119),
}
VALUES = {k: v for part in (LOOSE, *OTHER.values()) for k, v in part.model_dump().items()}


async def test_every_limit_a_prompt_names_arrives_with_the_value_in_force(tmp_path: Path) -> None:
    # An adopted change would otherwise be unknown to the agent that must use it.
    manager = Dutiful([reply({"names": [portfolio.name("X")], "holdings": []})])
    deps = make_deps(tmp_path / "a", manager, TODAY, method=LOOSE, **OTHER)
    await decide(deps, portfolio.world({"X": TODAY}))
    named = set(re.findall(r"limits\.(\w+)", load_team_prompt("portfolio")))
    facts = sent(manager.requests[0])["facts"]
    assert named >= {"horizon", *TeamExitCfg.model_fields, *TeamSaleCfg.model_fields}
    assert {n: facts.get(f"limits.{n}") for n in named} == {n: VALUES[n] for n in named}

    chart = Dutiful([reply({"names": []})])
    asked = TeamAgentsCfg(chart_by_script=False)
    deps = make_deps(tmp_path / "b", chart, TODAY, method=LOOSE, agents=asked, **OTHER)
    await technical_cards(deps, {"X": {"daily_volatility_60": 0.04}}, Desk())
    words = set(re.findall(r"`(?:limits\.)?(\w+)`", load_team_prompt("technical")))
    named = words & set(VALUES)
    facts = sent(chart.requests[0])["facts"]
    assert len(named) == 11
    assert {n: facts.get(f"limits.{n}") for n in named} == {n: VALUES[n] for n in named}


@pytest.mark.parametrize("stage", PROMPT_STAGES)
def test_no_prompt_repeats_a_number_of_the_config(stage: Any) -> None:
    # Review of 2026-12-23: the exits and the breakout stood there as numbers.
    fixed = r"\b126\b|-30%|\b[34]0% below|falls 30%|up 50%|at least 30%|three times|60-day|by half"
    assert re.findall(fixed, load_team_prompt(stage)) == []


@pytest.mark.parametrize("stage", ["catalyst", "social", "technical", "portfolio"])
def test_no_agent_is_told_that_lessons_come_from_losers(stage: Any) -> None:
    # Every lesson comes from a missed winner, so all of them argue for buying.
    line = next(p for p in load_team_prompt(stage).splitlines() if "`lessons`, when" in p)
    assert "winners the team missed; none comes from a loser it bought" in line


def test_every_skill_has_a_page_a_use_and_a_place_in_the_prompt() -> None:
    folder = files("squeeze_hunter.team") / "skills"
    assert sorted(p.name for p in folder.iterdir()) == sorted(f"{s}.md" for s in SKILLS)
    prompt = load_team_prompt("catalyst")
    for skill in SKILLS:
        text = (folder / f"{skill}.md").read_text(encoding="utf-8")
        assert "\nUse when" in text, skill
        assert "in this order:\n1. " in text, skill
        assert f"`{skill}`" in prompt, skill


# ------------------------------------------------------------- the verdicts
def test_a_number_that_is_not_one_is_neutral() -> None:
    names = ("daily_volatility_60", "breakout_day_return", "volume_ratio_since")
    facts = dict.fromkeys((*names, "close_to_60_day_high", "above_average_20"), NAN)
    assert set(technical_steps(facts, M).values()) == {"neutral"}
    assert fuel(NAN, NAN, M) == pressure(NAN, M) == demand(None, NAN, M) == "neutral"
    assert supply({"months_of_cash": NAN, "offerings_90d": None}, None, M) == "neutral"


@pytest.mark.parametrize(
    ("volume", "high", "verdict"),
    [
        (1.5, 0.999, "neutral"),  # enough volume, but no longer at the high
        (1.499, 1.2, "neutral"),
        (1.0, 0.97, "neutral"),  # neither fault is there yet
        (1.0, 0.9699, "against"),
        (0.999, 0.97, "against"),
    ],
)
def test_follow_through_needs_both_volume_and_price(
    volume: float, high: float, verdict: str
) -> None:
    facts = {"volume_ratio_since": volume, "close_to_60_day_high": high}
    assert technical_steps(facts, M)["follow_through"] == verdict


def test_borrowing_is_scarce_from_ten_percent() -> None:
    assert [pressure(f, M) for f in (None, 0.3, 9.99, 10.0)] == ["neutral"] * 3 + ["for"]


def test_mentions_count_from_three_times_usual() -> None:
    quiet = {"stage": "none", "origin": "unclear"}
    assert [demand(quiet, j, M) for j in (None, 2.99, 3.0)] == ["neutral", "neutral", "for"]
    assert demand({"stage": "early", "origin": "organic"}, None, M) == "neutral"


def test_the_shape_the_agent_saw_can_make_or_break_the_setup() -> None:
    lively = {"daily_volatility_60": 0.04, "breakout_day_return": 0.08}  # one for, one against
    one = Evidence(chart={"daily_volatility_60": 0.04})
    assert chart_setup(one, M) == "fair"
    assert chart_setup(replace(one, shape="for"), M) == "strong"
    assert chart_setup(Evidence(chart=lively, shape="against"), M) == "weak"
    assert chart_setup(Evidence(), M) is None


@pytest.mark.parametrize(
    ("changed", "against"),
    [
        ({}, []),
        ({"news": {"capped": True}}, ["room"]),  # a deal caps even a strong chart
        ({"news": {"supply": "yes"}}, ["supply"]),
        ({"news": {"lasting": "no"}}, ["ignition"]),
        ({"talk": {"stage": "euphoric", "origin": "organic"}}, ["demand"]),
        ({"talk": {"stage": "spreading", "origin": "coordinated"}}, ["demand"]),
        ({"months": 11.9}, ["supply"]),
        ({"offerings": 1}, ["supply"]),
    ],
)
def test_what_speaks_against_a_stock_reaches_the_right_step(
    changed: dict[str, Any], against: list[str]
) -> None:
    x = portfolio.world(
        {"X": TODAY}, catalyst={"X": portfolio.news("X", **changed.get("news", {}))}
    )
    if "talk" in changed:
        x = replace(x, social={"X": Card("social", "X", "ok", None, changed["talk"])})
    money = x.desk.results["cash_and_dilution"]["X"]
    money["months_of_cash"] = changed.get("months", 45.0)
    money["offerings_90d"] = changed.get("offerings", 0)
    steps = scripted_steps(evidence_for("X", x), M)
    assert [s for s in STEPS if steps[s] == "against"] == against


def test_tools_without_data_and_agents_without_an_answer_are_neutral() -> None:
    # §9: unknown is neutral, never against.
    nobody = {"X": Card("catalyst", "X", "failed")}
    x = portfolio.world({"X": TODAY}, catalyst=nobody, technical={}, desk=Desk(), fuel={})
    x = replace(x, social={"X": Card("social", "X", "rejected")})
    assert set(scripted_steps(evidence_for("X", x), M).values()) == {"neutral"}


async def test_silence_and_an_outage_are_told_apart_down_to_the_decision(tmp_path: Path) -> None:
    def quiet(why: str) -> dict[str, Card]:
        return {"X": Card("catalyst", "X", "no_data", None, {"why": why, "verdict": "neutral"})}

    stopped = []
    for i, why in enumerate(("nothing published", "source unavailable")):
        client = Dutiful([reply({"names": [portfolio.name("X")], "holdings": []})])
        d = await decide(
            make_deps(tmp_path / str(i), client, TODAY),
            portfolio.world({"X": TODAY}, catalyst=quiet(why)),
        )
        stopped.append(d.cards[0].payload["stopped_by"])
    assert stopped == [["no_route"], ["reason_unknown"]]


# ------------------------------------------------------------------ the rule
@pytest.mark.parametrize(
    ("start", "over", "probability", "buy"),
    [
        (0.07, {"ignition": "for"}, 0.10, True),  # exactly the bar
        (0.069, {"ignition": "for"}, 0.099, False),
        (0.13, {"supply": "against"}, 0.10, True),  # one objection is allowed
        (0.98, {"fuel": "for", "room": "for"}, 0.99, True),  # never certain
        (0.02, {"supply": "against"}, 0.01, False),  # never impossible
    ],
)
def test_three_points_a_step_and_ten_percent_to_buy(
    start: float, over: dict[str, Any], probability: float, buy: bool
) -> None:
    c = conclude(start, FOR_ALL | over, reason_known=True, capped=False, m=M)
    assert (c.probability, c.buy) == (probability, buy)


async def test_the_tool_and_the_script_agree_and_more_doubt_never_buys(tmp_path: Path) -> None:
    """The manager is told to follow `add_up`; the script decides by itself."""
    e = Evidence(
        start=0.09,
        si_pct=0.25,
        fee_pct=20.0,
        reason={
            "cause": "trial",
            "short_thesis": "broken",
            "lasting": "yes",
            "supply": "no",
            "capped": False,
        },
        talk={"stage": "spreading", "origin": "organic"},
        chart={"daily_volatility_60": 0.04, "breakout_day_return": 0.2},
    )
    assert scripted_steps(e, M) == dict.fromkeys(STEPS, "for") | {"supply": "neutral"}
    desk = Desk({"start_probability": {"X": {"start_probability": 0.09}}})
    box = Toolbox(["X"], desk, M, ("add_up",), reason_known={"X": True})
    rank = {"against": 0, "neutral": 1, "for": 2}
    bought: dict[tuple[str, ...], bool] = {}
    for own in itertools.product(rank, repeat=len(STEPS)):
        steps: dict[str, Any] = dict(zip(STEPS, own, strict=True))
        if steps["supply"] == "for":  # looser than the script
            continue
        said = await box.call("add_up", {"ticker": "X"} | steps)
        c = replay(replace(e, stricter=steps), M)
        assert (said["probability"], said["route"], said["action"] == "buy") == (
            c.probability,
            c.route,
            c.buy,
        )
        bought[own] = c.buy
    assert 0 < sum(bought.values()) < len(bought)
    for own, buy in bought.items():
        for i, v in enumerate(own):
            if v != "against":
                worse = (*own[:i], "against" if v == "neutral" else "neutral", *own[i + 1 :])
                assert buy or not bought[worse], (own, worse)


# ------------------------------------------------------------- the manager
async def test_short_places_go_to_the_highest_probabilities(tmp_path: Path) -> None:
    starts = {"AA": 0.15, "BB": 0.25, "CC": 0.20, "DD": 0.30}
    x = portfolio.world(dict.fromkeys(starts, TODAY), desk=portfolio.desk(starts, **starts))
    d, _ = await portfolio.run(tmp_path, x, [portfolio.name(t) for t in starts])
    assert [o.ticker for o in d.orders] == ["DD", "BB", "CC"]
    assert d.blocked == {"AA": ["daily_limit"]}


async def test_the_order_of_the_answer_does_not_decide_a_tie(tmp_path: Path) -> None:
    # §1: the same facts lead to the same decision.
    names = ["AA", "BB", "CC", "DD"]
    x = portfolio.world(dict.fromkeys(names, TODAY))
    one, _ = await portfolio.run(tmp_path / "a", x, [portfolio.name(t) for t in names])
    two, _ = await portfolio.run(tmp_path / "b", x, [portfolio.name(t) for t in names[::-1]])
    assert {o.ticker for o in one.orders} == {o.ticker for o in two.orders}


async def test_a_buy_must_name_its_route(tmp_path: Path) -> None:
    d, _ = await portfolio.run(
        tmp_path, portfolio.world({"X": TODAY}), [portfolio.name("X", route="none")]
    )
    p = d.cards[0].payload
    assert d.orders == []
    assert (p["action"], p["rule_action"], p["stopped_by"]) == ("skip", "buy", ["manager"])


async def test_the_manager_does_not_get_the_retold_headlines(tmp_path: Path) -> None:
    # Team design §5.3: it sees labels, numbers and a short summary.
    card = portfolio.news("X", timeline="2026-12-10 a.test: X wins approval")
    _, client = await portfolio.run(
        tmp_path, portfolio.world({"X": TODAY}, catalyst={"X": card}), [portfolio.name("X")]
    )
    facts = sent(client.requests[0])["facts"]
    assert facts["X.catalyst.summary"] == "s"
    assert "X.catalyst.timeline" not in facts


async def test_the_tool_and_the_order_follow_the_limits_in_force(tmp_path: Path) -> None:
    # With the shipped limits the same stock is a buy at 19% plus three points.
    strict = TeamMethodCfg(min_probability=0.25)
    neutral = portfolio.name("X", **dict.fromkeys(STEPS, "neutral"))
    client = Dutiful([reply({"names": [neutral], "holdings": []})])
    d = await decide(
        make_deps(tmp_path, client, TODAY, method=strict), portfolio.world({"X": TODAY})
    )
    said = [r for r in told(client.all[1]) if "action" in r]
    assert [(r["probability"], r["action"]) for r in said] == [(0.19, "skip")]
    assert d.cards[0].payload["stopped_by"] == said[0]["stopped_by"] == ["low_probability"]
    assert d.orders == []


@pytest.mark.parametrize(
    ("action", "half_sold", "sold"),
    [("trim", False, "trim"), ("exit", False, "exit"), ("exit", True, "exit")],
)
async def test_what_was_halved_can_still_be_sold(
    tmp_path: Path, action: str, half_sold: bool, sold: str
) -> None:
    sheet = portfolio.FACTS | {"open_reasons": ["shorts_covered"], "half_sold": half_sold}
    answer = [portfolio.held("H", action, "shorts_covered")]
    d, _ = await portfolio.run(tmp_path, portfolio.world({}, {"H": sheet}), holdings=answer)
    assert [(o.ticker, o.action, o.reason) for o in d.orders] == [("H", sold, "shorts_covered")]


def test_what_the_chart_agent_saw_reaches_the_manager() -> None:
    numbers = {"daily_volatility_60": 0.04, "breakout_day_return": 0.2}
    own: dict[str, Any] = {"breakout_day": "against"}
    payload = {"numbers": numbers, "steps": {"shape": "against"}, "stricter": own}
    seen = {"X": Card("technical", "X", "ok", None, payload)}
    e = evidence_for("X", portfolio.world({"X": TODAY}, technical=seen))
    assert (e.chart, e.shape, e.chart_stricter) == (numbers, "against", own)
    assert scripted_steps(e, M)["room"] == "against"  # by numbers alone it is `for`


async def test_only_the_first_answer_about_a_stock_counts(tmp_path: Path) -> None:
    x = portfolio.world(
        {"X": TODAY, "Y": TODAY}, {"H": portfolio.FACTS | {"open_reasons": ["offering_filed"]}}
    )
    names = [portfolio.name("X", "skip"), portfolio.name("X"), portfolio.name("Y")]
    sales = [portfolio.held("H", "hold"), portfolio.held("H", "exit", "offering_filed")]
    d, _ = await portfolio.run(tmp_path, x, [*names, portfolio.name("Y", "skip")], sales)
    assert [(o.ticker, o.action) for o in d.orders] == [("Y", "buy")]
    assert [c.ticker for c in d.cards] == ["X", "Y", "H"]


# -------------------------------------------------- reason: half of the sources
async def test_only_nothing_found_with_the_feed_down_is_an_outage(tmp_path: Path) -> None:
    script = [uses(CASH, INDUSTRY, SKILL), catalyst.report(cites=[])]
    down = catalyst.inputs(headlines={}, failed=frozenset({"AAA"}))
    deps = make_deps(tmp_path / "a", FakeLLMClient(script))
    found = (await catalyst_cards(deps, down))["AAA"]  # in the filing
    assert (found.status, found.payload["verdict"]) == ("ok", "for")

    nothing = catalyst.report(cause="unexplained", short_thesis="untouched")
    page = ("read_skill", {"name": "unexplained_volume"})
    card, _ = await ask_reason(tmp_path / "b", [uses(CASH, INDUSTRY, page), nothing])
    assert (card.status, card.payload["verdict"]) == ("ok", "against")


# ------------------------------------------------------------ social: timing
@pytest.mark.parametrize(
    ("breakout", "open_utc"),
    [
        (date(2026, 10, 30), datetime(2026, 10, 30, 13, 30, tzinfo=UTC)),  # summer time
        (date(2026, 11, 2), datetime(2026, 11, 2, 14, 30, tzinfo=UTC)),  # clocks went back
    ],
)
async def test_after_the_breakout_begins_at_the_new_york_open(
    tmp_path: Path, breakout: date, open_utc: datetime
) -> None:
    minutes = (-60, -1, 0, 1)
    posts = [
        social.post(i).model_copy(update={"created_at": open_utc + timedelta(minutes=m)})
        for i, m in enumerate(minutes, start=1)
    ]
    client = Dutiful([social.report()])
    x = social.inputs(["GME"], {"GME": posts}, breakout={"GME": breakout})
    await social_cards(make_deps(tmp_path, client), x)
    assert sent(client.requests[0])["facts"]["GME.posts_after_breakout"] == 2


async def test_the_most_discussed_posts_are_read_with_their_titles(tmp_path: Path) -> None:
    posts = [
        social.post(1, "same words", title="GME one").model_copy(update={"num_comments": 90}),
        social.post(2, "same words", title="GME two"),
        social.post(3, "same words", title="GME two"),
    ]
    client = Dutiful([social.report()])
    deps = make_deps(tmp_path, client, agents=TeamAgentsCfg(posts_per_name=2))
    await social_cards(deps, social.inputs(["GME"], {"GME": posts}))
    body = sent(client.requests[0])
    # One upvote and ninety comments go before three upvotes.
    assert body["posts"] == {"p1": "GME one same words", "p3": "GME two same words"}
    assert body["facts"]["GME.duplicate_share"] == 0.333  # a different title is a different post
    assert body["facts"]["GME.new_posts"] == 3


# --------------------------------------------------------- the start score
def flat_model(**weights: list[float]) -> StartModel:
    edges = {
        "daily_volatility_60": [0.03, 0.05, 0.07],
        "breakout_day_return": [0.09, 0.17, 0.27],
        "si_pct": [0.16, 0.19, 0.23],
        "as_traded_close": [9.0, 19.0, 39.0],
    }
    none = [0.0] * 4
    return StartModel(0.2, 500, "2026-06-18", edges, {k: weights.get(k, none) for k in FACTS})


KNOWN = {
    "daily_volatility_60": 0.04,
    "breakout_day_return": 0.2,
    "si_pct": 0.2,
    "as_traded_close": 10.0,
}


def test_the_score_adds_the_weight_of_each_quarter_to_the_base() -> None:
    two = math.log(2)
    m = flat_model(si_pct=[0.0, 0.0, two, 0.0], as_traded_close=[two, 0.0, 0.0, -two])
    # Odds of the base are 1:4; each weight doubles or halves them.
    assert m.probability(KNOWN | {"si_pct": 0.1}) == 0.2
    assert m.probability(KNOWN) == 0.333  # 2:4
    assert m.probability(KNOWN | {"as_traded_close": 5.0}) == 0.5  # 4:4
    assert m.probability(KNOWN | {"as_traded_close": 60.0}) == 0.2  # 1:4
    # A value on an edge belongs to the quarter above it, as in the fit.
    assert m.probability(KNOWN | {"si_pct": 0.19}) == 0.333
    assert m.probability(KNOWN | {"si_pct": 0.23}) == 0.2
    assert m.probability(KNOWN | {"si_pct": NAN}) is None


def test_the_fit_shrinks_each_quarter_towards_the_average() -> None:
    n = 400
    cases = pd.DataFrame(
        {
            "session": [date(2020, 1, 1) + timedelta(days=i) for i in range(n)],
            **{k: [float(i) for i in range(n)] for k in FACTS},
            "si_pct": [float(i % 100) for i in range(n)],
            "doubled": [i >= 300 for i in range(n)],  # the last hundred, and only they
        }
    )
    m = fit(cases)
    assert (m.base, m.cases, m.through) == (0.25, 400, "2021-02-03")
    assert m.edges["breakout_day_return"] == [99.75, 199.5, 299.25]
    # 40 average cases are mixed in: (100 + 10) / 140 on top, (0 + 10) / 140 below.
    top = math.log(110 / 30) - math.log(1 / 3)
    low = math.log(10 / 130) - math.log(1 / 3)
    assert m.weights["breakout_day_return"] == pytest.approx([low, low, low, top], abs=1e-4)
    assert m.weights["si_pct"] == pytest.approx([0.0] * 4, abs=1e-4)  # says nothing here


NOW = date(2026, 12, 14)


def past(n: int, doubled: int, session: date, value: float = 1.0) -> pd.DataFrame:
    """`n` cases whose facts are KNOWN times `value`; winners return +100%."""
    return pd.DataFrame(
        {
            "session": [session] * n,
            **{k: [v * value] * n for k, v in KNOWN.items()},
            "doubled": [i < doubled for i in range(n)],
            "scripted": [1.0 if i < doubled else -0.2 for i in range(n)],
        }
    )


def test_cases_like_this_one_are_counted_by_hand() -> None:
    old = date(2024, 5, 1)
    lib = pd.concat([past(60, 15, old), past(140, 1, old, 3.0)], ignore_index=True)
    out = similar_cases(lib, KNOWN, NOW)
    assert out == {
        "cases": 60,
        "succeeded": 0.25,
        "range_90": [0.17, 0.351],  # Wilson, z = 1.645
        "mean_return": 0.1,  # (15 x 1.0 - 45 x 0.2) / 60
        "median_return": -0.2,
        "all_breakouts_succeeded": 0.08,  # 16 of 200
    }
    # A case whose 126 sessions still run has no result to show.
    running = past(60, 60, NOW - timedelta(days=150))
    assert similar_cases(pd.concat([lib, running], ignore_index=True), KNOWN, NOW) == out
    assert similar_cases(lib.iloc[1:], KNOWN, NOW) is None  # 199 are too few


# --------------------------------------------------------------- the desk
D = sessions(200)
S = D[150]


def radar() -> pd.DataFrame:
    row = {
        "ticker": "AAA",
        "sic": 2834,
        "cik": 7,
        "si_pct": 0.2,
        "si_change": NAN,
        "si_age_days": (S - D[130]).days,
        "average_shares": True,
        "as_traded_close": 60.0,
    }
    peers = [row | {"ticker": t, "cik": 0} for t in ("P1", "P2", "P3")]
    return pd.DataFrame([row, *peers])


def fill(cache: ParquetCache, *, later: bool) -> None:
    """Fifty sessions after tonight are on disk as well when `later`."""
    n = 200 if later else 151
    closes = [10.0] * 146 + [12.0] * 5 + [90.0] * 49
    for t in ("AAA", "P1", "P2", "P3"):
        cache.write_partition(
            "bars",
            t,
            make_bars(closes[:n], volumes=[1e6] * 151 + [9e8] * 49)
            if later
            else make_bars(closes[:n]),
        )
    days = [D[120], D[130], *([D[160]] if later else [])]
    for i, day in enumerate(days):
        t = pd.DataFrame({"ticker": ["AAA"], "si_shares": [4e6 + 1e6 * i]})
        cache.write_partition("short_interest", day.isoformat(), t)
    for i in (149, 150, *([151] if later else [])):
        fee = pd.DataFrame({"ticker": ["AAA"], "fee_pct": [i / 10], "available": [NAN]})
        cache.write_partition(BORROW, D[i].isoformat(), fee)
        heat = pd.DataFrame({"ticker": ["AAA", "HHH"], "mentions": [i, 2 * i]})
        cache.write_partition(HEAT, D[i].isoformat(), heat)
    ends = [S - timedelta(days=370), S - timedelta(days=5), *([D[170]] if later else [])]
    for i, end in enumerate(ends):
        share = pd.DataFrame({"cik": [7], "name": ["A"], "end": [end], "shares": [10e6 + 1e6 * i]})
        cache.write_partition("shares", f"2024Q{i + 1}", share)
    old = pd.concat(
        [past(200, 20, S - timedelta(days=300)), *([past(90, 90, D[190])] if later else [])]
    )
    cache.write_partition("case_library", "all", old)


def desk_for(cache: ParquetCache, money: dict[str, Any], offerings: int | None = 0) -> Desk:
    facts = {"AAA": technical_facts(make_bars([10.0] * 146 + [12.0] * 5), S, D[146])}
    two = math.log(2)
    model = flat_model(as_traded_close=[two, 0.0, 0.0, -two])
    return build_desk(
        cache, CFG, model, radar(), ["AAA"], facts, money, {"AAA": offerings}, S, held=["HHH"]
    )


@pytest.mark.parametrize("later", [False, True])
def test_no_tool_knows_more_than_tonight(tmp_path: Path, later: bool) -> None:
    cache = ParquetCache(root=tmp_path)
    fill(cache, later=later)
    d = desk_for(cache, {"AAA": {"known": True, "months_of_cash": 20.0}})
    # The price people saw decides, not the one adjusted for later splits.
    assert d.get("start_probability", "AAA")["start_probability"] == 0.111  # 1:8
    assert d.get("similar_breakouts", "AAA")["succeeded"] == 0.333  # 20 of 60
    assert d.get("similar_breakouts", "AAA")["all_breakouts_succeeded"] == 0.1
    # Five million short, a million traded a day, twenty days since the report.
    assert d.get("short_pressure", "AAA") == {
        "si_pct": 0.2,
        "si_change": None,
        "report_age_days": (S - D[130]).days,
        "share_count": "quarterly average",
        "short_shares_change": 0.25,
        "shorts_loss_now": 0.2,
        "volume_since_report_vs_short": 4.0,
        "borrow_fee_pct": 15.0,
        "shares_to_borrow": None,
        "fee_change": 0.1,
    }
    assert d.get("cash_and_dilution", "AAA") == {
        "known": True,
        "months_of_cash": 20.0,
        "share_growth_1y": 0.1,
        "offerings_90d": 0,
    }
    assert d.get("industry_move", "AAA") == {
        "known": True,
        "similar_companies": 3,
        "their_median_return_5": 0.2,
        "own_return_5": 0.2,
    }
    mentions = {D[149].isoformat(): 298, D[150].isoformat(): 300}
    assert d.get("discussion_history", "HHH")["mentions_by_day"] == mentions  # held names too


def test_what_the_sec_did_not_answer_stays_unknown_on_the_desk(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    fill(cache, later=False)
    d = desk_for(cache, {}, offerings=None)
    got = d.get("cash_and_dilution", "AAA")
    assert (got["known"], got["offerings_90d"]) == (False, None)


async def test_one_company_without_an_answer_does_not_cost_the_others_theirs() -> None:
    class Sec:
        async def company_facts(self, cik: int) -> dict[str, Any] | None:
            if cik == 1:
                raise httpx.ConnectError("down")
            return None

    source: Any = Sec()
    out, silent = await money_results(source, {"AA": (1, 2834), "BB": (2, 2834)}, S)
    assert silent == ["AA"]  # named on the page; BB has filed nothing, which is no outage
    assert out == {"AA": {"known": False}, "BB": {"known": False}}


def test_a_share_count_of_zero_is_unknown_growth(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    for key, end, n in (("2025Q4", date(2025, 10, 30), 0), ("2026Q4", date(2026, 10, 30), 24e6)):
        row = pd.DataFrame({"cik": [7], "name": ["A"], "end": [end], "shares": [n]})
        cache.write_partition("shares", key, row)
    assert share_growth(cache, 7, date(2026, 12, 21), []) is None


def test_shorts_of_a_stock_that_did_not_trade_have_no_known_loss(tmp_path: Path) -> None:
    # Halted for the sixty sessions before the report, traded again since.
    cache = ParquetCache(root=tmp_path)
    report = pd.DataFrame({"ticker": ["AAA"], "si_shares": [1e6]})
    cache.write_partition("short_interest", D[70].isoformat(), report)
    bars = make_bars([10.0] * 100, volumes=[0.0] * 71 + [1e6] * 29)
    p = short_pressure(cache, "AAA", bars, D[70], D[99])
    assert (p["shorts_loss_now"], p["volume_since_report_vs_short"]) == (None, 29.0)


def test_a_young_stock_has_no_change_to_show(tmp_path: Path) -> None:
    # Its first report, its first day in the borrow file, peers a few days old.
    cache = ParquetCache(root=tmp_path)
    for day, t in ((D[60], "OLD"), (D[75], "AAA")):
        report = pd.DataFrame({"ticker": [t], "si_shares": [2e6]})
        cache.write_partition("short_interest", day.isoformat(), report)
    p = short_pressure(cache, "AAA", make_bars([10.0] * 80), D[75], D[79])
    assert (p["short_shares_change"], p["volume_since_report_vs_short"]) == (None, 2.0)

    for day, fee in ((D[77], NAN), (D[78], 4.0), (D[79], 7.0)):
        row = pd.DataFrame({"ticker": ["AAA"], "fee_pct": [fee], "available": [5.0]})
        cache.write_partition(BORROW, day.isoformat(), row)
    assert fee_history(cache, "AAA", D[79])["fee_change"] is None  # not a change from nothing
    first = pd.DataFrame({"ticker": ["NEW"], "fee_pct": [9.0], "available": [5.0]})
    cache.write_partition(BORROW, D[80].isoformat(), first)
    assert fee_history(cache, "NEW", D[80])["fee_change"] is None

    for t, n in (("P1", 40), ("P2", 6), ("P3", 5)):
        cache.write_partition("bars", t, make_bars([10.0] * (n - 1) + [11.0], start=D[80 - n]))
    peers = pd.DataFrame({"ticker": ["AAA", "P1", "P2", "P3"], "sic": [2834] * 4})
    # Five closes hold no move over five sessions, and two peers are too few.
    assert industry_move(cache, peers, "AAA", 0.2, D[79]) == {"known": False}
    cache.write_partition("bars", "P3", make_bars([10.0] * 79 + [12.0]))
    moved = industry_move(cache, peers, "AAA", 0.2, D[79])  # 10%, 10% and tonight's 20%
    assert (moved["similar_companies"], moved["their_median_return_5"]) == (3, 0.1)
    assert industry_move(cache, peers, "P1", 0.2, D[79])["known"] is False  # AAA has no bars


def test_nothing_is_divided_by_a_zero(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    for day, n in ((D[60], 0.0), (D[75], 2e6), (D[90], 0.0)):
        report = pd.DataFrame({"ticker": ["AAA"], "si_shares": [n]})
        cache.write_partition("short_interest", day.isoformat(), report)
    halted = make_bars([10.0] * 100, volumes=[1e6] * 70 + [0.0] * 30)
    p = short_pressure(cache, "AAA", halted, D[75], D[99])
    assert (p["short_shares_change"], p["shorts_loss_now"]) == (None, 0)
    none_short = short_pressure(cache, "AAA", halted, D[90], D[99])
    assert (none_short["short_shares_change"], none_short["volume_since_report_vs_short"]) == (
        -1.0,
        None,
    )
    assert price_on(halted, D[95], D[99]) == {"known": False}  # it has not traded since


def test_a_day_needs_twenty_sessions_before_it() -> None:
    bars = make_bars([10.0] * 18 + [8.0, 10.0] + [11.0] * 5, volumes=[1e6] * 20 + [3e6] * 5)
    assert price_on(bars, D[19], D[24]) == {"known": False}
    assert price_on(bars, D[20], D[24]) == {
        "known": True,
        "session": D[20].isoformat(),
        "return": 0.1,
        "volume_ratio": 3.0,
    }
    assert price_on(bars, D[24], D[24])["session"] == D[24].isoformat()  # tonight is over


# ---------------------------------------------------------- chart numbers
def test_every_number_of_a_chart_is_worked_out_by_hand() -> None:
    closes = [10.0] * 260
    closes[:8] = [50.0] * 8  # before the last 252 sessions
    closes[8] = 5.0
    closes[198] = 40.0  # before the last 60
    closes[199] = 16.0
    closes[239] = 25.0
    closes[240:] = [20.0] * 12 + [22.0, 20.0, 32.0] + [20.0] * 4 + [24.0]
    volumes = [1e6] * 254 + [3e6] + [1e6] * 4 + [5e6]
    days = sessions(260)
    f = technical_facts(make_bars(closes, volumes=volumes), days[259], days[254])
    assert f.pop("daily_volatility_60") is not None  # by itself below
    assert f == {
        "sessions_since_breakout": 5,
        "breakout_volume_ratio": 3.0,
        "breakout_day_return": 0.6,
        "volume_ratio_since": 1.6364,  # (4 x 1 + 5) / 5 against 1.1
        "close_to_60_day_high": 0.75,  # 24 / 32
        "return_5": -0.25,  # from 32
        "return_20": -0.04,  # from 25
        "return_60": 0.5,  # from 16
        "above_average_20": 0.1483,  # 24 / 20.9
        "range_position_252": 0.5429,  # 19 of the 35 from 5 to 40
        "up_volume_share_20": 0.3462,  # 9 of 26; a flat day is no up day
    }


def test_volatility_is_the_spread_of_the_last_sixty_daily_changes() -> None:
    closes = [5.0, 10.0]  # the first change, +100%, is the 61st from the end
    for i in range(60):
        closes.append(closes[-1] * (0.9 if i % 2 else 1.1))
    f = technical_facts(make_bars(closes), sessions(62)[-1], None)
    assert f["daily_volatility_60"] == 0.1008  # sqrt(60 x 0.1^2 / 59)


def test_a_chart_too_short_or_too_still_has_no_number() -> None:
    twenty = technical_facts(make_bars([10.0] * 20), D[19], None)
    assert (twenty["above_average_20"], twenty["return_20"]) == (0.0, None)
    assert (twenty["range_position_252"], twenty["up_volume_share_20"]) == (None, 0.0)
    never = technical_facts(make_bars([10.0] * 90, volumes=[0.0] * 90), D[89], None)
    assert set(never.values()) == {None}  # days without trading tell nothing
    assert technical_facts(make_bars([10.0] * 19), D[18], None)["above_average_20"] is None


def test_the_weekly_shape_takes_every_fifth_close_up_to_tonight() -> None:
    bars = make_bars([float(i) for i in range(1, 201)])
    shape = weekly_closes(bars, D[150])  # 151, 146, ... down to 26
    assert (len(shape), shape[0], shape[1], shape[-2:]) == (26, 17.2, 20.5, [96.7, 100.0])


def test_the_volume_since_the_breakout_leaves_the_breakout_out() -> None:
    bars = make_bars([10.0] * 70 + [12.0] * 9, volumes=[1e6] * 70 + [4e6] + [3e6] * 8)
    # 3 against (19 x 1 + 4) / 20 on the first day, against (18 x 1 + 4 + 3) / 20 on the second.
    two = technical_facts(bars, D[72], D[70])
    assert two["volume_ratio_since"] == pytest.approx((3 / 1.15 + 3 / 1.25) / 2, abs=1e-4)
    assert technical_facts(bars, D[70], D[70])["volume_ratio_since"] is None
    # Five sessions are looked at, whatever came after them.
    five = technical_facts(bars, D[75], D[70])["volume_ratio_since"]
    assert technical_facts(bars, D[78], D[70])["volume_ratio_since"] == five


# ---------------------------------------------------------------- reviewer
def missed(ticker: str, evidence: dict[str, Any] | None) -> Case:
    return Case(
        ticker,
        date(2026, 11, 25),
        bought=False,
        doubled=True,
        stopped_out=False,
        finished=False,
        multiple=2.3,
        scripted_return=1.1,
        decided_on=date(2026, 11, 30),
        stopped_by=["low_probability"],
        evidence=evidence,
    )


async def test_the_reviewer_gets_six_misses_the_rules_in_force_and_the_losers_kept_out(
    tmp_path: Path,
) -> None:
    answer = {
        "misses": [],
        "change": "none",
        **dict.fromkeys(("lesson_agent", "lesson_step", "lesson", "limit", "limit_value")),
    }
    client = FakeLLMClient([reply(answer)])
    known = asdict(Evidence(start=0.04, si_pct=0.17, stricter={"room": "against"}))
    cases = [missed(f"M{i}", known if i else None) for i in range(8)]
    kept_out = {"low_probability": StepRecord(8, 31, 20, 0.05, -0.18)}
    r = Reflection(cases, 1, 9, {}, kept_out, kept_out)
    lesson = {"agent": "social", "step": "stage", "text": "look twice", "event": "lesson"}
    method = M.model_copy(update={"fuel_si": 0.16})
    report, status = await review_misses(make_deps(tmp_path, client), cases, r, method, [lesson])
    assert (status, report is not None) == ("ok", True)
    request = client.requests[0]
    facts = sent(request)["facts"]
    assert request.tools == []
    assert facts["misses"] == [f"M{i}" for i in range(6)]
    assert "M6.miss" not in facts
    assert (facts["breakouts_that_succeeded"], facts["of_these_bought"]) == (9, 1)
    # A loser kept out stands beside every winner missed.
    assert facts["step_records.low_probability"]["dodged"] == 31
    assert facts["limits"]["fuel_si"] == 0.16
    one = facts["M1.miss"]
    # Fuel under the learned limit, minus the manager's own doubt about room.
    assert (one["verdicts"]["fuel"], one["verdicts"]["room"]) == ("for", "against")
    assert one["probability"] == 0.04
    assert one["sessions_until_double"] == 2  # Thanksgiving and a weekend lie between
    assert facts["M0.miss"]["evidence"] == "not judged by the agents"
    assert facts["lessons"] == [{"agent": "social", "step": "stage", "text": "look twice"}]
