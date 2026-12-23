"""The technical card: drawn by the script, or by one call over its numbers.

In the blind test of 2026-12-22 (335 cases, three models) the agent agreed with
the script on nine charts of ten and ranked the winners no better. So the script
draws the card, and the agent is asked only where `chart_by_script` is off."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from squeeze_hunter.team.agents.call import (
    AgentDeps,
    Card,
    Packet,
    Step,
    Text,
    call_agent,
    load_team_prompt,
)
from squeeze_hunter.team.agents.technical.facts import Facts
from squeeze_hunter.team.desk import Desk
from squeeze_hunter.team.method import (
    Verdict,
    limit_facts,
    room,
    setup_of,
    stricter,
    success_facts,
    technical_steps,
)
from squeeze_hunter.team.toolbox import Toolbox

TOOLS = ("similar_breakouts", "start_probability", "price_on", "calculate")
MUST = ("similar_breakouts",)


class TechnicalView(BaseModel):
    """The chain in the order it has to be written."""

    model_config = ConfigDict(extra="forbid")

    ticker: str
    volatility: Step
    breakout_day: Step
    follow_through: Step
    extension: Step
    shape: Step
    reason: Text
    cites: list[str]


class TechnicalReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    names: list[TechnicalView]


async def technical_cards(
    deps: AgentDeps,
    facts: Mapping[str, Facts],
    desk: Desk,
    *,
    closes: Mapping[str, Sequence[float]] | None = None,
    lessons: Sequence[str] = (),
) -> dict[str, Card]:
    """Every name gets a card; one the answer leaves out is `failed`. A verdict
    that follows from a number is the script's, unless the agent is stricter."""
    if not facts:
        return {}
    method = deps.cfg.method
    scripted = {t: technical_steps(values, method) for t, values in facts.items()}
    if deps.cfg.agents.chart_by_script:
        return {t: _scripted_card(t, scripted[t], facts[t]) for t in facts}
    keyed: dict[str, Any] = success_facts(deps.cfg) | limit_facts(
        method,
        "volatility_calm",
        "volatility_lively",
        "volatility_wild",
        "day_quiet",
        "day_wild",
        "follow_strong",
        "follow_weak",
        "follow_floor",
        "extended",
    )
    if lessons:
        keyed["lessons"] = list(lessons)
    for t, values in facts.items():
        keyed |= {f"{t}.{k}": v for k, v in values.items()}
        keyed |= {f"{t}.verdict.{k}": v for k, v in scripted[t].items()}
        if closes is not None and t in closes:
            keyed[f"{t}.weekly_closes"] = list(closes[t])
    report, status = await call_agent(
        deps,
        load_team_prompt("technical"),
        Packet("technical", keyed),
        TechnicalReport,
        tools=Toolbox(list(facts), desk, method, TOOLS, MUST),
    )
    if report is None:
        return {t: Card("technical", t, status) for t in facts}
    out: dict[str, Card] = {}
    for view in report.names:
        if view.ticker in facts and view.ticker not in out:
            out[view.ticker] = _card(view, scripted[view.ticker], facts[view.ticker])
    return {t: out.get(t, Card("technical", t, "failed")) for t in facts}


def _scripted_card(ticker: str, steps: Mapping[str, Verdict], numbers: Facts) -> Card:
    """`shape` needs an eye, so the script has no view of it."""
    setup = setup_of(steps)
    payload = {
        "steps": {**steps, "shape": "neutral"},
        "stricter": {},
        "why": {},
        "setup": setup,
        "reason": "",
        "numbers": numbers,
        "verdict": room(setup, capped=False),
    }
    return Card("technical", ticker, "ok", None, payload)


def _card(view: TechnicalView, scripted: Mapping[str, Verdict], numbers: Facts) -> Card:
    own: dict[str, Verdict] = {k: getattr(view, k).verdict for k in scripted}
    steps = {k: stricter(v, own[k]) for k, v in scripted.items()} | {"shape": view.shape.verdict}
    setup = setup_of(steps)
    payload = {
        "steps": steps,
        "stricter": {k: v for k, v in own.items() if steps[k] != scripted[k]},
        "why": {k: getattr(view, k).why for k in steps},
        "setup": setup,
        "reason": view.reason,
        "numbers": numbers,
        "verdict": room(setup, capped=False),
    }
    return Card("technical", view.ticker, "ok", None, payload, view.cites)
