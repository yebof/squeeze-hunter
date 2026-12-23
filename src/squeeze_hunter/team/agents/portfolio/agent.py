"""The portfolio manager: walks six steps for every candidate, then a script
applies the rule (spec 2026-12-22 reasoning §4.4). The manager may be stricter
than the script, never looser."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.agents.call import (
    NOTHING_PUBLISHED,
    AgentDeps,
    CallStatus,
    Card,
    Packet,
    Short,
    Step,
    Text,
    call_agent,
    load_team_prompt,
)
from squeeze_hunter.team.book import Order
from squeeze_hunter.team.desk import Desk
from squeeze_hunter.team.limits import LimitContext, choose, free_places
from squeeze_hunter.team.method import (
    STEPS,
    Evidence,
    Verdict,
    is_capped,
    limit_facts,
    reason_known,
    replay,
    scripted_steps,
    stricter,
    success_facts,
)
from squeeze_hunter.team.toolbox import Toolbox

TOOLS = (
    "start_probability",
    "short_pressure",
    "cash_and_dilution",
    "similar_breakouts",
    "add_up",
    "calculate",
)
MUST = ("start_probability", "short_pressure", "cash_and_dilution", "add_up")
MANAGER = "manager"  # stopped by the manager alone, against the rule
_SHOWN = ("open_reasons", "offering_priced_on", "short_shares_as_of")
_LONG = ("why", "timeline", "numbers", "stricter")  # not for the next agent
_REASON = ("cause", "short_thesis", "lasting", "supply", "capped")


class NameDecision(BaseModel):
    """The chain in the order it has to be written."""

    model_config = ConfigDict(extra="forbid")

    ticker: str
    fuel: Step
    pressure: Step
    ignition: Step
    demand: Step
    supply: Step
    room: Step
    premortem: Text
    route: Literal["squeeze", "rerating", "none"]
    action: Literal["buy", "skip"]
    reason: Text
    counter_argument: Text
    cites: list[str]


class HoldingDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticker: str
    owned_for: Short
    pressure_left: Short
    given_up: Short
    action: Literal["hold", "trim", "exit"]
    code: Literal["none", "offering_filed", "shorts_covered", "blow_off"]
    reason: Text
    cites: list[str]


class PlanReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    names: list[NameDecision]
    holdings: list[HoldingDecision]


@dataclass(frozen=True)
class DecisionInput:
    candidates: pd.DataFrame  # radar rows
    catalyst: Mapping[str, Card]
    social: Mapping[str, Card]
    technical: Mapping[str, Card]
    fuel: Mapping[str, Mapping[str, Any]]
    holdings: Mapping[str, Mapping[str, Any]]  # only those with an open reason to sell
    limits: LimitContext
    desk: Desk = field(default_factory=Desk)
    lessons: Sequence[str] = ()


@dataclass(frozen=True)
class Decision:
    status: CallStatus
    orders: list[Order] = field(default_factory=list)
    blocked: dict[str, list[str]] = field(default_factory=dict)  # wanted but not allowed
    cards: list[Card] = field(default_factory=list)


# --------------------------------------------------------- what the script says
def evidence_for(ticker: str, x: DecisionInput) -> Evidence:
    short = x.desk.get("short_pressure", ticker)
    reason, talk, chart = (c.get(ticker) for c in (x.catalyst, x.social, x.technical))
    ok = reason is not None and reason.status == "ok"  # an outage opens no route
    seen = chart is not None and chart.status == "ok"
    return Evidence(
        start=x.desk.get("start_probability", ticker).get("start_probability"),
        si_pct=short.get("si_pct"),
        shorts_loss=short.get("shorts_loss_now"),
        fee_pct=short.get("borrow_fee_pct"),
        mention_jump=x.fuel.get(ticker, {}).get("mention_jump"),
        money=x.desk.get("cash_and_dilution", ticker),
        reason={k: reason.payload[k] for k in _REASON} if reason is not None and ok else None,
        silent=reason is not None and reason.payload.get("why") == NOTHING_PUBLISHED,
        talk={k: talk.payload[k] for k in ("stage", "origin")}
        if talk is not None and talk.status == "ok"
        else None,
        chart=chart.payload["numbers"] if chart is not None and seen else None,
        shape=chart.payload["steps"]["shape"] if chart is not None and seen else "neutral",
        chart_stricter=chart.payload["stricter"] if chart is not None and seen else {},
    )


# --------------------------------------------------------------------- packet
def _view(card: Card | None) -> dict[str, Any]:
    if card is None:
        return {"status": "no_data"}
    return {"status": card.status} | {
        k: v
        for k, v in card.payload.items()
        if k not in _LONG or (k == "why" and isinstance(v, str))  # why there is no card
    }


def _packet(
    x: DecisionInput, scripted: Mapping[str, Mapping[str, Verdict]], cfg: TeamCfg
) -> Packet:
    names, m = list(scripted), cfg.method
    facts: dict[str, Any] = {
        "candidates": names,
        "holdings": list(x.holdings),
        "free_places": free_places(x.limits),
        **limit_facts(m, "min_probability", "max_against", "need_route", "fuel_si", "fuel_loss"),
        **limit_facts(m, "scarce_fee_pct", "mention_jump", "cash_low_months"),
        **success_facts(cfg),
        **limit_facts(cfg.exits),
        **limit_facts(cfg.sales),
    }
    if x.lessons:
        facts["lessons"] = list(x.lessons)

    def add(prefix: str, values: Mapping[str, Any]) -> None:
        facts.update({f"{prefix}.{k}": v for k, v in values.items()})

    for t in names:
        add(f"{t}.verdict", scripted[t])
        add(f"{t}.fact", x.fuel.get(t, {}))
        add(f"{t}.catalyst", _view(x.catalyst.get(t)))
    for t, sheet in x.holdings.items():
        add(f"{t}.held", sheet)
    for t in [*names, *x.holdings]:
        add(f"{t}.technical", _view(x.technical.get(t)))
        add(f"{t}.social", _view(x.social.get(t)))
    return Packet("portfolio", facts)


# -------------------------------------------------------------------- answers
def _missing(d: NameDecision, x: DecisionInput) -> str | None:
    """What a buy needs beyond the hard limits."""
    card = x.technical.get(d.ticker)
    if card is None or card.status != "ok":
        return "no_technical_card"
    if x.fuel.get(d.ticker, {}).get("offerings_90d") is None:
        return "no_fuel_sheet"
    return None if d.counter_argument.strip() else "no_counter_argument"


def _name_card(
    d: NameDecision, e: Evidence, scripted: Mapping[str, Verdict], deps: AgentDeps
) -> Card:
    own = {n: getattr(d, n).verdict for n in STEPS}
    full = replace(
        e, stricter={n: v for n, v in own.items() if stricter(v, scripted[n]) != scripted[n]}
    )
    end, rule = replay(full, deps.cfg.method), replay(e, deps.cfg.method)
    routed = d.route != "none" or not deps.cfg.method.need_route
    buy = end.buy and d.action == "buy" and routed
    payload = {
        "steps": {n: stricter(scripted[n], own[n]) for n in STEPS},
        "why": {n: getattr(d, n).why for n in STEPS},
        "premortem": d.premortem,
        "route": end.route,
        "start": e.start,
        "action": "buy" if buy else "skip",
        "rule_action": "buy" if rule.buy else "skip",
        "stopped_by": end.stopped_by or ([] if buy else [MANAGER]),
        "reason": d.reason,
        "counter_argument": d.counter_argument,
        "evidence": asdict(full),
    }
    return Card("portfolio", d.ticker, "ok", end.probability, payload, d.cites)


def _sale(d: HoldingDecision, facts: Mapping[str, Any]) -> Literal["trim", "exit"] | None:
    """The sale this decision allows: a script must have confirmed its reason."""
    if d.action == "hold" or d.code not in facts["open_reasons"]:
        return None
    if d.code == "blow_off":
        return "trim"  # half at most
    if d.action == "trim" and facts["half_sold"]:
        return None  # only once
    return d.action


async def decide(deps: AgentDeps, x: DecisionInput) -> Decision:
    names = [str(t) for t in x.candidates["ticker"]] if not x.candidates.empty else []
    if not names and not x.holdings:
        return Decision("ok")
    evidence = {t: evidence_for(t, x) for t in names}
    scripted = {t: scripted_steps(e, deps.cfg.method) for t, e in evidence.items()}
    box = Toolbox(
        names,
        x.desk,
        deps.cfg.method,
        TOOLS if names else ("calculate",),
        MUST if names else (),
        reason_known={t: reason_known(e) for t, e in evidence.items()},
        capped={t for t, e in evidence.items() if is_capped(e)},
    )
    report, status = await call_agent(
        deps,
        load_team_prompt("portfolio"),
        _packet(x, scripted, deps.cfg),
        PlanReport,
        tools=box,
    )
    if report is None:
        return Decision(status, cards=[Card("portfolio", t, status) for t in names])
    first: dict[str, NameDecision] = {}
    for d in report.names:
        if d.ticker in names:
            first.setdefault(d.ticker, d)
    cards = [_name_card(d, evidence[t], scripted[t], deps) for t, d in first.items()]
    # Equal ones in the order of the radar, not in that of the answer.
    wanted = sorted(
        (c for c in cards if c.payload["action"] == "buy"),
        key=lambda c: (-(c.p_double or 0), names.index(c.ticker)),
    )
    blocked = {c.ticker: [why] for c in wanted if (why := _missing(first[c.ticker], x)) is not None}
    buys, refused = choose(
        [c.ticker for c in wanted if c.ticker not in blocked], x.candidates, x.limits
    )
    held: dict[str, HoldingDecision] = {}
    for h in report.holdings:
        if h.ticker in x.holdings:
            held.setdefault(h.ticker, h)
    # Stored too, without a probability, and with the facts that were shown: none
    # of them is asked about again.
    cards += [
        Card(
            "portfolio",
            t,
            "ok",
            None,
            h.model_dump(exclude={"ticker", "cites"})
            | {"shown": {k: x.holdings[t].get(k) for k in _SHOWN}},
            h.cites,
        )
        for t, h in held.items()
    ]
    sales = [
        Order(x.limits.session, t, sale, h.code)
        for t, h in held.items()
        if (sale := _sale(h, x.holdings[t])) is not None
    ]
    return Decision("ok", [*sales, *buys], blocked | refused, cards)
