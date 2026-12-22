"""The portfolio manager: one call that sees everything, then scripts decide
what of its answer is allowed (spec 2026-12-22 §5.3, §5.4)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from squeeze_hunter.budget.ledger import Reservation
from squeeze_hunter.team.agents.call import (
    AgentDeps,
    CallStatus,
    Card,
    Packet,
    call_agent,
    load_team_prompt,
)
from squeeze_hunter.team.book import Order
from squeeze_hunter.team.limits import LimitContext, blocks, choose

_COVERED = 0.7  # short interest left, against the day of the purchase
_BLOW_OFF = 1.5  # a rise worth the name


class NameDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticker: str
    action: Literal["buy", "skip"]
    p_double: float = Field(ge=0, le=1)
    reason: str = Field(max_length=800)
    counter_argument: str = Field(max_length=800)
    wrong_if: str = Field(max_length=500)
    cites: list[str]


class HoldingDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticker: str
    action: Literal["hold", "trim", "exit"]
    code: Literal["none", "offering_filed", "shorts_covered", "story_broken", "blow_off"]
    reason: str = Field(max_length=800)
    cites: list[str]


class PlanReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    names: list[NameDecision]
    holdings: list[HoldingDecision]


@dataclass(frozen=True)
class DecisionInput:
    radar: pd.DataFrame  # the shown rows that are not held
    social: Mapping[str, Card]
    technical: Mapping[str, Card]
    fuel: Mapping[str, Mapping[str, Any]]
    holdings: Mapping[str, Mapping[str, Any]]
    base_rate: Mapping[str, float]
    scores: Mapping[str, str]
    limits: LimitContext


@dataclass(frozen=True)
class Decision:
    status: CallStatus
    orders: list[Order] = field(default_factory=list)
    blocked: dict[str, list[str]] = field(default_factory=dict)  # wanted but not allowed
    cards: list[Card] = field(default_factory=list)
    holdings: list[HoldingDecision] = field(default_factory=list)


def _view(card: Card | None) -> dict[str, Any]:
    if card is None:
        return {"status": "no_data"}
    out: dict[str, Any] = {"status": card.status} | card.payload
    return out if card.p_double is None else out | {"p_double": card.p_double}


def _packet(x: DecisionInput) -> Packet:
    facts: dict[str, Any] = dict(x.scores)
    names = [str(t) for t in x.radar["ticker"]] if not x.radar.empty else []
    facts["candidates"], facts["holdings"] = names, list(x.holdings)

    def add(prefix: str, values: Mapping[str, Any]) -> None:
        facts.update({f"{prefix}.{k}": v for k, v in values.items()})

    for (_, row), t in zip(x.radar.iterrows(), names, strict=True):
        facts[f"{t}.base_rate"] = x.base_rate[t]
        facts[f"{t}.blocked"] = blocks(row, x.limits)
        add(f"{t}.fuel", x.fuel.get(t, {}))
    for t, sheet in x.holdings.items():
        add(f"{t}.held", sheet)
    for t in [*names, *x.holdings]:
        add(f"{t}.technical", _view(x.technical.get(t)))
        add(f"{t}.social", _view(x.social.get(t)))
    return Packet("portfolio", facts)


def _missing(d: NameDecision, x: DecisionInput) -> str | None:
    """What a buy needs beyond the hard limits."""
    card = x.technical.get(d.ticker)
    if card is None or card.status != "ok":
        return "no_technical_card"
    if x.fuel.get(d.ticker, {}).get("offerings_90d") is None:
        return "no_fuel_sheet"
    return None if d.counter_argument.strip() else "no_counter_argument"


def _sale(d: HoldingDecision, facts: Mapping[str, Any]) -> Literal["trim", "exit"] | None:
    """The sale this decision allows, checked against the facts."""
    if d.action == "hold" or d.code == "none":
        return None
    if d.code == "offering_filed":
        return d.action if (facts.get("offerings_since_entry") or 0) > 0 else None
    if d.code == "shorts_covered":
        then, now = facts.get("si_pct_at_entry"), facts.get("si_pct_now")
        known = then is not None and now is not None
        return d.action if known and now <= then * _COVERED else None
    if d.code == "blow_off":
        return "trim" if facts["multiple"] >= _BLOW_OFF else None
    return d.action


async def decide(
    deps: AgentDeps, x: DecisionInput, *, reservation: Reservation | None = None
) -> Decision:
    packet = _packet(x)
    names: list[str] = packet.facts["candidates"]
    if not names and not x.holdings:
        return Decision("ok")
    report, status = await call_agent(
        deps, load_team_prompt("portfolio"), packet, PlanReport, reservation=reservation
    )
    if report is None:
        return Decision(status, cards=[Card("portfolio", t, status) for t in names])
    first: dict[str, NameDecision] = {}
    for d in report.names:
        if d.ticker in names:
            first.setdefault(d.ticker, d)
    cards = [
        Card(
            "portfolio",
            t,
            "ok",
            d.p_double,
            d.model_dump(exclude={"ticker", "p_double", "cites"}),
            d.cites,
        )
        for t, d in first.items()
    ]
    wanted = sorted((d for d in first.values() if d.action == "buy"), key=lambda d: -d.p_double)
    blocked = {d.ticker: [why] for d in wanted if (why := _missing(d, x)) is not None}
    buys, refused = choose([d.ticker for d in wanted if d.ticker not in blocked], x.radar, x.limits)
    session = x.limits.session
    sales: dict[str, Order] = {}
    for h in report.holdings:
        if h.ticker in x.holdings and h.ticker not in sales:
            sale = _sale(h, x.holdings[h.ticker])
            if sale is not None:
                sales[h.ticker] = Order(session, h.ticker, sale, h.code)
    return Decision("ok", [*sales.values(), *buys], blocked | refused, cards, report.holdings)
