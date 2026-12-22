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
    Text,
    call_agent,
    load_team_prompt,
)
from squeeze_hunter.team.book import Order
from squeeze_hunter.team.limits import LimitContext, choose, free_places
from squeeze_hunter.team.score import BASE_RATE

_SHOWN = ("open_reasons", "offering_priced_on", "short_shares_as_of")


class NameDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticker: str
    action: Literal["buy", "skip"]
    p_double: float = Field(ge=0, le=1)
    reason: Text
    counter_argument: Text
    cites: list[str]


class HoldingDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticker: str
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


@dataclass(frozen=True)
class Decision:
    status: CallStatus
    orders: list[Order] = field(default_factory=list)
    blocked: dict[str, list[str]] = field(default_factory=dict)  # wanted but not allowed
    cards: list[Card] = field(default_factory=list)


def _view(card: Card | None) -> dict[str, Any]:
    if card is None:
        return {"status": "no_data"}
    out: dict[str, Any] = {"status": card.status} | card.payload
    return out if card.p_double is None else out | {"p_double": card.p_double}


def _packet(x: DecisionInput) -> Packet:
    names = [str(t) for t in x.candidates["ticker"]] if not x.candidates.empty else []
    facts: dict[str, Any] = {
        "candidates": names,
        "holdings": list(x.holdings),
        "free_places": free_places(x.limits),
        "base_rate": BASE_RATE,
    }

    def add(prefix: str, values: Mapping[str, Any]) -> None:
        facts.update({f"{prefix}.{k}": v for k, v in values.items()})

    for t in names:
        add(f"{t}.fuel", x.fuel.get(t, {}))
        add(f"{t}.catalyst", _view(x.catalyst.get(t)))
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
    """The sale this decision allows: a script must have confirmed its reason."""
    if d.action == "hold" or d.code not in facts["open_reasons"]:
        return None
    if d.code == "blow_off":
        return "trim"  # half at most
    if d.action == "trim" and facts["half_sold"]:
        return None  # only once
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
    buys, refused = choose(
        [d.ticker for d in wanted if d.ticker not in blocked], x.candidates, x.limits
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
