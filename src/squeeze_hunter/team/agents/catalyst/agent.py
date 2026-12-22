"""The breakout-reason agent: one call per candidate that has a headline or a
filing to read (spec 2026-12-22 §5.3)."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from squeeze_hunter.team.agents.call import (
    NOTHING_PUBLISHED,
    AgentDeps,
    Card,
    Packet,
    Short,
    Text,
    call_agent,
    load_team_prompt,
)
from squeeze_hunter.team.desk import Desk
from squeeze_hunter.team.method import ignition
from squeeze_hunter.team.toolbox import Toolbox

UNAVAILABLE = "source unavailable"
TOOLS = ("cash_and_dilution", "industry_move", "price_on", "read_skill", "calculate")
MUST = ("cash_and_dilution", "industry_move")


class CatalystReport(BaseModel):
    """The chain in the order it has to be written."""

    model_config = ConfigDict(extra="forbid")

    timeline: Short
    cause: Literal[
        "earnings",
        "business",
        "trial",
        "deal",
        "financing",
        "holder",
        "sector",
        "unexplained",
    ]
    shorts_believed: Short
    short_thesis: Literal["broken", "weakened", "untouched"]
    lasting: Literal["yes", "no", "unclear"]
    supply_reason: Short
    supply: Literal["yes", "no", "unclear"]
    capped: bool
    summary: Text
    cites: list[str]


@dataclass(frozen=True)
class CatalystInput:
    facts: Mapping[str, Mapping[str, Any]]  # by ticker: the breakout in numbers
    filings: Mapping[str, Sequence[str] | None]  # None: the SEC did not answer
    headlines: Mapping[str, Mapping[str, str]]  # id -> text
    failed: Set[str]  # names whose headline feed did not answer
    desk: Desk = field(default_factory=Desk)
    lessons: Sequence[str] = ()


def _packet(ticker: str, x: CatalystInput) -> Packet:
    facts = {f"{ticker}.{k}": v for k, v in x.facts[ticker].items()}
    filings = x.filings.get(ticker)
    facts |= {f"{ticker}.filing_{i}": f for i, f in enumerate(filings or [], start=1)}
    if filings is None:
        facts[f"{ticker}.filings"] = "unknown: the SEC did not answer"
    if ticker in x.failed:
        facts[f"{ticker}.headlines"] = "unknown: the feed did not answer"
    if x.lessons:
        facts["lessons"] = list(x.lessons)
    return Packet("catalyst", facts, headlines=dict(x.headlines.get(ticker, {})))


async def catalyst_cards(deps: AgentDeps, x: CatalystInput) -> dict[str, Card]:
    """Every name gets a card. Silence is a finding of its own; a source that
    did not answer is not silence."""
    prompt = load_team_prompt("catalyst")

    async def one(ticker: str) -> Card:
        if not x.filings.get(ticker) and not x.headlines.get(ticker):
            unknown = ticker in x.failed or x.filings.get(ticker) is None
            why = UNAVAILABLE if unknown else NOTHING_PUBLISHED
            verdict = "neutral" if unknown else "against"  # silence explains nothing
            return Card("catalyst", ticker, "no_data", payload={"why": why, "verdict": verdict})
        box = Toolbox([ticker], x.desk, deps.cfg.method, TOOLS, MUST, need_skill=True)
        report, status = await call_agent(
            deps, prompt, _packet(ticker, x), CatalystReport, tools=box
        )
        if report is None:
            return Card("catalyst", ticker, status)
        if ticker in x.failed and report.cause == "unexplained":
            # Half of the sources were down: that it found nothing says nothing.
            return Card(
                "catalyst", ticker, "no_data", payload={"why": UNAVAILABLE, "verdict": "neutral"}
            )
        payload = report.model_dump(exclude={"cites"})
        payload["verdict"] = ignition(payload)
        return Card("catalyst", ticker, "ok", None, payload, report.cites)

    cards = await asyncio.gather(*map(one, x.facts))
    return {c.ticker: c for c in cards}
