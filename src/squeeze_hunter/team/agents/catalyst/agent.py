"""The breakout-reason agent: one call per candidate that has a headline or a
filing to read (spec 2026-12-22 §5.3)."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from squeeze_hunter.team.agents.call import (
    AgentDeps,
    Card,
    Packet,
    Text,
    call_agent,
    load_team_prompt,
)
from squeeze_hunter.team.score import BASE_RATE


class CatalystReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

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
    lasting: Literal["yes", "no", "unclear"]
    capped: bool
    summary: Text
    p_double: float = Field(ge=0, le=1)
    cites: list[str]


@dataclass(frozen=True)
class CatalystInput:
    facts: Mapping[str, Mapping[str, Any]]  # by ticker: the breakout in numbers
    filings: Mapping[str, Sequence[str] | None]  # None: the SEC did not answer
    headlines: Mapping[str, Mapping[str, str]]  # id -> text
    failed: Set[str]  # names whose headline feed did not answer


def _packet(ticker: str, x: CatalystInput) -> Packet:
    facts = {f"{ticker}.{k}": v for k, v in x.facts[ticker].items()}
    filings = x.filings.get(ticker)
    facts |= {f"{ticker}.filing_{i}": f for i, f in enumerate(filings or [], start=1)}
    if filings is None:
        facts[f"{ticker}.filings"] = "unknown: the SEC did not answer"
    if ticker in x.failed:
        facts[f"{ticker}.headlines"] = "unknown: the feed did not answer"
    facts[f"{ticker}.base_rate"] = BASE_RATE
    return Packet("catalyst", facts, headlines=dict(x.headlines.get(ticker, {})))


async def catalyst_cards(deps: AgentDeps, x: CatalystInput) -> dict[str, Card]:
    """Every name gets a card. Silence is a finding of its own; a source that
    did not answer is not silence."""
    prompt = load_team_prompt("catalyst")

    async def one(ticker: str) -> Card:
        if not x.filings.get(ticker) and not x.headlines.get(ticker):
            unknown = ticker in x.failed or x.filings.get(ticker) is None
            why = "source unavailable" if unknown else "nothing published"
            return Card("catalyst", ticker, "no_data", payload={"why": why})
        report, status = await call_agent(deps, prompt, _packet(ticker, x), CatalystReport)
        if report is None:
            return Card("catalyst", ticker, status)
        payload = report.model_dump(exclude={"p_double", "cites"})
        return Card("catalyst", ticker, "ok", report.p_double, payload, report.cites)

    cards = await asyncio.gather(*map(one, x.facts))
    return {c.ticker: c for c in cards}
