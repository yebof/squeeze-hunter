"""Deps and replies for the agent tests."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from squeeze_hunter.budget.ledger import BudgetLedger
from squeeze_hunter.config import Settings, load_settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.llm.client import LLMRequest, LLMResponse, Usage
from squeeze_hunter.records import RecordStore
from squeeze_hunter.team.agents.call import AgentDeps
from squeeze_hunter.team.toolbox import SKILL_OF
from tests.fakes.fake_llm import text_response

REPO = Path(__file__).resolve().parents[2]
SESSION = date(2026, 12, 14)
NOW = datetime(2026, 12, 15, 0, 10, tzinfo=UTC)


def team_settings(**team: Any) -> Settings:
    s = load_settings(REPO / "config" / "settings.example.yml")
    return s.model_copy(update={"team": s.team.model_copy(update=team)})


def make_deps(tmp_path: Path, client: Any, session: date = SESSION, **team: Any) -> AgentDeps:
    s = team_settings(**team)
    return AgentDeps(
        client=client,
        ledger=BudgetLedger(tmp_path, s.team_budget(), clock=lambda: NOW),
        records=RecordStore(ParquetCache(root=tmp_path), "team"),
        session=session,
        run_id="team-1",
        cfg=s.team,
    )


def reply(obj: Any) -> LLMResponse:
    return text_response(json.dumps(obj))


def sent(request: Any) -> dict[str, Any]:
    """The JSON a request carries inside its data block."""
    text = request.messages[0]["content"]
    return json.loads(text.split("<data>\n", 1)[1].rsplit("\n</data>", 1)[0])


COMPULSORY = {
    "catalyst": ("cash_and_dilution", "industry_move", "read_skill"),
    "social": ("discussion_history",),
    "technical": ("similar_breakouts",),
    "portfolio": ("start_probability", "short_pressure", "cash_and_dilution", "add_up"),
}


def duty(request: LLMRequest, cause: str = "trial") -> LLMResponse | None:
    """The compulsory tool calls of a stage, or None once they were made.
    `cause`: what the reason agent is going to answer."""
    if not request.tools or any(m["role"] == "assistant" for m in request.messages):
        return None
    calls = []
    for spec in request.tools:
        if spec["name"] not in COMPULSORY[request.stage]:
            continue
        props = spec["input_schema"]["properties"]
        for ticker in props.get("ticker", {}).get("enum", [None]):
            args = {k: "neutral" for k in props if k not in ("ticker", "name")}
            args |= {"ticker": ticker} if ticker else {"name": SKILL_OF[cause]}
            calls.append(
                {"type": "tool_use", "id": f"t{len(calls)}", "name": spec["name"], "input": args}
            )
    if not calls:
        return None
    return LLMResponse(calls, "tool_use", Usage(100, 50), request.model, None)


class Dutiful:
    """Makes the compulsory calls, then gives the next scripted answer.
    `requests` holds the first request of every agent call."""

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.requests: list[LLMRequest] = []
        self.all: list[LLMRequest] = []

    async def create(self, request: LLMRequest) -> LLMResponse:
        self.all.append(request)
        if not any(m["role"] == "assistant" for m in request.messages):
            self.requests.append(request)
        calls = duty(request, self._cause())
        if calls is not None:
            return calls
        if not self.script:
            raise AssertionError("script exhausted")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def _cause(self) -> str:
        item = self.script[0] if self.script else None
        said = json.loads(item.content[0]["text"]) if isinstance(item, LLMResponse) else {}
        return said.get("cause", "trial")


def step(verdict: str = "neutral") -> dict[str, str]:
    return {"why": "w", "verdict": verdict}
