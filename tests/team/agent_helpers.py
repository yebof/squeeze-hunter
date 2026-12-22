"""Deps and replies for the agent tests."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from squeeze_hunter.budget.ledger import BudgetLedger
from squeeze_hunter.config import Settings, load_settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.llm.client import LLMResponse
from squeeze_hunter.records import RecordStore
from squeeze_hunter.team.agents.call import AgentDeps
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
