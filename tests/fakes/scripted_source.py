"""A scripted DecisionSource for runner and runtime tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import pandas as pd

from squeeze_hunter.decision.source import PositionAction, SourceContext, SourceOutput


def agent_row(
    ticker: str = "GME",
    *,
    conviction: float = 0.8,
    weight: float = 0.04,
    stop: float = 50.0,
    horizon: int | None = None,
    setup: str = "CAR",
) -> dict[str, Any]:
    return {
        "ticker": ticker,
        "score": conviction,
        "conviction": conviction,
        "setup_type": setup,
        "target_weight": weight,
        "run_id": "run-1",
        "report_id": "rep-1",
        "invalidation_price": stop,
        "horizon_sessions": horizon,
    }


def agent_output(
    rows: list[dict[str, Any]],
    *,
    actions: dict[str, PositionAction] | None = None,
    held_scores: dict[str, float] | None = None,
    universe: frozenset[str] | None = None,
    threshold: float = 0.6,
) -> SourceOutput:
    frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["ticker", "score", "setup_type"])
    return SourceOutput(
        source="agent",
        status="ok",
        candidates=frame,
        position_actions=dict(actions or {}),
        held_scores=dict(held_scores or {}),
        gate_universe=universe if universe is not None else frozenset(r["ticker"] for r in rows),
        score_threshold=threshold,
    )


@dataclass
class ScriptedSource:
    outputs: dict[date, SourceOutput]
    calls: list[tuple[date, datetime]] = field(default_factory=list)

    async def decide(self, session: date, as_of: datetime, ctx: SourceContext) -> SourceOutput:
        self.calls.append((session, as_of))
        return self.outputs.get(session) or agent_output([])
