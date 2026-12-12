"""Plan-slot fixtures for runtime tests."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from squeeze_hunter.decision.source import PlanSlot
from squeeze_hunter.trading_calendar import NY, previous_session


def factor_slot(now: datetime, rows: list[dict[str, Any]] | None = None) -> PlanSlot:
    """The factor slot a nightly scan before `now`'s ET date would have written."""
    return PlanSlot(
        source="factor",
        session=previous_session(now.astimezone(NY).date()),
        status="ok",
        score_threshold=8.0,
        rows=rows if rows is not None else [{"ticker": "GME", "score": 99.0, "setup_type": "CAR"}],
    )
