"""The decision seam (spec 2026-12-12 §6.1): where entry candidates, held
position scores and position actions come from, and the JSON-safe per-source
plan slot the runtime persists between the evening decision and the open."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import pandas as pd

if TYPE_CHECKING:
    from squeeze_hunter.config import Settings
    from squeeze_hunter.data.cache import ParquetCache
    from squeeze_hunter.data.protocol import DataProvider
    from squeeze_hunter.execution.lifecycle import LifecycleState

SourceName = Literal["factor", "agent"]
ActionName = Literal["hold", "trim", "exit"]
_SOURCES = ("factor", "agent")
_ACTIONS = ("hold", "trim", "exit")

PLAN_ROW_COLUMNS = (
    "ticker",
    "score",
    "setup_type",
    "target_weight",
    "run_id",
    "report_id",
    "invalidation_price",
    "horizon_sessions",
    "conviction",
    "decision_close",
    "limit_price",
    "rationale",
    "recheck",
)


@dataclass(frozen=True)
class PositionAction:
    ticker: str
    action: ActionName
    reason: str
    run_id: str
    session: date

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "action": self.action,
            "reason": self.reason,
            "run_id": self.run_id,
            "session": self.session.isoformat(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PositionAction:
        action = d["action"]
        if action not in _ACTIONS:
            raise ValueError(f"unknown position action {action!r}")
        return cls(
            ticker=str(d["ticker"]),
            action=cast(ActionName, action),
            reason=str(d["reason"]),
            run_id=str(d["run_id"]),
            session=date.fromisoformat(d["session"]),
        )


@dataclass(frozen=True)
class PlanSlot:
    source: SourceName
    session: date
    status: str
    score_threshold: float
    rows: list[dict[str, Any]]
    position_actions: list[PositionAction] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.status != "ok" and self.rows:
            raise ValueError(f"a plan slot with status {self.status!r} carries no rows")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "session": self.session.isoformat(),
            "status": self.status,
            "score_threshold": self.score_threshold,
            "rows": [dict(r) for r in self.rows],
            "position_actions": [pa.to_dict() for pa in self.position_actions],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PlanSlot:
        source = d["source"]
        if source not in _SOURCES:
            raise ValueError(f"unknown plan source {source!r}")
        rows = d["rows"]
        actions = d.get("position_actions", [])
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise TypeError("plan slot rows must be a list of objects")
        if not isinstance(actions, list):
            raise TypeError("plan slot position_actions must be a list")
        return cls(
            source=cast(SourceName, source),
            session=date.fromisoformat(d["session"]),
            status=str(d["status"]),
            score_threshold=float(d["score_threshold"]),
            rows=[dict(r) for r in rows],
            position_actions=[PositionAction.from_dict(a) for a in actions],
        )


@dataclass(frozen=True)
class SourceContext:
    provider: DataProvider
    cache: ParquetCache
    settings: Settings
    static_tickers: list[str]
    book: LifecycleState
    equity_usd: float
    kill_active: bool


@dataclass(frozen=True)
class SourceOutput:
    source: SourceName
    status: str
    # ticker, score, setup_type [, target_weight, run_id, report_id,
    #   invalidation_price, horizon_sessions]
    candidates: pd.DataFrame
    position_actions: dict[str, PositionAction]
    held_scores: dict[str, float]
    gate_universe: frozenset[str]
    score_threshold: float


class DecisionSource(Protocol):
    async def decide(self, session: date, as_of: datetime, ctx: SourceContext) -> SourceOutput: ...


def _plain(v: Any) -> Any:
    """JSON-safe builtin: numpy scalars via .item(), NaN/NaT to None."""
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        v = v.item()
    if v is None or v is pd.NaT:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def slot_from_output(out: SourceOutput, session: date, *, status: str | None = None) -> PlanSlot:
    st = status or out.status
    rows: list[dict[str, Any]] = []
    if st == "ok" and not out.candidates.empty:
        cols = [c for c in PLAN_ROW_COLUMNS if c in out.candidates.columns]
        for rec in out.candidates[cols].to_dict("records"):
            rows.append({str(k): _plain(v) for k, v in rec.items()})
    return PlanSlot(
        source=out.source,
        session=session,
        status=st,
        score_threshold=float(out.score_threshold),
        rows=rows,
        position_actions=list(out.position_actions.values()),
    )


def plan_slot_problem(slot: PlanSlot | None, expected_session: date) -> str | None:
    if slot is None:
        return "missing"
    if slot.session != expected_session:
        return f"stale:{slot.session}"
    if slot.status != "ok":
        return f"status:{slot.status}"
    return None


def agent_action_from(pa: PositionAction) -> dict[str, Any] | None:
    """The `agent_action` meta entry for a trim/exit; `None` for hold."""
    if pa.action == "hold":
        return None
    out: dict[str, Any] = {"action": pa.action, "session": pa.session, "run_id": pa.run_id}
    if pa.reason == "agent_review_stale":
        out["reason"] = pa.reason
    return out
