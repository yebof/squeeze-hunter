"""`ReplaySource` (spec 2026-12-12 §6.1): one namespace's recorded terminal
plans, reviews and pre-market rechecks as `SourceOutput`s, so the unchanged
backtest runner trades exactly what the agents decided. No I/O beyond
`RecordStore` reads; no LLM call."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import pandas as pd

from squeeze_hunter.agents.recheck import apply_recheck_rules
from squeeze_hunter.agents.schemas import RecheckResult
from squeeze_hunter.decision.source import SourceContext, SourceOutput
from squeeze_hunter.execution.agent_meta import position_source
from squeeze_hunter.records import RecordStore
from squeeze_hunter.trading_calendar import next_session

RECHECK_COLUMNS = ("ticker", "plan_session", "decision", "new_weight", "reason", "ref_price")
REVIEW_COLUMNS = ("ticker", "conviction", "evidence_ok")
CANDIDATE_COLUMNS = (
    "ticker",
    "score",
    "setup_type",
    "target_weight",
    "run_id",
    "report_id",
    "invalidation_price",
    "horizon_sessions",
)
# What AgentSource hands the runner: the required eight plus the optional
# fields the runner reads at fill (limit_price) and the recheck needs.
OUTPUT_COLUMNS = (*CANDIDATE_COLUMNS, "conviction", "decision_close", "limit_price", "rationale")


class MissingTerminalRecordError(RuntimeError):
    def __init__(self, namespace: str, session: date) -> None:
        super().__init__(f"no terminal plan record for {namespace} session {session.isoformat()}")
        self.namespace = namespace
        self.session = session


def _missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return value is pd.NA or value is pd.NaT


def _require(columns: Any, required: tuple[str, ...], what: str) -> None:
    lacking = [c for c in required if c not in set(columns)]
    if lacking:
        raise ValueError(f"{what} lacks required columns {lacking}")


def _recheck_session(session: date) -> date:
    return next_session(session)


@dataclass
class ReplaySource:
    records: RecordStore
    status_counts: Counter[str] = field(default_factory=Counter)
    planned: dict[date, tuple[str, ...]] = field(default_factory=dict)  # rows kept after recheck
    recheck_drops: list[tuple[date, str, str]] = field(default_factory=list)

    async def decide(self, session: date, as_of: datetime, ctx: SourceContext) -> SourceOutput:
        slot = self.records.read_terminal_plan(session)
        if slot is None:
            raise MissingTerminalRecordError(self.records.namespace, session)
        self.status_counts[slot.status] += 1

        agent_held = {t for t, m in ctx.book.positions.items() if position_source(m) == "agent"}
        actions = {pa.ticker: pa for pa in slot.position_actions if pa.ticker in agent_held}
        held_scores = self._held_scores(session, agent_held)

        kept: list[dict[str, Any]] = []
        if slot.status == "ok" and slot.rows:
            for r in slot.rows:
                _require(r.keys(), CANDIDATE_COLUMNS, "plan row")
            kept = (
                list(slot.rows)
                if self.records.namespace.startswith("sim-")
                else self._apply_rechecks(session, slot.rows, ctx)
            )
        candidates = pd.DataFrame(
            [{c: r.get(c) for c in OUTPUT_COLUMNS} for r in kept], columns=list(OUTPUT_COLUMNS)
        )
        self.planned[session] = tuple(str(r["ticker"]) for r in kept)
        return SourceOutput(
            source=slot.source,
            status=slot.status,
            candidates=candidates,
            position_actions=actions,
            held_scores=held_scores,
            gate_universe=frozenset(ctx.static_tickers)
            | {str(r["ticker"]) for r in kept}
            | set(ctx.book.positions),
            score_threshold=slot.score_threshold,
        )

    def _held_scores(self, session: date, agent_held: set[str]) -> dict[str, float]:
        reviews = self.records.read("agent_reviews", session)
        if reviews.empty:
            return {}
        _require(reviews.columns, REVIEW_COLUMNS, "agent_reviews")
        out: dict[str, float] = {}
        for r in reviews.to_dict("records"):
            t = str(r["ticker"])
            if t in agent_held and not _missing(r["evidence_ok"]) and bool(r["evidence_ok"]):
                out[t] = float(r["conviction"])  # the last row per ticker wins
        return out

    def _apply_rechecks(
        self, session: date, rows: list[dict[str, Any]], ctx: SourceContext
    ) -> list[dict[str, Any]]:
        frame = self.records.read("agent_rechecks", _recheck_session(session))
        if not frame.empty:
            _require(frame.columns, RECHECK_COLUMNS, "agent_rechecks")
            frame = frame[frame["plan_session"].astype(str) == session.isoformat()]
        latest: dict[str, dict[str, Any]] = {}
        for r in frame.to_dict("records"):
            latest[str(r["ticker"])] = r  # the last row per ticker wins
        kept: list[dict[str, Any]] = []
        for row in rows:
            _require(row.keys(), ("decision_close",), "plan row")
            ticker = str(row["ticker"])
            rec = latest.get(ticker)
            if rec is None:
                self.recheck_drops.append((session, ticker, "recheck_missing"))
                continue
            decision = None if _missing(rec["decision"]) else str(rec["decision"]) or None
            result = (
                None
                if decision is None
                # Validated: a recorded decision outside the schema is loud.
                else RecheckResult.model_validate(
                    {
                        "ticker": ticker,
                        "decision": decision,
                        "new_weight": None
                        if _missing(rec["new_weight"])
                        else float(rec["new_weight"]),
                        "reason": "" if _missing(rec["reason"]) else str(rec["reason"]),
                    }
                )
            )
            new = apply_recheck_rules(
                row,
                result,
                ref_price=None if _missing(rec["ref_price"]) else float(rec["ref_price"]),
                decision_close=float(row["decision_close"]),
                cfg=ctx.settings.agents.recheck,
            )
            if new is None:
                status = rec.get("status")
                why = decision or (None if _missing(status) else str(status) or None) or "failed"
                self.recheck_drops.append((session, ticker, f"recheck_{why}"))
                continue
            kept.append(new)
        return kept
