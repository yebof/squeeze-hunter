"""Plan binder (spec 2026-12-12 §5.9-5.10): every plan entry is bound to an
accepted report of this session before it leaves the source. The plan can
only tighten what the report said (lower conviction, higher invalidation,
shorter horizon), its weight is clipped to the agent cap, and review actions
can be escalated by the plan but never softened."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

from squeeze_hunter.agents.schemas import PlanEntry, PositionReview, ResearchReport, TradePlan
from squeeze_hunter.config import AgentsCfg
from squeeze_hunter.decision.source import PositionAction
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.social.tickers import TICKER_RE

log = get_logger("agents.binder")

SEVERITY = {"hold": 0, "trim": 1, "exit": 2}


def more_severe(a: PositionAction | None, b: PositionAction | None) -> PositionAction | None:
    if a is None:
        return b
    if b is None:
        return a
    return b if SEVERITY[b.action] > SEVERITY[a.action] else a


@dataclass(frozen=True)
class BoundPlan:
    rows: list[dict[str, Any]]
    position_actions: list[PositionAction]
    dropped: list[tuple[str, str]]


def _finite(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


def _bind_entry(
    e: PlanEntry,
    reports: dict[str, ResearchReport],
    *,
    eligible: Callable[[str], bool],
    last_close: Callable[[str], float | None],
    cfg: AgentsCfg,
    time_stop_days: int,
    run_id: str,
) -> dict[str, Any] | str:
    """The bound row, or the drop reason."""
    report = reports.get(e.report_id)
    if report is None:
        return "unknown_report"
    if report.ticker != e.ticker:
        return "report_ticker_mismatch"
    if report.no_trade:
        return "report_no_trade"
    if e.setup_type != report.setup_type:
        return "setup_mismatch"
    if not (_finite(e.conviction) and _finite(report.conviction)):
        return "invalid_conviction"
    conviction = min(float(e.conviction), float(report.conviction))
    close = last_close(e.ticker)
    if close is None or not _finite(close) or close <= 0:
        return "no_last_close"
    inv_r = report.invalidation_price
    if not (_finite(e.invalidation_price) and inv_r is not None and _finite(inv_r)):
        return "invalid_invalidation"
    invalidation = max(float(e.invalidation_price), float(inv_r))
    if invalidation >= close:
        return "invalid_invalidation"
    hz_r = report.horizon_sessions
    if any(isinstance(h, bool) or not isinstance(h, int) for h in (e.horizon_sessions, hz_r)):
        return "invalid_horizon"
    horizon = min(e.horizon_sessions, hz_r or 0)
    if not 1 <= horizon <= time_stop_days:
        return "invalid_horizon"
    if not _finite(e.target_weight):
        return "invalid_weight"
    weight = min(max(float(e.target_weight), 0.0), cfg.max_position_weight)
    if weight == 0:
        return "zero_weight"
    if e.limit_price is not None and (not _finite(e.limit_price) or e.limit_price <= 0):
        return "invalid_limit"
    if not eligible(e.ticker):
        return "ineligible"
    return {
        "ticker": e.ticker,
        "score": conviction,
        "conviction": conviction,
        "setup_type": report.setup_type,
        "target_weight": weight,
        "run_id": run_id,
        "report_id": e.report_id,
        "invalidation_price": invalidation,
        "horizon_sessions": horizon,
        "limit_price": float(e.limit_price) if e.limit_price is not None else None,
        "decision_close": float(close),
        "rationale": e.rationale,
    }


def bind_plan(
    plan: TradePlan,
    reports: dict[str, ResearchReport],
    reviews: dict[str, PositionReview],
    *,
    held_agent: set[str],
    eligible: Callable[[str], bool],
    last_close: Callable[[str], float | None],
    cfg: AgentsCfg,
    time_stop_days: int,
    run_id: str,
    session: date,
) -> BoundPlan:
    rows: list[dict[str, Any]] = []
    dropped: list[tuple[str, str]] = []
    seen: set[str] = set()
    for e in plan.entries:
        if not isinstance(e.ticker, str) or not TICKER_RE.fullmatch(e.ticker):
            dropped.append((str(e.ticker), "invalid_ticker"))
            continue
        if e.ticker in seen:
            dropped.append((e.ticker, "duplicate"))
            continue
        seen.add(e.ticker)
        bound = _bind_entry(
            e,
            reports,
            eligible=eligible,
            last_close=last_close,
            cfg=cfg,
            time_stop_days=time_stop_days,
            run_id=run_id,
        )
        if isinstance(bound, str):
            dropped.append((e.ticker, bound))
        else:
            rows.append(bound)

    plan_actions: dict[str, PositionAction] = {}
    for a in plan.position_actions:
        if a.ticker not in held_agent:
            dropped.append((a.ticker, "not_agent_held"))
            continue
        cand = PositionAction(a.ticker, a.action, f"plan: {a.reason}", run_id, session)
        plan_actions[a.ticker] = more_severe(plan_actions.get(a.ticker), cand) or cand
    actions: list[PositionAction] = []
    for t in sorted(held_agent):
        rev = reviews.get(t)
        rev_action = (
            PositionAction(t, rev.action, f"review: {rev.reason}", run_id, session)
            if rev is not None and rev.action != "hold"
            else None
        )
        final = more_severe(rev_action, plan_actions.get(t))
        if final is not None and final.action != "hold":
            actions.append(final)
    for t, reason in dropped:
        log.info("plan_row_dropped", ticker=t, reason=reason, run_id=run_id)
    return BoundPlan(rows, actions, dropped)
