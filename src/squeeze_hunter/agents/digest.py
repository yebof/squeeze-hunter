"""The daily agent digest (spec 2026-12-12 §9): one LOW alert after each
agent run, one fact per line."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Any, Literal

from squeeze_hunter.trading_calendar import NY

if TYPE_CHECKING:
    from datetime import datetime

    from squeeze_hunter.agents.run import AgentRunResult
    from squeeze_hunter.budget.ledger import BudgetLedger
    from squeeze_hunter.config import Settings
    from squeeze_hunter.decision.source import PositionAction
    from squeeze_hunter.records import RecordStore

RATIONALE_CHARS = 120


@dataclass(frozen=True)
class DigestInput:
    session: date
    mode: Literal["agent", "shadow"]
    status: str
    run_id: str | None
    shortlist: list[str]
    entries: list[dict[str, Any]]
    position_actions: list[PositionAction]
    rejected: list[tuple[str, str]]
    closed: list[date]
    session_llm_usd: float
    session_x_usd: float
    month_usd: float
    llm_cap_usd: float
    x_cap_usd: float
    monthly_cap_usd: float


def _reason(v: Any) -> str | None:
    return v if isinstance(v, str) and v else None


def collect_digest_input(
    result: AgentRunResult,
    *,
    records: RecordStore,
    ledger: BudgetLedger,
    settings: Settings,
    now: datetime,
) -> DigestInput:
    session = result.session
    shortlist: list[str] = []
    rejected: list[tuple[str, str]] = []
    reports = records.read("agent_reports", session)
    if not reports.empty and "ticker" in reports.columns:
        for row in reports.to_dict("records"):
            t = str(row["ticker"])
            if t not in shortlist:
                shortlist.append(t)
            status = row.get("status")
            if status != "accepted":
                text = f"research {status}"
                reason = _reason(row.get("reason"))
                rejected.append((t, f"{text}: {reason}" if reason else text))
    drops = records.read("agent_plan_drops", session)
    if not drops.empty and "ticker" in drops.columns:
        for row in drops.to_dict("records"):
            rejected.append((str(row["ticker"]), f"plan {row.get('reason', '')}".rstrip()))
    slot = result.slot
    month = now.astimezone(NY)
    cfg = settings.budget
    return DigestInput(
        session=session,
        mode="agent" if settings.decision.source == "agent" else "shadow",
        status=result.status,
        run_id=result.run_id,
        shortlist=shortlist,
        entries=[] if slot is None else [dict(r) for r in slot.rows],
        position_actions=[] if slot is None else list(slot.position_actions),
        rejected=rejected,
        closed=list(result.closed),
        session_llm_usd=ledger.session_spent(session, "llm"),
        session_x_usd=ledger.session_spent(session, "x"),
        month_usd=ledger.month_spent(month.year, month.month),
        llm_cap_usd=cfg.llm_usd_per_trading_session,
        x_cap_usd=cfg.x_usd_per_trading_session,
        monthly_cap_usd=cfg.monthly_usd,
    )


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else None


def _entry_line(row: dict[str, Any]) -> str:
    w = _num(row.get("target_weight"))
    conv = _num(row.get("conviction"))
    if conv is None:
        conv = _num(row.get("score"))
    parts = [f"entry {row.get('ticker')}"]
    parts.append(f"w={w:.2%}" if w is not None else "w=?")
    parts.append(f"conv={conv:.2f}" if conv is not None else "conv=?")
    parts.append(str(row.get("setup_type") or "?"))
    line = " ".join(parts)
    rationale = row.get("rationale")
    if isinstance(rationale, str) and rationale:
        line += f": {rationale[:RATIONALE_CHARS]}"
    return line


def build_digest(d: DigestInput) -> str:
    lines = [
        f"squeeze-hunter agents {d.session.isoformat()} [{d.mode}] "
        f"status={d.status} run={d.run_id or '-'}",
        f"shortlist ({len(d.shortlist)}): {', '.join(d.shortlist) or '-'}",
    ]
    lines += [_entry_line(r) for r in d.entries]
    lines += [f"action {pa.ticker} {pa.action}: {pa.reason}" for pa in d.position_actions]
    lines += [f"rejected {t}: {why}" for t, why in d.rejected]
    lines += [f"closed {c.isoformat()}: failed:interrupted" for c in d.closed]
    lines.append(
        f"spend session llm ${d.session_llm_usd:.2f}/${d.llm_cap_usd:.2f} "
        f"x ${d.session_x_usd:.2f}/${d.x_cap_usd:.2f}, "
        f"month ${d.month_usd:.2f}/${d.monthly_cap_usd:.2f}"
    )
    return "\n".join(lines)
