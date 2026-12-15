"""Research (spec 2026-12-12 §5.6): one `gpt-6.1-sol` tool loop per
shortlisted candidate, in discovery order. A failed candidate never stops the
next; a budget refusal skips every remaining candidate. Each outcome is one
`agent_reports` row; only an `accepted` report can reach the portfolio call."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import pydantic

from squeeze_hunter.agents.discovery import frame_rows
from squeeze_hunter.agents.evidence import check_report
from squeeze_hunter.agents.prompts import data_block, load_prompt
from squeeze_hunter.agents.schemas import ResearchReport, ResearchReportDraft, api_schema
from squeeze_hunter.agents.tools import ResearchTools
from squeeze_hunter.budget.ledger import BudgetLedger
from squeeze_hunter.config import Settings
from squeeze_hunter.llm.client import LLMClient, LLMRequest
from squeeze_hunter.llm.tool_loop import run_tool_loop
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.records import RecordStore

log = get_logger("agents.research")


def report_id_for(session: date, ticker: str, run_id: str) -> str:
    return f"{session.isoformat()}_{ticker}_{run_id}"


def report_session(report_id: str) -> date | None:
    try:
        return date.fromisoformat(report_id[:10])
    except ValueError:
        return None


@dataclass(frozen=True)
class ResearchOutcome:
    ticker: str
    status: str
    report: ResearchReport | None
    reason: str | None
    loop_id: str


def _features_row(tools: ResearchTools, ticker: str) -> dict[str, Any] | None:
    f = tools.features
    if f.empty or "ticker" not in f.columns:
        return None
    rows = frame_rows(f[f["ticker"] == ticker].tail(1))
    return rows[0] if rows else None


def build_research_request(
    tools: ResearchTools, *, ticker: str, last_close: float, session: date, settings: Settings
) -> LLMRequest:
    cfg = settings.agents
    return LLMRequest(
        stage="research",
        model=cfg.models.research,
        system=load_prompt("research"),
        messages=[
            {
                "role": "user",
                "content": data_block(
                    {
                        "ticker": ticker,
                        "session": session.isoformat(),
                        "last_close": last_close,
                        "time_stop_days": settings.stops.time_stop_days,
                        "max_tool_calls": cfg.research.max_tool_calls,
                        "social_features": _features_row(tools, ticker),
                    }
                ),
            }
        ],
        max_tokens=cfg.research.output_token_ceiling,
        effort=cfg.effort.research,
        tools=tools.specs(),
        output_schema=api_schema(ResearchReportDraft),
    )


def _record(
    records: RecordStore,
    *,
    session: date,
    run_id: str,
    outcome: ResearchOutcome,
) -> None:
    report = outcome.report
    records.write(
        "agent_reports",
        session,
        [
            {
                "report_id": report_id_for(session, outcome.ticker, run_id),
                "run_id": run_id,
                "loop_id": outcome.loop_id,
                "ticker": outcome.ticker,
                "session": session.isoformat(),
                "status": outcome.status,
                "reason": outcome.reason or "",
                "conviction": float(report.conviction) if report is not None else None,
                "setup_type": (report.setup_type or "") if report is not None else "",
                "report_json": report.model_dump_json() if report is not None else "",
            }
        ],
        dedup_keys=["report_id"],
    )


async def research_candidate(
    client: LLMClient,
    ledger: BudgetLedger,
    records: RecordStore,
    tools: ResearchTools,
    *,
    ticker: str,
    last_close: float,
    session: date,
    run_id: str,
    namespace: str,
    settings: Settings,
) -> ResearchOutcome:
    request = build_research_request(
        tools, ticker=ticker, last_close=last_close, session=session, settings=settings
    )
    result = await run_tool_loop(
        client,
        ledger,
        request,
        tools,
        max_tool_calls=settings.agents.research.max_tool_calls,
        namespace=namespace,
        session=session,
        records=records,
        run_id=run_id,
        evidence_ticker=ticker,
    )
    loop_id = result.tool_ledger.loop_id
    outcome: ResearchOutcome
    if result.status != "ok" or result.output is None:
        outcome = ResearchOutcome(ticker, result.status, None, None, loop_id)
    else:
        try:
            report = ResearchReport.model_validate(
                {
                    **result.output,
                    "report_id": report_id_for(session, ticker, run_id),
                    "session": session,
                }
            )
        except pydantic.ValidationError as exc:
            outcome = ResearchOutcome(ticker, "invalid_output", None, str(exc)[:500], loop_id)
        else:
            check = check_report(
                report,
                result.tool_ledger,
                candidate=ticker,
                last_close=last_close,
                cfg=settings.agents,
                time_stop_days=settings.stops.time_stop_days,
            )
            if not check.ok:
                outcome = ResearchOutcome(ticker, "rejected", report, check.reason, loop_id)
            elif report.no_trade:
                outcome = ResearchOutcome(ticker, "no_trade", report, None, loop_id)
            else:
                outcome = ResearchOutcome(ticker, "accepted", report, None, loop_id)
    log.info("research_outcome", ticker=ticker, status=outcome.status, reason=outcome.reason)
    _record(records, session=session, run_id=run_id, outcome=outcome)
    return outcome


async def research_candidates(
    client: LLMClient,
    ledger: BudgetLedger,
    records: RecordStore,
    tools: ResearchTools,
    *,
    candidates: list[tuple[str, float]],
    session: date,
    run_id: str,
    namespace: str,
    settings: Settings,
) -> list[ResearchOutcome]:
    out: list[ResearchOutcome] = []
    out_of_budget = False
    for ticker, last_close in candidates:
        if out_of_budget:
            skipped = ResearchOutcome(ticker, "skipped_budget", None, None, "")
            _record(records, session=session, run_id=run_id, outcome=skipped)
            out.append(skipped)
            continue
        outcome = await research_candidate(
            client,
            ledger,
            records,
            tools,
            ticker=ticker,
            last_close=last_close,
            session=session,
            run_id=run_id,
            namespace=namespace,
            settings=settings,
        )
        out.append(outcome)
        out_of_budget = outcome.status == "budget"
    return out
