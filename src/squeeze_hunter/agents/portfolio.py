"""Portfolio decision (spec 2026-12-12 §5.9): one `gpt-6.1-sol` call, no
tools, sees the accepted reports, committed reviews, the book, the room left
under the hard caps, the killswitch state and recent agent trades, and returns
a TradePlan. Scripts bind and clip the plan afterwards (binder)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd
import pydantic

from squeeze_hunter.agents.discovery import frame_rows
from squeeze_hunter.agents.prompts import data_block, load_prompt
from squeeze_hunter.agents.schemas import PositionReview, ResearchReport, TradePlan, api_schema
from squeeze_hunter.budget.ledger import BudgetLedger, Reservation
from squeeze_hunter.config import Settings
from squeeze_hunter.execution.agent_meta import position_source
from squeeze_hunter.llm.client import LLMClient, LLMRequest
from squeeze_hunter.llm.tool_loop import structured_call
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.records import RecordStore

log = get_logger("agents.portfolio")


@dataclass(frozen=True)
class PortfolioResult:
    plan: TradePlan | None
    status: str


def _mark(ticker: str, meta: Mapping[str, Any], marks: Mapping[str, float] | None) -> float:
    if marks is not None and ticker in marks:
        return float(marks[ticker])
    last = meta.get("last_mark")
    if isinstance(last, int | float) and not isinstance(last, bool) and last > 0:
        return float(last)
    return float(meta.get("entry_price", 0.0) or 0.0)


def headroom(
    book: Mapping[str, Mapping[str, Any]],
    equity_usd: float,
    settings: Settings,
    *,
    marks: Mapping[str, float] | None = None,
) -> dict[str, float]:
    risk = settings.risk
    gross = sum(float(meta.get("qty", 0) or 0) * _mark(t, meta, marks) for t, meta in book.items())
    open_positions = len(book)
    return {
        "equity_usd": float(equity_usd),
        "open_positions": open_positions,
        "max_positions": risk.max_positions,
        "open_slots": max(risk.max_positions - open_positions, 0),
        "max_new_per_day": risk.max_new_per_day,
        "gross_exposure_pct": gross / equity_usd if equity_usd > 0 else 0.0,
        "max_gross_exposure": risk.max_gross_exposure,
        "agent_max_position_weight": settings.agents.max_position_weight,
    }


def build_portfolio_request(
    *,
    reports: list[ResearchReport],
    reviews: list[PositionReview],
    book: Mapping[str, Mapping[str, Any]],
    equity_usd: float,
    kill_active: bool,
    closed_trades: pd.DataFrame,
    session: date,
    settings: Settings,
) -> LLMRequest:
    cfg = settings.agents
    book_rows = [
        {
            "ticker": t,
            "source": position_source(meta),
            "qty": meta.get("qty"),
            "entry_price": meta.get("entry_price"),
            "setup_type": meta.get("setup_type"),
            "current_score": meta.get("current_score"),
        }
        for t, meta in sorted(book.items())
    ]
    return LLMRequest(
        stage="portfolio",
        model=cfg.models.portfolio,
        system=load_prompt("portfolio"),
        messages=[
            {
                "role": "user",
                "content": data_block(
                    {
                        "session": session.isoformat(),
                        "reports": [r.model_dump(mode="json") for r in reports],
                        "reviews": [r.model_dump(mode="json") for r in reviews],
                        "book": book_rows,
                        "headroom": headroom(book, equity_usd, settings),
                        "kill_active": kill_active,
                        "closed_trades": frame_rows(closed_trades),
                    }
                ),
            }
        ],
        max_tokens=cfg.portfolio.output_token_ceiling,
        effort=cfg.effort.portfolio,
        output_schema=api_schema(TradePlan),
    )


async def decide_portfolio(
    client: LLMClient,
    ledger: BudgetLedger,
    records: RecordStore,
    *,
    reports: list[ResearchReport],
    reviews: list[PositionReview],
    book: Mapping[str, Mapping[str, Any]],
    equity_usd: float,
    kill_active: bool,
    closed_trades: pd.DataFrame,
    session: date,
    run_id: str,
    namespace: str,
    settings: Settings,
    reservation: Reservation | None = None,
) -> PortfolioResult:
    request = build_portfolio_request(
        reports=reports,
        reviews=reviews,
        book=book,
        equity_usd=equity_usd,
        kill_active=kill_active,
        closed_trades=closed_trades,
        session=session,
        settings=settings,
    )
    result = await structured_call(
        client,
        ledger,
        request,
        namespace=namespace,
        session=session,
        records=records,
        run_id=run_id,
        reservation=reservation,
    )
    if result.status != "ok" or result.output is None:
        log.warning("portfolio_failed", status=result.status)
        return PortfolioResult(None, result.status)
    try:
        plan = TradePlan.model_validate(result.output)
    except pydantic.ValidationError as exc:
        log.warning("portfolio_invalid", err=str(exc)[:500])
        return PortfolioResult(None, "invalid_output")
    return PortfolioResult(plan, "ok")
