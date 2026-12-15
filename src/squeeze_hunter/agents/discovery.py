"""Discovery (spec 2026-12-12 §5.4): one `gpt-6.1-sol` call picks at most
`max_candidates` tickers from the aggregated table. Scripts drop anything the
model returns that is not in the table, duplicated, or past the cap."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd
import pydantic

from squeeze_hunter.agents.prompts import data_block, load_prompt
from squeeze_hunter.agents.schemas import DiscoveryOutput, ShortlistItem, api_schema
from squeeze_hunter.budget.ledger import BudgetLedger
from squeeze_hunter.config import Settings
from squeeze_hunter.llm.client import LLMClient, LLMRequest
from squeeze_hunter.llm.tool_loop import structured_call
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.records import RecordStore

log = get_logger("agents.discovery")


@dataclass(frozen=True)
class DiscoveryResult:
    shortlist: list[ShortlistItem]
    dropped: list[dict[str, str]]
    status: str


def frame_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """DataFrame rows as native JSON values (ints stay ints, NaN becomes null)."""
    if frame.empty:
        return []
    return json.loads(frame.to_json(orient="records", date_format="iso") or "[]")


async def discover(
    client: LLMClient,
    ledger: BudgetLedger,
    records: RecordStore,
    *,
    table: pd.DataFrame,
    excerpts: dict[str, list[dict[str, Any]]],
    session: date,
    run_id: str,
    namespace: str,
    settings: Settings,
) -> DiscoveryResult:
    if table.empty:
        return DiscoveryResult([], [], "ok")
    cfg = settings.agents
    request = LLMRequest(
        stage="discovery",
        model=cfg.models.discovery,
        system=load_prompt("discovery"),
        messages=[
            {
                "role": "user",
                "content": data_block(
                    {
                        "session": session.isoformat(),
                        "max_candidates": cfg.discovery.max_candidates,
                        "table": frame_rows(table),
                        "excerpts": excerpts,
                    }
                ),
            }
        ],
        max_tokens=cfg.discovery.output_token_ceiling,
        effort=cfg.effort.discovery,
        output_schema=api_schema(DiscoveryOutput),
    )
    result = await structured_call(
        client,
        ledger,
        request,
        namespace=namespace,
        session=session,
        records=records,
        run_id=run_id,
    )
    if result.status != "ok" or result.output is None:
        log.warning("discovery_failed", status=result.status)
        return DiscoveryResult([], [], result.status)
    try:
        parsed = DiscoveryOutput.model_validate(result.output)
    except pydantic.ValidationError as exc:
        log.warning("discovery_invalid", err=str(exc)[:500])
        return DiscoveryResult([], [], "invalid_output")
    allowed = set(table["ticker"].astype(str))
    kept: list[ShortlistItem] = []
    dropped: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in parsed.shortlist:
        if item.ticker not in allowed:
            dropped.append({"ticker": item.ticker, "reason": "not_in_input"})
        elif item.ticker in seen:
            dropped.append({"ticker": item.ticker, "reason": "duplicate"})
        elif len(kept) >= cfg.discovery.max_candidates:
            dropped.append({"ticker": item.ticker, "reason": "over_max_candidates"})
        else:
            kept.append(item)
            seen.add(item.ticker)
    dropped.extend({"ticker": d.ticker, "reason": d.reason} for d in parsed.dropped)
    for d in dropped:
        log.info("discovery_dropped", ticker=d["ticker"], reason=d["reason"], run_id=run_id)
    return DiscoveryResult(kept, dropped, "ok")
