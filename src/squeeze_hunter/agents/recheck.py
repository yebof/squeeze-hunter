"""Pre-open recheck and the fill-time check (spec 2026-12-12 §5.10-5.11).

The recheck can only keep, shrink or cancel a planned entry, and every failure
cancels (fail closed). `fill_time_check` runs again against the reference
quote when the order is placed. `execution/entries.py` imports this module,
so its top level imports only the standard library; the agent machinery is
imported inside the functions that need it."""

from __future__ import annotations

import math
import re
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from squeeze_hunter.agents.schemas import RecheckResult, ResearchReport
    from squeeze_hunter.budget.ledger import BudgetLedger
    from squeeze_hunter.config import RecheckCfg, Settings
    from squeeze_hunter.llm.client import LLMClient, LLMRequest
    from squeeze_hunter.records import RecordStore
    from squeeze_hunter.social.archive import SocialArchive
    from squeeze_hunter.social.schema import SocialPost


def _positive(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) and v > 0


def fill_time_check(
    row: dict[str, Any], ref_price: float, decision_close: float, max_gap_up: float
) -> str | None:
    """Reason to cancel at fill time, or None when the entry may go ahead."""
    if not _positive(ref_price):
        return "no_reference_price"
    if not _positive(decision_close):
        return "no_decision_close"
    inv = row.get("invalidation_price")
    if inv is not None and isinstance(inv, int | float) and ref_price <= inv:
        return "invalidation_breached"
    if ref_price > decision_close * (1 + max_gap_up):
        return "gap_up_exceeded"
    return None


def apply_recheck_rules(
    entry_row: dict[str, Any],
    result: RecheckResult | None,
    *,
    ref_price: float | None,
    decision_close: float,
    cfg: RecheckCfg,
) -> dict[str, Any] | None:
    """The entry row after the recheck, or None to cancel. Never mutates."""
    if result is None or result.decision == "cancel":
        return None
    if result.ticker != entry_row.get("ticker"):
        return None
    if ref_price is not None and fill_time_check(
        entry_row, ref_price, decision_close, cfg.max_gap_up
    ):
        return None
    current = float(entry_row["target_weight"])
    out = dict(entry_row)
    if result.decision == "shrink":
        w = result.new_weight
        if w is None or not _positive(w):
            return None
        if w < current:
            out["target_weight"] = float(w)
            out["recheck"] = "shrink"
            return out
    out["recheck"] = "keep"
    return out


def overnight_posts_for(
    archive: SocialArchive,
    ticker: str,
    *,
    plan_session: date,
    trade_session: date,
    after: datetime,
    now: datetime,
    limit: int,
) -> list[SocialPost]:
    """Posts (any fetcher) mentioning `ticker` created after the decision cutoff."""
    pat = re.compile(rf"(?<![A-Za-z0-9])\$?{re.escape(ticker)}(?![A-Za-z0-9])")
    posts = [
        p
        for p in archive.read(plan_session, trade_session, cutoff=now, fetched_by=None)
        if p.created_at > after and pat.search(f"{p.title or ''} {p.text}")
    ]
    posts.sort(key=lambda p: (p.score, p.created_at), reverse=True)
    return posts[:limit]


def build_recheck_request(
    *,
    row: dict[str, Any],
    report: ResearchReport | None,
    overnight_posts: list[SocialPost],
    ref_price: float | None,
    settings: Settings,
) -> LLMRequest:
    from squeeze_hunter.agents.prompts import data_block, load_prompt
    from squeeze_hunter.agents.schemas import RecheckResult, api_schema
    from squeeze_hunter.agents.tools import excerpt
    from squeeze_hunter.llm.client import LLMRequest

    cfg = settings.agents
    return LLMRequest(
        stage="recheck",
        model=cfg.models.recheck,
        system=load_prompt("recheck"),
        messages=[
            {
                "role": "user",
                "content": data_block(
                    {
                        "row": row,
                        "report": report.model_dump(mode="json") if report is not None else None,
                        "overnight_posts": [
                            {
                                "post_id": p.post_id,
                                "created_at": p.created_at.isoformat(),
                                "score": int(p.score),
                                "excerpt": excerpt(p, cfg.discovery.excerpt_chars),
                            }
                            for p in overnight_posts
                        ],
                        "ref_price": ref_price,
                    }
                ),
            }
        ],
        max_tokens=cfg.recheck.output_token_ceiling,
        effort=cfg.effort.recheck,
        output_schema=api_schema(RecheckResult),
    )


async def recheck_entry(
    client: LLMClient,
    ledger: BudgetLedger,
    records: RecordStore,
    *,
    row: dict[str, Any],
    report: ResearchReport | None,
    overnight_posts: list[SocialPost],
    ref_price: float | None,
    plan_session: date,
    trade_session: date,
    run_id: str,
    namespace: str,
    settings: Settings,
) -> RecheckResult | None:
    """One recheck call, charged to the trade session. None on any failure."""
    import pydantic

    from squeeze_hunter.agents.schemas import RecheckResult
    from squeeze_hunter.llm.tool_loop import structured_call
    from squeeze_hunter.logging_setup import get_logger

    log = get_logger("agents.recheck")
    request = build_recheck_request(
        row=row,
        report=report,
        overnight_posts=overnight_posts,
        ref_price=ref_price,
        settings=settings,
    )
    result = await structured_call(
        client,
        ledger,
        request,
        namespace=namespace,
        session=trade_session,
        records=records,
        run_id=run_id,
    )
    status = result.status
    parsed: RecheckResult | None = None
    if status == "ok" and result.output is not None:
        try:
            parsed = RecheckResult.model_validate(result.output)
        except pydantic.ValidationError:
            status = "invalid_output"
        else:
            if parsed.ticker != row.get("ticker"):
                status, parsed = "ticker_mismatch", None
    elif status == "ok":
        status = "invalid_output"
    if parsed is None:
        log.warning("recheck_failed", ticker=row.get("ticker"), status=status)
    records.write(
        "agent_rechecks",
        trade_session,
        [
            {
                "run_id": run_id,
                "ticker": row.get("ticker"),
                "plan_session": plan_session.isoformat(),
                "trade_session": trade_session.isoformat(),
                "status": status,
                "decision": parsed.decision if parsed is not None else "",
                "new_weight": parsed.new_weight if parsed is not None else None,
                "reason": parsed.reason if parsed is not None else "",
                "ref_price": ref_price,
            }
        ],
        dedup_keys=["ticker", "run_id"],
    )
    return parsed
