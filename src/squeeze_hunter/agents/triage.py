"""Triage (spec 2026-12-12 §5.2): `gpt-6-luna` labels archived posts in
batches; scripts then keep only label post ids from the batch and tickers that
appear in the post, pass the blocklist and exist in the symbol snapshot. The
result is written as `social_labels` rows, one per (post, ticker)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date

import pydantic

from squeeze_hunter.agents.prompts import data_block, load_prompt, prompt_hash
from squeeze_hunter.agents.schemas import PostLabel, TriageBatch, api_schema
from squeeze_hunter.budget.ledger import BudgetLedger
from squeeze_hunter.config import Settings
from squeeze_hunter.llm.client import LLMClient, LLMRequest
from squeeze_hunter.llm.tool_loop import structured_call
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.records import RecordStore
from squeeze_hunter.social.schema import SocialPost
from squeeze_hunter.social.tickers import make_blocklist, normalise_ticker

log = get_logger("agents.triage")


@dataclass(frozen=True)
class TriageResult:
    labels: list[PostLabel]
    batches: int
    failed: list[str]


def _valid_tickers(
    raw_tickers: list[str], post: SocialPost, *, blocklist: frozenset[str], listed: frozenset[str]
) -> list[str]:
    text = f"{post.title or ''} {post.text}"
    out: list[str] = []
    for raw in raw_tickers:
        bare = raw.strip().lstrip("$")
        if not bare:
            continue
        cashtag = re.search(rf"\${re.escape(bare)}(?![A-Za-z])", text, re.I) is not None
        if not cashtag and re.search(rf"\b{re.escape(bare)}\b", text, re.I) is None:
            continue  # the model invented it
        norm = normalise_ticker(bare, cashtag=cashtag, blocklist=blocklist)
        if norm is not None and norm in listed and norm not in out:
            out.append(norm)
    return out


async def triage_posts(
    client: LLMClient,
    ledger: BudgetLedger,
    records: RecordStore,
    *,
    posts: list[SocialPost],
    session: date,
    run_id: str,
    namespace: str,
    settings: Settings,
    listed: frozenset[str],
) -> TriageResult:
    cfg = settings.agents
    system = load_prompt("triage")
    blocklist = make_blocklist(settings.social.reddit.ticker_blocklist)
    ordered = sorted(posts, key=lambda p: (p.created_at, p.post_id))
    size = cfg.triage.batch_size
    labels: list[PostLabel] = []
    failed: list[str] = []
    batches = 0
    for start in range(0, len(ordered), size):
        batch = ordered[start : start + size]
        batches += 1
        request = LLMRequest(
            stage="triage",
            model=cfg.models.triage,
            system=system,
            messages=[
                {
                    "role": "user",
                    "content": data_block(
                        {
                            "session": session.isoformat(),
                            "posts": [
                                {
                                    "post_id": p.post_id,
                                    "platform": p.platform,
                                    "source": p.source,
                                    "title": p.title,
                                    "text": p.text,
                                }
                                for p in batch
                            ],
                        }
                    ),
                }
            ],
            max_tokens=cfg.triage.output_token_ceiling,
            effort=cfg.effort.triage,
            output_schema=api_schema(TriageBatch),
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
            failed.append(result.status)
            log.warning("triage_batch_failed", status=result.status, batch=batches)
            continue
        try:
            parsed = TriageBatch.model_validate(result.output)
        except pydantic.ValidationError as exc:
            failed.append("invalid_output")
            log.warning("triage_batch_invalid", batch=batches, err=str(exc)[:500])
            continue
        by_id = {p.post_id: p for p in batch}
        seen: set[str] = set()
        rows: list[dict[str, object]] = []
        for label in parsed.labels:
            post = by_id.get(label.post_id)
            if post is None or label.post_id in seen:
                continue
            seen.add(label.post_id)
            tickers = _valid_tickers(label.tickers, post, blocklist=blocklist, listed=listed)
            kept = label.model_copy(update={"tickers": tickers})
            labels.append(kept)
            common = {
                "post_id": post.post_id,
                "platform": post.platform,
                "session": session.isoformat(),
                "squeeze_related": kept.squeeze_related,
                "stance": kept.stance,
                "claims_json": json.dumps([c.model_dump() for c in kept.claims]),
                "promo_flags_json": json.dumps(kept.promo_flags),
                "model": request.model,
                "prompt_hash": prompt_hash(system),
                "run_id": run_id,
            }
            rows.extend({**common, "ticker": t} for t in (tickers or [""]))
        records.write("social_labels", session, rows, dedup_keys=["platform", "post_id", "ticker"])
    return TriageResult(labels=labels, batches=batches, failed=failed)
