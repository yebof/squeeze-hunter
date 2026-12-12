"""Budget: LLM and X cost functions and the spend ledger (spec 2026-12-12 §8;
provider amendment 2026-12-13).

Prices come from `budget.prices` (USD per million tokens; OpenAI list prices
as a proxy, the relay publishes none). `llm_worst_case_usd` keeps its name but
is the reservation *estimate*: the relay ignores `max_output_tokens`, so an
actual cost can exceed it, and the ledger books the actual cost.
"""

from __future__ import annotations

import json
import math

from squeeze_hunter.config import ModelPriceCfg, PricesCfg
from squeeze_hunter.llm.client import LLMRequest, Usage
from squeeze_hunter.logging_setup import get_logger

log = get_logger("budget")


def _rates(model: str, prices: PricesCfg) -> ModelPriceCfg:
    table = prices.models
    if not table:
        raise ValueError("empty price table")
    if model in table:
        return table[model]
    rows = list(table.values())
    log.warning("budget_unknown_model_priced_at_max", model=model)
    return ModelPriceCfg(
        input=max(r.input for r in rows),
        output=max(r.output for r in rows),
        cache_read=max(r.cache_read for r in rows),
        cache_write=max(r.cache_write for r in rows),
    )


def llm_cost_usd(model: str, usage: Usage, prices: PricesCfg) -> float:
    """Actual cost. `Usage` counts are inclusive totals: input includes cache
    reads and writes, output includes reasoning."""
    r = _rates(model, prices)
    written = usage.cache_creation_input_tokens
    cached = usage.cache_read_input_tokens
    uncached = max(usage.input_tokens - written - cached, 0)
    return (
        uncached * r.input
        + written * r.cache_write
        + cached * r.cache_read
        + usage.output_tokens * r.output
    ) / 1e6


def llm_worst_case_usd(
    model: str, est_input_tokens: int, max_tokens: int, prices: PricesCfg
) -> float:
    """Reservation estimate: every input token at the dearer of the input and
    cache-write rates, plus the stage's output ceiling."""
    r = _rates(model, prices)
    return (est_input_tokens * max(r.input, r.cache_write) + max_tokens * r.output) / 1e6


def estimate_input_tokens(request: LLMRequest) -> int:
    """Conservative: two UTF-8 bytes per token."""
    payload = {
        "system": request.system,
        "messages": request.messages,
        "tools": request.tools,
        "schema": request.output_schema,
    }
    return math.ceil(len(json.dumps(payload, default=str).encode()) / 2)


def x_reads_usd(n_reads: int, prices: PricesCfg) -> float:
    return n_reads * prices.x_post_read_usd
