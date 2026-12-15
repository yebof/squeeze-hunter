"""Phase 2 Task 5: LLM and X cost functions (spec 2026-12-12 §8)."""

from __future__ import annotations

import pytest

from squeeze_hunter.budget.ledger import (
    estimate_input_tokens,
    llm_cost_usd,
    llm_worst_case_usd,
    x_reads_usd,
)
from squeeze_hunter.config import ModelPriceCfg, PricesCfg
from squeeze_hunter.llm.client import LLMRequest, Usage

PRICES = PricesCfg(
    models={
        "gpt-6.1-sol": ModelPriceCfg(input=2, output=10, cache_read=0.1, cache_write=2.5),
        "gpt-6-luna": ModelPriceCfg(input=0.1, output=0.5, cache_read=0.01, cache_write=0.125),
    },
    x_post_read_usd=0.005,
)


def test_llm_cost_splits_inclusive_input_into_uncached_cached_and_written() -> None:
    # OpenAI usage: input_tokens includes cached and cache-write tokens; output includes reasoning
    u = Usage(
        input_tokens=100_000,
        output_tokens=2_000,
        cache_creation_input_tokens=10_000,
        cache_read_input_tokens=80_000,
        reasoning_tokens=500,
    )
    assert llm_cost_usd("gpt-6.1-sol", u, PRICES) == pytest.approx(
        (10_000 * 2 + 10_000 * 2.5 + 80_000 * 0.1 + 2_000 * 10) / 1e6
    )
    assert llm_cost_usd("gpt-6-luna", Usage(644, 585), PRICES) == pytest.approx(
        (644 * 0.1 + 585 * 0.5) / 1e6
    )


def test_reservation_estimate_uses_the_output_ceiling() -> None:
    assert llm_worst_case_usd("gpt-6.1-sol", 10_000, 16_000, PRICES) == pytest.approx(
        (10_000 * 2.5 + 16_000 * 10) / 1e6
    )
    assert llm_worst_case_usd("gpt-6-luna", 10_000, 8_000, PRICES) == pytest.approx(
        (10_000 * 0.125 + 8_000 * 0.5) / 1e6
    )


def test_unknown_model_priced_at_table_maximum() -> None:
    assert llm_cost_usd("gpt-unknown", Usage(1_000_000, 0), PRICES) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="price table"):
        llm_cost_usd("gpt-6.1-sol", Usage(1, 1), PricesCfg())


def test_estimate_input_tokens_is_conservative() -> None:
    req = LLMRequest(
        stage="research",
        model="m",
        system="s" * 400,
        messages=[{"role": "user", "content": "x" * 800}],
        max_tokens=10,
        effort="medium",
    )
    assert estimate_input_tokens(req) >= (400 + 800) // 2


def test_x_reads_usd() -> None:
    assert x_reads_usd(1_000, PRICES) == pytest.approx(5.0)
