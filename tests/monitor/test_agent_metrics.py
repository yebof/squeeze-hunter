"""Agent metric families and the metering LLM client (P5 Task 1)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from squeeze_hunter.llm.client import LLMRequest, LLMResponse, Usage
from squeeze_hunter.llm.metered import MeteredLLMClient
from squeeze_hunter.monitor.metrics import MetricsRegistry
from tests.fakes.fake_llm import FakeLLMClient


def _req() -> LLMRequest:
    return LLMRequest(
        stage="research",
        model="gpt-6.1-sol",
        system="s",
        messages=[],
        max_tokens=10,
        effort="medium",
    )


def _ok(usage: Usage) -> LLMResponse:
    return LLMResponse(
        content=[{"type": "text", "text": "{}"}],
        stop_reason="end_turn",
        usage=usage,
        model="gpt-6.1-sol",
        request_id="r1",
    )


def test_agent_metric_families_render():
    m = MetricsRegistry()
    m.set_llm_spend("session", 2.5)
    m.set_llm_spend("month", 41.0)
    m.add_x_reads(40)
    m.add_over_reservation("research")
    at = datetime(2026, 12, 14, 23, 5, tzinfo=UTC)
    m.set_agent_run_success(at)
    v = m.registry.get_sample_value
    assert v("sh_llm_spend_usd", {"period": "session"}) == 2.5
    assert v("sh_llm_spend_usd", {"period": "month"}) == 41.0
    assert v("sh_x_reads_total") == 40
    assert v("sh_llm_over_reservation_total", {"stage": "research"}) == 1
    assert v("sh_agent_run_last_success_timestamp") == at.timestamp()
    assert "sh_llm_calls_total" in m.render()


async def test_metered_client_counts_calls_tokens_and_errors():
    ok = _ok(
        Usage(
            input_tokens=1000,
            output_tokens=200,
            cache_read_input_tokens=500,
            cache_creation_input_tokens=7,
            reasoning_tokens=60,
        )
    )
    m = MetricsRegistry()
    client = MeteredLLMClient(inner=FakeLLMClient(script=[ok, TimeoutError("slow")]), metrics=m)
    assert await client.create(_req()) is ok
    with pytest.raises(TimeoutError):
        await client.create(_req())
    v = m.registry.get_sample_value
    labels = {"stage": "research", "model": "gpt-6.1-sol"}
    assert v("sh_llm_calls_total", {**labels, "status": "end_turn"}) == 1
    assert v("sh_llm_calls_total", {**labels, "status": "error"}) == 1
    tok = {"model": "gpt-6.1-sol"}
    assert v("sh_llm_tokens_total", {**tok, "kind": "input"}) == 1000
    assert v("sh_llm_tokens_total", {**tok, "kind": "output"}) == 200
    assert v("sh_llm_tokens_total", {**tok, "kind": "cache_read"}) == 500
    assert v("sh_llm_tokens_total", {**tok, "kind": "cache_write"}) == 7
    assert v("sh_llm_tokens_total", {**tok, "kind": "reasoning"}) == 60


async def test_metered_client_counts_no_tokens_when_usage_unreported():
    m = MetricsRegistry()
    resp = _ok(Usage(input_tokens=0, output_tokens=0, reported=False))
    client = MeteredLLMClient(inner=FakeLLMClient(script=[resp]), metrics=m)
    await client.create(_req())
    v = m.registry.get_sample_value
    labels = {"stage": "research", "model": "gpt-6.1-sol", "status": "end_turn"}
    assert v("sh_llm_calls_total", labels) == 1
    assert v("sh_llm_tokens_total", {"model": "gpt-6.1-sol", "kind": "input"}) is None


async def test_metered_client_without_metrics_is_pass_through():
    resp = _ok(Usage(10, 5))
    client = MeteredLLMClient(inner=FakeLLMClient(script=[resp]))
    assert await client.create(_req()) is resp
