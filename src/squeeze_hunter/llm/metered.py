"""An `LLMClient` wrapper that meters calls and tokens (spec 2026-12-12 §9)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from squeeze_hunter.llm.client import LLMClient, LLMRequest, LLMResponse

if TYPE_CHECKING:
    from squeeze_hunter.monitor.metrics import MetricsRegistry


@dataclass
class MeteredLLMClient:
    """Counts every call under `sh_llm_calls_total` (status = stop reason, or
    `error` when the inner client raised) and its tokens under
    `sh_llm_tokens_total`. With `metrics=None` it is a pure pass-through."""

    inner: LLMClient
    metrics: MetricsRegistry | None = None

    async def create(self, request: LLMRequest) -> LLMResponse:
        if self.metrics is None:
            return await self.inner.create(request)
        status = "error"
        model = request.model
        response: LLMResponse | None = None
        try:
            response = await self.inner.create(request)
            status = response.stop_reason
            model = response.model or request.model
            return response
        finally:
            u = response.usage if response is not None else None
            if u is not None and u.reported:
                self.metrics.record_llm_call(
                    request.stage,
                    model,
                    status,
                    input_tokens=u.input_tokens,
                    output_tokens=u.output_tokens,
                    cache_read=u.cache_read_input_tokens,
                    cache_write=u.cache_creation_input_tokens,
                    reasoning=u.reasoning_tokens,
                )
            else:
                self.metrics.record_llm_call(request.stage, model, status)
