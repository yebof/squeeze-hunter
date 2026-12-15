"""A fake LLMClient answering by `request.stage` (P6 Task 8)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from squeeze_hunter.llm.client import LLMRequest, LLMResponse, Usage

Handler = Callable[[LLMRequest], LLMResponse]


@dataclass
class StageScriptedLLM:
    by_stage: dict[str, Handler]
    requests: list[LLMRequest] = field(default_factory=list)

    async def create(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        handler = self.by_stage.get(request.stage)
        if handler is None:
            raise AssertionError(f"no handler for stage {request.stage!r}")
        return handler(request)


def refusal(request: LLMRequest) -> LLMResponse:
    return LLMResponse(
        content=[],
        stop_reason="refusal",
        usage=Usage(1000, 0),
        model=request.model,
        request_id=None,
    )


def json_text(payload: dict[str, Any]) -> Handler:
    def handler(request: LLMRequest) -> LLMResponse:
        text = json.dumps(payload)
        return LLMResponse(
            content=[{"type": "text", "text": text}],
            stop_reason="end_turn",
            usage=Usage(1000, 200),
            model=request.model,
            request_id=None,
        )

    return handler


def sequence(*handlers: Handler) -> Handler:
    """Each call takes the next handler; the last one repeats."""
    queue = list(handlers)

    def handler(request: LLMRequest) -> LLMResponse:
        h = queue.pop(0) if len(queue) > 1 else queue[0]
        return h(request)

    return handler
