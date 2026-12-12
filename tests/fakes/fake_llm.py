"""A scripted `LLMClient` for tests: replays responses, records requests."""

from __future__ import annotations

from dataclasses import dataclass, field

from squeeze_hunter.llm.client import LLMRequest, LLMResponse, Usage


@dataclass
class FakeLLMClient:
    script: list[LLMResponse | Exception]
    requests: list[LLMRequest] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.script = list(self.script)

    async def create(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self.script:
            raise AssertionError("FakeLLMClient script exhausted")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def text_response(
    text: str,
    *,
    model: str = "gpt-6.1-sol",
    usage: Usage = Usage(100, 50),  # noqa: B008 - frozen dataclass, safe default
    stop_reason: str = "end_turn",
) -> LLMResponse:
    return LLMResponse(
        content=[{"type": "text", "text": text}],
        stop_reason=stop_reason,
        usage=usage,
        model=model,
        request_id=None,
    )


def tool_use_response(
    name: str,
    tool_input: dict,
    *,
    tool_id: str = "call_1",
    model: str = "gpt-6.1-sol",
    usage: Usage = Usage(100, 50),  # noqa: B008 - frozen dataclass, safe default
) -> LLMResponse:
    return LLMResponse(
        content=[{"type": "tool_use", "id": tool_id, "name": name, "input": tool_input}],
        stop_reason="tool_use",
        usage=usage,
        model=model,
        request_id=None,
    )
