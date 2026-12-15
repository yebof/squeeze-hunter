"""Scripted LLM responses shaped like the OpenAI relay's canonical blocks, and
a stage-routing fake client."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from squeeze_hunter.llm.client import LLMRequest, LLMResponse, Usage

_USAGE = Usage(2000, 800)


def _commentary(text: str) -> dict[str, Any]:
    return {
        "type": "commentary",
        "text": text,
        "raw": {
            "type": "message",
            "id": "msg_c",
            "role": "assistant",
            "phase": "commentary",
            "content": [{"type": "output_text", "text": text}],
        },
    }


def final(
    obj: Any,
    *,
    model: str = "gpt-6.1-sol",
    usage: Usage = _USAGE,
    commentary: str | None = None,
) -> LLMResponse:
    text = json.dumps(obj)
    content: list[dict[str, Any]] = [_commentary(commentary)] if commentary is not None else []
    content.append(
        {
            "type": "text",
            "text": text,
            "raw": {
                "type": "message",
                "id": "msg_f",
                "role": "assistant",
                "phase": "final_answer",
                "content": [{"type": "output_text", "text": text}],
            },
        }
    )
    return LLMResponse(
        content=content, stop_reason="end_turn", usage=usage, model=model, request_id="req_final"
    )


def tool_calls(
    *calls: tuple[str, dict[str, Any]],
    reasoning: bool = True,
    commentary: str | None = "Checking.",
    usage: Usage = _USAGE,
    model: str = "gpt-6.1-sol",
) -> LLMResponse:
    content: list[dict[str, Any]] = [_commentary(commentary)] if commentary is not None else []
    if reasoning:
        content.append(
            {
                "type": "reasoning",
                "raw": {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [],
                    "content": [],
                    "encrypted_content": "enc-1",
                },
            }
        )
    for i, (name, args) in enumerate(calls, start=1):
        content.append(
            {
                "type": "tool_use",
                "id": f"call_{i}",
                "name": name,
                "input": args,
                "raw": {
                    "type": "function_call",
                    "id": f"fc_{i}",
                    "call_id": f"call_{i}",
                    "name": name,
                    "arguments": json.dumps(args),
                },
            }
        )
    return LLMResponse(
        content=content, stop_reason="tool_use", usage=usage, model=model, request_id="req_tools"
    )


def stopped(reason: str, *, usage: Usage = _USAGE) -> LLMResponse:
    content: list[dict[str, Any]] = []
    if reason == "refusal":
        content = [{"type": "refusal", "text": "I can't help with that."}]
    return LLMResponse(
        content=content, stop_reason=reason, usage=usage, model="gpt-6.1-sol", request_id="req_stop"
    )


@dataclass
class StageRouter:
    """A fake LLMClient that pops the next scripted item for the request's
    stage, after sleeping `delay` seconds."""

    scripts: dict[str, list[LLMResponse | Exception]]
    delay: float = 0.0
    requests: list[LLMRequest] = field(default_factory=list)
    responses_returned: list[LLMResponse] = field(default_factory=list)

    async def create(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if self.delay:
            await asyncio.sleep(self.delay)
        script = self.scripts.get(request.stage)
        if not script:
            raise AssertionError(f"no scripted response left for stage {request.stage!r}")
        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        self.responses_returned.append(item)
        return item
