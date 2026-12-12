"""The provider-neutral LLM client seam (spec 2026-12-12 §10.1, provider
amendment 2026-12-13). Agent stages call only `LLMClient.create`; tests inject
`tests.fakes.fake_llm.FakeLLMClient` and never need a key or the network.

Canonical content blocks (agent code reads only the first four):

- `{"type": "text", "text"}`: the answer (OpenAI: the `phase: final_answer`
  message, or the last message when no message has a phase).
- `{"type": "tool_use", "id", "name", "input": dict}` (OpenAI: a
  `function_call`; `id` is its `call_id`).
- `{"type": "tool_result", "tool_use_id", "content": str, "is_error": bool}`
  (user turns only; OpenAI: `function_call_output`, `is_error` is not sent).
- `{"type": "commentary", "text"}`: interim assistant text, recorded, never
  parsed.
- `{"type": "reasoning"}`, `{"type": "refusal", "text"}`,
  `{"type": "error", "code", "message"}`: opaque or diagnostic.

Any block an adapter builds from a provider item carries that item verbatim
under `"raw"`. The adapter replays an assistant turn from the `raw` items,
byte-identical and in order; a block without `raw` (fakes, other adapters) is
synthesised.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


@dataclass(frozen=True)
class Usage:
    # Inclusive totals: input includes cache read/write, output includes reasoning.
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    reasoning_tokens: int = 0  # informational subset of output_tokens
    reported: bool = True  # False when the provider omitted usage


@dataclass(frozen=True)
class LLMRequest:
    stage: str
    model: str
    system: str
    messages: list[dict[str, Any]]
    max_tokens: int  # the stage's output_token_ceiling
    effort: str
    tools: list[dict[str, Any]] = field(default_factory=list)
    output_schema: dict[str, Any] | None = None
    # "none" forces a final answer (tool-limit turn); sent only with tools.
    tool_choice: Literal["auto", "none"] = "auto"


@dataclass(frozen=True)
class LLMResponse:
    content: list[dict[str, Any]]  # canonical blocks, see the module docstring
    stop_reason: str
    usage: Usage
    model: str
    request_id: str | None
    # Provider-reported input rewrites (dropped reasoning); [] normally.
    input_transformations: list[Any] = field(default_factory=list)


class LLMClient(Protocol):
    async def create(self, request: LLMRequest) -> LLMResponse: ...
