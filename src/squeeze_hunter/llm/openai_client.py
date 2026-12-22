"""OpenAI Responses adapter for the agent layer (spec 2026-12-12 §4, §8, §9;
provider amendment 2026-12-13).

- The system prompt goes in `instructions`. Through the relay this replaces its
  hidden ~4.1k-token Codex prompt; a `system` input item would be merged into
  that prompt and a `developer` item would keep it.
- `store: false` with `include: ["reasoning.encrypted_content"]`: assistant turns
  are replayed from the raw provider items, byte-identical and in order, so
  reasoning, `phase` and `call_id`s round-trip without stored responses.
- `max_retries=0`: one `create` is at most one billed request, which the budget
  ledger reserved. SDK exceptions propagate unchanged; callers classify them
  with `is_transient_error`.

`openai` is imported only inside this module, lazily (optional extra `agents`).
"""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, cast
from urllib.parse import urlparse

from squeeze_hunter.llm.client import LLMRequest, LLMResponse, Usage
from squeeze_hunter.logging_setup import get_logger

log = get_logger("llm")

DEFAULT_BASE_URL = "https://api.openai.com/v1"
PERMANENT_ERROR_CODES = frozenset(
    {
        "insufficient_quota",
        "model_not_found",
        "invalid_json_schema",
        "unsupported_value",
        "invalid_api_key",
    }
)
_TRANSIENT_STATUSES = frozenset({408, 409, 429})
Verbosity = Literal["low", "medium", "high"]


class LLMConfigError(RuntimeError):
    """The LLM client cannot be built (missing key or missing extra)."""


# ----------------------------------------------------------------- requests
def _tool_result_output(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(b.get("text", ""))
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return json.dumps(content)


def _user_items(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": content}],
            }
        ]
    items: list[dict[str, Any]] = []
    parts: list[dict[str, Any]] = []

    def flush() -> None:
        if parts:
            items.append({"type": "message", "role": "user", "content": list(parts)})
            parts.clear()

    for block in content:
        kind = block.get("type")
        if kind == "text":
            parts.append({"type": "input_text", "text": block["text"]})
        elif kind == "tool_result":
            flush()
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": block["tool_use_id"],
                    "output": _tool_result_output(block.get("content", "")),
                }
            )
        else:
            raise ValueError(f"unsupported user block type {kind!r}")
    flush()
    return items


def _assistant_message(phase: str, text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "role": "assistant",
        "phase": phase,
        "content": [{"type": "output_text", "text": text}],
    }


def _assistant_items(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [_assistant_message("final_answer", content)]
    items: list[dict[str, Any]] = []
    for block in content:
        if "raw" in block:
            items.append(copy.deepcopy(block["raw"]))
            continue
        kind = block.get("type")
        if kind == "text":
            items.append(_assistant_message("final_answer", block["text"]))
        elif kind == "commentary":
            items.append(_assistant_message("commentary", block["text"]))
        elif kind == "tool_use":
            items.append(
                {
                    "type": "function_call",
                    "call_id": block["id"],
                    "name": block["name"],
                    "arguments": json.dumps(block["input"]),
                }
            )
        # reasoning / refusal / error without `raw` are dropped: the API rejects
        # a reasoning item without its encrypted content.
    return items


def to_input_items(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Canonical messages → Responses input items (pure; deep-copies)."""
    items: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role == "user":
            items.extend(_user_items(copy.deepcopy(m["content"])))
        elif role == "assistant":
            items.extend(_assistant_items(m["content"]))
        else:
            raise ValueError(f"unsupported message role {role!r}")
    return items


# ---------------------------------------------------------------- responses
def _message_text(item: dict[str, Any]) -> str:
    return "".join(
        str(p.get("text", "")) for p in item.get("content") or [] if p.get("type") == "output_text"
    )


def _refusal_text(item: dict[str, Any]) -> str | None:
    texts = [
        str(p.get("refusal", "")) for p in item.get("content") or [] if p.get("type") == "refusal"
    ]
    return "".join(texts) if texts else None


def _answer_index(items: list[dict[str, Any]]) -> int | None:
    messages = [i for i, it in enumerate(items) if it.get("type") == "message"]
    if not messages:
        return None
    if any("phase" in items[i] for i in messages):
        finals = [i for i in messages if items[i].get("phase") == "final_answer"]
        return finals[-1] if finals else None
    return messages[-1]


def _blocks(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    answer = _answer_index(items)
    out: list[dict[str, Any]] = []
    for i, it in enumerate(items):
        kind = it.get("type")
        if kind == "function_call":
            args = it.get("arguments") or ""
            try:
                parsed = json.loads(args)
            except (json.JSONDecodeError, TypeError):
                parsed = {"_invalid_json": args}
            if not isinstance(parsed, dict):
                parsed = {"_invalid_json": args}
            out.append(
                {
                    "type": "tool_use",
                    "id": it.get("call_id"),
                    "name": it.get("name"),
                    "input": parsed,
                    "raw": it,
                }
            )
        elif kind == "reasoning":
            out.append({"type": "reasoning", "raw": it})
        elif kind == "message":
            refusal = _refusal_text(it)
            if refusal is not None:
                out.append({"type": "refusal", "text": refusal, "raw": it})
            elif i == answer:
                out.append({"type": "text", "text": _message_text(it), "raw": it})
            else:
                out.append({"type": "commentary", "text": _message_text(it), "raw": it})
        else:
            out.append({"type": kind, "raw": it})
    return out


def _stop_reason(resp: Any, items: list[dict[str, Any]], blocks: list[dict[str, Any]]) -> str:
    status = str(getattr(resp, "status", None) or "")
    details = getattr(resp, "incomplete_details", None)
    reason = getattr(details, "reason", None) if details is not None else None
    if status == "incomplete" and reason == "max_output_tokens":
        return "max_tokens"
    if status == "incomplete" and reason == "content_filter":
        return "refusal"
    if status == "failed":
        return "failed"
    if any(b["type"] == "refusal" for b in blocks):
        return "refusal"
    if any(it.get("type") == "function_call" for it in items):
        return "tool_use"
    if status == "completed":
        return "end_turn"
    return status


def _int(x: Any) -> int:
    return int(x or 0)


def _usage(raw: Any) -> Usage:
    if raw is None:
        return Usage(0, 0, reported=False)
    in_details = getattr(raw, "input_tokens_details", None)
    out_details = getattr(raw, "output_tokens_details", None)
    return Usage(
        input_tokens=_int(getattr(raw, "input_tokens", 0)),
        output_tokens=_int(getattr(raw, "output_tokens", 0)),
        cache_creation_input_tokens=_int(getattr(in_details, "cache_write_tokens", 0)),
        cache_read_input_tokens=_int(getattr(in_details, "cached_tokens", 0)),
        reasoning_tokens=_int(getattr(out_details, "reasoning_tokens", 0)),
    )


# ------------------------------------------------------------------- client
@dataclass
class OpenAIResponsesClient:
    sdk: Any = field(repr=False)
    verbosity: Verbosity = "low"

    @classmethod
    def from_env(
        cls,
        *,
        timeout_s: float,
        verbosity: str,
        environ: Mapping[str, str] = os.environ,
    ) -> OpenAIResponsesClient:
        if verbosity not in ("low", "medium", "high"):
            raise LLMConfigError(f"unsupported verbosity {verbosity!r}")
        key = environ.get("OPENAI_API_KEY") or ""
        if not key:
            raise LLMConfigError("OPENAI_API_KEY is not set (put it in .env)")
        try:
            import openai
        except ImportError as e:
            raise LLMConfigError(
                "agents.enabled needs the 'agents' extra: uv sync --extra agents"
            ) from e
        base_url = environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL
        sdk = openai.AsyncOpenAI(api_key=key, base_url=base_url, timeout=timeout_s, max_retries=0)
        log.info("llm_client_ready", host=urlparse(base_url).hostname)
        return cls(sdk=sdk, verbosity=cast(Verbosity, verbosity))

    def build_params(self, request: LLMRequest) -> dict[str, Any]:
        text: dict[str, Any] = {"verbosity": self.verbosity}
        if request.output_schema is not None:
            text = {
                "format": {
                    "type": "json_schema",
                    "name": f"{request.stage}_output",
                    "schema": request.output_schema,
                    "strict": True,
                },
                "verbosity": self.verbosity,
            }
        params: dict[str, Any] = {
            "model": request.model,
            "instructions": request.system,
            "input": to_input_items(request.messages),
            "store": False,
            "include": ["reasoning.encrypted_content"],
            "reasoning": {"effort": request.effort},
            "max_output_tokens": request.max_tokens,
            "text": text,
        }
        if request.tools:
            params["tools"] = [
                {
                    "type": "function",
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t["input_schema"],
                    "strict": True,
                }
                for t in request.tools
            ]
            params["tool_choice"] = request.tool_choice
        return params

    async def create(self, request: LLMRequest) -> LLMResponse:
        import openai

        try:
            resp = await self.sdk.responses.create(**self.build_params(request))
        except json.JSONDecodeError as e:
            raise openai.OpenAIError("the provider sent a body that is not JSON") from e
        if isinstance(resp, str):  # the SDK hands over any 200 body as text
            raise openai.OpenAIError("the provider sent text instead of a response")
        items = [it.to_dict() for it in resp.output or []]
        blocks = _blocks(items)
        stop = _stop_reason(resp, items, blocks)
        if stop == "failed":
            err = getattr(resp, "error", None)
            blocks = [
                {
                    "type": "error",
                    "code": getattr(err, "code", None),
                    "message": getattr(err, "message", None),
                }
            ]
        request_id = getattr(resp, "_request_id", None)
        transformations = list(getattr(resp, "input_transformations", None) or [])
        if transformations:
            log.warning(
                "llm_reasoning_dropped",
                request_id=request_id,
                stage=request.stage,
                input_transformations=transformations,
            )
        return LLMResponse(
            content=blocks,
            stop_reason=stop,
            usage=_usage(getattr(resp, "usage", None)),
            model=getattr(resp, "model", None) or request.model,
            request_id=request_id,
            input_transformations=transformations,
        )

    async def aclose(self) -> None:
        await self.sdk.close()


def is_transient_error(e: BaseException) -> bool:
    try:
        import openai
    except ImportError:
        return False
    if isinstance(e, (openai.APITimeoutError, openai.APIConnectionError)):
        return True
    if not isinstance(e, openai.APIStatusError):
        return False
    code = getattr(e, "code", None)
    kind = getattr(e, "type", None)
    if code in PERMANENT_ERROR_CODES or kind in PERMANENT_ERROR_CODES:
        return False
    status = int(getattr(e, "status_code", 0) or 0)
    return status in _TRANSIENT_STATUSES or status >= 500
