"""Phase 2 Task 4: the OpenAI Responses adapter (provider amendment 2026-12-13).

Item fixtures copy the recorded relay probes. No test needs a key or the
network: the fake SDK is hand-written, and the wire test runs the real SDK
over an in-memory transport.
"""

from __future__ import annotations

import copy
import json
import sys
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import openai
import pytest
from structlog.testing import capture_logs

from squeeze_hunter.llm.client import LLMRequest, Usage
from squeeze_hunter.llm.openai_client import (
    DEFAULT_BASE_URL,
    LLMConfigError,
    OpenAIResponsesClient,
    is_transient_error,
    to_input_items,
)

COMMENTARY = {
    "type": "message",
    "id": "msg_1",
    "role": "assistant",
    "status": "completed",
    "phase": "commentary",
    "content": [
        {
            "type": "output_text",
            "text": "I'll pull the latest quote for GME.",
            "annotations": [],
            "logprobs": [],
        }
    ],
}
REASONING = {
    "type": "reasoning",
    "id": "rs_1",
    "summary": [],
    "content": [],
    "encrypted_content": "gAAAAABr-opaque-blob==",
}
CALL = {
    "type": "function_call",
    "id": "fc_1",
    "call_id": "call_1",
    "name": "get_price",
    "arguments": '{"ticker":"GME"}',
    "status": "completed",
}
FINAL = {
    "type": "message",
    "id": "msg_2",
    "role": "assistant",
    "status": "completed",
    "phase": "final_answer",
    "content": [{"type": "output_text", "text": '{"ok": true}', "annotations": [], "logprobs": []}],
}
REFUSAL = {
    **FINAL,
    "id": "msg_3",
    "content": [{"type": "refusal", "refusal": "I can't help with that."}],
}
USAGE = SimpleNamespace(
    input_tokens=4236,
    output_tokens=108,
    total_tokens=4344,
    input_tokens_details=SimpleNamespace(cached_tokens=3968, cache_write_tokens=0),
    output_tokens_details=SimpleNamespace(reasoning_tokens=57),
    attribution={"request_fields": {"instructions": {"input_tokens": 24}}},
)
SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
    "additionalProperties": False,
}
TOOL = {
    "name": "get_price",
    "description": "d",
    "input_schema": {
        "type": "object",
        "properties": {"ticker": {"type": "string"}},
        "required": ["ticker"],
        "additionalProperties": False,
    },
}
RELAY_BODY = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1765584000,
    "model": "gpt-6.1-sol",
    "status": "completed",
    "instructions": "SYS",
    "store": False,
    "max_output_tokens": None,
    "output": [COMMENTARY, REASONING, CALL],
    "usage": {
        "input_tokens": 4236,
        "input_tokens_details": {"cached_tokens": 3968, "cache_write_tokens": 0},
        "output_tokens": 108,
        "output_tokens_details": {"reasoning_tokens": 57},
        "total_tokens": 4344,
        "attribution": {
            "request_fields": {
                "instructions": {
                    "input_tokens": 24,
                    "cached_tokens": 0,
                    "cache_write_tokens": 0,
                    "output_tokens": 0,
                }
            }
        },
    },
    "reasoning": {"effort": "medium", "context": "all_turns", "summary": None, "mode": "standard"},
    "text": {"format": {"type": "text"}, "verbosity": "low"},
    "tools": [],
    "tool_choice": "auto",
    "parallel_tool_calls": True,
}


class _Item:
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data
        self.type = data.get("type")

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)


class _Resp:
    def __init__(
        self,
        output: list[dict[str, Any]],
        *,
        status: str = "completed",
        incomplete_details: Any = None,
        error: Any = None,
        usage: Any = USAGE,
        model: str = "gpt-6.1-sol",
        request_id: str | None = "req-1",
        input_transformations: list[Any] | None = None,
    ) -> None:
        self.output = [_Item(o) for o in output]
        self.status = status
        self.incomplete_details = incomplete_details
        self.error = error
        self.usage = usage
        self.model = model
        self._request_id = request_id
        self.input_transformations = input_transformations or []


class _FakeSDK:
    def __init__(self, resp: _Resp | None = None, error: BaseException | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        outer = self

        class _Responses:
            async def create(self, **params: Any) -> _Resp | None:
                outer.calls.append(params)
                if error is not None:
                    raise error
                return resp

        self.responses = _Responses()

    async def close(self) -> None:
        return None


def client(resp: _Resp | None) -> OpenAIResponsesClient:
    return OpenAIResponsesClient(sdk=_FakeSDK(resp=resp))


def _req(*, tools=(), schema=None, messages=None) -> LLMRequest:
    return LLMRequest(
        stage="research",
        model="gpt-6.1-sol",
        system="SYS",
        messages=messages or [{"role": "user", "content": "q"}],
        max_tokens=16000,
        effort="medium",
        tools=list(tools),
        output_schema=schema,
    )


def test_build_params_sends_instructions_store_false_and_encrypted_reasoning() -> None:
    p = client(None).build_params(_req())
    assert (p["model"], p["instructions"], p["store"], p["include"]) == (
        "gpt-6.1-sol",
        "SYS",
        False,
        ["reasoning.encrypted_content"],
    )
    assert (p["reasoning"], p["max_output_tokens"], p["text"]) == (
        {"effort": "medium"},
        16000,
        {"verbosity": "low"},
    )
    assert p["input"] == [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "q"}]}
    ]
    assert (
        not {
            "tools",
            "tool_choice",
            "previous_response_id",
            "conversation",
            "background",
            "prompt_cache_key",
            "temperature",
            "top_p",
        }
        & p.keys()
    )


def test_build_params_maps_tools_and_schema_to_strict_shapes() -> None:
    p = client(None).build_params(_req(tools=[TOOL], schema=SCHEMA))
    assert p["tools"] == [
        {
            "type": "function",
            "name": "get_price",
            "description": "d",
            "parameters": TOOL["input_schema"],
            "strict": True,
        }
    ]
    assert p["tool_choice"] == "auto"
    assert p["text"] == {
        "format": {
            "type": "json_schema",
            "name": "research_output",
            "schema": SCHEMA,
            "strict": True,
        },
        "verbosity": "low",
    }


async def test_reasoning_item_round_trips_byte_identical() -> None:
    c = client(_Resp([COMMENTARY, REASONING, CALL]))
    first = await c.create(_req(tools=[TOOL]))
    msgs = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": first.content},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_1",
                    "content": '{"close": 25.1}',
                    "is_error": False,
                }
            ],
        },
    ]
    items = c.build_params(_req(tools=[TOOL], messages=msgs))["input"]
    assert [json.dumps(i) for i in items[1:4]] == [
        json.dumps(COMMENTARY),
        json.dumps(REASONING),
        json.dumps(CALL),
    ]
    assert items[4] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": '{"close": 25.1}',
    }


def test_blocks_without_raw_are_synthesised_and_bare_reasoning_is_dropped() -> None:
    msgs = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": [
                {"type": "reasoning"},
                {"type": "commentary", "text": "c"},
                {"type": "text", "text": "hi"},
                {
                    "type": "tool_use",
                    "id": "call_9",
                    "name": "get_price",
                    "input": {"ticker": "GME"},
                },
            ],
        },
    ]
    items = to_input_items(msgs)
    assert items[1:] == [
        {
            "type": "message",
            "role": "assistant",
            "phase": "commentary",
            "content": [{"type": "output_text", "text": "c"}],
        },
        {
            "type": "message",
            "role": "assistant",
            "phase": "final_answer",
            "content": [{"type": "output_text", "text": "hi"}],
        },
        {
            "type": "function_call",
            "call_id": "call_9",
            "name": "get_price",
            "arguments": '{"ticker": "GME"}',
        },
    ]


async def test_items_map_to_canonical_blocks_with_raw_kept() -> None:
    r = await client(_Resp([COMMENTARY, REASONING, CALL])).create(_req(tools=[TOOL]))
    assert [b["type"] for b in r.content] == ["commentary", "reasoning", "tool_use"]
    assert r.stop_reason == "tool_use"
    assert r.content[0]["text"] == "I'll pull the latest quote for GME."
    assert r.content[1]["raw"] == REASONING
    assert {k: r.content[2][k] for k in ("id", "name", "input")} == {
        "id": "call_1",
        "name": "get_price",
        "input": {"ticker": "GME"},
    }


async def test_only_the_final_answer_phase_is_the_text_block() -> None:
    r = await client(_Resp([COMMENTARY, REASONING, FINAL])).create(_req())
    assert [b["type"] for b in r.content] == ["commentary", "reasoning", "text"]
    assert (r.content[2]["text"], r.stop_reason) == ('{"ok": true}', "end_turn")
    no_phase = [{k: v for k, v in m.items() if k != "phase"} for m in (COMMENTARY, FINAL)]
    r = await client(_Resp(no_phase)).create(_req())  # official API, older models
    assert [b["type"] for b in r.content] == ["commentary", "text"]
    r = await client(_Resp([COMMENTARY])).create(_req())  # commentary only: no answer
    assert [b["type"] for b in r.content] == ["commentary"]
    assert r.stop_reason == "end_turn"


@pytest.mark.parametrize(
    ("resp", "stop"),
    [
        (
            _Resp(
                [FINAL],
                status="incomplete",
                incomplete_details=SimpleNamespace(reason="max_output_tokens"),
            ),
            "max_tokens",
        ),
        (
            _Resp(
                [FINAL],
                status="incomplete",
                incomplete_details=SimpleNamespace(reason="content_filter"),
            ),
            "refusal",
        ),
        (_Resp([REFUSAL]), "refusal"),
        (
            _Resp([], status="failed", error=SimpleNamespace(code="server_error", message="m")),
            "failed",
        ),
        (_Resp([COMMENTARY, CALL]), "tool_use"),
        (_Resp([FINAL]), "end_turn"),
        (
            _Resp(
                [FINAL],
                status="incomplete",
                incomplete_details=SimpleNamespace(reason="reasoning_deadline_exceeded"),
            ),
            "incomplete",
        ),
    ],
)
async def test_stop_reason_mapping(resp, stop) -> None:
    r = await client(resp).create(_req())
    assert r.stop_reason == stop
    if (
        resp.status == "incomplete"
        and resp.incomplete_details.reason == "reasoning_deadline_exceeded"
    ):
        assert r.stop_reason != "end_turn"  # callers treat any unknown status as an error
    if stop == "refusal" and resp.status == "completed":
        assert r.content == [{"type": "refusal", "text": "I can't help with that.", "raw": REFUSAL}]
    if resp.status == "failed":
        assert r.content == [{"type": "error", "code": "server_error", "message": "m"}]


async def test_usage_request_id_and_model_are_mapped() -> None:
    r = await client(_Resp([FINAL], request_id="req-abc")).create(_req())
    assert r.usage == Usage(
        input_tokens=4236,
        output_tokens=108,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=3968,
        reasoning_tokens=57,
    )
    assert (r.model, r.request_id) == ("gpt-6.1-sol", "req-abc")
    r2 = await client(_Resp([FINAL], usage=None)).create(_req())
    assert r2.usage == Usage(0, 0, reported=False)


async def test_input_transformations_are_copied_and_logged() -> None:
    dropped = [{"type": "reasoning_dropped", "reason": "organization_mismatch"}]
    with capture_logs() as logs:
        r = await client(_Resp([FINAL], input_transformations=dropped)).create(_req())
    assert r.input_transformations == dropped
    assert [e["event"] for e in logs] == ["llm_reasoning_dropped"]
    with capture_logs() as logs:
        r2 = await client(_Resp([FINAL])).create(_req())
    assert r2.input_transformations == []
    assert logs == []


def test_tool_choice_none_is_sent_only_with_tools() -> None:
    p = client(None).build_params(replace(_req(tools=[TOOL]), tool_choice="none"))
    assert p["tool_choice"] == "none"
    assert "tool_choice" not in client(None).build_params(replace(_req(), tool_choice="none"))


async def test_sdk_errors_propagate_unchanged() -> None:
    with pytest.raises(TimeoutError):
        await OpenAIResponsesClient(sdk=_FakeSDK(error=TimeoutError("t"))).create(_req())


def test_transient_error_classification_reads_type_and_code() -> None:
    openai, httpx2 = pytest.importorskip("openai"), pytest.importorskip("httpx2")
    rq = httpx2.Request("POST", "https://relay.invalid/v1/responses")

    def st(cls, status, err):
        return cls("m", response=httpx2.Response(status, request=rq, json={"error": err}), body=err)

    assert is_transient_error(openai.APITimeoutError(request=rq))
    assert is_transient_error(openai.APIConnectionError(request=rq))
    assert is_transient_error(
        st(openai.RateLimitError, 429, {"code": "rate_limit_exceeded", "type": "requests"})
    )
    assert is_transient_error(st(openai.InternalServerError, 502, {"message": "bad gateway"}))
    assert is_transient_error(st(openai.APIStatusError, 408, {"message": "request timeout"}))
    assert is_transient_error(st(openai.ConflictError, 409, {"message": "lock timeout"}))
    for e in (
        st(
            openai.RateLimitError, 429, {"code": "insufficient_quota", "type": "insufficient_quota"}
        ),
        st(
            openai.BadRequestError,
            400,
            {"code": "invalid_json_schema", "type": "invalid_request_error"},
        ),
        st(openai.BadRequestError, 400, {"code": "unsupported_value", "param": "reasoning.effort"}),
        st(
            openai.BadRequestError,
            400,
            {"code": "model_not_found", "type": "invalid_request_error"},
        ),
        st(openai.NotFoundError, 404, {"type": "model_not_found", "message": "m"}),
        st(openai.AuthenticationError, 401, {"code": "invalid_api_key"}),
        ValueError("x"),
        TypeError("x"),
    ):
        assert not is_transient_error(e), e


def test_from_env_reads_base_url_and_key_and_disables_retries() -> None:
    pytest.importorskip("openai")
    env = {"OPENAI_API_KEY": "sk-test-not-real", "OPENAI_BASE_URL": "https://relay.invalid/v1"}
    c = OpenAIResponsesClient.from_env(timeout_s=180.0, verbosity="low", environ=env)
    assert str(c.sdk.base_url).rstrip("/") == "https://relay.invalid/v1"
    assert (c.sdk.max_retries, c.sdk.timeout) == (0, 180.0)
    assert "sk-test-not-real" not in repr(c)
    official = OpenAIResponsesClient.from_env(
        timeout_s=180.0, verbosity="low", environ={**env, "OPENAI_BASE_URL": ""}
    )
    assert str(official.sdk.base_url).rstrip("/") == DEFAULT_BASE_URL
    with pytest.raises(LLMConfigError, match="OPENAI_API_KEY") as exc:
        OpenAIResponsesClient.from_env(
            timeout_s=180.0, verbosity="low", environ={"OPENAI_BASE_URL": env["OPENAI_BASE_URL"]}
        )
    assert "sk-" not in str(exc.value)


def test_from_env_without_the_openai_extra_raises_llm_config_error(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "openai", None)  # `import openai` now raises ImportError
    with pytest.raises(LLMConfigError, match="uv sync --extra agents"):
        OpenAIResponsesClient.from_env(
            timeout_s=180.0, verbosity="low", environ={"OPENAI_API_KEY": "sk-test-not-real"}
        )


def test_sdk_is_a_required_field() -> None:
    with pytest.raises(TypeError):
        OpenAIResponsesClient()  # type: ignore[call-arg]


async def test_wire_shape_through_the_real_sdk() -> None:
    openai, httpx2 = pytest.importorskip("openai"), pytest.importorskip("httpx2")
    seen: dict[str, Any] = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, json=RELAY_BODY, headers={"x-request-id": "req-wire"})

    sdk = openai.AsyncOpenAI(
        api_key="sk-test-not-real",
        base_url="https://relay.invalid/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    r = await OpenAIResponsesClient(sdk=sdk).create(_req(tools=[TOOL], schema=SCHEMA))
    b = seen["body"]
    assert (b["instructions"], b["store"], b["include"], b["tools"][0]["strict"]) == (
        "SYS",
        False,
        ["reasoning.encrypted_content"],
        True,
    )
    assert not any(i.get("role") in ("system", "developer") for i in b["input"])
    assert (r.request_id, r.stop_reason, r.usage.cache_read_input_tokens) == (
        "req-wire",
        "tool_use",
        3968,
    )
    assert r.content[0]["raw"]["phase"] == "commentary"
    assert r.content[1]["raw"]["encrypted_content"] == REASONING["encrypted_content"]


class _RawSDK:
    """An SDK whose call returns `value` or raises it."""

    def __init__(self, value: Any) -> None:
        class _Responses:
            async def create(self, **params: Any) -> Any:
                if isinstance(value, Exception):
                    raise value
                return value

        self.responses = _Responses()


@pytest.mark.parametrize(
    "value", ["<html>502 Bad gateway</html>", json.JSONDecodeError("cut", "{", 1)]
)
async def test_a_reply_that_is_not_a_response_is_a_provider_error(value: Any) -> None:
    # A relay page or a truncated body is the provider's fault, not a bug here.
    c = OpenAIResponsesClient(sdk=_RawSDK(value), verbosity="low")
    with pytest.raises(openai.OpenAIError) as e:
        await c.create(_req())
    assert not is_transient_error(e.value)
