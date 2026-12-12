"""Phase 2 Task 3: the scripted fake satisfies the LLMClient protocol."""

from __future__ import annotations

import pytest

from squeeze_hunter.llm.client import LLMClient, LLMRequest
from tests.fakes.fake_llm import FakeLLMClient, text_response, tool_use_response

REQ = LLMRequest(
    stage="triage",
    model="gpt-6-luna",
    system="s",
    messages=[{"role": "user", "content": "x"}],
    max_tokens=100,
    effort="low",
)


async def test_fake_llm_replays_script_and_records_requests() -> None:
    fake = FakeLLMClient([text_response("hi"), tool_use_response("get_bars", {"ticker": "GME"})])
    client: LLMClient = fake
    r1, r2 = await client.create(REQ), await client.create(REQ)
    assert r1.content == [{"type": "text", "text": "hi"}]
    assert r1.stop_reason == "end_turn"
    assert r2.stop_reason == "tool_use"
    assert r2.content[0] == {
        "type": "tool_use",
        "id": "call_1",
        "name": "get_bars",
        "input": {"ticker": "GME"},
    }
    assert fake.requests == [REQ, REQ]
    assert REQ.tool_choice == "auto"
    assert r1.input_transformations == []


async def test_fake_llm_raises_scripted_exception_and_fails_when_exhausted() -> None:
    fake = FakeLLMClient([TimeoutError("slow")])
    with pytest.raises(TimeoutError):
        await fake.create(REQ)
    with pytest.raises(AssertionError, match="exhausted"):
        await fake.create(REQ)
