"""An evening waits for a busy provider instead of losing the call."""

from __future__ import annotations

from typing import Any

import httpx
import openai
import pytest

from squeeze_hunter.llm.client import LLMRequest
from squeeze_hunter.team.patient import WAITS_S, PatientClient
from tests.fakes.fake_llm import FakeLLMClient, text_response

REQUEST = LLMRequest("technical", "m", "s", [], 100, "low")


def status(code: int, error_code: str | None = None) -> openai.APIStatusError:
    response = httpx.Response(code, request=httpx.Request("POST", "https://x"))
    kind = openai.RateLimitError if code == 429 else openai.InternalServerError
    if code == 400:
        kind = openai.BadRequestError
    body: Any = {"code": error_code} if error_code else None
    return kind("busy", response=response, body=body)


def patient(*script: Any) -> tuple[PatientClient, FakeLLMClient, list[float]]:
    slept: list[float] = []

    async def sleep(s: float) -> None:
        slept.append(s)

    inner = FakeLLMClient(list(script))
    return PatientClient(inner, sleep=sleep), inner, slept


async def test_a_busy_relay_is_asked_again_after_a_wait() -> None:
    client, inner, slept = patient(status(429), status(503), text_response("{}"))
    assert (await client.create(REQUEST)).stop_reason == "end_turn"
    assert slept == list(WAITS_S[:2])
    assert len(inner.requests) == 3


async def test_a_lost_connection_is_tried_again() -> None:
    lost = openai.APIConnectionError(request=httpx.Request("POST", "https://x"))
    client, _, slept = patient(lost, text_response("{}"))
    await client.create(REQUEST)
    assert len(slept) == 1


async def test_it_gives_up_in_the_end() -> None:
    client, _, slept = patient(*[status(429)] * (len(WAITS_S) + 1))
    with pytest.raises(openai.RateLimitError):
        await client.create(REQUEST)
    assert slept == list(WAITS_S)


@pytest.mark.parametrize(
    "error",
    [
        status(400),
        status(429, "insufficient_quota"),  # waiting does not bring money back
        openai.APITimeoutError(request=httpx.Request("POST", "https://x")),  # may have been billed
        AttributeError("bug"),
    ],
)
async def test_what_waiting_cannot_fix_is_raised_at_once(error: Exception) -> None:
    client, inner, slept = patient(error)
    with pytest.raises(type(error)):
        await client.create(REQUEST)
    assert (len(inner.requests), slept) == (1, [])
