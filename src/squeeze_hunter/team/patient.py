"""Waits for a busy provider.

On 2026-12-22 the relay answered 429 "Too many pending requests" to two of
four single calls. An evening has hours, so a refused request is simply asked
again. A refused request costs nothing; that is why the waiting happens here,
inside one budget reservation, and not around it."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import openai

from squeeze_hunter.llm.client import LLMClient, LLMRequest, LLMResponse
from squeeze_hunter.llm.openai_client import is_transient_error
from squeeze_hunter.logging_setup import get_logger

log = get_logger("team.patient")

WAITS_S = (10, 20, 40, 80, 160, 300)


def _worth_waiting(e: Exception) -> bool:
    # A timed-out call may have been answered, and billed, at the other end.
    return is_transient_error(e) and not isinstance(e, openai.APITimeoutError)


@dataclass
class PatientClient:
    inner: LLMClient
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep

    async def create(self, request: LLMRequest) -> LLMResponse:
        for wait in WAITS_S:
            try:
                return await self.inner.create(request)
            except openai.OpenAIError as e:
                if not _worth_waiting(e):
                    raise
                log.warning(
                    "team_provider_busy", stage=request.stage, err=type(e).__name__, wait_s=wait
                )
            await self.sleep(wait)
        return await self.inner.create(request)
