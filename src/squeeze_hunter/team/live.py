"""Wires the daily run to the real services. Keys come from the environment
at the point of use and are never logged."""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from datetime import date

import httpx

from squeeze_hunter.agents.stack import build_live_llm_client
from squeeze_hunter.config import Settings
from squeeze_hunter.data.providers.errors import DATA_FETCH_ERRORS
from squeeze_hunter.data.providers.yahoo import YahooProvider
from squeeze_hunter.llm.client import LLMClient
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.monitor.alerts import AlertSender, Severity
from squeeze_hunter.team.collect import Sources
from squeeze_hunter.team.context import Earnings, Notify, TeamDeps
from squeeze_hunter.team.patient import PatientClient
from squeeze_hunter.team.sources.headlines import YahooHeadlines
from squeeze_hunter.team.sources.posts import MIN_SALT, ArcticShift

log = get_logger("team.live")

TIMEOUT_S = 600.0  # a high-effort answer can take minutes, and nobody is waiting
Close = Callable[[], Awaitable[None]]


def build_client(settings: Settings) -> tuple[LLMClient, Close | None]:
    client = build_live_llm_client(settings, timeout_s=TIMEOUT_S)
    return PatientClient(client), client.aclose


async def _next_earnings(tickers: list[str]) -> dict[str, date]:
    """Known upcoming report dates; a failed look-up is simply unknown."""
    source, out = YahooProvider(), {}
    for t in tickers:
        try:
            events = await source.fetch_earnings(t)
        except DATA_FETCH_ERRORS as e:
            log.info("team_earnings_unknown", ticker=t, err=type(e).__name__)
            continue
        days = [e.report_at.date() for e in events]
        if days:
            out[t] = min(days)
    return out


next_earnings: Earnings | None = _next_earnings


def alert_sender() -> AlertSender | None:
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not (token and chat):
        return None
    return AlertSender(telegram_bot_token=token, telegram_chat_id=chat, slack_webhook_url=None)


def notifier(sender: AlertSender | None) -> Notify:
    async def notify(text: str) -> None:
        if sender is None:
            return
        try:
            await sender.send(text, Severity.HIGH)
        except (httpx.HTTPError, OSError) as e:
            log.warning("team_notify_failed", err=type(e).__name__)

    return notify


async def tell(text: str) -> None:
    """A message outside of a run."""
    await notifier(alert_sender())(text)


def live_deps(
    settings: Settings, sources: Sources, *, agents: bool
) -> tuple[TeamDeps, Close | None]:
    client, close = build_client(settings) if agents else (None, None)
    salt = os.environ.get("SOCIAL_AUTHOR_SALT", "")
    deps = TeamDeps(
        settings=settings,
        sources=sources,
        posts=ArcticShift(salt) if len(salt) >= MIN_SALT else None,
        client=client,
        headlines=YahooHeadlines(),
        notify=notifier(alert_sender()),
        earnings=next_earnings,
    )
    return deps, close
