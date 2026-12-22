"""What was written about a stock around its breakout, from Yahoo Finance's
public RSS feed per ticker (spec 2026-12-22 §5.1). Company press releases are
in it. The feed holds about 20 recent items and no history, so this works for
tonight's names only. Texts are untrusted and are not stored here."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from typing import Protocol
from urllib.parse import urlsplit
from xml.etree import ElementTree

import httpx

from squeeze_hunter.data.providers.errors import DATA_FETCH_ERRORS
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.trading_calendar import NY

log = get_logger("team.headlines")

URL = "https://feeds.finance.yahoo.com/rss/2.0/headline"
_TITLE_CHARS = 160
_TEXT_CHARS = 240


@dataclass(frozen=True)
class Headline:
    at: datetime  # UTC
    title: str
    text: str
    site: str


class HeadlineSource(Protocol):
    async def fetch(self, ticker: str) -> list[Headline]: ...


@dataclass
class YahooHeadlines:
    transport: httpx.AsyncBaseTransport | None = None
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    pause_s: float = 0.5
    timeout_s: float = 30.0

    async def fetch(self, ticker: str) -> list[Headline]:
        async with httpx.AsyncClient(
            timeout=self.timeout_s,
            transport=self.transport,
            headers={"User-Agent": "research-client/1.0"},
        ) as client:
            r = await client.get(URL, params={"s": ticker, "region": "US", "lang": "en-US"})
        await self.sleep(self.pause_s)
        r.raise_for_status()
        return _parse(r.text)


def _parse(body: str) -> list[Headline]:
    if "<!DOCTYPE" in body or "<!ENTITY" in body:  # a feed needs neither
        raise ValueError("unexpected markup in the feed")
    try:
        root = ElementTree.fromstring(body.encode())
    except ElementTree.ParseError as e:
        raise ValueError(f"not a feed: {e}") from e
    if root.tag != "rss":
        raise ValueError(f"not a feed: <{root.tag}>")
    out = []
    for item in root.iter("item"):
        try:
            at = parsedate_to_datetime(item.findtext("pubDate") or "")
        except ValueError:
            continue
        if at.tzinfo is None:
            at = at.replace(tzinfo=UTC)
        out.append(
            Headline(
                at.astimezone(UTC),
                _one_line(item.findtext("title"), _TITLE_CHARS),
                _one_line(item.findtext("description"), _TEXT_CHARS),
                urlsplit(item.findtext("link") or "").hostname or "unknown site",
            )
        )
    return out


def _one_line(text: str | None, limit: int) -> str:
    return " ".join((text or "").split())[:limit]


async def headlines_for(
    source: HeadlineSource, since: Mapping[str, date], now: datetime, *, limit: int
) -> tuple[dict[str, dict[str, str]], list[str]]:
    """({ticker: {id: text}} newest first, tickers whose feed failed). `since`
    holds the first day that matters for each ticker."""
    found: dict[str, dict[str, str]] = {}
    failed: list[str] = []
    for ticker, first in since.items():
        try:
            items = await source.fetch(ticker)
        except DATA_FETCH_ERRORS as e:
            log.warning("team_headlines_failed", ticker=ticker, err=type(e).__name__)
            failed.append(ticker)
            continue
        near = [h for h in items if h.at <= now and h.at.astimezone(NY).date() >= first]
        near.sort(key=lambda h: h.at, reverse=True)
        found[ticker] = {f"{ticker}.h{i}": _text(h) for i, h in enumerate(near[:limit], start=1)}
    return found, failed


def _text(h: Headline) -> str:
    when = f"{h.at.astimezone(NY):%Y-%m-%d %H:%M} New York, {h.site}: "
    return when + (f"{h.title}. {h.text}" if h.text else h.title)
