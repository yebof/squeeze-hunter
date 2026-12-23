"""Reddit posts from the Arctic Shift archive (spec 2026-12-22 §5.1).

A free service run by one person, without guarantees and some days behind.
We read each subreddit's new posts once a day, oldest first, and look for
tickers here: the archive's own text search is the part that breaks most."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Protocol

import httpx
import pandas as pd

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.errors import DATA_FETCH_ERRORS
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.social.archive import SocialArchive
from squeeze_hunter.social.schema import SocialPost, author_hash, utc_now
from squeeze_hunter.social.tickers import extract_candidates

log = get_logger("team.posts")

URL = "https://arctic-shift.photon-reddit.com/api/posts/search"
MIN_SALT = 16
_LOOK_BACK = timedelta(days=3)  # the archive is usually a day or two behind
_TOO_OLD = timedelta(days=10)  # a holiday weekend and the archive's lag fit in twice
_CURSOR = "posts_cursor"
_MAX_PAGES = 15
_GONE = {"[removed]", "[deleted]"}


class PostSource(Protocol):
    async def listing(
        self, subreddit: str, since: datetime, until: datetime
    ) -> list[SocialPost]: ...


@dataclass
class ArcticShift:
    author_salt: str
    transport: httpx.AsyncBaseTransport | None = None
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    pause_s: float = 1.0
    page_size: int = 100
    timeout_s: float = 60.0

    def __post_init__(self) -> None:
        if len(self.author_salt) < MIN_SALT:
            raise ValueError(f"the author salt needs at least {MIN_SALT} characters")

    async def _page(self, client: httpx.AsyncClient, params: dict[str, Any]) -> list[Any]:
        r = await client.get(URL, params=params)
        if r.status_code >= 500:  # it hiccups; ask once more
            await self.sleep(5 * self.pause_s)
            r = await client.get(URL, params=params)
        r.raise_for_status()
        return r.json().get("data") or []

    async def listing(self, subreddit: str, since: datetime, until: datetime) -> list[SocialPost]:
        out: list[SocialPost] = []
        after = int(since.timestamp())
        async with httpx.AsyncClient(timeout=self.timeout_s, transport=self.transport) as client:
            for _ in range(_MAX_PAGES):
                page = await self._page(
                    client,
                    {
                        "subreddit": subreddit,
                        "after": after,
                        "before": int(until.timestamp()),
                        "sort": "asc",
                        "limit": self.page_size,
                    },
                )
                out += [p for raw in page if (p := self._post(raw)) is not None]
                if len(page) < self.page_size:
                    break
                after = max(int(raw["created_utc"]) for raw in page)
                await self.sleep(self.pause_s)
        return out

    def _post(self, raw: dict[str, Any]) -> SocialPost | None:
        text = str(raw.get("selftext") or "")
        if raw.get("removed_by_category") or text.strip() in _GONE:
            return None
        author = raw.get("author")
        return SocialPost(
            post_id=str(raw["id"]),
            platform="reddit",
            source=f"r/{raw['subreddit']}",
            parent_id=None,
            created_at=datetime.fromtimestamp(int(raw["created_utc"]), UTC),
            fetched_at=utc_now(),
            fetched_by="ingest",
            author_hash=author_hash(
                "reddit", None if author in _GONE else author, self.author_salt
            ),
            title=str(raw.get("title") or ""),
            text=text,
            url=f"https://www.reddit.com{raw.get('permalink', '')}",
            score=int(raw.get("score") or 0),
            num_comments=max(0, int(raw.get("num_comments") or 0)),
        )


def _cursors(cache: ParquetCache) -> dict[str, datetime]:
    df = cache.read_partition(_CURSOR, "all")
    if df.empty:
        return {}
    return {
        str(s): datetime.fromtimestamp(int(t), UTC)
        for s, t in zip(df["subreddit"], df["newest"], strict=True)
    }


async def refresh_posts(
    cache: ParquetCache,
    source: PostSource,
    subreddits: Sequence[str],
    session: date,
    now: datetime,
) -> str | None:
    """Store every post newer than the last one seen. Returns what is wrong with
    the archive, or None. What was read before a failure is kept."""
    archive = SocialArchive(cache)
    cursors = _cursors(cache)
    # From where the last run stopped. After weeks without one, only the last
    # days: older posts are not tonight's talk.
    known = {s: t for s, t in cursors.items() if t >= now - _TOO_OLD}
    recent = now - _LOOK_BACK
    failed = False
    for sub in subreddits:
        try:
            posts = await source.listing(sub, known.get(sub, recent), now)
        except DATA_FETCH_ERRORS as e:
            log.warning("team_posts_failed", subreddit=sub, err=type(e).__name__)
            failed = True
            break
        archive.append(session, posts)
        if posts:
            cursors[sub] = max(p.created_at for p in posts)
    if cursors:
        table = pd.DataFrame(
            {
                "subreddit": list(cursors),
                "newest": [int(t.timestamp()) for t in cursors.values()],
            }
        )
        cache.write_partition(_CURSOR, "all", table)
    if failed:
        return "服务器没有响应"
    # An archive that Reddit has shut out still answers, with nothing in it.
    if not any(cursors[sub] >= recent for sub in subreddits if sub in cursors):
        return f"最近 {_LOOK_BACK.days} 天没有新帖子"
    return None


def new_posts(
    cache: ParquetCache, session: date, tickers: Iterable[str], *, blocklist: frozenset[str]
) -> dict[str, list[SocialPost]]:
    """Posts first stored in `session`'s run, by the tickers they mention.
    Names without one are left out."""
    wanted = set(tickers)
    out: dict[str, list[SocialPost]] = {}
    posts = SocialArchive(cache).read(session, session, cutoff=datetime.max.replace(tzinfo=UTC))
    for p in posts:
        found = extract_candidates(f"{p.title or ''} {p.text}", blocklist=blocklist)
        for t in wanted & set(found):
            out.setdefault(t, []).append(p)
    return out
