"""Reddit posts through PRAW (spec 2026-12-12 §5.1).

Tier-1 subreddits: every new post in the window plus the top-level comments
of the highest-scoring posts. Tier-2: hot posts in the window, no comments.
PRAW is synchronous, so each subreddit is fetched in a worker thread. Only
this module imports praw / prawcore."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from prawcore.exceptions import RequestException, ResponseException

from squeeze_hunter.config import RedditCfg
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.social.protocol import SocialFetchIncomplete
from squeeze_hunter.social.schema import SocialPost, author_hash, utc_now

log = get_logger("social.reddit")

_UNIT_ERRORS = (RequestException, ResponseException, TimeoutError, OSError)
_LISTING_CAP = 1000
_REDDIT = "https://www.reddit.com"


def _created(item: Any) -> datetime:
    return datetime.fromtimestamp(float(item.created_utc), tz=UTC)


def _failure(name: str, e: BaseException) -> tuple[str, int | None]:
    status = None
    if isinstance(e, ResponseException):
        status = getattr(getattr(e, "response", None), "status_code", None)
    text = f"r/{name}:{type(e).__name__}"
    return (f"{text}:{status}" if status is not None else text), status


@dataclass
class RedditPostsSource:
    reddit: Any
    cfg: RedditCfg
    author_salt: str = field(repr=False)
    clock: Callable[[], datetime] = utc_now
    fetched_by: str = "ingest"
    name: str = "reddit"

    @classmethod
    def from_credentials(
        cls,
        client_id: str,
        client_secret: str,
        user_agent: str,
        *,
        cfg: RedditCfg,
        author_salt: str,
    ) -> RedditPostsSource:
        import praw

        reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
            ratelimit_seconds=60,
            check_for_async=False,
        )
        reddit.read_only = True
        return cls(reddit, cfg, author_salt)

    def _author(self, item: Any) -> str:
        author = getattr(item, "author", None)
        return author_hash("reddit", None if author is None else author.name, self.author_salt)

    def _post(self, sub: str, item: Any, fetched_at: datetime) -> SocialPost:
        return SocialPost(
            post_id=item.fullname,
            platform="reddit",
            source=f"r/{sub}",
            parent_id=None,
            created_at=_created(item),
            fetched_at=fetched_at,
            fetched_by=self.fetched_by,
            author_hash=self._author(item),
            title=item.title,
            text=item.selftext or "",
            url=_REDDIT + item.permalink,
            score=int(item.score),
            num_comments=int(item.num_comments),
        )

    def _comment(self, sub: str, item: Any, fetched_at: datetime) -> SocialPost:
        return SocialPost(
            post_id=item.fullname,
            platform="reddit",
            source=f"r/{sub}",
            parent_id=item.parent_id,
            created_at=_created(item),
            fetched_at=fetched_at,
            fetched_by=self.fetched_by,
            author_hash=self._author(item),
            title=None,
            text=item.body or "",
            url=_REDDIT + item.permalink,
            score=int(item.score),
            num_comments=0,
        )

    def _fetch_one(
        self, name: str, tier: Literal[1, 2], since: datetime, until: datetime
    ) -> tuple[list[SocialPost], BaseException | None]:
        """One subreddit, in a worker thread. Keeps what was read before an
        error."""
        posts: list[Any] = []
        comments: list[Any] = []
        error: BaseException | None = None
        try:
            subreddit = self.reddit.subreddit(name)
            if tier == 1:
                read = 0
                left_window = False
                for item in subreddit.new(limit=None):
                    read += 1
                    created = _created(item)
                    if created >= until:
                        continue
                    if created < since:
                        left_window = True
                        break
                    posts.append(item)
                if read >= _LISTING_CAP and not left_window:
                    log.warning("reddit_listing_cap_reached", subreddit=name, read=read)
                top = sorted(posts, key=lambda p: p.score, reverse=True)
                for item in top[: self.cfg.tier1_comment_posts]:
                    item.comments.replace_more(limit=0)
                    for c in item.comments:
                        if since <= _created(c) < until:
                            comments.append(c)
            else:
                for item in subreddit.hot(limit=self.cfg.tier2_hot_limit):
                    if since <= _created(item) < until:
                        posts.append(item)
        except _UNIT_ERRORS as e:
            error = e
        fetched_at = self.clock()
        out = [self._post(name, p, fetched_at) for p in posts]
        out += [self._comment(name, c, fetched_at) for c in comments]
        return out, error

    async def fetch_posts(self, since: datetime, until: datetime) -> list[SocialPost]:
        units: list[tuple[str, Literal[1, 2]]] = [(n, 1) for n in self.cfg.tier1]
        units += [(n, 2) for n in self.cfg.tier2]
        collected: list[SocialPost] = []
        failures: list[str] = []
        rate_limited = False
        for name, tier in units:
            if rate_limited:
                failures.append(f"r/{name}:skipped_after_429")
                continue
            posts, error = await asyncio.to_thread(self._fetch_one, name, tier, since, until)
            collected.extend(posts)
            if error is not None:
                text, status = _failure(name, error)
                failures.append(text)
                log.warning("reddit_unit_failed", subreddit=name, failure=text, kept=len(posts))
                rate_limited = status == 429
        seen: set[str] = set()
        unique = []
        for p in collected:
            if p.post_id not in seen:
                seen.add(p.post_id)
                unique.append(p)
        if failures:
            raise SocialFetchIncomplete(unique, failures)
        return unique
