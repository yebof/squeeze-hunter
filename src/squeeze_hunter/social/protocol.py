"""The social source protocol and partial-result signalling."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from squeeze_hunter.social.schema import SocialPost


class SocialSource(Protocol):
    name: str

    async def fetch_posts(self, since: datetime, until: datetime) -> list[SocialPost]: ...


class SocialFetchIncomplete(Exception):  # noqa: N818 (index contract name)
    """A fetch where some unit failed (or the X budget refused). `posts` holds
    everything fetched before and after the failures; callers keep them."""

    def __init__(self, posts: list[SocialPost], failures: list[str]) -> None:
        super().__init__("; ".join(failures))
        self.posts = posts
        self.failures = failures
