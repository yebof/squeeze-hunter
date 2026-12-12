"""Social-data fakes: posts and a scripted Reddit source."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from squeeze_hunter.social.schema import SocialPost


def make_post(**overrides: Any) -> SocialPost:
    base: dict[str, Any] = {
        "post_id": "t3_p1",
        "platform": "reddit",
        "source": "r/wallstreetbets",
        "parent_id": None,
        "created_at": datetime(2026, 12, 11, 20, 0, tzinfo=UTC),
        "fetched_at": datetime(2026, 12, 11, 22, 31, tzinfo=UTC),
        "fetched_by": "ingest",
        "author_hash": "0" * 64,
        "title": "GME squeeze",
        "text": "$GME borrow fee up",
        "url": "https://www.reddit.com/r/wallstreetbets/comments/p1/",
        "score": 10,
        "num_comments": 2,
    }
    base.update(overrides)
    return SocialPost(**base)


@dataclass
class FakeRedditSource:
    """Each fetch_posts pops the next script item: posts are returned, an
    exception is raised."""

    script: list[list[SocialPost] | BaseException]
    name: str = "reddit"
    calls: list[tuple[datetime, datetime]] = field(default_factory=list)

    async def fetch_posts(self, since: datetime, until: datetime) -> list[SocialPost]:
        self.calls.append((since, until))
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item
