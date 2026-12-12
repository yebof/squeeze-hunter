"""Social-data fakes: posts and a scripted Reddit source."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import httpx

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


def tweet(i: int, likes: int = 1) -> dict[str, Any]:
    return {
        "id": str(1000 + i),
        "text": f"$GME tweet {i}",
        "created_at": "2026-12-10T21:00:00.000Z",
        "author_id": f"u{i}",
        "public_metrics": {"like_count": likes, "reply_count": 2, "retweet_count": 0},
    }


def x_transport(
    responses: list[dict[str, Any] | int],
    seen: list[httpx.Request],
    events: list[str] | None = None,
) -> httpx.MockTransport:
    """Pops the next response per request; an int is that HTTP status."""
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if events is not None:
            events.append(f"request:{request.url.params.get('max_results')}")
        item = queue.pop(0)
        if isinstance(item, int):
            return httpx.Response(item, json={"title": "error"})
        return httpx.Response(200, json=item)

    return httpx.MockTransport(handler)
