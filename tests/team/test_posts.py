"""Post text from the Reddit archive (spec 2026-12-22 §5.1). All posts here
are invented."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.team.sources.posts import ArcticShift, new_posts, refresh_posts

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "arctic_posts.json").read_text())["data"]
T0 = datetime.fromtimestamp(1797500000, UTC)
NOW = T0 + timedelta(days=1)
SESSION = date(2026, 12, 17)
SALT = "s" * 16


class Archive:
    """Serves posts by subreddit, oldest first, like the real listing."""

    def __init__(self, posts: list[dict[str, Any]], status: int = 200) -> None:
        self.posts, self.status = posts, status
        self.params: list[dict[str, str]] = []

    def source(self, page_size: int = 100) -> ArcticShift:
        def handler(request: httpx.Request) -> httpx.Response:
            q = dict(request.url.params)
            self.params.append(q)
            if self.status != 200:
                return httpx.Response(self.status, json={"data": None, "error": "x"})
            hits = [
                p
                for p in self.posts
                if p["subreddit"] == q["subreddit"]
                and int(q["after"]) < p["created_utc"] < int(q["before"])
            ]
            return httpx.Response(200, json={"data": hits[: int(q["limit"])]})

        async def sleep(_: float) -> None:
            return None

        return ArcticShift(
            SALT, transport=httpx.MockTransport(handler), sleep=sleep, page_size=page_size
        )


@pytest.fixture
def cache(tmp_path: Path) -> ParquetCache:
    return ParquetCache(root=tmp_path)


async def refresh(cache: ParquetCache, a: Archive, session: date = SESSION, now: datetime = NOW):
    return await refresh_posts(cache, a.source(), ["wallstreetbets"], session, now)


async def test_removed_posts_are_dropped_and_authors_are_hashed(cache: ParquetCache) -> None:
    posts = await Archive(FIXTURE).source().listing("wallstreetbets", T0 - timedelta(1), NOW)
    assert [p.post_id for p in posts] == ["aa1", "aa2", "aa4"]
    assert all(len(p.author_hash) == 64 for p in posts)
    assert posts[2].score == 0
    assert posts[0].url == "https://www.reddit.com/r/wallstreetbets/comments/aa1/x/"


async def test_the_listing_pages_by_time_until_it_is_short() -> None:
    a = Archive([p for p in FIXTURE if p["id"] != "aa3"])
    posts = await a.source(page_size=2).listing("wallstreetbets", T0 - timedelta(1), NOW)
    assert [p.post_id for p in posts] == ["aa1", "aa2", "aa4"]
    assert [q["after"] for q in a.params][1] == "1797500100"
    assert {q["sort"] for q in a.params} == {"asc"}


async def test_only_posts_about_the_ticker_are_given(cache: ParquetCache) -> None:
    assert await refresh(cache, Archive(FIXTURE)) is None
    got = new_posts(cache, SESSION, ["CAR", "GME", "OKLO"], blocklist=frozenset({"CAR"}))
    # A blocked word counts only as a cashtag; "a car" is never the stock.
    assert {t: [p.post_id for p in ps] for t, ps in got.items()} == {
        "CAR": ["aa1", "aa4"],
        "GME": ["aa4"],
    }


async def test_the_next_run_asks_only_for_newer_posts(cache: ParquetCache) -> None:
    a = Archive(FIXTURE)
    await refresh(cache, a)
    a.params.clear()
    await refresh(cache, a, date(2026, 12, 18), NOW + timedelta(days=1))
    assert a.params[0]["after"] == "1797500300"
    assert new_posts(cache, date(2026, 12, 18), ["GME"], blocklist=frozenset()) == {}


async def test_a_first_run_looks_three_days_back(cache: ParquetCache) -> None:
    a = Archive(FIXTURE)
    await refresh(cache, a)
    assert a.params[0]["after"] == str(int((NOW - timedelta(days=3)).timestamp()))


async def test_source_down_is_reported_after_one_retry(cache: ParquetCache) -> None:
    a = Archive(FIXTURE, status=530)
    wrong = await refresh_posts(cache, a.source(), ["wallstreetbets", "Shortsqueeze"], SESSION, NOW)
    assert wrong == "服务器没有响应"
    assert len(a.params) == 2  # one retry, then the other subreddits are not tried


async def test_posts_read_before_a_failure_are_kept(cache: ParquetCache) -> None:
    good = Archive(FIXTURE)
    source = good.source()

    async def listing(subreddit: str, since: datetime, until: datetime):
        if subreddit == "bad":
            raise httpx.ConnectError("x")
        return await ArcticShift.listing(source, subreddit, since, until)

    source.listing = listing  # type: ignore[method-assign]
    subs = ["wallstreetbets", "bad"]
    assert await refresh_posts(cache, source, subs, SESSION, NOW) == "服务器没有响应"
    assert new_posts(cache, SESSION, ["GME"], blocklist=frozenset())["GME"]


async def test_an_archive_that_stopped_collecting_is_no_silence(cache: ParquetCache) -> None:
    # On 2026-12-17 Reddit blocked the archive. For four days it answered every
    # request with "200, no posts", which read as "nobody talks about it".
    a = Archive(FIXTURE)
    assert await refresh(cache, a) is None
    assert (
        await refresh(cache, a, date(2026, 12, 18), T0 + timedelta(days=2)) is None
    )  # its usual lag
    late = T0 + timedelta(days=4)
    assert await refresh(cache, a, date(2026, 12, 21), late) == "档案从 2026-12-17 起没有新帖子"


async def test_an_empty_archive_is_no_silence_either(cache: ParquetCache) -> None:
    assert await refresh(cache, Archive([])) == "档案里没有最近 3 天的帖子"


async def test_one_quiet_forum_is_no_outage(cache: ParquetCache) -> None:
    subs = ["wallstreetbets", "Shortsqueeze"]
    assert await refresh_posts(cache, Archive(FIXTURE).source(), subs, SESSION, NOW) is None


async def test_posts_from_before_a_long_outage_are_not_tonights_talk(cache: ParquetCache) -> None:
    a = Archive(FIXTURE)
    await refresh(cache, a)
    back = T0 + timedelta(days=30)
    old = {**FIXTURE[0], "id": "old1", "created_utc": int((T0 + timedelta(days=5)).timestamp())}
    new = {**FIXTURE[0], "id": "new1", "created_utc": int((back - timedelta(days=1)).timestamp())}
    a.posts = [*FIXTURE, old, new]
    a.params.clear()
    night = date(2027, 1, 15)
    assert await refresh(cache, a, night, back) is None
    assert a.params[0]["after"] == str(int((back - timedelta(days=3)).timestamp()))
    got = new_posts(cache, night, ["CAR"], blocklist=frozenset({"CAR"}))
    assert [p.post_id for p in got["CAR"]] == ["new1"]


def test_a_salt_is_required() -> None:
    with pytest.raises(ValueError, match="salt"):
        ArcticShift("short")
