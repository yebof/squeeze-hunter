"""Hand-written PRAW stand-ins: only the surface RedditPostsSource uses."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any


@dataclass
class FakeRedditor:
    name: str


@dataclass
class FakeComment:
    id: str
    body: str
    author: FakeRedditor | None
    created_utc: float
    score: int
    permalink: str
    parent_id: str

    @property
    def fullname(self) -> str:
        return f"t1_{self.id}"


@dataclass
class FakeCommentForest:
    comments: list[FakeComment] = field(default_factory=list)
    error: BaseException | None = None
    replace_more_calls: list[int | None] = field(default_factory=list)

    def replace_more(self, limit: int | None = 32) -> list[Any]:
        self.replace_more_calls.append(limit)
        return []

    def __iter__(self) -> Iterator[FakeComment]:
        if self.error is not None:
            raise self.error
        return iter(self.comments)


@dataclass
class FakeSubmission:
    id: str
    title: str
    selftext: str
    author: FakeRedditor | None
    created_utc: float
    score: int
    num_comments: int
    permalink: str
    comments: FakeCommentForest = field(default_factory=FakeCommentForest)

    @property
    def fullname(self) -> str:
        return f"t3_{self.id}"


@dataclass
class FakeSubreddit:
    new_items: Any = ()
    hot_items: Any = ()
    error: BaseException | None = None
    fail_after: int | None = None
    new_limit: int | None = None
    hot_limit: int | None = None
    consumed: int = 0
    thread_ids: list[int] = field(default_factory=list)

    def _gen(self, items: Any) -> Iterator[Any]:
        items = list(items)
        for i, item in enumerate(items):
            self.thread_ids.append(threading.get_ident())
            if self.fail_after is not None and i >= self.fail_after and self.error is not None:
                raise self.error
            self.consumed += 1
            yield item
        if self.fail_after is not None and self.fail_after >= len(items) and self.error is not None:
            raise self.error

    def new(self, limit: int | None = 100) -> Iterator[Any]:
        self.new_limit = limit
        return self._gen(self.new_items)

    def hot(self, limit: int | None = 100) -> Iterator[Any]:
        self.hot_limit = limit
        return self._gen(self.hot_items)


@dataclass
class FakeReddit:
    subs: dict[str, FakeSubreddit]
    requested: list[str] = field(default_factory=list)

    def subreddit(self, name: str) -> FakeSubreddit:
        self.requested.append(name)
        return self.subs[name]


def submission(
    i: int,
    until: datetime,
    hours_before_until: float,
    score: int,
    author: str | None = "alice",
    comments: tuple[FakeComment, ...] | list[FakeComment] = (),
) -> FakeSubmission:
    return FakeSubmission(
        id=f"s{i}",
        title=f"post {i}",
        selftext="$GME",
        author=None if author is None else FakeRedditor(author),
        created_utc=(until - timedelta(hours=hours_before_until)).timestamp(),
        score=score,
        num_comments=len(comments),
        permalink=f"/r/wallstreetbets/comments/s{i}/",
        comments=FakeCommentForest(list(comments)),
    )
