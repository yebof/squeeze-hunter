"""Phase 3 Task 5: RedditPostsSource (tiers, comments, partial failures)."""

from __future__ import annotations

import re
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from prawcore.exceptions import RequestException, ResponseException

from squeeze_hunter.config import RedditCfg, Settings, load_settings
from squeeze_hunter.social.protocol import SocialFetchIncomplete
from squeeze_hunter.social.reddit_posts import RedditPostsSource
from tests.fakes.fake_praw import FakeComment, FakeReddit, FakeRedditor, FakeSubreddit, submission

UNTIL = datetime(2026, 12, 10, 22, 30, tzinfo=UTC)
SINCE = UNTIL - timedelta(hours=24)
SALT = "s" * 16
YAML = Path(__file__).resolve().parents[2] / "config" / "settings.example.yml"


def _sub(i, h, s, **kw):
    return submission(i, UNTIL, h, s, **kw)


async def test_reddit_tier1_reads_new_window_and_top_post_comments():
    c1 = FakeComment(
        "c1",
        "borrow fee 80%",
        FakeRedditor("bob"),
        (UNTIL - timedelta(minutes=30)).timestamp(),
        3,
        "/r/wallstreetbets/comments/s2/x/c1/",
        "t3_s2",
    )
    wsb = FakeSubreddit(
        new_items=[
            _sub(1, 1, 10),
            _sub(2, 2, 50, comments=[c1]),
            _sub(5, 3, 5, author=None),
            _sub(3, 25, 99),
            _sub(4, 26, 1),
        ]
    )
    src = RedditPostsSource(
        FakeReddit({"wallstreetbets": wsb}),
        RedditCfg(tier1=["wallstreetbets"], tier2=[], tier1_comment_posts=1),
        SALT,
        clock=lambda: UNTIL,
    )
    posts = await src.fetch_posts(SINCE, UNTIL)
    assert [p.post_id for p in posts] == ["t3_s1", "t3_s2", "t3_s5", "t1_c1"]
    assert wsb.consumed == 4  # stopped at the first post older than since
    assert wsb.new_limit is None
    p, c = posts[1], posts[3]
    assert (p.source, p.url, p.fetched_by, p.fetched_at) == (
        "r/wallstreetbets",
        "https://www.reddit.com/r/wallstreetbets/comments/s2/",
        "ingest",
        UNTIL,
    )
    assert re.fullmatch(r"[0-9a-f]{64}", p.author_hash)
    assert posts[2].author_hash == ""
    assert (c.parent_id, c.title, c.num_comments) == ("t3_s2", None, 0)
    # Only the top-scoring post was expanded.
    assert wsb.new_items[0].comments.replace_more_calls == []


async def test_reddit_tier2_reads_hot_only_and_runs_off_the_event_loop():
    c9 = FakeComment(
        "c9", "nice", None, (UNTIL - timedelta(minutes=5)).timestamp(), 1, "/c9/", "t3_s1"
    )
    stocks = FakeSubreddit(hot_items=[_sub(1, 1, 10, comments=[c9]), _sub(2, 30, 99)])
    src = RedditPostsSource(
        FakeReddit({"stocks": stocks}), RedditCfg(tier1=[], tier2=["stocks"]), SALT
    )
    posts = await src.fetch_posts(SINCE, UNTIL)
    assert [p.post_id for p in posts] == ["t3_s1"]
    assert stocks.hot_limit == 100
    assert stocks.new_limit is None
    assert stocks.hot_items[0].comments.replace_more_calls == []
    assert stocks.thread_ids
    assert all(t != threading.get_ident() for t in stocks.thread_ids)


async def test_reddit_partial_failure_raises_incomplete_with_fetched_posts():
    subs = {
        "a": FakeSubreddit(new_items=[_sub(1, 1, 1)]),
        "b": FakeSubreddit(
            new_items=[_sub(2, 1, 1), _sub(3, 2, 1)],
            fail_after=1,
            error=RequestException(OSError("reset"), (), {}),
        ),
        "c": FakeSubreddit(new_items=[_sub(4, 1, 1)]),
    }
    src = RedditPostsSource(
        FakeReddit(subs), RedditCfg(tier1=["a", "b", "c"], tier2=[], tier1_comment_posts=0), SALT
    )
    with pytest.raises(SocialFetchIncomplete) as ei:
        await src.fetch_posts(SINCE, UNTIL)
    assert [p.post_id for p in ei.value.posts] == ["t3_s1", "t3_s2", "t3_s4"]
    assert ei.value.failures == ["r/b:RequestException"]


async def test_reddit_stops_remaining_subreddits_after_429():
    subs = {
        "a": FakeSubreddit(new_items=[_sub(1, 1, 1)]),
        "b": FakeSubreddit(fail_after=0, error=ResponseException(SimpleNamespace(status_code=429))),
        "c": FakeSubreddit(new_items=[_sub(4, 1, 1)]),
    }
    fake = FakeReddit(subs)
    src = RedditPostsSource(
        fake, RedditCfg(tier1=["a", "b", "c"], tier2=[], tier1_comment_posts=0), SALT
    )
    with pytest.raises(SocialFetchIncomplete) as ei:
        await src.fetch_posts(SINCE, UNTIL)
    assert ei.value.failures == ["r/b:ResponseException:429", "r/c:skipped_after_429"]
    assert "c" not in fake.requested


def test_reddit_cfg_defaults_match_spec_and_yaml():
    for cfg in (Settings().social.reddit, load_settings(YAML).social.reddit):
        assert cfg.tier1 == ["wallstreetbets", "Shortsqueeze", "smallstreetbets", "Superstonk"]
        assert cfg.tier2 == ["stocks", "options", "StockMarket"]
        assert (cfg.tier1_comment_posts, cfg.tier2_hot_limit) == (30, 100)
