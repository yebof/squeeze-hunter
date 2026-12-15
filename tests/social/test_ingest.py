"""Phase 3 Task 7: ingest_social (partial failures, sessions, symbols, freshness)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from prawcore.exceptions import ResponseException

from squeeze_hunter.budget.ledger import BudgetLedger
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.ingest.freshness import read_freshness
from squeeze_hunter.social.archive import SocialArchive
from squeeze_hunter.social.ingest import ingest_social, social_session, sources_from_env
from squeeze_hunter.social.reddit_posts import RedditPostsSource
from squeeze_hunter.social.x_posts import XPostsSource
from tests.fakes.fake_praw import FakeReddit, FakeSubreddit, submission
from tests.fakes.fake_social import FakeRedditSource, make_post, tweet, x_transport
from tests.social.test_symbols import NASDAQ, OTHER

NOW = datetime(2026, 12, 10, 22, 30, tzinfo=UTC)
D = date(2026, 12, 10)
SALT = "s" * 16


def _budget(x):
    return Settings().budget.model_copy(
        update={"x_usd_per_trading_session": x, "monthly_usd": 350.0}
    )


async def test_social_ingest_keeps_partial_results_on_rate_limit(tmp_path):
    cache, ledger = (
        ParquetCache(root=tmp_path),
        BudgetLedger(tmp_path, _budget(5.0), clock=lambda: NOW),
    )
    s = Settings()
    s.social.reddit.tier1 = ["wallstreetbets", "Shortsqueeze"]
    s.social.reddit.tier2 = []
    s.social.reddit.tier1_comment_posts = 0
    s.social.x.enabled = True
    s.social.x.discovery_queries = ["q-one", "q-two"]
    s.social.x.discovery_reads_per_day = 400
    praw = FakeReddit(
        {
            "wallstreetbets": FakeSubreddit(
                new_items=[submission(1, NOW, 1, 10), submission(2, NOW, 2, 5)]
            ),
            "Shortsqueeze": FakeSubreddit(
                fail_after=0, error=ResponseException(SimpleNamespace(status_code=429))
            ),
        }
    )
    reddit = RedditPostsSource(praw, s.social.reddit, SALT, clock=lambda: NOW)
    seen = []
    x = XPostsSource(
        "tok",
        ledger,
        "live",
        price_per_read=0.005,
        author_salt=SALT,
        clock=lambda: NOW,
        transport=x_transport(
            [{"data": [tweet(1), tweet(2)], "meta": {"next_token": "n2"}}, 429], seen
        ),
    )
    report = await ingest_social(cache, s, NOW, reddit=reddit, x=x, ledger=ledger)
    assert (report.session, report.reddit_posts, report.x_posts) == (D, 2, 2)
    assert report.failures == [
        "reddit:r/Shortsqueeze:ResponseException:429",
        "x:q0:HTTPStatusError:429",
    ]
    assert not report.ok
    assert len(seen) == 2  # q-two never sent after the failure
    posts = SocialArchive(cache).read(D, D, cutoff=NOW + timedelta(hours=1))
    assert sorted(p.platform for p in posts) == ["reddit", "reddit", "x", "x"]
    stamp = read_freshness(tmp_path)["social_posts"]
    assert stamp["rows"] == 4
    assert (
        stamp["note"]
        == "partial: reddit:r/Shortsqueeze:ResponseException:429; x:q0:HTTPStatusError:429"
    )
    # Settled page + kept 429 reservation.
    assert ledger.session_spent(D, "x") == pytest.approx(2 * 0.005 + 100 * 0.005)


async def test_social_ingest_on_saturday_keys_monday_and_reads_no_x(tmp_path):
    sat, mon = datetime(2026, 12, 12, 22, 30, tzinfo=UTC), date(2026, 12, 14)
    cache, ledger = (
        ParquetCache(root=tmp_path),
        BudgetLedger(tmp_path, _budget(5.0), clock=lambda: sat),
    )
    s = Settings()
    s.social.x.enabled = True
    s.social.x.discovery_queries = ["q-one"]
    post = make_post(created_at=sat - timedelta(hours=1), fetched_at=sat)
    fake, seen = FakeRedditSource([[post]]), []
    x = XPostsSource(
        "tok",
        ledger,
        "live",
        price_per_read=0.005,
        author_salt=SALT,
        transport=x_transport([], seen),
        clock=lambda: sat,
    )
    report = await ingest_social(cache, s, sat, reddit=fake, x=x, ledger=ledger)
    assert (report.session, report.failures, report.x_posts) == (mon, [], 0)
    assert fake.calls == [(sat - timedelta(hours=24), sat)]
    assert seen == []
    assert ledger.session_spent(mon, "x") == 0.0
    assert [p.post_id for p in SocialArchive(cache).read(mon, mon, cutoff=sat)] == [post.post_id]
    stamp = read_freshness(tmp_path)["social_posts"]
    assert (stamp["note"], stamp["rows"], stamp["as_of"]) == (None, 1, post.created_at.isoformat())


def test_social_session_uses_et_date_and_rolls_non_trading_days_forward():
    assert social_session(datetime(2026, 12, 11, 22, 30, tzinfo=UTC)) == date(2026, 12, 11)  # Fri
    # Fri 19:30 ET, already Saturday in UTC.
    assert social_session(datetime(2026, 12, 12, 0, 30, tzinfo=UTC)) == date(2026, 12, 11)
    assert social_session(datetime(2026, 12, 12, 22, 30, tzinfo=UTC)) == date(2026, 12, 14)  # Sat
    assert social_session(datetime(2026, 12, 24, 22, 30, tzinfo=UTC)) == date(
        2026, 12, 24
    )  # half day
    assert social_session(datetime(2026, 12, 25, 22, 30, tzinfo=UTC)) == date(2026, 12, 28)  # Xmas


async def test_ingest_social_refreshes_symbols_weekly_and_survives_fetch_failure(tmp_path):
    calls = []

    async def fetch():
        calls.append(1)
        return NASDAQ, OTHER

    s, ledger = Settings(), BudgetLedger(tmp_path, _budget(0.0), clock=lambda: NOW)

    def run(now):
        return ingest_social(
            ParquetCache(root=tmp_path),
            s,
            now,
            reddit=None,
            x=None,
            ledger=ledger,
            symbol_fetch=fetch,
        )

    assert (await run(NOW)).symbols == "updated"
    assert (await run(NOW + timedelta(days=2))).symbols == "skipped:fresh"
    assert (await run(NOW + timedelta(days=7))).symbols == "updated"
    assert len(calls) == 2

    async def down():
        raise httpx.ConnectError("down")

    r = await ingest_social(
        ParquetCache(root=tmp_path / "b"),
        s,
        NOW,
        reddit=FakeRedditSource([[make_post()]]),
        x=None,
        ledger=ledger,
        symbol_fetch=down,
    )
    assert r.symbols == "failed:ConnectError"
    assert r.failures == ["symbols:ConnectError"]
    assert r.reddit_posts == 1


def test_sources_from_env_requires_salt_and_enabled_x(tmp_path, monkeypatch):
    for k in (
        "SOCIAL_AUTHOR_SALT",
        "REDDIT_CLIENT_ID",
        "REDDIT_CLIENT_SECRET",
        "REDDIT_USER_AGENT",
        "X_BEARER_TOKEN",
    ):
        monkeypatch.delenv(k, raising=False)
    s, ledger = Settings(), BudgetLedger(tmp_path, _budget(0.0), clock=lambda: NOW)
    s.social.x.enabled = True
    monkeypatch.setenv("X_BEARER_TOKEN", "tok")
    assert sources_from_env(s, ledger) == (None, None)
    monkeypatch.setenv("SOCIAL_AUTHOR_SALT", "short")
    assert sources_from_env(s, ledger) == (None, None)
    monkeypatch.setenv("SOCIAL_AUTHOR_SALT", SALT)
    reddit, x = sources_from_env(s, ledger)
    assert reddit is None
    assert isinstance(x, XPostsSource)
    assert x.price_per_read == s.budget.prices.x_post_read_usd
    for k, v in (
        ("REDDIT_CLIENT_ID", "id"),
        ("REDDIT_CLIENT_SECRET", "sec"),
        ("REDDIT_USER_AGENT", "ua"),
    ):
        monkeypatch.setenv(k, v)
    s.social.x.enabled = False
    reddit, x = sources_from_env(s, ledger)
    assert isinstance(reddit, RedditPostsSource)
    assert x is None
