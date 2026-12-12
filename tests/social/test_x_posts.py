"""Phase 3 Task 6: XPostsSource (reserve before every request, settle reads)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from squeeze_hunter.budget.ledger import BudgetLedger
from squeeze_hunter.config import Settings
from squeeze_hunter.social.protocol import SocialFetchIncomplete
from squeeze_hunter.social.x_posts import XPostsSource, cashtag_query
from tests.fakes.fake_social import tweet, x_transport

NOW = datetime(2026, 12, 10, 22, 30, tzinfo=UTC)  # Thu 17:30 ET
D = date(2026, 12, 10)


class _SpyLedger(BudgetLedger):
    events: list[str]

    async def reserve(self, **kw):
        self.events.append(f"reserve:{kw['usd']:.3f}")
        return await super().reserve(**kw)

    async def settle(self, res, *, actual_usd, detail):
        self.events.append(f"settle:{actual_usd:.3f}")
        return await super().settle(res, actual_usd=actual_usd, detail=detail)

    async def keep_reserved(self, res, *, reason):
        self.events.append("keep_reserved")
        return await super().keep_reserved(res, reason=reason)


def _ledger(tmp_path, x_cap) -> _SpyLedger:
    cfg = Settings().budget.model_copy(
        update={"x_usd_per_trading_session": x_cap, "monthly_usd": 350.0}
    )
    led = _SpyLedger(tmp_path, cfg, clock=lambda: NOW)
    led.events = []
    return led


def _src(ledger, transport, clock=lambda: NOW) -> XPostsSource:
    return XPostsSource(
        "tok",
        ledger,
        "live",
        price_per_read=0.005,
        author_salt="s" * 16,
        transport=transport,
        clock=clock,
    )


async def test_x_search_reserves_before_each_request_and_settles_actual_reads(tmp_path):
    ledger, seen = _ledger(tmp_path, 5.0), []
    t = x_transport(
        [
            {"data": [tweet(1), tweet(2), tweet(3)], "meta": {"next_token": "n2"}},
            {"data": [tweet(4), tweet(5)], "meta": {}},
        ],
        seen,
        ledger.events,
    )
    posts = await _src(ledger, t).search(
        "q", D, 150, "ingest", since=NOW - timedelta(hours=24), stage="social_ingest"
    )
    assert ledger.events == [
        "reserve:0.500",
        "request:100",
        "settle:0.015",
        "reserve:0.250",
        "request:50",
        "settle:0.010",
    ]
    assert seen[0].headers["Authorization"] == "Bearer tok"
    assert seen[0].url.params["start_time"] == "2026-12-09T22:30:00Z"
    assert "next_token" not in seen[0].url.params
    assert seen[1].url.params["next_token"] == "n2"
    p = posts[0]
    assert (p.post_id, p.platform, p.source, p.score, p.num_comments, p.fetched_at) == (
        "1001",
        "x",
        "x",
        1,
        2,
        NOW,
    )
    assert p.url == "https://x.com/i/web/status/1001"
    assert p.author_hash not in ("", "u1")
    assert ledger.session_spent(D, "x") == pytest.approx(0.025)


async def test_x_search_stops_with_partial_posts_when_budget_refuses(tmp_path):
    ledger, seen = _ledger(tmp_path, 0.6), []
    t = x_transport([{"data": [tweet(i) for i in range(100)], "meta": {"next_token": "n2"}}], seen)
    with pytest.raises(SocialFetchIncomplete) as ei:
        await _src(ledger, t).search("q", D, 200, "ingest")
    assert len(ei.value.posts) == 100
    assert ei.value.failures == ["budget_exhausted"]
    assert len(seen) == 1


async def test_x_search_keeps_reservation_when_request_fails(tmp_path):
    ledger, seen = _ledger(tmp_path, 5.0), []
    with pytest.raises(SocialFetchIncomplete) as ei:
        await _src(ledger, x_transport([429], seen)).search("q", D, 100, "ingest")
    assert ei.value.posts == []
    assert ei.value.failures == ["HTTPStatusError:429"]
    assert ledger.events[-1] == "keep_reserved"
    assert ledger.session_spent(D, "x") == pytest.approx(0.5)


async def test_x_search_never_requests_on_non_trading_day_and_always_terminates(tmp_path):
    ledger, seen = _ledger(tmp_path, 5.0), []
    sat = datetime(2026, 12, 12, 22, 30, tzinfo=UTC)
    src = _src(ledger, x_transport([], seen), clock=lambda: sat)
    assert await src.search("q", date(2026, 12, 14), 600, "ingest") == []
    assert seen == []
    assert ledger.events == []
    endless, seen2 = [{"meta": {"result_count": 0, "next_token": "again"}}] * 10, []
    assert await _src(ledger, x_transport(endless, seen2)).search("q", D, 250, "ingest") == []
    assert [r.url.params["max_results"] for r in seen2] == ["100", "100", "50"]


def test_cashtag_query_validates_ticker_and_repr_hides_secrets(tmp_path):
    assert cashtag_query("GME", use_operator=True) == "$GME -is:retweet"
    # Review I2 / spec §5.1: the fallback is the plain $TICKER keyword, never
    # the bare word (which would buy reads about "ON", "IT", "NOW" ...).
    assert cashtag_query("GME", use_operator=False) == '"$GME" -is:retweet'
    assert cashtag_query("BRK.B", use_operator=True) == '"$BRK.B" -is:retweet'
    with pytest.raises(ValueError, match="ticker"):
        cashtag_query("GME OR $AMC", use_operator=True)
    src = XPostsSource(
        "secret-token",
        _ledger(tmp_path, 5.0),
        "live",
        price_per_read=0.005,
        author_salt="salt-salt-salt-16",
    )
    assert "secret-token" not in repr(src)
    assert "salt-salt-salt-16" not in repr(src)
