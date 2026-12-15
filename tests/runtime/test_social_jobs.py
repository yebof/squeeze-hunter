"""Phase 3 Task 8: RuntimeContext social ingest and premarket social delta."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

from squeeze_hunter.budget.ledger import BudgetLedger
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.decision.source import PlanSlot
from squeeze_hunter.monitor.alerts import Severity
from squeeze_hunter.runtime import RuntimeContext
from squeeze_hunter.social.archive import SocialArchive
from squeeze_hunter.social.protocol import SocialFetchIncomplete
from squeeze_hunter.social.x_posts import XPostsSource
from tests.fakes.fake_social import FakeRedditSource, make_post, tweet, x_transport

MON = datetime(2026, 12, 14, 12, 30, tzinfo=UTC)  # 07:30 ET


def _rc(tmp_path, **kw) -> RuntimeContext:
    return RuntimeContext(
        cache=ParquetCache(root=tmp_path), settings=Settings(), tickers=[], mode="sim", **kw
    )


def _budget(x):
    return Settings().budget.model_copy(
        update={"x_usd_per_trading_session": x, "monthly_usd": 350.0}
    )


@dataclass
class _Alerts:
    sent: list = field(default_factory=list)

    async def send(self, text, severity):
        self.sent.append((text, severity))


async def test_social_ingest_safe_archives_and_sends_low_alert_on_failures(tmp_path):
    post = make_post(
        created_at=datetime(2026, 12, 10, 21, tzinfo=UTC),
        fetched_at=datetime(2026, 12, 10, 22, 31, tzinfo=UTC),
    )
    rc = _rc(
        tmp_path,
        social_sources=(
            FakeRedditSource([SocialFetchIncomplete([post], ["r/b:RequestException"])]),
            None,
        ),
        symbol_fetch=None,
    )
    rc.alerts = _Alerts()
    assert await rc.social_ingest_safe(datetime(2026, 12, 10, 22, 30, tzinfo=UTC)) is True
    archived = SocialArchive(rc.cache).read(date(2026, 12, 10), date(2026, 12, 10), cutoff=MON)
    assert [p.post_id for p in archived] == ["t3_p1"]
    ((text, sev),) = rc.alerts.sent
    assert sev is Severity.LOW
    assert "reddit:r/b:RequestException" in text


async def test_social_ingest_safe_returns_false_on_programming_error(tmp_path):
    rc = _rc(tmp_path, social_sources=(FakeRedditSource([AttributeError("bug")]), None))
    assert await rc.social_ingest_safe(datetime(2026, 12, 10, 22, 30, tzinfo=UTC)) is False


def test_runtime_sim_mode_never_builds_social_sources_from_env(tmp_path, monkeypatch):
    for k, v in (
        ("SOCIAL_AUTHOR_SALT", "s" * 16),
        ("REDDIT_CLIENT_ID", "id"),
        ("REDDIT_CLIENT_SECRET", "x"),
        ("REDDIT_USER_AGENT", "ua"),
        ("X_BEARER_TOKEN", "tok"),
    ):
        monkeypatch.setenv(k, v)
    assert _rc(tmp_path)._social_sources() == (None, None)


async def test_social_premarket_archives_planned_ticker_posts_as_premarket(tmp_path):
    rc = _rc(tmp_path)
    rc.settings.social.x.enabled = True
    rc.budget_ledger = BudgetLedger(tmp_path, _budget(5.0), clock=lambda: MON)
    seen = []
    x = XPostsSource(
        "tok",
        rc.budget_ledger,
        "live",
        price_per_read=0.005,
        author_salt="s" * 16,
        clock=lambda: MON,
        transport=x_transport([{"data": [tweet(1)], "meta": {}}], seen),
    )
    reddit = FakeRedditSource(
        [
            [
                make_post(post_id="t3_g", text="$GME overnight"),
                make_post(post_id="t3_a", title="AMC", text="AMC only"),
            ]
        ]
    )
    rc.social_sources = (reddit, x)
    rc.plan_slots["agent"] = PlanSlot(
        source="agent",
        session=date(2026, 12, 11),
        status="ok",
        score_threshold=0.6,
        rows=[{"ticker": "GME"}],
    )
    assert await rc.social_premarket_safe(MON) is True
    got = SocialArchive(rc.cache).read(
        date(2026, 12, 14), date(2026, 12, 14), cutoff=MON, fetched_by=None
    )
    assert {p.post_id for p in got} == {"t3_g", "1001"}
    assert {p.fetched_by for p in got} == {"premarket"}
    assert reddit.calls == [(MON - timedelta(hours=14), MON)]
    assert [(r.url.params["query"], r.url.params["max_results"]) for r in seen] == [
        ("$GME -is:retweet", "40")
    ]


async def test_social_premarket_noops_on_holiday_and_on_stale_or_failed_slot(tmp_path):
    reddit = FakeRedditSource([])
    rc = _rc(tmp_path, social_sources=(reddit, None))
    rc.plan_slots["agent"] = PlanSlot(
        source="agent",
        session=date(2026, 12, 24),
        status="ok",
        score_threshold=0.6,
        rows=[{"ticker": "GME"}],
    )
    # Christmas.
    assert await rc.social_premarket_safe(datetime(2026, 12, 25, 12, 30, tzinfo=UTC)) is True
    rc.plan_slots["agent"] = PlanSlot(
        source="agent",
        session=date(2026, 12, 10),
        status="ok",
        score_threshold=0.6,
        rows=[{"ticker": "GME"}],
    )
    assert await rc.social_premarket_safe(MON) is True  # stale slot
    rc.plan_slots["agent"] = PlanSlot(
        source="agent",
        session=date(2026, 12, 11),
        status="failed:deadline",
        score_threshold=0.6,
        rows=[],
    )
    assert await rc.social_premarket_safe(MON) is True
    assert reddit.calls == []


async def test_social_ingest_alerts_when_no_source_is_configured(tmp_path):
    """Review I1: outside sim, a missing salt / credential must not look healthy."""
    from squeeze_hunter.ingest.freshness import read_freshness
    from tests.social.test_symbols import NASDAQ, OTHER

    async def symbols():
        return NASDAQ, OTHER

    rc = RuntimeContext(
        cache=ParquetCache(root=tmp_path),
        settings=Settings(),
        tickers=[],
        mode="paper",
        social_sources=(None, None),
        symbol_fetch=symbols,
    )
    rc.settings.social.x.enabled = True
    rc.alerts = _Alerts()
    report = await rc.social_ingest(datetime(2026, 12, 10, 22, 30, tzinfo=UTC))
    assert report.failures == ["reddit:not_configured", "x:not_configured"]
    ((text, sev),) = rc.alerts.sent
    assert sev is Severity.LOW
    assert "reddit:not_configured" in text
    assert read_freshness(tmp_path)["social_posts"]["note"].startswith("partial: ")
    rc_sim = _rc(tmp_path / "sim", social_sources=(None, None))
    assert (await rc_sim.social_ingest(datetime(2026, 12, 10, 22, 30, tzinfo=UTC))).failures == []
