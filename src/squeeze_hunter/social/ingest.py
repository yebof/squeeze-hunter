"""The 17:30 ET social ingest (spec 2026-12-12 §5.1, §5.5).

Order: weekly symbol-directory refresh, Reddit, then X discovery queries.
Each source's posts are archived as soon as they arrive, so a later failure
never loses an earlier source's work; failures are collected into the
report and the freshness note instead of aborting the run. Programming
errors propagate."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

import httpx

from squeeze_hunter.budget.ledger import BudgetLedger
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.ingest.freshness import read_freshness, record_freshness, recorded_age_days
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.social.archive import SocialArchive
from squeeze_hunter.social.protocol import SocialFetchIncomplete, SocialSource
from squeeze_hunter.social.schema import SocialPost
from squeeze_hunter.social.symbols import SymbolDirectory, SymbolFetch
from squeeze_hunter.social.x_posts import XPostsSource
from squeeze_hunter.trading_calendar import NY, is_trading_day, next_session

log = get_logger("social.ingest")

_TRANSPORT_ERRORS = (httpx.HTTPError, TimeoutError, OSError)
_MIN_SALT = 16


def social_session(now: datetime) -> date:
    """The ET calendar date of `now`, rolled forward to the next NYSE session
    when that date does not trade."""
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    d = now.astimezone(NY).date()
    return d if is_trading_day(d) else next_session(d)


@dataclass
class SocialIngestReport:
    session: date
    reddit_posts: int = 0
    x_posts: int = 0
    failures: list[str] = field(default_factory=list)
    symbols: str = "skipped"

    @property
    def ok(self) -> bool:
        return not self.failures


def _parse_ts(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        ts = datetime.fromisoformat(value)
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)


async def _refresh_symbols(
    cache: ParquetCache,
    settings: Settings,
    now: datetime,
    session: date,
    symbol_fetch: SymbolFetch | None,
    report: SocialIngestReport,
) -> None:
    if symbol_fetch is None:
        report.symbols = "skipped:no_fetcher"
        return
    age = recorded_age_days(cache.root, "symbols", now)
    if age is not None and age < settings.social.symbols_refresh_days:
        report.symbols = "skipped:fresh"
        return
    try:
        nasdaq, other = await symbol_fetch()
        n = SymbolDirectory(cache).refresh(session, nasdaq, other)
        record_freshness(cache.root, "symbols", as_of=now, rows=n, now=now)
        report.symbols = "updated"
    except (httpx.HTTPError, OSError, ValueError) as e:
        report.symbols = f"failed:{type(e).__name__}"
        report.failures.append(f"symbols:{type(e).__name__}")
        log.warning("social_symbols_refresh_failed", error=type(e).__name__)


async def ingest_social(
    cache: ParquetCache,
    settings: Settings,
    now: datetime,
    *,
    reddit: SocialSource | None,
    x: XPostsSource | None,
    ledger: BudgetLedger,
    symbol_fetch: SymbolFetch | None = None,
    expect_sources: bool = False,
) -> SocialIngestReport:
    """`expect_sources` (paper/live): a missing source is a failure, so a
    missing salt or credential alerts instead of archiving nothing quietly."""
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    session = social_session(now)
    since = now - timedelta(hours=settings.social.lookback_hours)
    report = SocialIngestReport(session=session)
    archive = SocialArchive(cache)
    archived: list[SocialPost] = []

    await _refresh_symbols(cache, settings, now, session, symbol_fetch, report)
    if expect_sources:
        if reddit is None:
            report.failures.append("reddit:not_configured")
        if x is None and settings.social.x.enabled:
            report.failures.append("x:not_configured")

    if reddit is not None:
        posts: list[SocialPost] = []
        try:
            posts = await reddit.fetch_posts(since, now)
        except SocialFetchIncomplete as e:
            posts = list(e.posts)
            report.failures.extend(f"reddit:{f}" for f in e.failures)
        except _TRANSPORT_ERRORS as e:
            report.failures.append(f"reddit:{type(e).__name__}")
        archive.append(session, posts)
        archived.extend(posts)
        report.reddit_posts = len(posts)

    xcfg = settings.social.x
    if (
        x is not None
        and xcfg.enabled
        and xcfg.discovery_queries
        and is_trading_day(now.astimezone(NY).date())
    ):
        per_query = xcfg.discovery_reads_per_day // len(xcfg.discovery_queries)
        for i, query in enumerate(xcfg.discovery_queries):
            failed = False
            try:
                posts = await x.search(
                    query, session, per_query, "ingest", since=since, stage="social_ingest"
                )
            except SocialFetchIncomplete as e:
                posts = list(e.posts)
                report.failures.extend(f"x:q{i}:{f}" for f in e.failures)
                failed = True
            except _TRANSPORT_ERRORS as e:
                posts = []
                report.failures.append(f"x:q{i}:{type(e).__name__}")
                failed = True
            archive.append(session, posts)
            archived.extend(posts)
            report.x_posts += len(posts)
            if failed:
                break

    if archived:
        as_of = max(p.created_at for p in archived)
    else:
        previous = read_freshness(cache.root).get("social_posts", {})
        as_of = _parse_ts(previous.get("as_of")) or since
    record_freshness(
        cache.root,
        "social_posts",
        as_of=as_of,
        rows=report.reddit_posts + report.x_posts,
        now=now,
        note=("partial: " + "; ".join(report.failures)) if report.failures else None,
    )
    log.info(
        "social_ingest_complete",
        session=session.isoformat(),
        reddit_posts=report.reddit_posts,
        x_posts=report.x_posts,
        symbols=report.symbols,
        failures=report.failures,
    )
    return report


def sources_from_env(
    settings: Settings, ledger: BudgetLedger, *, namespace: str = "live"
) -> tuple[SocialSource | None, XPostsSource | None]:
    """Build the configured sources from the environment. No source runs
    without SOCIAL_AUTHOR_SALT. Secret values are never logged."""
    salt = os.environ.get("SOCIAL_AUTHOR_SALT", "")
    if len(salt) < _MIN_SALT:
        log.warning("social_author_salt_missing", min_length=_MIN_SALT)
        return None, None
    reddit: SocialSource | None = None
    client_id = os.environ.get("REDDIT_CLIENT_ID")
    client_secret = os.environ.get("REDDIT_CLIENT_SECRET")
    user_agent = os.environ.get("REDDIT_USER_AGENT")
    if client_id and client_secret and user_agent:
        from squeeze_hunter.social.reddit_posts import RedditPostsSource

        reddit = RedditPostsSource.from_credentials(
            client_id, client_secret, user_agent, cfg=settings.social.reddit, author_salt=salt
        )
    x: XPostsSource | None = None
    token = os.environ.get("X_BEARER_TOKEN")
    if settings.social.x.enabled and token:
        x = XPostsSource(
            token,
            ledger,
            namespace,
            price_per_read=settings.budget.prices.x_post_read_usd,
            author_salt=salt,
        )
    return reddit, x
