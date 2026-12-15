"""Point-in-time helpers for AgentSource sim mode (spec 2026-12-12 §10.3)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, time

from squeeze_hunter.agents.reference import session_close
from squeeze_hunter.agents.schemas import ShortlistItem
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.protocol import DataProvider
from squeeze_hunter.evaluation.sim_env import partition_date
from squeeze_hunter.scan import run_scan
from squeeze_hunter.scheduler import list_job_specs
from squeeze_hunter.trading_calendar import NY


def sim_social_cutoff(session: date) -> datetime:
    """agent_run's scheduled start on `session`, as UTC: the live run saw
    every post the 17:30 ingest fetched, and nothing later."""
    spec = next(j for j in list_job_specs() if j["id"] == "agent_run")
    start = datetime.combine(session, time(int(spec["hour"]), int(spec["minute"])), tzinfo=NY)
    return start.astimezone(UTC)


def archive_start(cache: ParquetCache) -> date | None:
    folder = cache.root / "social_posts"
    days = [d for p in folder.glob("*.parquet") if (d := partition_date(p.stem)) is not None]
    return min(days) if days else None


def technicals_only(session: date, first_archive_session: date | None) -> bool:
    return first_archive_session is None or session < first_archive_session


async def factor_shortlist(
    provider: DataProvider,
    static_tickers: list[str],
    as_of: datetime,
    settings: Settings,
    *,
    top_n: int,
    eligible: Callable[[str], bool],
) -> list[ShortlistItem]:
    """The factor ranking stands in for discovery before the archive began."""
    scan = await run_scan(list(static_tickers), provider, as_of, settings)
    items: list[ShortlistItem] = []
    ranked = scan.sort_values("score", ascending=False)
    ranks = ranked["rank"] if "rank" in ranked.columns else range(1, len(ranked) + 1)
    for ticker, score, rank in zip(ranked["ticker"], ranked["score"], ranks, strict=True):
        if not eligible(str(ticker)):
            continue
        items.append(
            ShortlistItem(
                ticker=str(ticker), reason=f"factor rank {int(rank)}, score {float(score):.2f}"
            )
        )
        if len(items) >= top_n:
            break
    return items


def sim_admission_reason(cache: ParquetCache, ticker: str, session: date) -> str | None:
    """Never fetches: a ticker without a cached bar on the session is dropped."""
    return None if session_close(cache, ticker, session) is not None else "sim_missing_bars"
