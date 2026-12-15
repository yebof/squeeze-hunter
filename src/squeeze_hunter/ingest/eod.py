"""Daily EOD ingest (P6): keep the parquet cache current for paper / live.

Until now the nightly scan in paper / live read whatever the operator had
last backfilled by hand. This job runs at 17:00 ET (`scheduler.ingest_eod`):

- bars: for every ticker, fetch from the day after the last cached bar to
  now (Yahoo) and append. One ticker failing never blocks the others.
- short interest: re-run the FINRA backfill when the last ingest is older
  than `data.finra_refresh_days` (the CDN → API fallback lives in the
  backfill); a fully failed download is reported, not raised.
- earnings: re-run the Finnhub backfill when older than
  `data.earnings_refresh_days`; skipped (and reported) without a key.

Every dataset writes a freshness stamp the premarket gate reads.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from typing import TYPE_CHECKING, Protocol

import pandas as pd

from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.errors import DATA_FETCH_ERRORS
from squeeze_hunter.data.schema import Bar
from squeeze_hunter.ingest.backfill_earnings import backfill_earnings
from squeeze_hunter.ingest.backfill_finra import backfill_finra
from squeeze_hunter.ingest.freshness import record_freshness, recorded_age_days
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.trading_calendar import NY, is_trading_day

if TYPE_CHECKING:
    # Types only: agents.ondemand imports this module's BarSource.
    from squeeze_hunter.agents.ondemand import OptionChainSource, SplitSource
    from squeeze_hunter.agents.reference import ShareCountSource

log = get_logger("ingest.eod")

# Transient / data-shaped failures a daily job must survive per ticker.
# AttributeError / TypeError / NotImplementedError still propagate (bugs).
_INGEST_ERRORS = (*DATA_FETCH_ERRORS, RuntimeError)


class BarSource(Protocol):
    """The one provider method the EOD job needs (YahooProvider satisfies it)."""

    async def fetch_bars(
        self, ticker: str, start: datetime, end: datetime, resolution: str = "1d"
    ) -> list[Bar]: ...


@dataclass(frozen=True)
class AgentIngest:
    """What the 17:00 ingest keeps current for the agent layer (spec
    2026-12-12 §5.5): bars for the dynamic ingest set, the session's reference
    snapshot and option-chain snapshots for active dynamic and held tickers."""

    bar_tickers: list[str]
    option_tickers: list[str]
    reference_tickers: list[str]
    options: OptionChainSource
    shares: ShareCountSource
    splits: SplitSource


@dataclass
class EodIngestReport:
    bars_updated: dict[str, int] = field(default_factory=dict)
    bars_failed: list[str] = field(default_factory=list)
    finra: str = "skipped"
    earnings: str = "skipped"
    options_written: list[str] = field(default_factory=list)
    options_failed: list[str] = field(default_factory=list)
    # Logged only: a delisted static name would otherwise alert every day.
    reference_failed: dict[str, str] = field(default_factory=dict)
    splits_rebackfilled: list[str] = field(default_factory=list)
    # Tickers whose whole bar history was re-fetched because Yahoo re-adjusted
    # it (a split) since it was cached.
    bars_readjusted: list[str] = field(default_factory=list)
    # ticker -> the splits first recorded by this ingest, (ex-date, ratio).
    # The runtime rescales held agent positions entered before the ex-date.
    splits_new: dict[str, list[tuple[date, float]]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return (
            not self.bars_failed
            and not self.finra.startswith("failed")
            and not self.earnings.startswith("failed")
            and not self.options_failed
        )


def _latest_bar_ts(cache: ParquetCache, ticker: str) -> datetime | None:
    df = cache.read_partition("bars", ticker)
    if df.empty:
        return None
    ts = pd.to_datetime(df["ts"], utc=True).max()
    return ts.to_pydatetime() if pd.notna(ts) else None


def _bars_df(bars: list[Bar]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ticker": b.ticker,
                "ts": b.ts,
                "open": b.open,
                "high": b.high,
                "low": b.low,
                "close": b.close,
                "volume": b.volume,
            }
            for b in bars
        ]
    )


# A replacement history must reach back to within this of the first cached
# day (a short Yahoo answer must not drop history).
_COVER_SLACK = timedelta(days=7)


def _readjusted(cache: ParquetCache, ticker: str, bars: list[Bar], tolerance: float) -> bool:
    """True when any fresh close differs from the cached close of the same
    day. Closes are split-adjusted at fetch time (auto_adjust=False leaves
    dividends alone), so a mismatch means a split since that bar was cached,
    wherever in the history it sits."""
    df = cache.read_partition("bars", ticker)
    if df.empty:
        return False
    cached = dict(
        zip(pd.to_datetime(df["ts"], utc=True).dt.date, df["close"].astype(float), strict=True)
    )
    for b in bars:
        c0, c1 = cached.get(b.ts.astimezone(UTC).date()), float(b.close)
        if c0 is None or not (math.isfinite(c0) and math.isfinite(c1) and c0 > 0 and c1 > 0):
            continue
        if abs(c1 / c0 - 1.0) > tolerance:
            return True
    return False


async def _ingest_bars(
    tickers: list[str],
    cache: ParquetCache,
    settings: Settings,
    now: datetime,
    yahoo: BarSource,
    report: EodIngestReport,
) -> None:
    newest_overall: datetime | None = None
    for t in tickers:
        last = _latest_bar_ts(cache, t)
        if last is not None and (last + timedelta(days=1)).date() > now.date():
            newest_overall = max(newest_overall or last, last)
            continue
        # The whole cached span is fetched again (one request either way): its
        # closes are the check that Yahoo did not re-adjust the history (a
        # split) since it was cached, including a split Yahoo applied late.
        first = _first_bar_day(cache, t)
        start = (
            datetime.combine(first, time(0), tzinfo=UTC)
            if first is not None
            else now - timedelta(days=settings.data.bars_backfill_days)
        )
        try:
            bars = await yahoo.fetch_bars(t, start, now)
        except _INGEST_ERRORS as e:
            log.warning("eod_bars_failed", ticker=t, err=str(e), err_type=type(e).__name__)
            report.bars_failed.append(t)
            continue
        if first is not None and _readjusted(cache, t, bars, settings.data.bars_readjust_tolerance):
            # Replace the whole span, never append new units to old ones; a
            # short answer writes nothing and the next run checks again.
            reach = min(b.ts.astimezone(UTC).date() for b in bars)
            if reach > first + _COVER_SLACK:
                log.error(
                    "eod_bars_readjust_failed",
                    ticker=t,
                    err="short response",
                    first_cached=first.isoformat(),
                    first_fetched=reach.isoformat(),
                )
                report.bars_failed.append(t)
                continue
            cache.write_partition("bars", t, _bars_df(bars))
            report.bars_readjusted.append(t)
            log.warning("eod_bars_readjusted", ticker=t, first=reach.isoformat(), bars=len(bars))
        elif bars:
            cache.append_partition("bars", t, _bars_df(bars), dedup_keys=["ticker", "ts"])
        new = [b for b in bars if last is None or b.ts > last]
        if new:
            report.bars_updated[t] = len(new)
            newest_ticker = max(b.ts for b in bars)
        else:
            log.info("eod_bars_none", ticker=t, start=start.isoformat())
            newest_ticker = last
        if newest_ticker is not None:
            newest_overall = max(newest_overall or newest_ticker, newest_ticker)
    if newest_overall is not None:
        record_freshness(
            cache.root,
            "bars",
            as_of=newest_overall,
            rows=sum(report.bars_updated.values()),
            now=now,
            note=f"failed={report.bars_failed}" if report.bars_failed else None,
        )


def _first_bar_day(cache: ParquetCache, ticker: str) -> date | None:
    df = cache.read_partition("bars", ticker)
    if df.empty:
        return None
    ts = pd.to_datetime(df["ts"], utc=True).min()
    return date.fromisoformat(ts.strftime("%Y-%m-%d")) if pd.notna(ts) else None


async def _rebackfill_splits(
    agent: AgentIngest,
    cache: ParquetCache,
    session: date,
    now: datetime,
    source: BarSource,
    report: EodIngestReport,
) -> None:
    """Yahoo bars are split-adjusted at fetch time, so after a split the cached
    history is in old units. Replace the whole cached span once per new split.
    The split is recorded only after the replace succeeds, so a failed re-fetch
    is retried at the next ingest instead of leaving mixed units for good."""
    from squeeze_hunter.agents.ondemand import bars_frame
    from squeeze_hunter.agents.reference import known_splits, record_splits

    for t in agent.bar_tickers:
        first = _first_bar_day(cache, t)
        if first is None:
            continue
        try:
            splits = await agent.splits.get_split_ratios(t)
        except _INGEST_ERRORS as e:
            log.warning("eod_splits_failed", ticker=t, err=str(e), err_type=type(e).__name__)
            continue
        seen = {d for d, _ in known_splits(cache, t)}
        new = [s for s in splits if first < s[0] <= session and s[0] not in seen]
        if not new:
            continue
        start = datetime.combine(first, time(0), tzinfo=UTC)
        try:
            bars = await source.fetch_bars(t, start, now)
        except _INGEST_ERRORS as e:
            log.error("eod_split_rebackfill_failed", ticker=t, err=str(e), splits=new)
            continue
        if not bars:
            log.error("eod_split_rebackfill_failed", ticker=t, err="no bars", splits=new)
            continue
        cache.write_partition("bars", t, bars_frame(bars))
        recorded = record_splits(cache, t, new, detected=session)
        if recorded:
            report.splits_new[t] = recorded
        report.splits_rebackfilled.append(t)
        log.warning("eod_split_rebackfilled", ticker=t, splits=new, bars=len(bars))


async def _agent_hook(
    agent: AgentIngest,
    cache: ParquetCache,
    now: datetime,
    source: BarSource,
    report: EodIngestReport,
) -> None:
    session = now.astimezone(NY).date()
    if not is_trading_day(session):
        return
    from squeeze_hunter.agents.ondemand import write_option_snapshot
    from squeeze_hunter.agents.reference import refresh_reference

    await _rebackfill_splits(agent, cache, session, now, source, report)
    if agent.reference_tickers:
        ref = await refresh_reference(
            agent.reference_tickers, session, cache, agent.shares, now=now
        )
        report.reference_failed = dict(ref.failed)
        if ref.failed:
            log.info("eod_reference_failed", failed=ref.failed)
    for t in agent.option_tickers:
        try:
            chain = await agent.options.fetch_option_chain(t)
        except (*_INGEST_ERRORS, IndexError) as e:
            log.warning("eod_options_failed", ticker=t, err=str(e), err_type=type(e).__name__)
            report.options_failed.append(t)
            continue
        if write_option_snapshot(cache, t, session, chain):
            report.options_written.append(t)
        else:
            log.info("eod_options_empty", ticker=t)


def _latest_settlement(cache: ParquetCache) -> datetime | None:
    df = cache.read_partition("short_interest", "all")
    if df.empty:
        return None
    d = pd.to_datetime(df["settlement_date"]).max()
    return d.to_pydatetime().replace(tzinfo=UTC) if pd.notna(d) else None


def _latest_report(cache: ParquetCache) -> datetime | None:
    df = cache.read_partition("earnings", "all")
    if df.empty:
        return None
    d = pd.to_datetime(df["report_at"], utc=True).max()
    return d.to_pydatetime() if pd.notna(d) else None


async def ingest_eod(
    tickers: list[str],
    cache: ParquetCache,
    settings: Settings,
    now: datetime,
    *,
    yahoo: BarSource | None = None,
    agent: AgentIngest | None = None,
) -> EodIngestReport:
    report = EodIngestReport()
    source: BarSource
    if yahoo is None:
        from squeeze_hunter.data.providers.yahoo import YahooProvider

        source = YahooProvider()
    else:
        source = yahoo
    bar_tickers = list(tickers)
    if agent is not None:
        bar_tickers += [t for t in agent.bar_tickers if t not in tickers]
    await _ingest_bars(bar_tickers, cache, settings, now, source, report)
    if agent is not None:
        await _agent_hook(agent, cache, now, source, report)

    # --- FINRA short interest (biweekly; cheap trailing-window bulk fetch)
    age = recorded_age_days(cache.root, "short_interest", now)
    if age is not None and age < settings.data.finra_refresh_days:
        report.finra = "skipped:fresh"
    else:
        try:
            await backfill_finra(tickers, cache)
            latest = _latest_settlement(cache)
            record_freshness(
                cache.root,
                "short_interest",
                as_of=latest or now,
                rows=len(cache.read_partition("short_interest", "all")),
                now=now,
            )
            report.finra = "updated"
        except _INGEST_ERRORS as e:
            log.error("eod_finra_failed", err=str(e), err_type=type(e).__name__)
            report.finra = f"failed:{type(e).__name__}: {e}"

    # --- Earnings calendar (weekly; needs FINNHUB_KEY)
    if not os.environ.get("FINNHUB_KEY"):
        report.earnings = "skipped:no_key"
    else:
        age = recorded_age_days(cache.root, "earnings", now)
        if age is not None and age < settings.data.earnings_refresh_days:
            report.earnings = "skipped:fresh"
        else:
            try:
                await backfill_earnings(tickers, cache)
                record_freshness(
                    cache.root,
                    "earnings",
                    as_of=_latest_report(cache) or now,
                    rows=len(cache.read_partition("earnings", "all")),
                    now=now,
                )
                report.earnings = "updated"
            except _INGEST_ERRORS as e:
                log.error("eod_earnings_failed", err=str(e), err_type=type(e).__name__)
                report.earnings = f"failed:{type(e).__name__}: {e}"

    log.info(
        "eod_ingest_complete",
        bars_updated=sum(report.bars_updated.values()),
        bars_failed=report.bars_failed,
        finra=report.finra,
        earnings=report.earnings,
        options_written=len(report.options_written),
        options_failed=report.options_failed,
        splits_rebackfilled=report.splits_rebackfilled,
    )
    return report
