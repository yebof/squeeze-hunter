"""On-demand data for shortlisted tickers (spec 2026-12-12 §5.5): bars, the
session's market cap, eligibility, the dynamic-universe event, then for newly
admitted tickers batched FINRA short interest into `short_interest/dynamic`,
split history, earnings and today's option-chain snapshot. A failure for one
ticker is recorded and never stops the others."""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Any, Protocol

import pandas as pd

from squeeze_hunter.agents.eligibility import EligibilityResult, check_eligibility
from squeeze_hunter.agents.reference import (
    ShareCountSource,
    market_cap,
    record_splits,
    refresh_reference,
    session_close,
)
from squeeze_hunter.agents.universe import DynamicUniverse
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.errors import DATA_FETCH_ERRORS
from squeeze_hunter.data.schema import Bar, OptionChain, ShortInterest
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.social.tickers import TICKER_RE

if TYPE_CHECKING:
    from squeeze_hunter.ingest.eod import AgentIngest, BarSource

log = get_logger("agents.ondemand")

# Data-provider failures one ticker may hit (yfinance raises KeyError/ValueError
# on odd payloads); programming errors propagate.
_DATA_ERRORS = DATA_FETCH_ERRORS
# yfinance's option chain also raises IndexError on an empty price history.
_OPTION_ERRORS = (*_DATA_ERRORS, IndexError)


class FinraBulkSource(Protocol):
    async def fetch_short_interest_bulk(
        self, tickers: list[str], since: date | None = None
    ) -> dict[str, list[ShortInterest]]: ...


class OptionChainSource(Protocol):
    async def fetch_option_chain(self, ticker: str, expiry: date | None = None) -> OptionChain: ...


class SplitSource(Protocol):
    async def get_split_ratios(self, ticker: str) -> list[tuple[date, float]]: ...


EarningsFetch = Callable[[list[str], ParquetCache], Awaitable[None]]


@dataclass(frozen=True)
class OnDemandDeps:
    bars: BarSource
    shares: ShareCountSource
    finra: FinraBulkSource
    options: OptionChainSource
    splits: SplitSource
    earnings: EarningsFetch | None


@dataclass
class _FinraWithApiFallback:
    """CDN monthly files first (spec §5.5); when every file fails and FINRA API
    credentials are configured, the Query API, as `backfill_finra` does."""

    cdn: FinraBulkSource

    async def fetch_short_interest_bulk(
        self, tickers: list[str], since: date | None = None
    ) -> dict[str, list[ShortInterest]]:
        try:
            return await self.cdn.fetch_short_interest_bulk(tickers, since=since)
        except RuntimeError as cdn_error:
            from squeeze_hunter.data.providers.finra_api import (
                FinraApiClient,
                api_credentials_from_env,
            )

            creds = api_credentials_from_env()
            if creds is None:
                raise
            log.warning("finra_cdn_failed_using_api", err=str(cdn_error))
            api = FinraApiClient(client_id=creds[0], client_secret=creds[1])
            return await api.fetch_short_interest(tickers, since=since)


def live_ondemand_deps() -> OnDemandDeps:
    from squeeze_hunter.data.providers.finra import FinraProvider
    from squeeze_hunter.data.providers.yahoo import YahooProvider
    from squeeze_hunter.ingest.backfill_earnings import backfill_earnings

    yahoo = YahooProvider()
    return OnDemandDeps(
        bars=yahoo,
        shares=yahoo,
        finra=_FinraWithApiFallback(FinraProvider()),
        options=yahoo,
        splits=yahoo,
        earnings=backfill_earnings if os.environ.get("FINNHUB_KEY") else None,
    )


def bars_frame(bars: list[Bar]) -> pd.DataFrame:
    """The cached bar columns (same as `backfill_bars_for_ticker`)."""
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
        ],
        columns=["ticker", "ts", "open", "high", "low", "close", "volume"],
    )


def write_option_snapshot(
    cache: ParquetCache, ticker: str, session: date, chain: OptionChain
) -> bool:
    """Write `options/{ticker}__{session}` in the format BacktestProvider reads.
    Nothing is written for an empty chain."""
    if not chain.quotes:
        return False
    frame = pd.DataFrame(
        [
            {
                "strike": float(q.strike),
                "expiry": q.expiry.isoformat(),
                "right": q.right,
                "open_interest": int(q.open_interest),
                "volume": int(q.volume),
                "implied_vol": float(q.implied_vol),
                "bid": float(q.bid),
                "ask": float(q.ask),
                "spot": float(chain.spot),
            }
            for q in chain.quotes
        ]
    )
    cache.write_partition("options", f"{ticker}__{session.isoformat()}", frame)
    return True


def si_since(session: date, months: int) -> date:
    """First day of the month `months - 1` months before `session`'s month."""
    index = session.year * 12 + (session.month - 1) - (months - 1)
    return date(index // 12, index % 12 + 1, 1)


@dataclass
class AdmissionReport:
    eligibility: dict[str, EligibilityResult] = field(default_factory=dict)
    admitted: list[str] = field(default_factory=list)
    reshortlisted: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    si_status: str = "skipped"


def _fail(report: AdmissionReport, ticker: str, reason: str) -> None:
    prior = report.failed.get(ticker)
    report.failed[ticker] = reason if prior is None else f"{prior},{reason}"


async def _fetch_si(
    new: list[str], session: date, cache: ParquetCache, settings: Settings, deps: OnDemandDeps
) -> str:
    since = si_since(session, settings.agents.universe.si_lookback_months)
    try:
        by_ticker = await deps.finra.fetch_short_interest_bulk(new, since=since)
    except (RuntimeError, *_DATA_ERRORS) as exc:
        # The CDN raises RuntimeError; the API fallback raises httpx / JSON
        # errors (review F10). SI is optional for admission either way.
        log.warning("dynamic_si_missing", tickers=new, err=str(exc), err_type=type(exc).__name__)
        return f"missing:{exc}"
    rows = [
        {
            "ticker": t,
            "settlement_date": si.settlement_date,
            "si_shares": int(si.si_shares),
            "avg_daily_volume_20d": int(si.avg_daily_volume_20d),
        }
        for t in new
        for si in by_ticker.get(t, [])
    ]
    if rows:
        cache.append_partition(
            "short_interest",
            "dynamic",
            pd.DataFrame(rows),
            dedup_keys=["ticker", "settlement_date"],
        )
    cache.append_partition(
        "short_interest",
        _SI_FETCHED_KEY,
        pd.DataFrame({"ticker": new, "fetched_session": [session] * len(new)}),
        dedup_keys=["ticker"],
    )
    return "updated"


_SI_FETCHED_KEY = "dynamic_fetched"


def _si_due(cache: ParquetCache, ticker: str, session: date, settings: Settings) -> bool:
    """A dynamic ticker's SI is re-fetched when it never succeeded or the last
    success is at least `data.finra_refresh_days` old (review F11)."""
    df = cache.read_partition("short_interest", _SI_FETCHED_KEY)
    if df.empty:
        return True
    rows = df[df["ticker"] == ticker]
    if rows.empty:
        return True
    last = max(pd.to_datetime(rows["fetched_session"]).dt.date)
    return (session - last).days >= settings.data.finra_refresh_days


async def admit_and_fetch(
    tickers: list[str],
    session: date,
    *,
    now: datetime,
    cache: ParquetCache,
    settings: Settings,
    listed: frozenset[str],
    static: frozenset[str],
    universe: DynamicUniverse,
    deps: OnDemandDeps,
    run_id: str,
) -> AdmissionReport:
    report = AdmissionReport()
    new: list[str] = []
    for t in dict.fromkeys(tickers):
        if not TICKER_RE.fullmatch(t):
            report.failed[t] = "invalid_ticker"
            continue
        if t in listed:
            if session_close(cache, t, session) is None:
                start = now - timedelta(days=settings.data.bars_backfill_days)
                try:
                    bars = await deps.bars.fetch_bars(t, start, now)
                except _DATA_ERRORS as exc:
                    log.warning("bars_fetch_failed", ticker=t, err=repr(exc))
                    _fail(report, t, "bars_fetch_failed")
                    bars = []
                if bars:
                    cache.append_partition("bars", t, bars_frame(bars), dedup_keys=["ticker", "ts"])
            if market_cap(cache, t, session) is None and session_close(cache, t, session):
                ref = await refresh_reference([t], session, cache, deps.shares, now=now)
                if t in ref.failed:
                    log.info("reference_failed", ticker=t, reason=ref.failed[t])
        result = check_eligibility(t, session, cache=cache, listed=listed, cfg=settings.universe)
        report.eligibility[t] = result
        if not result.eligible or t in static:
            continue
        if universe.last_shortlisted(t, session) is not None:
            universe.record(t, "reshortlisted", session, run_id)
            report.reshortlisted.append(t)
        else:
            universe.record(t, "admitted", session, run_id)
            report.admitted.append(t)
            new.append(t)
    due = new + [t for t in report.reshortlisted if _si_due(cache, t, session, settings)]
    if due:
        report.si_status = await _fetch_si(due, session, cache, settings, deps)
    if not new:
        return report
    for t in new:
        try:
            record_splits(cache, t, await deps.splits.get_split_ratios(t), detected=session)
        except _DATA_ERRORS as exc:
            log.warning("splits_fetch_failed", ticker=t, err=repr(exc))
            _fail(report, t, "splits_fetch_failed")
    if deps.earnings is not None:
        try:
            await deps.earnings(new, cache)
        except _DATA_ERRORS as exc:
            log.warning("earnings_fetch_failed", tickers=new, err=repr(exc))
    for t in new:
        try:
            write_option_snapshot(cache, t, session, await deps.options.fetch_option_chain(t))
        except _OPTION_ERRORS as exc:
            log.warning("options_fetch_failed", ticker=t, err=repr(exc))
            _fail(report, t, "options_fetch_failed")
    return report


def agent_ingest_for(
    cache: ParquetCache,
    settings: Settings,
    session: date,
    positions: Mapping[str, Mapping[str, Any]],
    static: list[str],
    deps: OnDemandDeps,
) -> AgentIngest:
    """The agent tickers the 17:00 ingest keeps current for `session`."""
    from squeeze_hunter.ingest.eod import AgentIngest

    held = {t for t, m in positions.items() if m.get("source") == "agent"}
    u = DynamicUniverse(cache)
    ttl = settings.agents.universe.dynamic_ttl_days
    active = u.active(session, held=held, ttl_sessions=ttl)
    return AgentIngest(
        bar_tickers=sorted(
            u.ingest_set(
                session,
                held=held,
                ttl_sessions=ttl,
                keep_sessions=settings.stops.time_stop_days + 5,
            )
        ),
        option_tickers=sorted(active | held),
        reference_tickers=sorted(set(static) | active | held),
        options=deps.options,
        shares=deps.shares,
        splits=deps.splits,
    )
