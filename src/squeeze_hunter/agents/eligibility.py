"""Eligibility for agent entries (spec 2026-12-12 §5.5), checked every time a
ticker is shortlisted or proposed, static names included. Fails closed: a
missing input is a failure, never a pass."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from squeeze_hunter.agents.reference import market_cap, session_close
from squeeze_hunter.agents.universe import sessions_after
from squeeze_hunter.config import UniverseCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.social.tickers import TICKER_RE


@dataclass(frozen=True)
class EligibilityResult:
    ticker: str
    eligible: bool
    reason: str | None
    last_close: float | None
    market_cap: float | None
    days_listed: int | None


def _first_bar_date(cache: ParquetCache, ticker: str) -> date | None:
    df = cache.read_partition("bars", ticker)
    if df.empty or "ts" not in df.columns:
        return None
    first = pd.to_datetime(df["ts"], utc=True).min()
    return None if pd.isna(first) else date.fromisoformat(first.strftime("%Y-%m-%d"))


def check_eligibility(
    ticker: str,
    session: date,
    *,
    cache: ParquetCache,
    listed: frozenset[str],
    cfg: UniverseCfg,
) -> EligibilityResult:
    """First failing check wins. `listed` is SymbolDirectory.as_of(session)."""

    def result(
        reason: str | None,
        close: float | None = None,
        mcap: float | None = None,
        days: int | None = None,
    ) -> EligibilityResult:
        return EligibilityResult(ticker, reason is None, reason, close, mcap, days)

    if not TICKER_RE.fullmatch(ticker):
        return result("invalid_ticker")
    if ticker not in listed:
        return result("not_listed_common_stock")
    first = _first_bar_date(cache, ticker)
    if first is None:
        return result("no_bars")
    days = sessions_after(first, session) + 1 if first <= session else 0
    close = session_close(cache, ticker, session)
    if close is None:
        return result("no_bar_for_session", days=days)
    if close < cfg.min_price:
        return result("price_below_floor", close, days=days)
    mcap = market_cap(cache, ticker, session)
    if mcap is None:
        return result("missing_market_cap", close, days=days)
    if mcap < cfg.min_market_cap:
        return result("market_cap_below_floor", close, mcap, days)
    if mcap > cfg.max_market_cap:
        return result("market_cap_above_ceiling", close, mcap, days)
    if days < cfg.min_days_listed:
        return result("listed_too_recently", close, mcap, days)
    return result(None, close, mcap, days)
