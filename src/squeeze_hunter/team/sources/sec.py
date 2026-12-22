"""SEC EDGAR: share counts as filed, which company owns a ticker, and recent
filings (spec 2026-12-22 §5.1). Only `data.sec.gov` is used; it needs no key.

Tables: `shares/{YYYYQn}` (one XBRL frame per quarter), `shares_average/{YYYYQn}`
(the quarter's average, for companies whose cover page counts each share class
on its own), `companies/all` (one row per listed ticker, `ticker` empty when a
company has none) and `filings/{ticker}`."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, time, timedelta
from typing import Any, Protocol

import httpx
import pandas as pd

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.errors import DATA_FETCH_ERRORS
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.trading_calendar import NY, is_trading_day, next_session

log = get_logger("team.sec")

BASE = "https://data.sec.gov"
_REGISTRATIONS = frozenset(
    {f"{form}{end}" for form in ("S-1", "S-3", "F-1", "F-3") for end in ("", "/A", "MEF")}
) | {"S-3ASR", "F-3ASR"}
OFFERING_FORMS = _REGISTRATIONS | {f"424B{i}" for i in (1, 2, 3, 4, 5, 7, 8)}
# Shares are being sold now, not only registered for a later sale.
PRICED_OFFERINGS = frozenset({"424B1", "424B4", "424B5"})
DELISTING_FORMS = frozenset({"25", "25-NSE"})
RUN_TIME = time(18, 0)  # New York; a filing accepted later belongs to the next session
_RECENT_QUARTERS = 3
_AVERAGE_QUARTERS = 5  # what the first run needs; the table is for live use only
_DEAL_DAYS = 15
_GIVE_UP_AFTER = 5  # look-ups in a row without an answer
_DIRECTORY_MAX_AGE = timedelta(days=90)
_SHARE_COLUMNS = ["cik", "name", "end", "shares"]


@dataclass(frozen=True)
class Submissions:
    cik: int
    name: str
    tickers: list[str]
    exchanges: list[str]
    sic: int  # 0 when the SEC gives none
    filings: pd.DataFrame  # form, accepted (UTC), items, listed, tickers


class FilingSource(Protocol):
    async def frame(self, year: int, quarter: int) -> pd.DataFrame: ...
    async def average_frame(self, year: int, quarter: int) -> pd.DataFrame: ...
    async def submissions(self, cik: int) -> Submissions: ...
    async def company_facts(self, cik: int) -> dict[str, Any] | None: ...


@dataclass
class SecClient:
    transport: httpx.AsyncBaseTransport | None = None
    min_interval_s: float = 0.2  # the SEC allows 10 requests a second
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    _asked: bool = field(default=False, init=False)

    async def _get(self, path: str) -> dict[str, Any] | None:
        """The JSON body, or None on 404."""
        if self._asked:
            await self.sleep(self.min_interval_s)
        self._asked = True
        # The SEC asks for a contact here; it is sent only if the owner sets one.
        agent = os.environ.get("SEC_USER_AGENT", "").strip() or "research-client/1.0"
        async with httpx.AsyncClient(
            timeout=60.0, transport=self.transport, headers={"User-Agent": agent}
        ) as client:
            r = await client.get(BASE + path)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()

    async def frame(self, year: int, quarter: int) -> pd.DataFrame:
        return await self._shares(
            f"dei/EntityCommonStockSharesOutstanding/shares/CY{year}Q{quarter}I"
        )

    async def average_frame(self, year: int, quarter: int) -> pd.DataFrame:
        name = "us-gaap/WeightedAverageNumberOfSharesOutstandingBasic"
        return await self._shares(f"{name}/shares/CY{year}Q{quarter}")

    async def _shares(self, path: str) -> pd.DataFrame:
        body = await self._get(f"/api/xbrl/frames/{path}.json")
        rows = (body or {}).get("data", [])
        return pd.DataFrame(
            [
                (int(r["cik"]), str(r["entityName"]), date.fromisoformat(r["end"]), int(r["val"]))
                for r in rows
            ],
            columns=_SHARE_COLUMNS,
        )

    async def company_facts(self, cik: int) -> dict[str, Any] | None:
        """Every figure the company has filed; None when it has none."""
        return await self._get(f"/api/xbrl/companyfacts/CIK{cik:010d}.json")

    async def submissions(self, cik: int) -> Submissions:
        body = await self._get(f"/submissions/CIK{cik:010d}.json")
        if body is None:
            return Submissions(cik, "", [], [], 0, _filings({}, []))
        exchanges = [str(e) for e in body.get("exchanges", []) if e]
        on_exchange = [
            str(t).upper()
            for t, e in zip(body.get("tickers", []), body.get("exchanges", []), strict=False)
            if t and e and str(e).upper() != "OTC"
        ]
        sic = str(body.get("sic") or "")
        return Submissions(
            cik=cik,
            name=str(body.get("name", "")),
            tickers=[str(t).upper() for t in body.get("tickers", []) if t],
            exchanges=exchanges,
            sic=int(sic) if sic.isdigit() else 0,
            filings=_filings(body.get("filings", {}).get("recent", {}), on_exchange),
        )


def _filings(recent: dict[str, list[Any]], on_exchange: list[str]) -> pd.DataFrame:
    forms = recent.get("form", [])
    return pd.DataFrame(
        {
            "form": pd.Series(forms, dtype=object),
            "accepted": pd.to_datetime(pd.Series(recent.get("acceptanceDateTime", [])), utc=True),
            "items": pd.Series(recent.get("items", []), dtype=object),
            "listed": pd.Series([bool(on_exchange)] * len(forms), dtype=bool),
            "tickers": pd.Series([",".join(on_exchange)] * len(forms), dtype=object),
        }
    )


# --------------------------------------------------------------------- tables
async def refresh_shares(
    cache: ParquetCache, client: FilingSource, today: date, *, first_year: int = 2017
) -> list[str]:
    """Every quarter once; the newest three again on each run, since companies
    keep filing into them."""
    count = _quarter(today) - first_year * 4 + 1
    return await _refresh_quarters(cache, "shares", client.frame, today, count)


async def refresh_average_shares(
    cache: ParquetCache, client: FilingSource, today: date
) -> list[str]:
    """The same for the quarterly averages, without the years before."""
    return await _refresh_quarters(
        cache, "shares_average", client.average_frame, today, _AVERAGE_QUARTERS
    )


def _quarter(day: date) -> int:
    return day.year * 4 + (day.month - 1) // 3


async def _refresh_quarters(
    cache: ParquetCache,
    domain: str,
    fetch: Callable[[int, int], Awaitable[pd.DataFrame]],
    today: date,
    count: int,
) -> list[str]:
    last = _quarter(today)
    have = set(cache.list_partitions(domain))
    done: list[str] = []
    for i in range(last - count + 1, last + 1):
        year, q0 = divmod(i, 4)
        key = f"{year}Q{q0 + 1}"
        if key in have and i <= last - _RECENT_QUARTERS:
            continue
        df = await fetch(year, q0 + 1)
        if not df.empty:
            cache.write_partition(domain, key, df)
            done.append(key)
    return done


def companies_due(cache: ParquetCache, today: date) -> list[int]:
    """Companies in the newest share tables that are unknown or were last
    checked over 90 days ago."""
    ciks = sorted(
        {
            int(c)
            for domain in ("shares", "shares_average")
            for k in cache.list_partitions(domain)[-_RECENT_QUARTERS:]
            for c in cache.read_partition(domain, k)["cik"]
        }
    )
    known = cache.read_partition("companies", "all")
    checked = (
        {}
        if known.empty
        else {int(c): d for c, d in zip(known["cik"], known["checked"], strict=True)}
    )
    return [c for c in ciks if c not in checked or today - checked[c] > _DIRECTORY_MAX_AGE]


async def refresh_companies(
    cache: ParquetCache, client: FilingSource, today: date, *, max_requests: int = 1500
) -> int:
    """Learn the ticker and industry of the companies that are due. Returns the
    number of answers; what failed or came after `max_requests` stays due."""
    rows: list[dict[str, Any]] = []
    asked: list[int] = []
    failed = 0
    for cik in companies_due(cache, today)[:max_requests]:
        try:
            s = await client.submissions(cik)
        except DATA_FETCH_ERRORS as e:
            log.warning("team_company_failed", cik=cik, err=repr(e))
            failed += 1
            if failed >= _GIVE_UP_AFTER:  # a server that hangs would eat the evening
                break
            continue
        failed = 0
        asked.append(cik)
        rows += [
            {"cik": cik, "ticker": t, "name": s.name, "sic": s.sic, "checked": today}
            for t in (s.tickers or [""])
        ]
    if rows:
        known = cache.read_partition("companies", "all")
        keep = known if known.empty else known[~known["cik"].isin(asked)]
        table = pd.DataFrame(rows) if keep.empty else pd.concat([keep, pd.DataFrame(rows)])
        cache.write_partition("companies", "all", table.reset_index(drop=True))
    return len(asked)


async def refresh_filings(
    cache: ParquetCache, client: FilingSource, ciks: Mapping[str, int]
) -> list[str]:
    """Replace `filings/{ticker}` for each name; returns the ones that failed,
    whose old table stays."""
    failed: list[str] = []
    for ticker, cik in ciks.items():
        try:
            s = await client.submissions(cik)
        except DATA_FETCH_ERRORS as e:
            log.warning("team_filings_failed", ticker=ticker, err=repr(e))
            failed.append(ticker)
            continue
        cache.write_partition("filings", ticker, s.filings)
    return failed


# ----------------------------------------------------------------- questions
def filing_session(accepted: pd.Timestamp) -> date:
    """The first session whose evening run can see the filing."""
    et = accepted.tz_convert(NY)
    day = et.date()
    return day if is_trading_day(day) and et.time() < RUN_TIME else next_session(day)


def _newest(filings: pd.DataFrame, forms: frozenset[str], until: date | None) -> date | None:
    if filings.empty:
        return None
    hits = filings.loc[filings["form"].isin(forms), "accepted"]
    seen = [s for s in map(filing_session, hits) if until is None or s <= until]
    return max(seen, default=None)


def last_offering(filings: pd.DataFrame, session: date) -> date | None:
    return _newest(filings, OFFERING_FORMS, session)


def taken_over(filings: pd.DataFrame, delisted: date) -> bool:
    """A completed deal (8-K item 2.01 or 5.01) around the delisting, without
    a bankruptcy in the year before: holders were paid."""
    items = _items(filings, delisted, before=_DEAL_DAYS, after=_DEAL_DAYS)
    return bool(items & {"2.01", "5.01"}) and not _bankrupt(filings, delisted)


def renamed(filings: pd.DataFrame, ticker: str, last_bar: date) -> bool:
    """The company still has common stock on an exchange, under another ticker."""
    if filings.empty or "tickers" not in filings:
        return False
    now = [t for t in str(filings["tickers"].iloc[0]).split(",") if t and "-" not in t]
    return bool(now) and ticker not in now and not _bankrupt(filings, last_bar)


def _bankrupt(filings: pd.DataFrame, around: date) -> bool:
    return "1.03" in _items(filings, around, before=365, after=60)


def _items(filings: pd.DataFrame, around: date, *, before: int, after: int) -> set[str]:
    """8-K items from `before` to `after` days around a date."""
    days = pd.Series(
        [(filing_session(a) - around).days for a in filings["accepted"]],
        index=filings.index,
        dtype=float,
    )
    near = filings[(filings["form"] == "8-K") & (days >= -before) & (days <= after)]
    return {i.strip() for text in near["items"] for i in str(text).split(",")}


def delisted_on(filings: pd.DataFrame) -> date | None:
    """A Form 25 alone is not enough: issuers also file it for one bond or
    warrant. The company must have no exchange listing left."""
    if filings.empty or bool(filings["listed"].iloc[0]):
        return None
    return _newest(filings, DELISTING_FORMS, None)
