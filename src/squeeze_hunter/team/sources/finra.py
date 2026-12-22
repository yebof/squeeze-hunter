"""Whole-market consolidated short interest from FINRA's public Query API, one
table per settlement date (spec 2026-12-22 §5.1). Anonymous access is enough;
the older per-ticker client in `data/providers/finra_api.py` stays separate."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Protocol

import httpx
import numpy as np
import pandas as pd

from squeeze_hunter.config import TeamShortInterestCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.finra_api import BASE_URL, DATASET_PATH
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.trading_calendar import nyse_holidays_dt64, session_on_or_before

log = get_logger("team.finra")

DOMAIN = "short_interest"
GAPS = "short_interest_gaps"  # dates FINRA has no report for; never offered as a settlement
_FIELDS = [
    "symbolCode",
    "issueName",
    "marketClassCode",
    "currentShortPositionQuantity",
    "averageDailyVolumeQuantity",
    "daysToCoverQuantity",
]
COLUMNS = ["ticker", "name", "market", "si_shares", "adv", "days_to_cover", "settlement"]
_NO_DAYS_TO_COVER = 999.0  # FINRA writes 999.99 when it has no volume
_GIVE_UP_AFTER_DAYS = 45  # an empty settlement older than this will not appear any more


def settlement_candidates(first: date, last: date) -> list[date]:
    """Mid-month and month-end settlement dates in [first, last]."""
    out: list[date] = []
    y, m = first.year, first.month
    while (y, m) <= (last.year, last.month):
        for day in (15, calendar.monthrange(y, m)[1]):
            d = session_on_or_before(date(y, m, day))
            if first <= d <= last:
                out.append(d)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def published_on(settlement: date, lag_bdays: int) -> date:
    """The first session on which the settlement's report may be used."""
    out = np.busday_offset(
        np.datetime64(settlement), lag_bdays, roll="forward", holidays=nyse_holidays_dt64()
    )
    return out.astype("datetime64[D]").astype(object)


def usable_settlement(
    settlements: list[date], session: date, cfg: TeamShortInterestCfg
) -> date | None:
    """The newest settlement that was public on `session` and is not stale."""
    known = [s for s in settlements if published_on(s, cfg.publish_lag_bdays) <= session]
    if not known or (session - max(known)).days > cfg.max_age_days:
        return None
    return max(known)


class SettlementSource(Protocol):
    async def settlement(self, day: date) -> pd.DataFrame: ...


@dataclass
class FinraMarket:
    transport: httpx.AsyncBaseTransport | None = None
    page_size: int = 5000
    timeout_s: float = 60.0

    async def settlement(self, day: date) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        async with httpx.AsyncClient(timeout=self.timeout_s, transport=self.transport) as client:
            while True:
                body = {
                    "limit": self.page_size,
                    "offset": len(rows),
                    "fields": _FIELDS,  # the whole record is several times larger
                    "compareFilters": [
                        {
                            "fieldName": "settlementDate",
                            "compareType": "EQUAL",
                            "fieldValue": day.isoformat(),
                        }
                    ],
                }
                r = await client.post(
                    BASE_URL + DATASET_PATH, json=body, headers={"Accept": "application/json"}
                )
                r.raise_for_status()
                page = r.json() if r.content else []
                if not isinstance(page, list):
                    raise ValueError(f"FINRA returned a non-list payload for {day}")
                rows += page
                if len(page) < self.page_size:
                    break
        return _table(rows, day)


def _table(rows: list[dict[str, Any]], day: date) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    raw = pd.DataFrame(rows)
    df = pd.DataFrame(
        {
            "ticker": raw["symbolCode"].astype(str).str.strip().str.upper(),
            "name": raw["issueName"].astype(str),
            "market": raw["marketClassCode"].astype(str).str.upper(),
            "si_shares": pd.to_numeric(raw["currentShortPositionQuantity"], errors="coerce"),
            "adv": pd.to_numeric(raw["averageDailyVolumeQuantity"], errors="coerce"),
            "days_to_cover": pd.to_numeric(raw["daysToCoverQuantity"], errors="coerce"),
        }
    )
    df["days_to_cover"] = df["days_to_cover"].where(df["days_to_cover"] < _NO_DAYS_TO_COVER)
    df = df[~df["market"].str.contains("OTC") & df["si_shares"].notna()]
    return df.assign(settlement=day).reset_index(drop=True)[COLUMNS]


async def refresh_short_interest(
    cache: ParquetCache,
    source: SettlementSource,
    today: date,
    cfg: TeamShortInterestCfg,
    *,
    first: date = date(2018, 1, 1),
) -> list[date]:
    """Fetch every published settlement that is not on disk; returns the new
    ones. An empty answer is asked again next time until it is clearly too old
    to appear, and is then remembered as a gap."""
    have = {*cache.list_partitions(DOMAIN), *cache.list_partitions(GAPS)}
    new: list[date] = []
    for day in settlement_candidates(first, today):
        key = day.isoformat()
        if key in have or published_on(day, cfg.publish_lag_bdays) > today:
            continue
        df = await source.settlement(day)
        if not df.empty:
            cache.write_partition(DOMAIN, key, df)
            new.append(day)
        elif today - day > timedelta(days=_GIVE_UP_AFTER_DAYS):
            cache.write_partition(GAPS, key, df)
            log.warning("team_settlement_empty", settlement=key)
    return new


def stored_settlements(cache: ParquetCache) -> list[date]:
    return [date.fromisoformat(k) for k in cache.list_partitions(DOMAIN)]
