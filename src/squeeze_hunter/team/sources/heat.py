"""How much each stock is talked about, from ApeWisdom's public counts
(spec 2026-12-22 §5.1). The service serves only the last 24 hours, so our own
history starts on the day we first store it."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Protocol

import httpx
import pandas as pd

from squeeze_hunter.data.cache import ParquetCache

BASE = "https://apewisdom.io"
DOMAIN = "heat"
COLUMNS = ["ticker", "mentions", "upvotes", "mentions_24h_ago"]
MIN_MENTIONS = 20
_HISTORY = 30
_ENOUGH_HISTORY = 5
_MAX_PAGES = 30
_LONG_LIST = 100  # names; shorter lists can repeat by chance


class HeatSource(Protocol):
    async def fetch(self) -> pd.DataFrame: ...


@dataclass
class ApeWisdom:
    transport: httpx.AsyncBaseTransport | None = None
    timeout_s: float = 30.0

    async def fetch(self) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        async with httpx.AsyncClient(timeout=self.timeout_s, transport=self.transport) as client:
            page, pages = 1, 1
            while page <= min(pages, _MAX_PAGES):
                r = await client.get(f"{BASE}/api/v1.0/filter/all-stocks/page/{page}")
                r.raise_for_status()
                body = r.json()
                pages = int(body.get("pages", 1))
                found = body.get("results")
                # Stored, it would be a day on which nobody spoke.
                if found is None or (page == 1 and not found):
                    raise ValueError("ApeWisdom answered without names")
                rows += found
                page += 1
        df = pd.DataFrame(rows, columns=COLUMNS)
        for col in COLUMNS[1:]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int64")
        df["ticker"] = df["ticker"].astype(str).str.upper()
        # Ranks move while we page, so a name can come twice.
        return df.drop_duplicates("ticker").reset_index(drop=True)


def store_heat(cache: ParquetCache, session: date, df: pd.DataFrame) -> None:
    earlier = [k for k in cache.list_partitions(DOMAIN) if k < session.isoformat()]
    if earlier and len(df) >= _LONG_LIST:
        last = cache.read_partition(DOMAIN, earlier[-1])
        if _counts(df) == _counts(last):
            raise ValueError("ApeWisdom serves the same list as on an earlier day")
    cache.write_partition(DOMAIN, session.isoformat(), df)


def _counts(df: pd.DataFrame) -> dict[str, int]:
    if df.empty:
        return {}
    return {str(t): int(n) for t, n in zip(df["ticker"], df["mentions"], strict=True)}


def mentions_on(cache: ParquetCache, session: date) -> dict[str, int]:
    """Mentions in the 24 hours before the run. The source lists every stock
    that was mentioned at all, so a missing name in a stored list means none."""
    return _counts(cache.read_partition(DOMAIN, session.isoformat()))


def heat_jump(cache: ParquetCache, session: date, *, min_mentions: int = MIN_MENTIONS) -> pd.Series:
    """Today's mentions over the name's own average of up to 30 earlier stored
    days, largest first. A day without a mention counts as zero. Until five
    earlier days exist, the source's figure for the day before is used."""
    today = cache.read_partition(DOMAIN, session.isoformat())
    if today.empty:
        return pd.Series(dtype=float)
    now = today.set_index("ticker")
    now = now[now["mentions"] >= min_mentions]
    earlier = [k for k in cache.list_partitions(DOMAIN) if k < session.isoformat()][-_HISTORY:]
    if len(earlier) < _ENOUGH_HISTORY:
        usual = now["mentions_24h_ago"].astype(float)
    else:
        past = pd.concat([cache.read_partition(DOMAIN, k) for k in earlier])
        total = past.groupby("ticker")["mentions"].sum()
        usual = total.reindex(now.index).fillna(0) / len(earlier)
    return (now["mentions"] / usual.clip(lower=1.0)).sort_values(ascending=False)
