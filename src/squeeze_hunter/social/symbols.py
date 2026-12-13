"""Dated common-stock snapshots from the NASDAQ Trader symbol directory
(spec 2026-12-12 §5.5: candidates must be common stock listed on NASDAQ,
NYSE, NYSE American or NYSE Arca as of their session; NYSE American and Arca
added by owner decision 2026-12-13 for small caps). Snapshots are point in time: `as_of(session)`
reads the latest snapshot on or before the session, and fails closed (an
empty set) when there is none."""

from __future__ import annotations

import io
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date

import httpx
import pandas as pd

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.social.tickers import TICKER_RE

NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
SymbolFetch = Callable[[], Awaitable[tuple[str, str]]]

DOMAIN = "reference"
_PREFIX = "symbols__"
_NASDAQ_HEADER = (
    "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares"
)
_OTHER_HEADER = (
    "ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol"
)
_FOOTER = "File Creation Time:"
_NON_COMMON = re.compile(r"(?i)\b(?:warrants?|units?|rights?|preferred|notes?|debentures?)\b")
_COLUMNS = ["ticker", "exchange", "security_name"]
# otherlisted.txt exchange codes kept; Cboe (Z) and IEX (V) stay excluded.
_OTHER_EXCHANGES = {"N": "NYSE", "A": "NYSE American", "P": "NYSE Arca"}


async def fetch_symbol_files(
    *, transport: httpx.AsyncBaseTransport | None = None, timeout_s: float = 30.0
) -> tuple[str, str]:
    async with httpx.AsyncClient(transport=transport, timeout=timeout_s) as client:
        texts = []
        for url in (NASDAQ_LISTED_URL, OTHER_LISTED_URL):
            resp = await client.get(url)
            resp.raise_for_status()
            texts.append(resp.text)
    return texts[0], texts[1]


def _check(text: str, header: str, name: str) -> None:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines or not lines[0].startswith(header):
        raise ValueError(f"{name} symbol file has an unexpected header")
    if not lines[-1].startswith(_FOOTER):
        raise ValueError(f"{name} symbol file is truncated (no '{_FOOTER}' footer)")


def _parse(text: str) -> pd.DataFrame:
    body = "\n".join(ln for ln in text.splitlines() if ln.strip() and not ln.startswith(_FOOTER))
    return pd.read_csv(io.StringIO(body), sep="|", dtype=str, keep_default_na=False)


def _keep(df: pd.DataFrame, symbol_col: str) -> pd.DataFrame:
    mask = (
        df[symbol_col].map(lambda s: TICKER_RE.fullmatch(s) is not None)
        & (df["ETF"] != "Y")
        & (df["Test Issue"] != "Y")
        & ~df["Security Name"].str.contains(_NON_COMMON)
    )
    return df[mask]


@dataclass
class SymbolDirectory:
    cache: ParquetCache
    _loaded: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)

    def refresh(self, session: date, nasdaq_text: str, other_text: str) -> int:
        _check(nasdaq_text, _NASDAQ_HEADER, "nasdaq")
        _check(other_text, _OTHER_HEADER, "other")
        nasdaq = _keep(_parse(nasdaq_text), "Symbol")
        other = _keep(_parse(other_text), "ACT Symbol")
        other = other[other["Exchange"].isin(_OTHER_EXCHANGES)]
        frame = pd.concat(
            [
                pd.DataFrame(
                    {
                        "ticker": nasdaq["Symbol"],
                        "exchange": "NASDAQ",
                        "security_name": nasdaq["Security Name"],
                    }
                ),
                pd.DataFrame(
                    {
                        "ticker": other["ACT Symbol"],
                        "exchange": other["Exchange"].map(_OTHER_EXCHANGES),
                        "security_name": other["Security Name"],
                    }
                ),
            ],
            ignore_index=True,
        )[_COLUMNS]
        key = f"{_PREFIX}{session.isoformat()}"
        self.cache.write_partition(DOMAIN, key, frame)
        self._loaded.pop(key, None)
        return len(frame)

    def _snapshot(self, session: date) -> pd.DataFrame | None:
        keys = [
            k
            for k in self.cache.list_partitions(DOMAIN)
            if k.startswith(_PREFIX) and k[len(_PREFIX) :] <= session.isoformat()
        ]
        if not keys:
            return None
        key = max(keys)
        if key not in self._loaded:
            self._loaded[key] = self.cache.read_partition(DOMAIN, key)
        return self._loaded[key]

    def as_of(self, session: date) -> frozenset[str]:
        snap = self._snapshot(session)
        if snap is None or snap.empty:
            return frozenset()
        return frozenset(str(t) for t in snap["ticker"])

    def names(self, session: date) -> dict[str, str]:
        """ticker -> security name, from the snapshot `as_of` reads."""
        snap = self._snapshot(session)
        if snap is None or snap.empty:
            return {}
        return {str(t): str(n) for t, n in zip(snap["ticker"], snap["security_name"], strict=True)}

    def exchange(self, ticker: str, session: date) -> str | None:
        snap = self._snapshot(session)
        if snap is None or snap.empty:
            return None
        hit = snap.loc[snap["ticker"] == ticker, "exchange"]
        return None if hit.empty else str(hit.iloc[0])
