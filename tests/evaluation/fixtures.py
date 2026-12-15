"""Reference snapshots a simulation needs (P6 Task 8)."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, date, datetime

import pandas as pd

from squeeze_hunter.agents.reference import session_close
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.social.symbols import SymbolDirectory

_NASDAQ_HEADER = (
    "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares"
)
_OTHER_HEADER = (
    "ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol"
)
_FOOTER = "File Creation Time: 0101202600:00|||||||"


def seed_agent_reference(
    cache: ParquetCache,
    tickers: Iterable[str],
    sessions: Iterable[date],
    *,
    market_cap: float = 1e9,
) -> None:
    """A symbol snapshot at the earliest session and a market-cap snapshot
    for every session (eligibility reads the exact session key). Seed the
    SHARED cache before create_sim_environment: `reference` is seeded."""
    tickers = list(tickers)
    days = sorted(sessions)
    nasdaq = "\n".join(
        [_NASDAQ_HEADER, *[f"{t}|{t} Corp - Common Stock|Q|N|N|100|N|N" for t in tickers], _FOOTER]
    )
    # One NYSE placeholder row: SymbolDirectory._keep fails on an empty frame.
    other = "\n".join([_OTHER_HEADER, "ZZZZ|ZZZZ Corp Common Stock|N|ZZZZ|N|100|N|ZZZZ", _FOOTER])
    SymbolDirectory(cache).refresh(days[0], nasdaq, other)
    for s in days:
        rows = []
        for t in tickers:
            close = session_close(cache, t, s) or 10.0
            rows.append(
                {
                    "ticker": t,
                    "session": s.isoformat(),
                    "shares_outstanding": int(market_cap / close),
                    "close": close,
                    "market_cap": market_cap,
                    "fetched_at": datetime(2026, 1, 1, tzinfo=UTC),
                }
            )
        cache.write_partition("reference", f"market_cap__{s.isoformat()}", pd.DataFrame(rows))
