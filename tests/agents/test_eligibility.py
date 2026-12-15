"""Phase 4 Task 5: fail-closed eligibility for every shortlisting."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from squeeze_hunter.agents.eligibility import check_eligibility
from squeeze_hunter.config import UniverseCfg
from squeeze_hunter.data.cache import ParquetCache
from tests.agents.fakes import seed_bars

S = date(2026, 12, 11)


@pytest.mark.parametrize(
    ("ticker", "n_bars", "close", "mcap", "listed", "reason"),
    [
        ("ABCD", 40, 12.5, 5e8, True, None),
        ("BRK.B", 40, 12.5, 5e8, True, None),
        ("PLTR", 40, 150.0, 6e10, True, "market_cap_above_ceiling"),  # static name, still checked
        ("ABCD", 40, 4.99, 5e8, True, "price_below_floor"),
        ("ABCD", 40, 12.5, None, True, "missing_market_cap"),
        ("ABCD", 40, 12.5, 1.5e8, True, "market_cap_below_floor"),
        ("ABCD", 29, 12.5, 5e8, True, "listed_too_recently"),
        ("ABCD", 30, 12.5, 5e8, True, None),
        ("ABCD", 40, 12.5, 5e8, False, "not_listed_common_stock"),
        ("ABCD", 0, 12.5, 5e8, True, "no_bars"),
        ("../x", 0, 0.0, None, True, "invalid_ticker"),
    ],
)
def test_check_eligibility_fails_closed(
    tmp_path: Path,
    ticker: str,
    n_bars: int,
    close: float,
    mcap: float | None,
    listed: bool,
    reason: str | None,
) -> None:
    cache = ParquetCache(root=tmp_path)
    if n_bars:
        seed_bars(cache, ticker, S, n_bars, close=close)
    if mcap is not None:
        cache.append_partition(
            "reference",
            f"market_cap__{S.isoformat()}",
            pd.DataFrame(
                [
                    {
                        "ticker": ticker,
                        "session": S.isoformat(),
                        "shares_outstanding": 1,
                        "close": close,
                        "market_cap": mcap,
                        "fetched_at": S.isoformat(),
                    }
                ]
            ),
            dedup_keys=["ticker"],
        )
    res = check_eligibility(
        ticker,
        S,
        cache=cache,
        listed=frozenset({ticker}) if listed else frozenset(),
        cfg=UniverseCfg(),
    )
    assert res.reason == reason
    assert res.eligible is (reason is None)


def test_bar_only_for_previous_session_is_not_enough(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    seed_bars(cache, "ABCD", date(2026, 12, 10), 40, close=12.5)
    res = check_eligibility("ABCD", S, cache=cache, listed=frozenset({"ABCD"}), cfg=UniverseCfg())
    assert res.reason == "no_bar_for_session"
