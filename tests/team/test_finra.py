"""Whole-market FINRA short interest (spec 2026-12-22 §5.1)."""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from squeeze_hunter.config import TeamShortInterestCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.team.sources.finra import (
    FinraMarket,
    refresh_short_interest,
    settlement_candidates,
    stored_settlements,
    usable_settlement,
)

CFG = TeamShortInterestCfg()


def row(ticker: str = "GME", **over: Any) -> dict[str, Any]:
    base = {
        "symbolCode": ticker,
        "issueName": f"{ticker} Corp",
        "settlementDate": "2026-11-30",
        "currentShortPositionQuantity": 1000,
        "averageDailyVolumeQuantity": 100,
        "daysToCoverQuantity": 10.0,
        "marketClassCode": "NYSE",
    }
    return base | over


class Api:
    """Serves `rows` by settlement date with FINRA's offset paging."""

    def __init__(self, rows: dict[str, list[dict[str, Any]]]) -> None:
        self.rows = rows
        self.offsets: list[int] = []
        self.days: list[str] = []

    def transport(self) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            flt = body["compareFilters"][0]
            assert (flt["fieldName"], flt["compareType"]) == ("settlementDate", "EQUAL")
            assert "symbolCode" in body["fields"]
            assert len(body["fields"]) == 6
            self.offsets.append(body["offset"])
            self.days.append(flt["fieldValue"])
            rows = self.rows.get(flt["fieldValue"], [])
            page = rows[body["offset"] : body["offset"] + body["limit"]]
            # FINRA answers a date without data with an empty body, not [].
            return httpx.Response(200, json=page) if rows else httpx.Response(204)

        return httpx.MockTransport(handler)


def test_candidates_move_back_to_a_trading_day() -> None:
    assert settlement_candidates(date(2026, 11, 1), date(2026, 11, 30)) == [
        date(2026, 11, 13),  # the 15th is a Sunday
        date(2026, 11, 30),
    ]
    assert settlement_candidates(date(2026, 11, 14), date(2026, 11, 29)) == []


async def test_settlement_reads_every_page_and_drops_otc() -> None:
    rows = [row("A"), row("B"), row("C", marketClassCode="OTC"), row("D"), row("E")]
    api = Api({"2026-11-30": rows})
    df = await FinraMarket(transport=api.transport(), page_size=2).settlement(date(2026, 11, 30))
    assert (df.ticker.tolist(), api.offsets) == (["A", "B", "D", "E"], [0, 2, 4])
    assert list(df.columns) == [
        "ticker",
        "name",
        "market",
        "si_shares",
        "adv",
        "days_to_cover",
        "settlement",
    ]
    assert set(df.settlement) == {date(2026, 11, 30)}


async def test_missing_days_to_cover_marker_is_not_a_number() -> None:
    api = Api({"2026-11-30": [row(daysToCoverQuantity=999.99), row("B", daysToCoverQuantity=None)]})
    df = await FinraMarket(transport=api.transport()).settlement(date(2026, 11, 30))
    assert [math.isnan(v) for v in df.days_to_cover] == [True, True]


async def test_a_row_without_a_short_position_is_dropped() -> None:
    api = Api({"2026-11-30": [row(currentShortPositionQuantity=None), row("B")]})
    df = await FinraMarket(transport=api.transport()).settlement(date(2026, 11, 30))
    assert df.ticker.tolist() == ["B"]


def test_short_interest_is_invisible_before_publication() -> None:
    s = [date(2026, 10, 30), date(2026, 11, 13)]
    # 8 business days after Nov 13, Thanksgiving not yet reached: Nov 25.
    assert usable_settlement(s, date(2026, 11, 24), CFG) == date(2026, 10, 30)
    assert usable_settlement(s, date(2026, 11, 25), CFG) == date(2026, 11, 13)
    assert usable_settlement(s, date(2027, 1, 15), CFG) is None  # stale
    assert usable_settlement([], date(2026, 11, 25), CFG) is None


async def test_refresh_fetches_only_what_is_missing_and_published(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    api = Api({"2026-10-30": [row()], "2026-11-13": [row()], "2026-11-30": [row()]})
    src = FinraMarket(transport=api.transport())
    got = await refresh_short_interest(
        cache, src, date(2026, 11, 25), CFG, first=date(2026, 10, 20)
    )
    assert got == [date(2026, 10, 30), date(2026, 11, 13)]
    assert "2026-11-30" not in api.days  # not published yet
    api.days.clear()
    assert (
        await refresh_short_interest(cache, src, date(2026, 11, 25), CFG, first=date(2026, 10, 20))
        == []
    )
    assert api.days == []


async def test_an_empty_recent_settlement_is_retried_and_an_old_one_is_not(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    api = Api({})
    src = FinraMarket(transport=api.transport())
    for _ in range(2):
        await refresh_short_interest(cache, src, date(2026, 11, 25), CFG, first=date(2026, 9, 1))
    # Sep 15 and Sep 30 are more than 45 days old: asked once. Oct 15 as well
    # as Oct 30 and Nov 13 are recent and asked again.
    assert api.days.count("2026-09-15") == 1
    assert api.days.count("2026-10-15") == 2
    assert api.days.count("2026-11-13") == 2
    assert stored_settlements(cache) == []  # a gap is never offered as a settlement
