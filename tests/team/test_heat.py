"""Discussion counts (spec 2026-12-22 §5.1, §5.2)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.team.sources.heat import ApeWisdom, heat_jump, mentions_on, store_heat
from tests.team.helpers import sessions

DAYS = sessions(40)


def item(ticker: str, mentions: int, before: int | None = 1) -> dict[str, Any]:
    return {"ticker": ticker, "mentions": mentions, "upvotes": 5, "mentions_24h_ago": before}


def table(**mentions: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": list(mentions),
            "mentions": list(mentions.values()),
            "upvotes": 0,
            "mentions_24h_ago": 10,
        }
    )


@pytest.fixture
def cache(tmp_path: Path) -> ParquetCache:
    return ParquetCache(root=tmp_path)


async def test_all_pages_are_read() -> None:
    pages = {1: [item("GME", 50), item("CAR", 7, None)], 2: [item("GME", 50), item("BRK.B", 3)]}
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        n = int(request.url.path.rsplit("/", 1)[1])
        return httpx.Response(200, json={"pages": 2, "results": pages[n]})

    df = await ApeWisdom(transport=httpx.MockTransport(handler)).fetch()
    assert seen == [f"/api/v1.0/filter/all-stocks/page/{n}" for n in (1, 2)]
    assert df.ticker.tolist() == ["GME", "CAR", "BRK.B"]  # a name that moved a page counts once
    assert df.mentions_24h_ago.tolist() == [1, 0, 1]


async def test_source_down_raises_a_fetch_error() -> None:
    down = httpx.MockTransport(lambda r: httpx.Response(503))
    with pytest.raises(httpx.HTTPStatusError):
        await ApeWisdom(transport=down).fetch()


def test_jump_compares_with_the_names_own_average(cache: ParquetCache) -> None:
    for d in DAYS[:30]:
        store_heat(cache, d, table(GME=10, CAR=100))
    store_heat(cache, DAYS[30], table(GME=50, CAR=100))
    j = heat_jump(cache, DAYS[30])
    assert (j["GME"], j["CAR"]) == (5.0, 1.0)


def test_days_without_a_mention_count_as_zero(cache: ParquetCache) -> None:
    for i, d in enumerate(DAYS[:10]):
        store_heat(cache, d, table(OTHER=1, **({"GME": 40} if i == 0 else {})))
    store_heat(cache, DAYS[10], table(GME=40))
    assert heat_jump(cache, DAYS[10])["GME"] == 10.0  # 40 against a mean of 4


def test_few_mentions_are_not_heat(cache: ParquetCache) -> None:
    store_heat(cache, DAYS[0], table(A=19, B=20))
    assert heat_jump(cache, DAYS[0]).index.tolist() == ["B"]


def test_a_new_archive_uses_the_sources_own_yesterday(cache: ParquetCache) -> None:
    for d in DAYS[:4]:
        store_heat(cache, d, table(GME=1))
    store_heat(cache, DAYS[4], table(GME=30))
    assert heat_jump(cache, DAYS[4])["GME"] == 3.0  # 30 / mentions_24h_ago 10


def test_only_the_last_thirty_stored_days_count(cache: ParquetCache) -> None:
    store_heat(cache, DAYS[0], table(GME=100_000))
    for d in DAYS[1:31]:
        store_heat(cache, d, table(GME=10))
    store_heat(cache, DAYS[31], table(GME=20))
    assert heat_jump(cache, DAYS[31])["GME"] == 2.0


def test_no_data_for_the_session_is_empty(cache: ParquetCache) -> None:
    store_heat(cache, DAYS[0], table(GME=100))
    assert heat_jump(cache, date(2030, 1, 2)).empty


def test_a_list_that_did_not_change_since_yesterday_is_an_outage(cache: ParquetCache) -> None:
    # Reddit closes its public interface in March 2027; a counter that is shut
    # out may go on serving its last list.
    names = {f"T{i}": i for i in range(1, 200)}
    store_heat(cache, date(2026, 12, 18), table(**names | {"T9": 1}))
    store_heat(cache, date(2026, 12, 21), table(**names))
    store_heat(cache, date(2026, 12, 21), table(**names))  # a second try tonight
    with pytest.raises(ValueError, match="same list"):
        store_heat(cache, date(2026, 12, 22), table(**names))
    assert mentions_on(cache, date(2026, 12, 22)) == {}
    store_heat(cache, date(2026, 12, 22), table(**names | {"T1": 2}))
    assert mentions_on(cache, date(2026, 12, 22))["T1"] == 2
