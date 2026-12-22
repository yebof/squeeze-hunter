"""SEC share counts, company directory and filings (spec 2026-12-22 §5.1)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.team.sources.sec import (
    SecClient,
    delisted_on,
    last_offering,
    refresh_average_shares,
    refresh_companies,
    refresh_filings,
    refresh_shares,
)

GME = json.loads((Path(__file__).parent / "fixtures" / "sec_submissions_gme.json").read_text())


class Sec:
    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.paths: list[str] = []
        self.agents: set[str] = set()
        self.sleeps: list[float] = []

    def client(self) -> SecClient:
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.host == "data.sec.gov"
            self.paths.append(request.url.path)
            self.agents.add(request.headers["User-Agent"])
            for part, body in self.answers.items():
                if part in request.url.path:
                    if isinstance(body, int):
                        return httpx.Response(body)
                    return httpx.Response(200, json=body)
            return httpx.Response(404)

        async def sleep(s: float) -> None:
            self.sleeps.append(s)

        return SecClient(transport=httpx.MockTransport(handler), sleep=sleep)


def frame(*rows: tuple[int, str, str, int]) -> dict[str, Any]:
    return {"data": [{"cik": c, "entityName": n, "end": e, "val": v} for c, n, e, v in rows]}


def submissions(cik: int, ticker: str | None, *forms: tuple[str, str]) -> dict[str, Any]:
    return {
        "cik": f"{cik:010d}",
        "name": f"Company {cik}",
        "tickers": [ticker] if ticker else [],
        "exchanges": ["NYSE"] if ticker else [],
        "sic": "5734",
        "filings": {
            "recent": {
                "form": [f for f, _ in forms],
                "acceptanceDateTime": [a for _, a in forms],
                "filingDate": [a[:10] for _, a in forms],
                "items": ["" for _ in forms],
            }
        },
    }


def filings(*forms: tuple[str, str], listed: bool = True) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "form": [f for f, _ in forms],
            "accepted": pd.to_datetime([a for _, a in forms], utc=True),
            "items": ["" for _ in forms],
            "listed": [listed for _ in forms],
        }
    )


async def test_submissions_carry_ticker_industry_and_forms() -> None:
    sec = Sec({"submissions/CIK0001326380": GME})
    s = await sec.client().submissions(1326380)
    assert (s.tickers, s.exchanges, s.sic) == (["GME"], ["NYSE"], 5734)
    assert "424B5" in set(s.filings.form)
    assert s.filings.accepted.dt.tz is not None


async def test_an_otc_quote_is_not_a_listing() -> None:
    raw = submissions(5, "FAIL", ("25", "2026-12-10T15:00:00.000Z")) | {"exchanges": ["OTC"]}
    s = await Sec({"submissions": raw}).client().submissions(5)
    assert not s.filings.listed.iloc[0]
    assert s.filings.tickers.iloc[0] == ""


async def test_the_tickers_listed_today_travel_with_the_filings() -> None:
    raw = submissions(5, "NEW", ("8-K", "2026-12-10T15:00:00.000Z"))
    raw |= {"tickers": ["NEW", "NEWOF", "NEW-PA"], "exchanges": ["NYSE", "OTC", "NYSE"]}
    s = await Sec({"submissions": raw}).client().submissions(5)
    assert s.filings.tickers.iloc[0] == "NEW,NEW-PA"


async def test_requests_are_spaced_and_name_no_person(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    sec = Sec({"submissions": GME})
    client = sec.client()
    for _ in range(3):
        await client.submissions(1326380)
    assert sec.sleeps == [0.2, 0.2]
    assert sec.agents == {"research-client/1.0"}


async def test_frame_rows_have_dates_and_missing_quarters_are_empty() -> None:
    sec = Sec({"CY2021Q1I": frame((1326380, "GameStop Corp.", "2021-03-17", 69_935_065))})
    client = sec.client()
    df = await client.frame(2021, 1)
    assert df.to_dict("records") == [
        {
            "cik": 1326380,
            "name": "GameStop Corp.",
            "end": date(2021, 3, 17),
            "shares": 69_935_065,
        }
    ]
    assert (await client.frame(2030, 1)).empty  # 404: the quarter has no frame yet


async def test_old_quarters_are_fetched_once_and_recent_ones_every_time(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    sec = Sec({"frames": frame((1, "A Inc", "2026-01-31", 10))})
    await refresh_shares(cache, sec.client(), date(2026, 12, 21), first_year=2025)
    assert len(sec.paths) == 8
    sec.paths.clear()
    await refresh_shares(cache, sec.client(), date(2026, 12, 21), first_year=2025)
    assert [p[-13:-5] for p in sec.paths] == ["Y2026Q2I", "Y2026Q3I", "Y2026Q4I"]


async def test_quarterly_averages_come_from_their_own_frame(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    name = "WeightedAverageNumberOfSharesOutstandingBasic"
    sec = Sec({name: frame((7, "Two Class Co", "2026-09-30", 50))})
    done = await refresh_average_shares(cache, sec.client(), date(2026, 12, 21))
    assert done == ["2025Q4", "2026Q1", "2026Q2", "2026Q3", "2026Q4"]
    assert sec.paths[-1].endswith("/shares/CY2026Q4.json")  # a period, not an instant
    assert cache.read_partition("shares_average", "2026Q3").shares.tolist() == [50]
    sec.paths.clear()
    await refresh_average_shares(cache, sec.client(), date(2026, 12, 21))
    assert len(sec.paths) == 3
    assert cache.list_partitions("shares") == []  # the study never sees them


async def test_directory_learns_new_companies_within_its_request_limit(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    cache.write_partition(
        "shares",
        "2026Q3",
        pd.DataFrame(
            {
                "cik": [1, 2, 3],
                "name": list("ABC"),
                "end": [date(2026, 8, 1)] * 3,
                "shares": [9] * 3,
            }
        ),
    )
    answers = {f"CIK{c:010d}": submissions(c, f"T{c}") for c in (1, 2)}
    sec = Sec({**answers, "CIK0000000003": submissions(3, None)})
    today = date(2026, 12, 21)
    assert await refresh_companies(cache, sec.client(), today, max_requests=2) == 2
    assert await refresh_companies(cache, sec.client(), today, max_requests=2) == 1
    assert await refresh_companies(cache, sec.client(), today, max_requests=2) == 0
    df = cache.read_partition("companies", "all").sort_values("cik")
    assert df.ticker.tolist() == ["T1", "T2", ""]  # 3 is known to have no listed share
    assert set(df.sic) == {5734}
    assert await refresh_companies(cache, sec.client(), date(2027, 4, 1), max_requests=9) == 3


async def test_a_dead_server_does_not_eat_the_evening(tmp_path: Path) -> None:
    # Review finding: 535 look-ups at a minute each ended the run without a page.
    cache = ParquetCache(root=tmp_path)
    end = [date(2026, 8, 1)] * 20
    table = pd.DataFrame({"cik": range(1, 21), "name": "A", "end": end, "shares": 9})
    cache.write_partition("shares", "2026Q3", table)
    good = {f"CIK{c:010d}": submissions(c, f"T{c}") for c in (1, 2)}
    sec = Sec({**good, "submissions": 500})
    assert await refresh_companies(cache, sec.client(), date(2026, 12, 21)) == 2
    assert len(sec.paths) == 7
    assert set(cache.read_partition("companies", "all").ticker) == {"T1", "T2"}  # kept


async def test_one_failed_filing_request_does_not_stop_the_rest(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    sec = Sec(
        {
            "CIK0000000001": 500,
            "CIK0000000002": submissions(2, "B", ("424B5", "2026-12-10T21:25:40.000Z")),
        }
    )
    assert await refresh_filings(cache, sec.client(), {"A": 1, "B": 2}) == ["A"]
    assert cache.read_partition("filings", "B").form.tolist() == ["424B5"]


def test_a_filing_belongs_to_the_session_whose_run_can_see_it() -> None:
    f = filings(("424B5", "2026-12-15T21:30:00Z"))  # 16:30 New York
    assert last_offering(f, date(2026, 12, 14)) is None
    assert last_offering(f, date(2026, 12, 15)) == date(2026, 12, 15)
    late = filings(("S-3", "2026-12-18T23:30:00Z"))  # Friday 18:30, after the run
    assert last_offering(late, date(2026, 12, 18)) is None
    assert last_offering(late, date(2026, 12, 21)) == date(2026, 12, 21)


@pytest.mark.parametrize("form", ["F-1", "F-3", "F-1/A", "F-3/A", "F-3ASR", "424B7"])
def test_foreign_and_resale_offerings_count_too(form: str) -> None:
    f = filings((form, "2026-12-15T15:00:00Z"))
    assert last_offering(f, date(2026, 12, 15)) == date(2026, 12, 15)


def test_only_offering_forms_count_as_offerings() -> None:
    f = filings(("8-K", "2026-12-15T15:00:00Z"), ("S-3ASR", "2026-12-01T15:00:00Z"))
    assert last_offering(f, date(2026, 12, 15)) == date(2026, 12, 1)
    assert last_offering(filings(), date(2026, 12, 15)) is None


@pytest.mark.parametrize(("listed", "expected"), [(True, None), (False, date(2026, 12, 10))])
def test_form_25_counts_only_when_nothing_is_listed_any_more(
    listed: bool, expected: date | None
) -> None:
    f = filings(("25-NSE", "2026-12-10T15:00:00Z"), listed=listed)
    assert delisted_on(f) == expected
