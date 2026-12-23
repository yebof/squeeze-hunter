"""One evening's data and radar (spec 2026-12-22 §5, §5.1)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.records import RecordStore
from squeeze_hunter.team.book import Delisting
from squeeze_hunter.team.collect import (
    Sources,
    build_radar,
    collect,
    find_delisted,
    short_interest_table,
)
from squeeze_hunter.team.ownership import is_common_stock
from squeeze_hunter.team.sources.sec import Submissions
from tests.team.helpers import make_bars, sessions
from tests.team.test_sec import filings

CFG = TeamCfg()
START = date(2026, 8, 3)
D = sessions(90, START)
TODAY = D[85]  # 2026-12-02
SETTLED = date(2026, 11, 13)
NAMES = {1: "NA", 2: "NB", 3: "NC"}


class Finra:
    def __init__(self, table: pd.DataFrame | None) -> None:
        self.table, self.asked = table, []

    async def settlement(self, day: date) -> pd.DataFrame:
        self.asked.append(day)
        if self.table is None:
            raise httpx.ConnectError("down")
        return self.table.assign(settlement=day) if day == SETTLED else self.table.iloc[:0]


class Sec:
    def __init__(self) -> None:
        self.asked: list[int] = []
        self.averages: list[tuple[int, str, date, int]] = []

    async def company_facts(self, cik: int) -> dict[str, Any] | None:
        def value(end: str, val: float, **more: str) -> dict[str, Any]:
            return {"end": end, "val": val, "filed": "2026-11-05", **more}

        def tag(*rows: dict[str, Any]) -> dict[str, Any]:
            return {"units": {"USD": list(rows)}}

        flow = value("2026-09-30", -9e6, start="2026-01-01")
        gaap = {
            "CashAndCashEquivalentsAtCarryingValue": tag(value("2026-09-30", 50e6)),
            "Assets": tag(value("2026-09-30", 200e6)),
            "NetCashProvidedByUsedInOperatingActivities": tag(flow),
        }
        return {"facts": {"us-gaap": gaap}}

    async def average_frame(self, year: int, quarter: int) -> pd.DataFrame:
        rows = [r for r in self.averages if (r[2].year, (r[2].month + 2) // 3) == (year, quarter)]
        return pd.DataFrame(rows, columns=["cik", "name", "end", "shares"])

    async def frame(self, year: int, quarter: int) -> pd.DataFrame:
        rows = [(i, f"{NAMES[i]} Inc", date(2026, 10, 30), 10_000_000) for i in NAMES]
        full = pd.DataFrame(rows, columns=["cik", "name", "end", "shares"])
        return full if (year, quarter) == (2026, 4) else full.iloc[:0]

    async def submissions(self, cik: int) -> Submissions:
        self.asked.append(cik)
        forms = [("424B5", "2026-12-01T15:00:00Z")] if cik == 2 else []
        name = NAMES.get(cik, f"C{cik}")
        return Submissions(cik, name, [name], ["NYSE"], 1000 * cik, filings(*forms))


class Bars:
    def __init__(self, data: dict[str, pd.DataFrame]) -> None:
        self.data, self.asked = data, []

    async def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        self.asked.append(ticker)
        df = self.data[ticker]
        return df[(df.session >= start) & (df.session <= end)].reset_index(drop=True)


class Heat:
    def __init__(self, down: bool = False) -> None:
        self.down = down

    async def fetch(self) -> pd.DataFrame:
        if self.down:
            raise httpx.ConnectError("down")
        return pd.DataFrame(
            {"ticker": ["NA"], "mentions": [50], "upvotes": [1], "mentions_24h_ago": [5]}
        )


class Borrow:
    def __init__(self, down: bool = False) -> None:
        self.down = down

    async def fetch(self) -> pd.DataFrame:
        if self.down:
            raise ConnectionError("down")
        return pd.DataFrame(
            {"ticker": ["NA"], "fee_pct": [12.5], "available": [40_000.0], "as_of": ["x"]}
        )


def finra(**pct: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": list(pct),
            "name": [f"{t} Inc Common Stock" for t in pct],
            "market": "NYSE",
            "si_shares": [p * 10_000_000 for p in pct.values()],
            "adv": 1_000_000.0,
            "days_to_cover": 3.0,
        }
    )


def breakout_bars() -> pd.DataFrame:
    closes = [10.0] * 85 + [11.0] * 5
    volumes = [1e6] * 85 + [4e6] + [1e6] * 4
    return make_bars(closes, volumes=volumes, start=START)


def world(**over: object) -> Sources:
    parts = {
        "finra": Finra(finra(NA=0.2, NB=0.2, NC=0.05)),
        "sec": Sec(),
        "bars": Bars({t: breakout_bars() for t in ("NA", "NB", "OLD")}),
        "heat": Heat(),
        "borrow": Borrow(),
    }
    return Sources(**{**parts, **over})  # type: ignore[arg-type]


@pytest.fixture
def cache(tmp_path: Path) -> ParquetCache:
    return ParquetCache(root=tmp_path)


def radar_of(cache: ParquetCache) -> pd.DataFrame:
    return build_radar(cache, CFG, TODAY, held=set())


async def test_an_evening_from_empty_disk_to_radar(cache: ParquetCache) -> None:
    r = await collect(cache, world(), CFG, TODAY, also=set())
    assert (r.settlement, r.pool_size, r.missing_bars, r.failures) == (SETTLED, 2, [], {})
    radar = radar_of(cache)
    assert radar.ticker.tolist() == ["NA", "NB"]
    assert radar.reason.tolist() == ["breakout", "breakout"]
    assert radar.last_offering.tolist() == [None, date(2026, 12, 1)]
    stored = RecordStore(cache, "team").read("team_radar", TODAY)
    assert stored.ticker.tolist() == ["NA", "NB"]
    assert stored.breakout_session.tolist() == [TODAY, TODAY]


async def test_one_failing_source_does_not_stop_the_others(cache: ParquetCache) -> None:
    down = world(heat=Heat(down=True), borrow=Borrow(down=True))
    r = await collect(cache, down, CFG, TODAY, also=set())
    assert r.failures == {"heat": "ConnectError", "borrow": "ConnectionError"}
    assert len(radar_of(cache)) == 2


async def test_bars_are_fetched_only_for_the_pool_and_open_names(cache: ParquetCache) -> None:
    w = world()
    await collect(cache, w, CFG, TODAY, also={"OLD"})
    assert sorted(w.bars.asked) == ["NA", "NB", "OLD"]  # NC is at 5%


async def test_collect_twice_is_idempotent(cache: ParquetCache) -> None:
    w = world()
    await collect(cache, w, CFG, TODAY, also=set())
    first = radar_of(cache)
    asked = len([d for d in w.finra.asked if d == SETTLED])
    w.bars.asked.clear()
    await collect(cache, w, CFG, TODAY, also=set())
    pd.testing.assert_frame_equal(radar_of(cache), first)
    assert len([d for d in w.finra.asked if d == SETTLED]) == asked == 1
    assert w.bars.asked == []
    assert len(RecordStore(cache, "team").read("team_radar", TODAY)) == 2


async def test_no_short_interest_means_no_radar(cache: ParquetCache) -> None:
    r = await collect(cache, world(finra=Finra(None)), CFG, TODAY, also=set())
    assert (r.settlement, r.pool_size) == (None, 0)
    assert r.failures["short_interest"] == "ConnectError"
    assert radar_of(cache).empty


async def test_a_split_after_the_share_count_is_applied_from_the_bars(cache: ParquetCache) -> None:
    b = breakout_bars()
    b.loc[b.session == date(2026, 11, 9), "split"] = 2.0
    w = world(bars=Bars({"NA": b, "NB": breakout_bars()}))
    await collect(cache, w, CFG, TODAY, also=set())
    t = short_interest_table(cache, [SETTLED]).set_index("ticker").si_pct
    assert (t["NA"], t["NB"]) == (pytest.approx(0.1), pytest.approx(0.2))


# -------------------------------------------------- companies with share classes
def two_classes(**over: object) -> Sources:
    """TC has no count on its cover page, only a quarterly average."""
    w = world(
        finra=Finra(finra(NA=0.2, TC=0.3)),
        bars=Bars({"NA": breakout_bars(), "TC": breakout_bars()}),
        **over,
    )
    w.sec.averages = [
        (8, "TC Inc", date(2026, 6, 30), 11_000_000),
        (8, "TC Inc", date(2026, 9, 30), 12_000_000),
        (1, "NA Inc", date(2026, 6, 30), 5_000_000),
        (1, "NA Inc", date(2026, 9, 30), 5_000_000),
    ]
    return w


async def test_a_company_with_share_classes_is_measured_by_its_average(
    cache: ParquetCache,
) -> None:
    # Logic review 2026-12-22: a third of the liquid names had no percentage.
    r = await collect(cache, two_classes(), CFG, TODAY, also=set())
    assert (r.pool_size, r.average_shares) == (2, 1)
    radar = radar_of(cache).set_index("ticker")
    assert (radar.si_pct["TC"], radar.average_shares["TC"]) == (pytest.approx(0.25), True)
    # The count on the cover page goes first.
    assert (radar.si_pct["NA"], radar.average_shares["NA"]) == (pytest.approx(0.2), False)


async def test_an_average_is_not_lent_to_a_company_of_the_same_name(cache: ParquetCache) -> None:
    w = two_classes()
    w.sec.averages = [
        (1, "TC Inc", date(2026, 6, 30), 5_000_000),
        (1, "TC Inc", date(2026, 9, 30), 5_000_000),
    ]
    await collect(cache, w, CFG, TODAY, also=set())
    both = short_interest_table(cache, [SETTLED], averages=True)
    assert both.ticker.tolist() == ["NA"]  # company 1 is NA's


async def test_the_study_does_not_see_the_averages(cache: ParquetCache) -> None:
    await collect(cache, two_classes(), CFG, TODAY, also=set())
    assert short_interest_table(cache, [SETTLED]).ticker.tolist() == ["NA"]
    both = short_interest_table(cache, [SETTLED], averages=True)
    assert both.ticker.tolist() == ["NA", "TC"]


async def test_an_average_is_not_used_across_a_split(cache: ParquetCache) -> None:
    b = breakout_bars()
    b.loc[b.session == date(2026, 11, 9), "split"] = 0.1
    w = two_classes()
    w.bars = Bars({"NA": breakout_bars(), "TC": b})
    await collect(cache, w, CFG, TODAY, also=set())
    assert "TC" not in set(radar_of(cache).ticker)


def test_a_count_that_expires_between_two_settlements_gives_way_to_the_average(
    cache: ParquetCache,
) -> None:
    # Audit 2026-12-23: IREN, 32% short, was in no pool. Its count of April was
    # valid at the older settlement and kept the average away from both.
    older, newer = SETTLED, date(2026, 11, 30)
    for day in (older, newer):
        table = finra(TC=0.3).assign(settlement=day)
        cache.write_partition("short_interest", day.isoformat(), table)

    def counts(*rows: tuple[date, int]) -> pd.DataFrame:
        return pd.DataFrame(averages(*rows), columns=["cik", "name", "end", "shares"])

    cache.write_partition("shares", "2026Q2", counts((date(2026, 4, 30), 10_000_000)))
    quarters = counts((date(2026, 6, 30), 11_000_000), (date(2026, 9, 30), 12_000_000))
    cache.write_partition("shares_average", "all", quarters)
    t = short_interest_table(cache, [older, newer], averages=True)
    assert list(zip(t.settlement, t.average_shares, strict=True)) == [(older, False), (newer, True)]
    assert t.si_pct.tolist() == pytest.approx([0.3, 0.25])


def averages(*rows: tuple[date, int]) -> list[tuple[int, str, date, int]]:
    return [(8, "TC Inc", day, n) for day, n in rows]


@pytest.mark.parametrize(
    "rows",
    [
        # Review finding: the first average after a listing made 4% look like 92%.
        averages((date(2026, 9, 30), 12_000_000)),
        averages((date(2026, 6, 30), 1_300_000), (date(2026, 9, 30), 12_000_000)),
        # Doubled its shares: the older, smaller count must not come back.
        averages(
            (date(2026, 3, 31), 12_000_000),
            (date(2026, 6, 30), 12_000_000),
            (date(2026, 9, 30), 24_000_000),
        ),
        # Too old on Nov 13.
        averages((date(2025, 12, 31), 12_000_000), (date(2026, 3, 27), 12_000_000)),
    ],
)
async def test_an_average_that_proves_nothing_is_not_used(
    cache: ParquetCache, rows: list[tuple[int, str, date, int]]
) -> None:
    w = two_classes()
    w.sec.averages = rows
    await collect(cache, w, CFG, TODAY, also=set())
    assert "TC" not in set(radar_of(cache).ticker)


async def test_an_older_session_gets_no_figures_of_today(cache: ParquetCache) -> None:
    # Review finding: a look at a past day overwrote its borrow fees with today's.
    r = await collect(cache, world(), CFG, TODAY, also=set(), live=False)
    assert r.failures == {}
    assert cache.list_partitions("borrow") == cache.list_partitions("heat") == []


async def test_filings_are_read_for_breakouts_held_and_vanished_names(cache: ParquetCache) -> None:
    cache.write_partition(
        "companies",
        "all",
        pd.DataFrame(
            {"cik": [7, 8, 9], "ticker": ["HELD", "OLD", "SEEN"], "sic": 0, "checked": TODAY}
        ),
    )
    late = breakout_bars()
    w = world(
        bars=Bars(
            {
                "NA": breakout_bars(),
                "NB": breakout_bars().assign(volume=1e6),  # in the pool, no breakout
                "HELD": late,
                "SEEN": late,
                "OLD": late.iloc[:50],
            }
        )
    )
    await collect(cache, w, CFG, TODAY, also={"OLD", "SEEN"}, held={"HELD"})
    assert set(cache.list_partitions("filings")) == {"NA", "HELD", "OLD"}


def test_missing_bars_alone_are_not_a_delisting(cache: ParquetCache) -> None:
    for t in ("GONE", "HALT", "FORM", "LIVE"):
        n = 90 if t == "LIVE" else 40
        cache.write_partition("bars", t, make_bars([10.0] * n, start=START))
    cache.write_partition(
        "filings", "FORM", filings(("25-NSE", "2026-10-02T15:00:00Z"), listed=False)
    )
    assert find_delisted(cache, ["GONE", "HALT", "FORM", "LIVE"], TODAY) == {
        "FORM": Delisting(date(2026, 10, 2))
    }
    # The next short-interest list still has HALT, but not GONE.
    cache.write_partition("short_interest", "2026-10-15", finra(HALT=0.1, LIVE=0.1))
    assert find_delisted(cache, ["GONE", "HALT", "FORM", "LIVE"], TODAY) == {
        "FORM": Delisting(date(2026, 10, 2)),
        "GONE": Delisting(date(2026, 10, 15)),
    }


LAST = date(2026, 9, 28)  # the fortieth bar


@pytest.mark.parametrize("filed", ["2026-09-28T15:00:00Z", "2026-09-18T15:00:00Z"])
def test_a_form_filed_by_the_last_bar_ends_the_stock_the_day_after(
    cache: ParquetCache, filed: str
) -> None:
    # Review finding: the same day made it look alive for ever.
    cache.write_partition("bars", "FORM", make_bars([10.0] * 40, start=START))
    cache.write_partition("filings", "FORM", filings(("25", filed), listed=False))
    assert find_delisted(cache, ["FORM"], TODAY) == {"FORM": Delisting(date(2026, 9, 29))}


@pytest.mark.parametrize(
    ("items", "payout"), [("2.01,9.01", 1.0), ("5.01", 1.0), ("1.03,2.01", 0.5), ("8.01", 0.5)]
)
def test_a_completed_takeover_pays_in_full(cache: ParquetCache, items: str, payout: float) -> None:
    cache.write_partition("bars", "DEAL", make_bars([10.0] * 40, start=START))
    f = filings(("8-K", "2026-09-29T15:00:00Z"), ("25-NSE", "2026-09-30T15:00:00Z"), listed=False)
    f.loc[0, "items"] = items
    cache.write_partition("filings", "DEAL", f)
    assert find_delisted(cache, ["DEAL"], TODAY)["DEAL"].payout == payout


def _silent(cache: ParquetCache, now: str, *forms: tuple[str, str]) -> None:
    """OLD has no bar after Sep 28; the SEC lists its company as `now`."""
    cache.write_partition("bars", "OLD", make_bars([10.0] * 40, start=START))
    cache.write_partition("filings", "OLD", filings(*forms).assign(tickers=now))
    cache.write_partition("short_interest", "2026-10-15", finra(LIVE=0.1))


def test_a_renamed_stock_is_not_a_loss(cache: ParquetCache) -> None:
    _silent(cache, "NEW", ("8-K", "2026-09-29T15:00:00Z"))
    assert find_delisted(cache, ["OLD"], date(2026, 10, 15)) == {}
    # Closed on one fixed day: the books are replayed every night.
    closed = {"OLD": Delisting(date(2026, 10, 26), payout=1.0)}
    assert find_delisted(cache, ["OLD"], date(2026, 10, 26)) == closed
    assert find_delisted(cache, ["OLD"], TODAY) == closed


@pytest.mark.parametrize("now", ["OLD", "OLD-PA", ""])
def test_a_listing_that_is_no_new_ticker_does_not_pay(cache: ParquetCache, now: str) -> None:
    _silent(cache, now, ("8-K", "2026-09-29T15:00:00Z"))
    assert find_delisted(cache, ["OLD"], TODAY) == {"OLD": Delisting(date(2026, 10, 15))}


def test_a_bankrupt_company_is_not_a_renamed_one(cache: ParquetCache) -> None:
    _silent(cache, "NEW", ("8-K", "2026-09-29T15:00:00Z"))
    f = cache.read_partition("filings", "OLD").assign(items="1.03,9.01")
    cache.write_partition("filings", "OLD", f)
    assert find_delisted(cache, ["OLD"], TODAY)["OLD"].payout == 0.5


def test_a_bankruptcy_months_before_the_deal_still_counts(cache: ParquetCache) -> None:
    cache.write_partition("bars", "DEAL", make_bars([10.0] * 40, start=START))
    f = filings(
        ("8-K", "2026-09-29T15:00:00Z"),
        ("25-NSE", "2026-09-30T15:00:00Z"),
        ("8-K", "2026-06-01T15:00:00Z"),
        listed=False,
    )
    f["items"] = ["2.01", "", "1.03"]
    cache.write_partition("filings", "DEAL", f)
    assert find_delisted(cache, ["DEAL"], TODAY)["DEAL"].payout == 0.5


def test_a_halted_stock_is_gone_once_finras_lists_drop_it(cache: ParquetCache) -> None:
    # Review finding: still on the first list after its last bar, it ran for ever.
    cache.write_partition("bars", "HALT", make_bars([10.0] * 40, start=START))
    for day, names in {
        "2026-09-30": {"HALT": 0.1, "LIVE": 0.1},
        "2026-10-15": {"LIVE": 0.1},
        "2026-10-30": {"LIVE": 0.1},
    }.items():
        cache.write_partition("short_interest", day, finra(**names))
    assert find_delisted(cache, ["HALT"], TODAY) == {"HALT": Delisting(date(2026, 10, 15))}
    # Back on the newest list: it was only left out once.
    cache.write_partition("short_interest", "2026-11-13", finra(HALT=0.1))
    assert find_delisted(cache, ["HALT"], TODAY) == {}


@pytest.mark.parametrize(
    ("name", "sic", "kept"),
    [
        ("GameStop Corporation Class A", 5734, True),
        ("United Airlines Holdings, Inc. Common Stock", 4512, True),
        ("BrightSpring Health Services, Inc.", 8000, True),
        ("Bright Horizons Family Solutions Inc.", 8351, True),
        ("iShares Russell 2000 ETF", 0, False),
        ("Acme Acquisition Corp Unit", 6770, False),
        ("Acme Corp Warrants", 6770, False),
        ("Acme Inc. 6.5% Series A Preferred Stock", 3000, False),
        ("Teucrium Wheat Something", 6221, False),
        ("PIMCO Income Strategy Fund", 0, False),
    ],
)
def test_only_common_stock_is_a_candidate(name: str, sic: int, kept: bool) -> None:
    assert is_common_stock(name, sic) == kept
