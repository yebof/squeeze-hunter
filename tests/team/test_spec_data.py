"""Promises of the design about data and the radar that no other test holds
(team design 5.1, 5.2 and 9, reasoning design 5). Figures are worked out by hand."""

from __future__ import annotations

import contextlib
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pandas as pd
import pytest
from yfinance.exceptions import YFRateLimitError

from squeeze_hunter.config import TeamCfg, TeamShortInterestCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.records import RecordStore
from squeeze_hunter.team import backfill as backfill_module
from squeeze_hunter.team.backfill import backfill
from squeeze_hunter.team.book import Holding
from squeeze_hunter.team.collect import build_radar, collect, find_delisted, short_interest_table
from squeeze_hunter.team.fuel import fuel_sheet, holding_sheet, recent_filings
from squeeze_hunter.team.pipeline import run_team
from squeeze_hunter.team.sources import bars as bars_module
from squeeze_hunter.team.sources.bars import YahooBars, refresh_bars
from squeeze_hunter.team.sources.finra import (
    FinraMarket,
    refresh_short_interest,
    usable_settlement,
)
from squeeze_hunter.team.sources.heat import ApeWisdom, heat_jump, store_heat
from squeeze_hunter.team.sources.money import company_money
from squeeze_hunter.team.sources.posts import new_posts, refresh_posts
from squeeze_hunter.team.sources.sec import (
    Submissions,
    filing_session,
    last_offering,
    refresh_companies,
)
from tests.team import test_finra, test_heat, test_money, test_ownership, test_posts, test_radar
from tests.team.helpers import make_bars, sessions
from tests.team.test_bars import FakeSource
from tests.team.test_collect import (
    CFG,
    SETTLED,
    START,
    TODAY,
    Bars,
    Finra,
    Heat,
    Sec,
    breakout_bars,
    finra,
    world,
)
from tests.team.test_headlines import Yahoo, ask, feed, item
from tests.team.test_ownership import company, si_table
from tests.team.test_pipeline import EVENING, Look, World
from tests.team.test_sec import filings

D = sessions(90, START)
YESTERDAY = D[84]


@pytest.fixture
def cache(tmp_path: Path) -> ParquetCache:
    return ParquetCache(root=tmp_path)


# ----------------------------------------------------------- short interest: when
@pytest.mark.parametrize(
    ("settled", "usable_from"),
    [
        (date(2023, 11, 15), date(2023, 11, 28)),  # Thanksgiving, but not the day after it
        (date(2026, 12, 15), date(2026, 12, 28)),  # Christmas
        (date(2026, 3, 31), date(2026, 4, 13)),  # Good Friday
    ],
)
def test_eight_business_days_leave_out_the_holidays(settled: date, usable_from: date) -> None:
    cfg = TeamShortInterestCfg()
    assert usable_settlement([settled], usable_from - timedelta(days=1), cfg) is None
    assert usable_settlement([settled], usable_from, cfg) == settled


def test_short_interest_is_used_for_fifty_days_and_not_fifty_one() -> None:
    cfg = TeamShortInterestCfg()
    assert usable_settlement([SETTLED], SETTLED + timedelta(days=50), cfg) == SETTLED
    assert usable_settlement([SETTLED], SETTLED + timedelta(days=51), cfg) is None


async def test_a_list_that_ends_with_a_full_page_is_complete() -> None:
    rows = [test_finra.row(t) for t in "ABCD"]
    api = test_finra.Api({"2026-11-30": rows})
    source = FinraMarket(transport=api.transport(), page_size=2)
    df = await source.settlement(date(2026, 11, 30))
    assert (df.ticker.tolist(), api.offsets) == (["A", "B", "C", "D"], [0, 2, 4])


async def test_settlements_read_before_an_outage_are_not_asked_for_again(
    cache: ParquetCache,
) -> None:
    class Breaks(Finra):
        down = True

        async def settlement(self, day: date) -> pd.DataFrame:
            self.asked.append(day)
            if self.down and day == date(2026, 11, 13):
                raise httpx.ReadTimeout("slow")
            return finra(NA=0.2).assign(settlement=day)

    source, since = Breaks(None), date(2026, 10, 1)
    with pytest.raises(httpx.ReadTimeout):
        await refresh_short_interest(cache, source, TODAY, CFG.short_interest, first=since)
    source.down = False
    source.asked.clear()
    got = await refresh_short_interest(cache, source, TODAY, CFG.short_interest, first=since)
    assert got == source.asked == [date(2026, 11, 13)]


# ------------------------------------------------------- short interest: of how many
@pytest.mark.parametrize(
    ("counted", "used"),
    [("2020-06-29", True), ("2020-06-28", False), ("2021-01-10", True), ("2021-01-11", False)],
)
def test_the_age_of_a_share_count_at_its_limits(counted: str, used: bool) -> None:
    # Settled 2021-01-15: 200 days before it, and the five days a filing takes.
    t = si_table(
        test_ownership.si("GME", "2021-01-15", 20_000_000),
        test_ownership.shares((1, counted, 100_000_000)),
        company(1, "GME"),
        {},
    )
    assert t.si_pct.tolist() == ([0.2] if used else [])


def test_a_whole_last_word_is_part_of_the_name() -> None:
    # FINRA cuts at thirty characters, but not every name of thirty was cut:
    # the second company of a series must not get the share count of the first.
    name = "Wonderful Acquisitions Corp II"
    assert len(name) == 30
    t = si_table(
        test_ownership.si("WND", "2021-01-15", 20_000_000).assign(name=name),
        test_ownership.shares((1, "2020-12-01", 100_000_000), name="Wonderful Acquisitions Corp."),
        company(1, "WNDA"),
        {},
    )
    assert t.empty


@pytest.mark.parametrize(
    ("split_day", "pct"),
    [
        (date(2020, 12, 1), 0.2),  # the count of that day already holds it
        (date(2020, 12, 2), 0.1),
        (date(2021, 1, 15), 0.1),  # first traded split on the settlement day
        (date(2021, 1, 19), 0.2),  # nobody could know it
    ],
)
def test_a_split_counts_after_the_share_count_and_up_to_the_settlement(
    split_day: date, pct: float
) -> None:
    t = si_table(
        test_ownership.si("GME", "2021-01-15", 20_000_000),
        test_ownership.shares((1, "2020-12-01", 100_000_000)),
        company(1, "GME"),
        {"GME": [(split_day, 2.0)]},
    )
    assert t.si_pct.tolist() == [pytest.approx(pct)]


def on_disk(cache: ParquetCache, *counts: tuple[date, int], domain: str = "shares_average") -> None:
    """TC with 3M shares short on Nov 13; `counts` are its share counts."""
    cache.write_partition("short_interest", "2026-11-13", finra(TC=0.3).assign(settlement=SETTLED))
    other = pd.DataFrame(
        [(99, "Other Inc", date(2026, 10, 30), 1)], columns=["cik", "name", "end", "shares"]
    )
    cache.write_partition("shares", "2026Q4", other)
    rows = [(8, "TC Inc", day, n) for day, n in counts]
    table = pd.DataFrame(rows, columns=["cik", "name", "end", "shares"])
    cache.write_partition(domain, "2026Q3", table)


@pytest.mark.parametrize(
    ("before", "newest", "pct"),
    [
        ((date(2026, 6, 30), 8_000_000), (date(2026, 9, 30), 12_000_000), 0.25),  # 1.5x
        ((date(2026, 6, 30), 7_900_000), (date(2026, 9, 30), 12_000_000), None),
        ((date(2026, 6, 30), 18_000_000), (date(2026, 9, 30), 12_000_000), 0.25),
        ((date(2026, 6, 30), 18_200_000), (date(2026, 9, 30), 12_000_000), None),
        # Few companies report a fourth quarter: the first follows the third.
        ((date(2025, 9, 30), 12_000_000), (date(2026, 3, 31), 12_000_000), 0.25),
        ((date(2025, 12, 31), 12_000_000), (date(2026, 3, 28), 12_000_000), 0.25),  # 230 days
        ((date(2025, 6, 30), 12_000_000), (date(2026, 9, 30), 12_000_000), None),  # a year apart
    ],
)
def test_the_limits_of_the_second_share_source(
    cache: ParquetCache, before: tuple[date, int], newest: tuple[date, int], pct: float | None
) -> None:
    on_disk(cache, before, newest)
    t = short_interest_table(cache, [SETTLED], averages=True)
    assert t.si_pct.tolist() == ([] if pct is None else [pytest.approx(pct)])


def test_a_split_is_no_change_of_short_interest(cache: ParquetCache) -> None:
    # 2M of 10M shares short; after a 2:1 split it is 4M of 20M.
    on_disk(cache, (date(2026, 10, 20), 10_000_000), domain="shares")
    for day, short in {"2026-10-30": 0.2, "2026-11-13": 0.4}.items():
        table = finra(TC=short).assign(settlement=date.fromisoformat(day))
        cache.write_partition("short_interest", day, table)
    b = breakout_bars()
    b.loc[b.session == date(2026, 11, 9), "split"] = 2.0
    cache.write_partition("bars", "TC", b)
    row = build_radar(cache, CFG, TODAY, held=set()).iloc[0]
    assert row.si_pct == pytest.approx(0.2)
    assert row.si_change == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("name", "sic", "kept"),
    [
        ("TC Inc Common Stock", 6770, True),
        ("TC Inc Warrants", 6770, False),
        ("TC Inc Common Stock", 6221, False),  # a commodity pool
    ],
)
def test_only_common_stock_enters_the_table(
    cache: ParquetCache, name: str, sic: int, kept: bool
) -> None:
    on_disk(cache, (date(2026, 10, 20), 10_000_000), domain="shares")
    table = finra(TC=0.2).assign(name=name, settlement=SETTLED)
    cache.write_partition("short_interest", "2026-11-13", table)
    cache.write_partition("companies", "all", company(8, "TC", sic))
    assert (len(short_interest_table(cache, [SETTLED])) == 1) == kept


@pytest.mark.parametrize(
    "name",
    [
        "Imaginary Wide Acquisitio Warr",
        "Imaginary Wide Acquis. 7% Pref",
        "Imaginary Wide Acquisitio Righ",
    ],
)
def test_a_warrant_whose_name_was_cut_is_not_common_stock(cache: ParquetCache, name: str) -> None:
    assert len(name) == 30
    on_disk(cache, (date(2026, 10, 20), 10_000_000), domain="shares")
    table = finra(TCW=0.2).assign(name=name, settlement=SETTLED)
    cache.write_partition("short_interest", "2026-11-13", table)
    # The SEC lists a company's warrants among its tickers.
    cache.write_partition("companies", "all", company(8, "TCW", 6770))
    assert short_interest_table(cache, [SETTLED]).empty


# --------------------------------------------------------------------- the pool
def test_a_name_exactly_at_the_pool_floors_is_in() -> None:
    # 10% short, $2.00, and $2.00 x 1M shares a day.
    p = test_radar.pool(test_radar.si(pct=0.10), test_radar.bars(price=2.0))
    assert p.ticker.tolist() == ["X"]
    short = test_radar.bars(price=2.0).assign(volume=999_999.0)
    assert test_radar.pool(test_radar.si(pct=0.10), short).empty


def test_a_breakout_counts_from_exactly_fifteen_percent() -> None:
    p = test_radar.pool(test_radar.si(pct=0.15), test_radar.bars(0))
    assert p.breakout_session.tolist() == [test_radar.TODAY]


def test_a_stock_without_twenty_days_of_volume_is_not_in_the_pool() -> None:
    # Nobody knows its median volume; unknown is not enough.
    b = test_radar.bars().iloc[-19:].reset_index(drop=True)
    assert test_radar.pool(test_radar.si(), b).empty
    assert len(test_radar.pool(test_radar.si(), test_radar.bars().iloc[-20:])) == 1


def test_a_name_that_rose_into_the_pool_shows_its_whole_change() -> None:
    before = test_radar.si(pct=0.04, settlement=test_radar.DAYS[45])
    p = test_radar.pool(pd.concat([before, test_radar.si(pct=0.12)]), test_radar.bars())
    assert p.si_change.tolist() == [pytest.approx(0.08)]


@pytest.mark.parametrize(("adv", "kept"), [(5e5, True), (1e7, False)])
def test_the_volume_check_compares_shares_as_they_traded(adv: float, kept: bool) -> None:
    # Ten sessions after the settlement the stock split 10:1. Yahoo then shows
    # 10M shares for days on which 1M traded, and FINRA's report says 1M.
    b = test_radar.bars().assign(volume=1e7)
    b.loc[70, "split"] = 10.0
    b.loc[71:, "volume"] = 9e7  # what traded after the report proves nothing
    assert (len(test_radar.pool(test_radar.si(adv=adv), b)) == 1) == kept


def test_the_newest_of_two_breakouts_counts() -> None:
    b = test_radar.bars(4)
    b.loc[78, ["close", "high", "volume"]] = [12.0, 12.0, 6_000_000.0]
    b.loc[79, ["close", "high"]] = [12.0, 12.0]
    p = test_radar.pool(test_radar.si(), b)
    assert p.breakout_session.tolist() == [test_radar.DAYS[78]]


def test_a_breakout_does_not_stay_fresh_through_a_trading_halt() -> None:
    # Broke out nine sessions ago, was halted for seven, traded again for two.
    b = test_radar.bars(9).drop(index=range(71, 78)).reset_index(drop=True)
    p = test_radar.pool(test_radar.si(), b)
    assert len(p) == 1
    assert p.breakout_session.isna().all()
    # Four sessions ago, of which it traded on none but the last: still fresh.
    b = test_radar.bars(4).drop(index=range(76, 79)).reset_index(drop=True)
    p = test_radar.pool(test_radar.si(), b)
    assert p.breakout_session.tolist() == [test_radar.DAYS[75]]


# ------------------------------------------------------------------- the evening
class DeafSec(Sec):
    """Does not answer the kinds of question named."""

    def __init__(self, *down: str) -> None:
        super().__init__()
        self.down = down

    async def frame(self, year: int, quarter: int) -> pd.DataFrame:
        self._refuse("frame")
        return await super().frame(year, quarter)

    async def average_frame(self, year: int, quarter: int) -> pd.DataFrame:
        self._refuse("average_frame")
        return await super().average_frame(year, quarter)

    async def submissions(self, cik: int) -> Submissions:
        self._refuse("submissions")
        return await super().submissions(cik)

    def _refuse(self, kind: str) -> None:
        if kind in self.down:
            raise httpx.ConnectError("down")


@pytest.mark.parametrize(
    ("down", "named"),
    [
        ({"finra": Finra(None)}, {"short_interest": "ConnectError"}),
        ({"sec": DeafSec("frame")}, {"shares": "ConnectError"}),
        ({"sec": DeafSec("average_frame")}, {"average_shares": "ConnectError"}),
        ({"sec": DeafSec("submissions")}, {"filings": "NA, NB"}),
    ],
)
async def test_an_outage_is_named_and_yesterdays_tables_carry_the_evening(
    cache: ParquetCache, down: dict[str, Any], named: dict[str, str]
) -> None:
    await collect(cache, world(), CFG, YESTERDAY, also=set(), held={"NB"})
    r = await collect(cache, world(**down), CFG, TODAY, also=set(), held={"NB"})
    assert (r.failures, r.settlement, r.pool_size) == (named, SETTLED, 2)
    radar = build_radar(cache, CFG, TODAY, held=set())
    assert radar.reason.tolist() == ["breakout", "breakout"]
    # Read on an earlier evening; a failed request does not wipe it out.
    assert cache.read_partition("filings", "NB").form.tolist() == ["424B5"]


async def test_a_dead_company_directory_is_named(cache: ParquetCache) -> None:
    # Without the directory every industry code is 0, and the limit of four
    # positions in one industry does not hold.
    calm = {t: breakout_bars().assign(volume=1e6) for t in ("NA", "NB")}
    w = world(sec=DeafSec("submissions"), bars=Bars(calm))
    r = await collect(cache, w, CFG, TODAY, also=set())
    assert build_radar(cache, CFG, TODAY, held=set()).sic.tolist() == [0, 0]
    assert r.failures != {}


async def test_one_company_the_directory_did_not_answer_for_is_named(cache: ParquetCache) -> None:
    class NotNc(Sec):
        async def submissions(self, cik: int) -> Submissions:
            if cik == 3:
                raise httpx.ConnectError("down")
            return await super().submissions(cik)

    r = await collect(cache, world(sec=NotNc()), CFG, TODAY, also=set())
    assert r.failures == {"companies": "还有 1 家没查到或该更新了"}


async def test_a_programming_error_in_a_source_is_not_an_outage(cache: ParquetCache) -> None:
    class Broken(Heat):
        async def fetch(self) -> pd.DataFrame:
            raise TypeError("bug")

    with pytest.raises(TypeError):
        await collect(cache, world(heat=Broken()), CFG, TODAY, also=set())


async def test_holdings_get_their_prices_first_and_only_pool_names_count_as_its_gaps(
    cache: ParquetCache,
) -> None:
    # Yahoo may stop answering half way.
    b = breakout_bars()
    w = world(bars=Bars({"NA": b, "NB": b.iloc[:80], "OLD": b.iloc[:80], "ZZ": b}))
    r = await collect(cache, w, CFG, TODAY, also={"OLD"}, held={"ZZ"})
    assert w.bars.asked == ["ZZ", "NA", "NB", "OLD"]
    assert (r.missing_bars, r.pool_missing, r.pool_size) == (["NB", "OLD"], 1, 2)


async def test_the_whole_pool_is_stored_and_not_only_breakouts(cache: ParquetCache) -> None:
    calm = breakout_bars().assign(volume=1e6)
    w = world(
        finra=Finra(finra(NA=0.2, NB=0.10, NC=0.12)),
        bars=Bars({"NA": breakout_bars(), "NB": calm, "NC": breakout_bars()}),
    )
    await collect(cache, w, CFG, TODAY, also=set())
    build_radar(cache, CFG, TODAY, held=set())
    stored = RecordStore(cache, "team").read("team_radar", TODAY).set_index("ticker")
    # NB stands exactly at the floor. NC has the price and the volume of a
    # breakout, but not the short interest.
    assert stored.reason.to_dict() == {"NA": "breakout", "NB": "pool", "NC": "pool"}


async def test_an_offering_stays_with_its_company_when_the_radar_is_ranked(
    cache: ParquetCache,
) -> None:
    older = breakout_bars()
    older.loc[older.session.isin(D[83:85]), ["open", "high", "low", "close"]] = 11.0
    older.loc[older.session == D[83], "volume"] = 4e6
    w = world(bars=Bars({"NA": older, "NB": breakout_bars()}))
    await collect(cache, w, CFG, TODAY, also=set())
    radar = build_radar(cache, CFG, TODAY, held=set())
    assert radar.breakout_session.tolist() == [TODAY, D[83]]
    # The SEC had NB's 424B5, and nothing from NA.
    assert dict(zip(radar.ticker, radar.last_offering, strict=True)) == {
        "NB": date(2026, 12, 1),
        "NA": None,
    }


async def test_a_second_look_stores_tonights_pool_and_nothing_else(cache: ParquetCache) -> None:
    await collect(cache, world(), CFG, TODAY, also=set())
    build_radar(cache, CFG, TODAY, held=set())
    # Later that night the SEC serves the company's newest count: 40M shares, 5% short.
    s = cache.read_partition("shares", "2026Q4")
    cache.write_partition("shares", "2026Q4", s.assign(shares=[40_000_000, 10_000_000, 10_000_000]))
    now = build_radar(cache, CFG, TODAY, held=set())
    assert now.ticker.tolist() == ["NB"]
    assert RecordStore(cache, "team").read("team_radar", TODAY).ticker.tolist() == ["NB"]


async def test_a_second_look_at_an_empty_pool_leaves_nothing_behind(cache: ParquetCache) -> None:
    await collect(cache, world(), CFG, TODAY, also=set())
    build_radar(cache, CFG, TODAY, held=set())
    s = cache.read_partition("shares", "2026Q4")
    cache.write_partition("shares", "2026Q4", s.assign(shares=40_000_000))
    assert build_radar(cache, CFG, TODAY, held=set()).empty
    assert RecordStore(cache, "team").read("team_radar", TODAY).empty


async def test_a_look_at_the_radar_need_not_be_stored(cache: ParquetCache) -> None:
    await collect(cache, world(), CFG, TODAY, also=set())
    assert len(build_radar(cache, CFG, TODAY, held=set(), store=False)) == 2
    assert cache.list_partitions("team_radar") == []


async def test_it_is_known_whose_filings_were_read_tonight(cache: ParquetCache) -> None:
    # A table of an earlier evening stays on disk, but it is not tonight's.
    class NotNb(Sec):
        async def submissions(self, cik: int) -> Submissions:
            if cik == 2:
                raise httpx.ConnectError("down")
            return await super().submissions(cik)

    first = await collect(cache, world(), CFG, YESTERDAY, also=set(), held={"NA", "NB"})
    r = await collect(cache, world(sec=NotNb()), CFG, TODAY, also=set())
    assert (first.filings_read, r.filings_read) == (["NA", "NB"], ["NA"])
    assert (r.failures, cache.list_partitions("filings")) == ({"filings": "NB"}, ["NA", "NB"])


async def test_an_offering_is_seen_when_a_split_learned_tonight_makes_the_breakout(
    cache: ParquetCache,
) -> None:
    # 1.2M short of 10M shares; the first bars show a 1-for-2 reverse split
    # after the share count, so it is 24% and a breakout. NB filed a 424B5 on
    # December 1, but all that is on disk is what was read in the summer.
    cache.write_partition("filings", "NB", filings(("10-Q", "2026-08-05T15:00:00Z")))
    b = breakout_bars()
    b.loc[b.session == date(2026, 11, 9), "split"] = 0.5
    w = world(finra=Finra(finra(NB=0.12)), bars=Bars({"NB": b}))
    r = await collect(cache, w, CFG, TODAY, also=set())
    row = build_radar(cache, CFG, TODAY, held=set()).iloc[0]
    assert (r.failures, row.reason, row.si_pct) == ({}, "breakout", pytest.approx(0.24))
    assert row.last_offering == date(2026, 12, 1)


def test_a_stock_with_a_price_tonight_is_still_traded(cache: ParquetCache) -> None:
    # The Form 25 comes days before the last trade. NEVER has no bars at all.
    for t in ("LAST", "NEVER"):
        f = filings(("25", "2026-11-30T15:00:00Z"), listed=False)
        cache.write_partition("filings", t, f)
    cache.write_partition("bars", "LAST", breakout_bars().iloc[:86])
    cache.write_partition("short_interest", "2026-11-30", finra(LIVE=0.1))
    assert find_delisted(cache, ["LAST", "NEVER"], TODAY) == {}
    assert set(find_delisted(cache, ["LAST", "NEVER"], D[86])) == {"LAST"}


def test_a_business_bought_long_ago_is_no_takeover(cache: ParquetCache) -> None:
    # Item 2.01 is also a company's own purchase. Months before the Form 25 it
    # pays nobody: the shares lose half of their last price.
    f = filings(("8-K", "2026-06-01T15:00:00Z"), ("25", "2026-09-30T15:00:00Z"), listed=False)
    f.loc[0, "items"] = "2.01,9.01"
    cache.write_partition("filings", "GONE", f)
    cache.write_partition("bars", "GONE", make_bars([10.0] * 40, start=START))
    assert find_delisted(cache, ["GONE"], TODAY)["GONE"].payout == 0.5


# -------------------------------------------------------------------------- bars
def test_yahoo_is_asked_for_unadjusted_prices_through_the_last_day(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Prices adjusted for dividends would change the past and move old highs.
    # Yahoo's end is exclusive.
    asked: dict[str, Any] = {}

    class Ticker:
        _price_history = SimpleNamespace(_history_metadata=None)

        def __init__(self, _: str) -> None: ...

        def history(self, **kwargs: Any) -> pd.DataFrame:
            asked.update(kwargs)
            return pd.DataFrame()

    monkeypatch.setattr(bars_module.yf, "Ticker", Ticker)
    bars_module._history("GME", date(2026, 12, 18), date(2026, 12, 31))
    assert (asked["start"], asked["end"]) == ("2026-12-18", "2027-01-01")
    assert (asked["auto_adjust"], asked["actions"]) == (False, True)


async def test_yahoo_answers_after_a_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    answers: list[Any] = [YFRateLimitError(), YFRateLimitError(), pd.DataFrame()]
    slept: list[float] = []

    def history(*_: object) -> pd.DataFrame:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def sleep(s: float) -> None:
        slept.append(s)

    monkeypatch.setattr(bars_module, "_history", history)
    assert (await YahooBars(sleep=sleep, pause_s=0.25).fetch("X", D[0], D[1])).empty
    assert slept == [60, 120, 0.25]


async def test_a_new_history_that_is_much_shorter_does_not_replace_the_old(
    cache: ParquetCache,
) -> None:
    old = make_bars([100.0] * 39)
    cache.write_partition("bars", "X", old)
    short = make_bars([25.0] * 40).iloc[-20:]
    day = sessions(40)[-1]
    r = await refresh_bars(cache, FakeSource({"X": short}), ["X"], day)
    assert (r.missing, r.refetched) == (["X"], [])
    assert cache.read_partition("bars", "X").close.tolist() == [100.0] * 39


async def test_throttling_does_not_lose_prices_that_are_on_disk(cache: ParquetCache) -> None:
    # A second try of the evening: HALT had no bar and is asked for again.
    full = make_bars([10.0] * 40)
    cache.write_partition("bars", "HALT", full.iloc[:39])
    cache.write_partition("bars", "GOOD", full)
    source = FakeSource({}, down={"HALT": YFRateLimitError()})
    r = await refresh_bars(cache, source, ["HALT", "GOOD"], sessions(40)[-1])
    assert r.missing == ["HALT"]


# --------------------------------------------------------------- filings and the SEC
@pytest.mark.parametrize(
    ("accepted", "session"),
    [
        ("2026-12-15T22:59:59Z", date(2026, 12, 15)),
        ("2026-12-15T23:00:00Z", date(2026, 12, 16)),  # 18:00 New York, the run may have begun
        ("2026-07-15T21:59:59Z", date(2026, 7, 15)),  # summer time
        ("2026-07-15T22:00:00Z", date(2026, 7, 16)),
        ("2026-12-24T23:30:00Z", date(2026, 12, 28)),  # Christmas and a weekend follow
        ("2026-12-27T15:00:00Z", date(2026, 12, 28)),
    ],
)
def test_the_first_evening_that_can_see_a_filing(accepted: str, session: date) -> None:
    assert filing_session(pd.Timestamp(accepted)) == session


@pytest.mark.parametrize(
    "form",
    [
        *("S-1", "S-3", "424B1", "424B2", "424B3", "424B4", "424B8"),
        *("S-1MEF", "S-3MEF", "F-1MEF", "F-3MEF"),
    ],
)
def test_every_kind_of_offering_the_design_names_blocks(form: str) -> None:
    f = filings((form, "2026-12-15T15:00:00Z"))
    assert last_offering(f, date(2026, 12, 15)) == date(2026, 12, 15)


async def test_the_directory_follows_a_new_ticker_after_ninety_days(cache: ParquetCache) -> None:
    class Renames(Sec):
        now = "OLDT"

        async def submissions(self, cik: int) -> Submissions:
            self.asked.append(cik)
            return Submissions(cik, "A", [self.now], ["NYSE"], 5734, filings())

    count = pd.DataFrame({"cik": [1], "name": "A", "end": [TODAY], "shares": [9]})
    cache.write_partition("shares", "2026Q4", count)
    sec = Renames()
    await refresh_companies(cache, sec, TODAY)
    sec.now = "NEWT"
    assert await refresh_companies(cache, sec, TODAY + timedelta(days=90)) == 0
    assert await refresh_companies(cache, sec, TODAY + timedelta(days=91)) == 1
    assert cache.read_partition("companies", "all").ticker.tolist() == ["NEWT"]


@pytest.mark.parametrize(
    ("form", "items", "word"),
    [
        ("SC TO-T/A", "", "takeover"),
        ("SCHEDULE 13G", "", "passive"),
        ("SC 13D", "", "influence"),
        ("25-NSE", "", "delisting"),
        ("8-K/A", "1.01, 3.02", "unregistered sale of shares"),
        ("8-K", "1.03,9.01", "bankruptcy"),
        ("8-K", "", "no item named"),
    ],
)
def test_the_filings_the_design_names_reach_the_agent(form: str, items: str, word: str) -> None:
    f = filings((form, "2026-12-05T15:00:00Z")).assign(items=items)  # Saturday: Monday 7th
    told = recent_filings(f, date(2026, 12, 7), date(2026, 12, 7))
    assert told is not None
    assert len(told) == 1
    assert told[0].startswith(f"2026-12-07 {form}: ")
    assert word in told[0]


# ------------------------------------------------------------------- fact sheets
def candidate(f: pd.DataFrame | None, **over: Any) -> dict[str, Any]:
    row = {"si_pct": 0.2, "si_change": float("nan"), "si_age_days": 18, "average_shares": True}
    return fuel_sheet(pd.Series(row), f, date(2026, 12, 15), **over)


def test_a_candidates_unknowns_are_null_and_its_silence_is_zero() -> None:
    s = candidate(filings())
    assert (s["offerings_90d"], s["si_change"]) == (0, None)
    assert s["share_count"] == "quarterly average"
    told = candidate(filings(), borrow={"borrow_fee_pct": None, "shares_to_borrow": 0}, mentions=0)
    assert (told["borrow_fee_pct"], told["shares_to_borrow"], told["mentions_24h"]) == (None, 0, 0)


def test_offerings_of_ninety_days_end_with_what_is_known_tonight() -> None:
    f = filings(
        ("S-3", "2026-09-16T15:00:00Z"),  # the day before the ninety that end tonight
        ("S-3", "2026-09-17T15:00:00Z"),
        ("424B5", "2026-12-15T22:00:00Z"),  # an hour before the run
        ("424B5", "2026-12-15T23:30:00Z"),  # after it began
    )
    assert candidate(f)["offerings_90d"] == 2


@pytest.mark.parametrize(("entry", "opened"), [(10.0, ["blow_off"]), (10.1, [])])
def test_a_blow_off_needs_one_and_a_half_times_the_entry(entry: float, opened: list[str]) -> None:
    # +50% in five sessions either way; 15 is 1.5x 10 and only 1.485x 10.1.
    b = make_bars([10.0] * 5 + [15.0], start=date(2026, 12, 8))
    day = b.session.iloc[-1]
    h = Holding("H", date(2026, 10, 5), entry, 2000.0, 1.0, 15.0, 3000.0, 50, 7.0, False)
    s = holding_sheet(h, filings(), b, day, rules=TeamCfg().sales)
    assert (s["open_reasons"], s["half_sold"]) == (opened, False)


# -------------------------------------------------------------------- discussion
def test_five_stored_days_are_enough_for_a_names_own_average(cache: ParquetCache) -> None:
    for d in D[:5]:
        store_heat(cache, d, test_heat.table(GME=8))
    store_heat(cache, D[5], test_heat.table(GME=40))
    assert heat_jump(cache, D[5])["GME"] == 5.0  # not 4.0, the source's own yesterday


async def test_the_manager_is_told_that_mentions_are_unknown_and_not_that_there_are_none(
    tmp_path: Path,
) -> None:
    w = World(tmp_path, heat=Heat(down=True))
    w.brain = Look()
    assert (await run_team(EVENING, w.deps())).status == "ok"
    facts = w.brain.seen["portfolio"]["facts"]
    assert (facts["NA.fact.mentions_24h"], facts["NA.fact.mention_jump"]) == (None, None)


@pytest.mark.parametrize("body", [{"pages": 1, "results": []}, {"error": "try again later"}])
async def test_an_empty_answer_is_an_outage_and_not_a_silent_day(
    cache: ParquetCache, body: dict[str, Any]
) -> None:
    for d in D[:5]:
        store_heat(cache, d, test_heat.table(GME=10))
    empty = httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    with contextlib.suppress(ValueError):  # refusing it is as good
        store_heat(cache, D[5], await ApeWisdom(transport=empty).fetch())
    store_heat(cache, D[6], test_heat.table(GME=40))
    assert heat_jump(cache, D[6])["GME"] == 4.0


async def test_a_later_page_without_names_is_an_outage_too() -> None:
    def handler(r: httpx.Request) -> httpx.Response:
        first = r.url.path.endswith("/1")
        page = {"pages": 2, "results": [test_heat.item("GME", 50)]}
        return httpx.Response(200, json=page if first else {"error": "try again later"})

    with pytest.raises(ValueError, match="without names"):
        await ApeWisdom(transport=httpx.MockTransport(handler)).fetch()


def busy(n: int) -> list[dict[str, Any]]:
    first = int(test_posts.T0.timestamp())
    return [
        test_posts.FIXTURE[0] | {"id": f"b{i}", "created_utc": first + 60 * i, "title": "$GME"}
        for i in range(n)
    ]


async def test_a_busy_day_is_read_over_two_runs_without_a_gap(cache: ParquetCache) -> None:
    # At most fifteen pages a run: 30 of 40 posts, then the rest.
    source = test_posts.Archive(busy(40)).source(page_size=2)
    for expected in (30, 40):
        wrong = await refresh_posts(
            cache, source, ["wallstreetbets"], test_posts.SESSION, test_posts.NOW
        )
        assert wrong is None
        got = new_posts(cache, test_posts.SESSION, ["GME"], blocklist=frozenset())["GME"]
        assert sorted(p.post_id for p in got) == sorted(f"b{i}" for i in range(expected))


async def test_what_is_read_of_a_post_and_what_is_not_kept(cache: ParquetCache) -> None:
    first = busy(1)[0]
    posts = [
        first | {"id": "body", "title": "look at this", "selftext": "$GME again"},
        first | {"id": "spam", "removed_by_category": "spam", "selftext": "$GME $GME"},
        first | {"id": "gone", "selftext": "[deleted]"},  # by its author
    ]
    assert await test_posts.refresh(cache, test_posts.Archive(posts)) is None
    got = new_posts(cache, test_posts.SESSION, ["GME"], blocklist=frozenset())
    assert [p.post_id for p in got["GME"]] == ["body"]


# --------------------------------------------------------------------- headlines
async def test_the_first_day_of_the_news_is_a_day_in_new_york() -> None:
    y = Yahoo(
        AAA=feed(
            item("Sat, 05 Dec 2026 04:59:00 +0000", "still the fourth"),
            item("Sat, 05 Dec 2026 05:00:00 +0000", "midnight"),
            item("Sat, 05 Dec 2026 01:00:00 -0500", "an hour later"),  # New York's own clock
            item("Tue, 22 Dec 2026 00:05:00 +0000", "the moment of the run"),
        )
    )
    found, _ = await ask(y, AAA=date(2026, 12, 5))
    assert [t.rsplit(": ", 1)[1] for t in found["AAA"].values()] == [
        "the moment of the run",
        "an hour later",
        "midnight",
    ]


async def test_headline_texts_are_kept_only_inside_the_logged_call(tmp_path: Path) -> None:
    w = World(tmp_path)
    r = await run_team(EVENING, w.deps())
    assert (r.session, r.status) == (TODAY, "ok")
    root = w.store.root
    holds = {
        p.relative_to(root).parts[0]
        for p in root.rglob("*")
        if p.is_file()
        and "wins approval"
        in (
            pd.read_parquet(p).to_csv()
            if p.suffix == ".parquet"
            else p.read_bytes().decode("utf-8", "replace")
        )
    }
    assert holds == {"agent_calls"}


# ------------------------------------------------------------------------- money
def purse(cash: float, flow: float, day: str = "2026-09-30", sic: int = 2834) -> dict[str, Any]:
    """A company without securities whose cash flow covers the year to `day`."""
    start = (date.fromisoformat(day) - timedelta(days=364)).isoformat()
    body = test_money.facts(
        CashAndCashEquivalentsAtCarryingValue=[test_money.row(cash, end=day)],
        AvailableForSaleSecuritiesDebtSecurities=[],
        Assets=[test_money.row(900e6, end=day)],
        NetCashProvidedByUsedInOperatingActivities=[test_money.row(flow, end=day, start=start)],
    )
    return company_money(body, sic, test_money.S)


def test_the_months_since_the_balance_sheet_are_taken_off() -> None:
    # 100M at 10M a month is ten months; 82 days are gone on December 21.
    assert purse(100e6, -120e6)["months_of_cash"] == pytest.approx(7.3, abs=0.06)
    # 20M lasted two months: nothing is left, and less than nothing is no answer.
    assert purse(20e6, -120e6)["months_of_cash"] == 0.0


def test_a_company_that_burns_nothing_is_not_short_of_cash() -> None:
    m = purse(1e6, 0.0)
    assert (m["cash_flow_positive"], m["months_of_cash"]) == (True, None)


def test_only_the_newest_balance_sheet_counts() -> None:
    # Cash and bonds were 500M in June; 60M and 30M are left.
    june = {"end": "2026-06-30", "filed": "2026-08-06"}
    body = test_money.facts(
        CashAndCashEquivalentsAtCarryingValue=[test_money.row(300e6, **june), test_money.row(60e6)],
        AvailableForSaleSecuritiesDebtSecurities=[
            test_money.row(200e6, **june),
            test_money.row(30e6),
        ],
        ConvertibleDebt=[test_money.row(80e6, **june), test_money.row(20e6)],
    )
    m = company_money(body, 2834, test_money.S)
    assert (m["as_of"], m["cash_usd_m"], m["convertible_debt_usd_m"]) == ("2026-09-30", 90.0, 20.0)


def test_a_company_that_owns_nothing_but_cash_is_known() -> None:
    assert purse(900e6, -120e6)["cash_usd_m"] == 900.0  # all its assets


@pytest.mark.parametrize(("day", "known"), [("2026-06-04", True), ("2026-06-03", False)])
def test_a_balance_sheet_is_too_old_after_two_hundred_days(day: str, known: bool) -> None:
    assert purse(100e6, -120e6, day=day)["known"] is known


@pytest.mark.parametrize(
    ("sic", "known"), [(5999, True), (6000, False), (6999, False), (7000, True)]
)
def test_the_cash_of_a_bank_or_insurer_says_nothing(sic: int, known: bool) -> None:
    assert purse(100e6, -120e6, sic=sic)["known"] is known


def test_figures_in_another_currency_are_unknown() -> None:
    body = test_money.facts()
    for tag in body["facts"]["us-gaap"].values():
        tag["units"] = {"CNY": tag["units"]["USD"]}
    assert company_money(body, 2834, test_money.S) == {"known": False}
    assert company_money({"facts": {"ifrs-full": {}}}, 2834, test_money.S) == {"known": False}


def test_a_correction_counts_from_the_day_it_was_filed() -> None:
    first = test_money.row(200e6, filed="2026-11-04")
    again = test_money.row(110e6, filed="2026-12-01")
    body = test_money.facts(
        CashAndCashEquivalentsAtCarryingValue=[again, first],  # in any order
        AvailableForSaleSecuritiesDebtSecurities=[],
    )
    assert company_money(body, 2834, date(2026, 11, 30))["cash_usd_m"] == 200.0
    assert company_money(body, 2834, date(2026, 12, 1))["cash_usd_m"] == 110.0


def test_convertible_bonds_are_found_under_their_other_name() -> None:
    body = test_money.facts(ConvertibleNotesPayableNoncurrent=[test_money.row(75e6)])
    assert company_money(body, 2834, test_money.S)["convertible_debt_usd_m"] == 75.0


@pytest.mark.parametrize("tag", ["ConvertibleNotesPayableCurrent", "ConvertibleDebtCurrent"])
def test_a_convertible_that_falls_due_soon_is_not_no_convertible(tag: str) -> None:
    body = test_money.facts(**{tag: [test_money.row(75e6)]})
    assert company_money(body, 2834, test_money.S)["convertible_debt_usd_m"] in (75.0, None)


@pytest.mark.parametrize(
    ("tags", "total"),
    [
        ({"ConvertibleNotesPayableCurrent": 75e6, "ConvertibleNotesPayableNoncurrent": 40e6}, 115),
        # The total holds its parts.
        ({"ConvertibleDebtCurrent": 75e6, "ConvertibleDebt": 100e6}, 100),
        ({"ConvertibleDebt": 0.0}, 0),
        ({}, None),  # nobody said that there is none
    ],
)
def test_the_parts_of_a_convertible_add_up(tags: dict[str, float], total: float | None) -> None:
    body = test_money.facts(**{tag: [test_money.row(value)] for tag, value in tags.items()})
    assert company_money(body, 2834, test_money.S)["convertible_debt_usd_m"] == total


def test_a_convertible_of_an_older_balance_sheet_is_unknown() -> None:
    # Repaid, or filed under a tag we do not know.
    june = test_money.row(80e6, end="2026-06-30", filed="2026-08-06")
    body = test_money.facts(ConvertibleDebt=[june])
    assert company_money(body, 2834, test_money.S)["convertible_debt_usd_m"] is None


# ---------------------------------------------------------------------- backfill
async def test_the_history_begins_in_2018_and_a_missing_name_is_reported(
    cache: ParquetCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(backfill_module, "_CHUNK", 1)  # so that the report spans chunks
    quarters: list[tuple[int, int]] = []

    class Counting(Sec):
        async def frame(self, year: int, quarter: int) -> pd.DataFrame:
            quarters.append((year, quarter))
            return await super().frame(year, quarter)

    w = world(
        finra=Finra(finra(NA=0.2, NB=0.2, NC=0.2)),
        sec=Counting(),
        bars=Bars({"NA": breakout_bars(), "NC": breakout_bars()}),
    )
    r = await backfill(cache, w, TeamCfg(), TODAY, say=lambda _: None)
    assert w.finra.asked[0] == date(2018, 1, 12)  # the 15th was a holiday
    assert len(w.finra.asked) == 213  # two a month for 106 months, and mid-November 2026
    assert quarters[0][0] == 2017  # a count from before the first settlement
    assert (r.updated, r.missing) == (["NA", "NC"], ["NB"])
