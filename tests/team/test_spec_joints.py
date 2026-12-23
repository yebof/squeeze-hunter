"""Rules that hold only when several parts keep them together: what counts as a
trading day, whose filings are known, which buys were carried out (specs
2026-12-22, team §5, reasoning §7)."""

# ruff: noqa: RUF001 - the page is in Chinese
from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from squeeze_hunter.config import TeamCfg, TeamLearningCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.social.schema import SocialPost
from squeeze_hunter.team import collect as collecting
from squeeze_hunter.team import pipeline
from squeeze_hunter.team.book import Delisting, Order, replay
from squeeze_hunter.team.collect import build_radar, collect, find_delisted
from squeeze_hunter.team.misses import Case, reflect
from squeeze_hunter.team.owner import Event, append_event
from squeeze_hunter.team.pipeline import run_team
from squeeze_hunter.team.report_reasoning import reflection_lines
from squeeze_hunter.team.score import evaluate
from squeeze_hunter.team.study import PRODUCTION, run_study
from tests.team.helpers import make_bars, sessions
from tests.team.test_collect import SETTLED, START, TODAY, Bars, breakout_bars, world
from tests.team.test_pipeline import EVENING, World
from tests.team.test_reflecting import NEXT, doubling_world
from tests.team.test_sec import filings

CFG = TeamCfg()


@pytest.fixture
def cache(tmp_path: Path) -> ParquetCache:
    return ParquetCache(root=tmp_path)


def silent(bars: pd.DataFrame, n: int, *, until: int | None = None) -> pd.DataFrame:
    """From bar `n` on Yahoo repeats the last close with volume 0."""
    rows, last = slice(n, None if until is None else until - 1), float(bars["close"].iloc[n - 1])
    out = bars.copy()
    out.loc[out.index[rows], ["open", "high", "low", "close"]] = last
    out.loc[out.index[rows], "volume"] = 0.0
    return out


# ------------------------------------------------------- nobody trades (team §5.4)
def test_a_stock_whose_last_price_is_repeated_for_ever_is_gone(cache: ParquetCache) -> None:
    """It is delisted as it would be if Yahoo sent no rows any more."""
    whole = make_bars([10.0] * 90, start=START)
    cache.write_partition("bars", "DEAL", silent(whole, 40))
    f = filings(("8-K", "2026-09-29T15:00:00Z"), ("25-NSE", "2026-09-30T15:00:00Z"), listed=False)
    f.loc[0, "items"] = "2.01"
    cache.write_partition("filings", "DEAL", f)
    assert find_delisted(cache, ["DEAL"], TODAY) == {"DEAL": Delisting(date(2026, 9, 30), 1.0)}


def test_a_stock_that_never_traded_is_no_delisting(cache: ParquetCache) -> None:
    cache.write_partition("bars", "NONE", make_bars([10.0] * 90, start=START).assign(volume=0.0))
    assert find_delisted(cache, ["NONE"], TODAY) == {}


async def test_filings_are_read_for_a_scored_name_that_nobody_trades(cache: ParquetCache) -> None:
    """Without them a completed takeover would pay only half."""
    known = pd.DataFrame({"cik": [8, 9], "ticker": ["OLD", "SEEN"], "sic": 0, "checked": TODAY})
    cache.write_partition("companies", "all", known)
    late = breakout_bars()
    bars = Bars({"NA": late, "NB": late, "SEEN": late, "OLD": silent(late, 50)})
    await collect(cache, world(bars=bars), CFG, TODAY, also={"OLD", "SEEN"})
    assert set(cache.list_partitions("filings")) == {"NA", "NB", "OLD"}


# --------------------------------------------- one rule for study, book and score
S = sessions(330)
SI = pd.DataFrame({"ticker": ["AA"], "settlement": [S[50]], "si_pct": [0.2], "days_to_cover": 3.0})
LATE = S[-1] + timedelta(days=60)


def breaking(*, end: float = 11.0) -> pd.DataFrame:
    """Breaks out on bar 70 and is bought at the open of bar 71, at 11."""
    closes = [10.0] * 70 + [11.0] * 100 + [end] * 160
    return make_bars(closes, volumes=[1e6] * 70 + [4e6] + [1e6] * 259)


def studied(bars: pd.DataFrame) -> pd.DataFrame:
    return run_study({"AA": bars}, SI, CFG, PRODUCTION, still_trading=LATE).cases


@pytest.mark.parametrize(
    "bars",
    [
        silent(breaking(end=15.0), 180, until=205),  # over the end of the window
        silent(breaking(end=9.0), 100, until=140),
        breaking(end=15.0).drop(index=range(100, 110)).reset_index(drop=True),
        breaking().assign(low=lambda d: d["low"].where(d.index != 90, 0.0)),  # one bad price
        silent(breaking(), 120),  # until it is gone
    ],
)
def test_study_book_and_score_agree_on_days_without_trading(bars: pd.DataFrame) -> None:
    (case,) = studied(bars).to_dict("records")
    e = evaluate("AA", S[70], "seen", bars, None, CFG, S[-1])
    assert case["session"] == S[70]
    assert case["scripted"] == pytest.approx(e.scripted_return)
    assert case["multiple"] == pytest.approx(e.multiple)
    state = replay([Order(S[70], "AA", "buy", "x")], {"AA": bars}, CFG, S[-1], delisted={})
    if state.closed:
        assert case["scripted"] == pytest.approx(state.closed[0].net_return)


def test_the_study_has_no_case_that_could_not_be_bought() -> None:
    """Halted on the morning after: as in the score, that breakout starts
    nothing, and the next one counts."""
    bars = silent(breaking(), 71, until=74)
    bars.loc[80, ["high", "close"]] = 12.0
    bars.loc[80, "volume"] = 4e6
    assert studied(bars)["session"].tolist() == [S[80]]


# ------------------------------------------------------------------ the evening
async def test_a_breakout_whose_filings_nobody_asked_for_is_not_bought(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An older table on disk does not know tonight's offering."""
    w = World(tmp_path)
    w.store.cache.write_partition("filings", "NA", filings(("10-Q", "2026-11-05T15:00:00Z")))
    monkeypatch.setattr(collecting, "_filing_names", lambda *_: {})
    r = await run_team(EVENING, w.deps())
    assert (r.status, w.brain.stages, w.store.orders()) == ("no_filings", [], [])


async def test_a_failed_sale_does_not_make_a_purchase_a_miss(tmp_path: Path) -> None:
    w = doubling_world(tmp_path)
    await run_team(EVENING, w.deps())  # buys NA
    # A sale for the same open finds nothing to sell yet; the purchase stands.
    append_event(w.store.owner_path, Event(EVENING + timedelta(minutes=5), "close", "NA"))
    r = await run_team(NEXT, w.deps())
    assert [h["ticker"] for h in w.store.last_state()["holdings"]] == ["NA"]
    assert r.report_path is not None
    assert "已经翻倍的突破股有 1 只，买到了 1 只" in r.report_path.read_text()


def test_a_winner_that_was_bought_too_late_is_named() -> None:
    """It counts as doubled and not as caught, so the page has to say why."""
    late = Case("AA", S[0], True, False, False, False, 1.5, 0.4, None)
    late = replace(late, bought_on=S[3], seen_doubled_on=S[6])
    page = reflection_lines(reflect([late], {}), [], {}, S[8], TeamLearningCfg())
    assert "- 已经翻倍的突破股有 1 只，买到了 0 只" in page
    assert f"  - 买晚了 AA（{S[0]} 突破，{S[3]} 才决定买）：从我们的买入价算还没有翻倍" in page


# --------------------------------------------------- a decision and its radar
async def test_a_retry_after_the_decision_keeps_the_radar_it_rests_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Share counts can change between two tries. Without its row a purchase
    would leave the industry limit and the scoreboard."""

    async def crash(*_: object) -> Path:
        raise RuntimeError("no page")

    w = World(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(pipeline, "_report", crash)
        with pytest.raises(RuntimeError):
            await run_team(EVENING, w.deps())
    before = w.store.radar()
    assert "NA" in set(before["ticker"])
    stored = w.store.cache.read_partition("short_interest", SETTLED.isoformat())
    less = stored["si_shares"].where(stored["ticker"] != "NA", stored["si_shares"] / 4)
    w.store.cache.write_partition(
        "short_interest", SETTLED.isoformat(), stored.assign(si_shares=less)
    )
    fresh = build_radar(w.store.cache, w.settings.team, TODAY, set(), store=False)
    assert "NA" not in set(fresh["ticker"])
    r = await run_team(EVENING, w.deps())
    assert r.status == "ok"
    pd.testing.assert_frame_equal(w.store.radar(), before)
    assert r.report_path is not None
    assert "| NA |" in r.report_path.read_text()


async def test_an_archive_without_new_posts_is_named_and_not_read_as_silence(
    tmp_path: Path,
) -> None:
    class Shut:
        async def listing(self, *_: object) -> list[SocialPost]:
            return []

    w = World(tmp_path)
    r = await run_team(EVENING, replace(w.deps(), posts=Shut()))
    assert r.report_path is not None
    assert "Reddit 帖子没取到（最近 3 天没有新帖子）" in r.report_path.read_text()
    social = w.store.cards().query("agent == 'social'")["payload"]
    assert ["source unavailable" in p for p in social] == [True]
