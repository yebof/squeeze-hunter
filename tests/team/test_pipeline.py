"""One automatic evening, end to end with fake sources and models
(spec 2026-12-22 §5, §9)."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from squeeze_hunter.config import TeamAgentsCfg, TeamMethodCfg
from squeeze_hunter.llm.client import LLMRequest, LLMResponse
from squeeze_hunter.team import pipeline
from squeeze_hunter.team.agents.call import Card
from squeeze_hunter.team.book import Order
from squeeze_hunter.team.clock import session_for
from squeeze_hunter.team.context import TeamDeps
from squeeze_hunter.team.method import STEPS
from squeeze_hunter.team.owner import Event, append_event
from squeeze_hunter.team.pipeline import run_team
from squeeze_hunter.team.sources.headlines import Headline
from squeeze_hunter.team.sources.sec import Submissions
from squeeze_hunter.team.store import TeamStore
from tests.team.agent_helpers import duty, reply, sent, step, team_settings
from tests.team.helpers import make_bars, sessions
from tests.team.test_collect import (
    START,
    Bars,
    Borrow,
    Finra,
    Sec,
    breakout_bars,
    finra,
    world,
)
from tests.team.test_sec import filings

D = sessions(130, START)
TODAY = D[85]  # Wednesday 2026-12-02
EVENING = datetime(2026, 12, 3, 0, 5, tzinfo=UTC)  # 19:05 New York


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        ("2026-12-21T23:30", (date(2026, 12, 21), True)),  # 18:30 New York
        ("2026-12-21T22:30", (date(2026, 12, 18), False)),  # 17:30: today is not complete
        ("2026-12-22T12:30", (date(2026, 12, 21), True)),  # 07:30 the next morning
        ("2026-12-22T16:00", (date(2026, 12, 21), False)),  # 11:00
        ("2026-12-26T15:00", (date(2026, 12, 24), True)),  # Saturday after a holiday
    ],
)
def test_session_and_buy_window(now: str, expected: tuple[date, bool]) -> None:
    assert session_for(datetime.fromisoformat(now).replace(tzinfo=UTC)) == expected


class Brain:
    """Answers every agent; buys everything it may."""

    def __init__(self) -> None:
        self.stages: list[str] = []
        self.fail: set[str] = set()

    async def create(self, request: LLMRequest) -> LLMResponse:
        first = not any(m["role"] == "assistant" for m in request.messages)
        if first:
            self.stages.append(request.stage)
        if request.stage in self.fail:
            raise TimeoutError
        calls = duty(request)
        return calls if calls is not None else reply(self.answer(request))

    def answer(self, request: LLMRequest) -> dict[str, Any]:
        facts = sent(request)["facts"]
        if request.stage == "catalyst":
            return {
                "timeline": "t",
                "cause": "trial",
                "shorts_believed": "b",
                "short_thesis": "weakened",
                "lasting": "yes",
                "supply_reason": "r",
                "supply": "no",
                "capped": False,
                "summary": "s",
                "cites": [],
            }
        if request.stage == "technical":
            names = list(dict.fromkeys(k.split(".")[0] for k in facts if "." in k))
            chain = ("volatility", "breakout_day", "follow_through", "extension", "shape")
            return {
                "names": [
                    {"ticker": n, **{c: step("for") for c in chain}, "reason": "r", "cites": []}
                    for n in names
                ]
            }
        assert request.stage == "portfolio"
        return {
            "names": [
                {
                    "ticker": n,
                    **{c: step("for") for c in STEPS},
                    "premortem": "p",
                    "route": "rerating",
                    "action": "buy",
                    "reason": "r",
                    "counter_argument": "c",
                    "cites": [],
                }
                for n in facts["candidates"]
            ],
            "holdings": [self.holding(n) for n in facts["holdings"]],
        }

    def holding(self, ticker: str) -> dict[str, Any]:
        chain = {"owned_for": "o", "pressure_left": "p", "given_up": "g", "reason": "r"}
        return {"ticker": ticker, **chain, "action": "hold", "code": "none", "cites": []}


class News:
    """One headline per name, a day before the breakout."""

    def __init__(self, down: bool = False) -> None:
        self.down = down

    async def fetch(self, ticker: str) -> list[Headline]:
        if self.down:
            raise httpx.ConnectError("down")
        at = datetime(2026, 12, 1, 21, 0, tzinfo=UTC)
        return [Headline(at, f"{ticker} wins approval", "", "a.test")]


class World:
    def __init__(self, tmp_path: Path, **over: Any) -> None:
        self.brain = Brain()
        self.sources = world(**over)
        self.said: list[str] = []
        # The made-up stocks are flat and calm; the bar is not what is tested here.
        easy = TeamMethodCfg(min_probability=0.02, max_against=2)
        self.settings = team_settings(data_root=str(tmp_path / "team"), method=easy)
        self.news: News | None = News()

    def ask_for_charts(self) -> None:
        """The agent instead of the script, to play an analyst's failure through."""
        team = self.settings.team.model_copy(
            update={"agents": TeamAgentsCfg(chart_by_script=False)}
        )
        self.settings = self.settings.model_copy(update={"team": team})

    def deps(self) -> TeamDeps:
        async def say(text: str) -> None:
            self.said.append(text)

        return TeamDeps(
            settings=self.settings,
            sources=self.sources,
            posts=None,
            client=self.brain,
            headlines=self.news,
            notify=say,
        )

    @property
    def store(self) -> TeamStore:
        return TeamStore(Path(self.settings.team.data_root))


@pytest.fixture
def w(tmp_path: Path) -> World:
    return World(tmp_path)


async def test_full_run_from_radar_to_report(w: World) -> None:
    r = await run_team(EVENING, w.deps())
    assert (r.session, r.status) == (TODAY, "ok")
    # No posts, so no social call; NB cannot be bought, so nobody reads about it.
    assert w.brain.stages == ["catalyst", "portfolio"]  # the script reads the chart
    orders = w.store.orders()
    # NB filed an offering the day before; NA is clean.
    assert [(o.session, o.ticker, o.action) for o in orders] == [(TODAY, "NA", "buy")]
    cards = w.store.cards()
    assert sorted(set(cards.agent)) == ["catalyst", "portfolio", "social", "technical"]
    assert set(cards.ticker) == {"NA"}
    assert r.report_path is not None
    assert "NA" in r.report_path.read_text()
    assert w.said
    runs = w.store.runs()
    assert runs.status.tolist() == ["ok"]
    assert 0 <= runs.usd.iloc[0] < 1


async def test_second_run_for_a_session_spends_nothing(w: World) -> None:
    await run_team(EVENING, w.deps())
    w.brain.stages.clear()
    r = await run_team(EVENING, w.deps())
    assert r.status == "already_done"
    assert w.brain.stages == []
    assert len(w.store.runs()) == 1


async def test_a_run_in_progress_locks_out_another(w: World) -> None:
    with w.store.lock() as mine:
        assert mine
        assert (await run_team(EVENING, w.deps())).status == "locked"
    assert w.store.runs().empty


async def test_a_late_run_catches_up_but_does_not_buy(w: World) -> None:
    late = datetime(2026, 12, 3, 16, 0, tzinfo=UTC)  # 11:00 the next morning
    r = await run_team(late, w.deps())
    assert (r.session, r.status) == (TODAY, "late")
    assert w.brain.stages == []
    assert w.store.orders() == []
    assert not w.store.radar().empty


def three_weeks_later() -> dict[str, pd.DataFrame]:
    """NA breaks out, is bought on Dec 3 at 11 and crashes on Dec 7."""
    closes = [10.0] * 85 + [11.0] * 3 + [5.0] * 40
    volumes = [1e6] * 85 + [4e6] + [1e6] * 42
    na = make_bars(closes, volumes=volumes, start=START)
    return {"NA": na, "NB": make_bars([10.0] * 128, start=START)}


async def test_two_weeks_off_are_recorded_and_stops_still_fire(tmp_path: Path) -> None:
    w = World(tmp_path, bars=Bars(three_weeks_later()))
    await run_team(EVENING, w.deps())
    r = await run_team(datetime(2026, 12, 17, 0, 5, tzinfo=UTC), w.deps())
    assert r.session == date(2026, 12, 16)
    runs = w.store.runs().sort_values("session")
    assert runs.status.tolist() == ["ok", *["not_run"] * 9, r.status]
    trades = w.store.exits()
    assert trades.ticker.tolist() == ["NA"]
    assert (trades.reason.iloc[0], trades.exit_session.iloc[0]) == ("stop", D[88])


async def test_a_failed_manager_leaves_no_order_and_says_so(w: World) -> None:
    w.brain.fail = {"portfolio"}
    r = await run_team(EVENING, w.deps())
    assert r.status == "agents_failed"
    assert w.store.orders() == []


async def test_analysts_cannot_use_up_the_managers_budget(w: World) -> None:
    w.ask_for_charts()
    team = w.settings.team
    w.settings = team_settings(
        data_root=team.data_root, method=team.method, agents=team.agents, usd_per_session=1.1
    )
    r = await run_team(EVENING, w.deps())
    # The manager's worst case is held back first; the analyst has to go without.
    assert "technical" not in w.brain.stages
    assert w.brain.stages[-1] == "portfolio"
    assert r.status == "agents_failed"  # without the technical view nothing can be bought
    assert set(w.store.cards().query("agent == 'technical'").status) == {"failed"}


async def test_a_crash_still_leaves_one_run_row(w: World) -> None:
    class Broken:
        async def create(self, request: LLMRequest) -> LLMResponse:
            raise AttributeError("bug")

    d = w.deps()
    d.client = Broken()
    with pytest.raises(AttributeError):
        await run_team(EVENING, d)
    assert w.store.runs().status.tolist() == ["failed:AttributeError"]
    assert any("AttributeError" in s for s in w.said)
    assert (await run_team(EVENING, w.deps())).status == "ok"  # a crash may be repeated
    assert w.store.runs().status.tolist() == ["ok"]


async def _crash_after_deciding(w: World, monkeypatch: pytest.MonkeyPatch) -> None:
    async def crash(*_: object) -> Path:
        raise AttributeError("bug")

    with monkeypatch.context() as m:
        m.setattr(pipeline, "_report", crash)
        with pytest.raises(AttributeError):
            await run_team(EVENING, w.deps())
    assert [o.ticker for o in w.store.orders()] == ["NA"]
    w.brain.stages.clear()


async def test_a_rerun_after_a_crash_keeps_the_decision_and_pays_nothing(
    w: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Review findings: a second set of buys; later, a failed rerun deleted them.
    await _crash_after_deciding(w, monkeypatch)
    w.ask_for_charts()
    w.brain.fail = {"portfolio", "technical"}
    r = await run_team(EVENING, w.deps())
    assert (r.status, w.brain.stages) == ("ok", [])
    assert [o.ticker for o in w.store.orders()] == ["NA"]
    assert r.report_path is not None
    page = r.report_path.read_text()
    assert "**买入 NA**：r" in page
    assert ("| NA | 20% | 12.5% | 临床或审批，削弱空头逻辑 | 没数据 | 一般 | 买（19%） |") in page


async def test_a_late_rerun_shows_the_orders_that_fill(
    w: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _crash_after_deciding(w, monkeypatch)
    r = await run_team(datetime(2026, 12, 3, 16, 0, tzinfo=UTC), w.deps())
    assert r.status == "late"
    assert r.report_path is not None
    page = r.report_path.read_text()
    assert "**买入 NA**" in page
    assert "## 明天的操作" not in page  # that open is over


async def test_no_analyst_is_paid_when_the_manager_cannot_be(w: World) -> None:
    team = w.settings.team
    w.settings = team_settings(data_root=team.data_root, method=team.method, usd_per_session=0.5)
    r = await run_team(EVENING, w.deps())
    assert (r.status, r.usd, w.brain.stages) == ("no_budget", 0, [])
    assert "花费到上限了" in w.said[-1]


async def test_a_crash_before_the_decision_frees_the_managers_money(w: World) -> None:
    class Broken:
        async def create(self, request: LLMRequest) -> LLMResponse:
            raise AttributeError("bug")

    d = w.deps()
    d.client = Broken()
    with pytest.raises(AttributeError):
        await run_team(EVENING, d)
    # Only the technical call, whose cost is unknown, stays booked.
    assert w.store.runs().usd.iloc[0] < 0.5


async def test_a_technical_outage_is_tried_again(w: World) -> None:
    w.ask_for_charts()
    w.brain.fail = {"technical"}
    assert (await run_team(EVENING, w.deps())).status == "agents_failed"
    assert w.store.orders() == []
    w.brain.fail = set()
    assert (await run_team(EVENING, w.deps())).status == "ok"
    assert [o.ticker for o in w.store.orders()] == ["NA"]


async def test_a_failed_retry_does_not_erase_views_or_sales(w: World) -> None:
    await run_team(EVENING, w.deps())
    # As if the first run had only been partly usable.
    sale = Order(TODAY, "HH", "exit", "shorts_covered")
    w.store.write_orders(TODAY, [sale])
    w.store.write_decision(TODAY, {}, "partial")
    w.store.write_run(TODAY, "agents_failed", "x", 0.0, "")
    w.ask_for_charts()
    w.brain.fail = {"portfolio", "technical"}
    assert (await run_team(EVENING, w.deps())).status == "agents_failed"
    assert w.store.orders() == [sale]
    assert set(w.store.cards().query("agent == 'technical'").status) == {"ok"}


async def test_an_outage_is_tried_again_the_same_evening(tmp_path: Path) -> None:
    w = World(tmp_path, finra=Finra(None))
    assert (await run_team(EVENING, w.deps())).status == "no_radar"
    w.sources = world()
    later = datetime(2026, 12, 3, 4, 0, tzinfo=UTC)  # 23:00 New York
    assert (await run_team(later, w.deps())).status == "ok"
    assert w.store.runs().status.tolist() == ["ok"]


async def test_after_the_last_call_an_outage_stays_as_it_is(tmp_path: Path) -> None:
    w = World(tmp_path, finra=Finra(None))
    await run_team(EVENING, w.deps())
    late = datetime(2026, 12, 3, 16, 0, tzinfo=UTC)
    assert (await run_team(late, w.deps())).status == "already_done"


async def test_missing_prices_for_most_of_the_pool_stop_the_agents(tmp_path: Path) -> None:
    class Down(Bars):
        async def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
            raise ConnectionError("yahoo")

    w = World(tmp_path, bars=Down({}))
    r = await run_team(EVENING, w.deps())
    assert (r.status, w.brain.stages) == ("no_bars", [])
    assert r.report_path is not None
    assert "行情" in r.report_path.read_text()


async def test_an_evening_without_agents_does_not_block_the_real_one(w: World) -> None:
    d = w.deps()
    d.client = None
    assert (await run_team(EVENING, d)).status == "no_agents"
    assert (await run_team(EVENING, w.deps())).status == "ok"


async def test_an_evening_that_hangs_ends_with_a_record(
    w: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Hangs:
        async def create(self, request: LLMRequest) -> LLMResponse:
            await asyncio.sleep(60)
            raise AssertionError

    monkeypatch.setattr(pipeline, "MAX_RUN_S", 5.0)
    d = w.deps()
    d.client = Hangs()
    with pytest.raises(TimeoutError):
        await run_team(EVENING, d)
    assert w.store.runs().status.tolist() == ["failed:TimeoutError"]
    assert any("TimeoutError" in s for s in w.said)


async def test_the_page_says_what_the_owner_changed(w: World) -> None:
    append_event(w.store.owner_path, Event(EVENING, "pause"))
    r = await run_team(EVENING, w.deps())
    assert r.report_path is not None
    page = r.report_path.read_text()
    assert "你已暂停买入" in page
    assert "**买入 NA**" not in page
    assert "你已暂停买入" in w.said[-1]


async def test_no_short_interest_means_no_agents(tmp_path: Path) -> None:
    w = World(tmp_path, finra=Finra(None))
    r = await run_team(EVENING, w.deps())
    assert (r.status, w.brain.stages) == ("no_radar", [])


async def test_a_paused_owner_still_gets_views_but_no_fill(tmp_path: Path) -> None:
    w = World(tmp_path, bars=Bars(three_weeks_later()))
    append_event(w.store.owner_path, Event(EVENING, "pause"))
    await run_team(EVENING, w.deps())
    await run_team(datetime(2026, 12, 4, 0, 5, tzinfo=UTC), w.deps())
    assert w.store.exits().empty
    assert w.store.last_state()["holdings"] == []


class Look(Brain):
    """Keeps what each stage was shown."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: dict[str, dict[str, Any]] = {}

    async def create(self, request: LLMRequest) -> LLMResponse:
        if not any(m["role"] == "assistant" for m in request.messages):
            self.seen[request.stage] = sent(request)
        return await super().create(request)


async def test_the_manager_sees_why_it_moved_and_what_borrowing_costs(w: World) -> None:
    # Logic review 2026-12-22: nobody was told why a stock had broken out.
    w.brain = Look()
    await run_team(EVENING, w.deps())
    news = w.brain.seen["catalyst"]
    assert news["headlines"] == {"NA.h1": "2026-12-01 16:00 New York, a.test: NA wins approval"}
    facts = w.brain.seen["portfolio"]["facts"]
    assert facts["candidates"] == ["NA"]
    assert (facts["NA.catalyst.cause"], facts["free_places"]) == ("trial", 3)
    assert (facts["NA.fact.borrow_fee_pct"], facts["NA.fact.mentions_24h"]) == (12.5, 50)
    assert facts["NA.fact.breakout_day_return"] == pytest.approx(0.1)
    assert facts["NA.verdict.pressure"] == "for"  # 12.5% a year is scarce
    assert "wins approval" not in str(facts)  # headlines go no further than their reader


async def test_sources_that_are_down_are_named_and_stop_nothing(tmp_path: Path) -> None:
    w = World(tmp_path, borrow=Borrow(down=True))
    w.news = News(down=True)
    r = await run_team(EVENING, w.deps())
    # Nobody could look for a reason: no route, so nobody is paid to guess.
    assert (r.status, w.brain.stages, w.store.orders()) == ("no_headlines", [], [])
    assert r.report_path is not None
    page = r.report_path.read_text()
    assert "新闻源没有响应" in page.split("## 持仓")[0]
    assert "新闻标题没取到（NA）" in page
    assert "借券费率没取到（ConnectionError）" in page
    w.news = News()  # back at 21:00
    assert (await run_team(EVENING, w.deps())).status == "ok"
    assert [o.ticker for o in w.store.orders()] == ["NA"]


async def test_scarce_shares_are_judged_even_without_headlines(w: World) -> None:
    w.news = News(down=True)  # borrowing NA costs 12.5% a year
    assert (await run_team(EVENING, w.deps())).status == "ok"
    assert [o.ticker for o in w.store.orders()] == ["NA"]


async def test_an_evening_whose_reason_agent_failed_is_tried_again(tmp_path: Path) -> None:
    w = World(tmp_path, borrow=Borrow(down=True))
    w.brain.fail = {"catalyst"}
    r = await run_team(EVENING, w.deps())
    assert (r.status, w.store.orders()) == ("agents_failed", [])
    assert r.report_path is not None
    assert "查不到突破原因" in r.report_path.read_text()
    w.brain.fail = set()
    assert (await run_team(EVENING, w.deps())).status == "ok"
    assert [o.ticker for o in w.store.orders()] == ["NA"]


# ------------------------------------------------------- nothing to decide
def quiet_world(tmp_path: Path) -> World:
    calm = breakout_bars().assign(volume=1e6)  # a new high on ordinary volume
    return World(tmp_path, bars=Bars({"NA": calm, "NB": calm}))


async def test_an_evening_without_a_candidate_costs_nothing(tmp_path: Path) -> None:
    # Logic review 2026-12-22: agents judged names that could never be bought.
    w = quiet_world(tmp_path)
    w.settings = team_settings(data_root=w.settings.team.data_root, usd_per_session=0.0)
    r = await run_team(EVENING, w.deps())  # not even the manager's share is needed
    assert (r.status, r.usd, w.brain.stages) == ("ok", 0, [])
    assert r.report_path is not None
    page = r.report_path.read_text()
    assert "没有调用 AI" in page
    assert "已过 60 日高点，成交量不够" in page
    assert (await run_team(EVENING, w.deps())).status == "already_done"


async def test_a_holding_without_a_reason_to_sell_costs_nothing(tmp_path: Path) -> None:
    w = World(tmp_path, bars=Bars({"NA": breakout_bars(), "NB": breakout_bars()}))
    await run_team(EVENING, w.deps())
    w.brain.stages.clear()
    r = await run_team(datetime(2026, 12, 4, 0, 5, tzinfo=UTC), w.deps())
    assert (r.status, w.brain.stages) == ("ok", [])
    assert [h["ticker"] for h in w.store.last_state()["holdings"]] == ["NA"]


async def test_a_holding_with_a_confirmed_reason_reaches_the_manager(tmp_path: Path) -> None:
    w = World(tmp_path, bars=Bars({"NA": breakout_bars(), "NB": breakout_bars()}))
    await run_team(EVENING, w.deps())

    class Selling(Sec):
        async def submissions(self, cik: int) -> Submissions:
            s = await super().submissions(cik)
            return replace(s, filings=filings(("424B5", "2026-12-03T15:00:00Z")))

    w.sources.sec = Selling()
    w.brain = Look()
    await run_team(datetime(2026, 12, 4, 0, 5, tzinfo=UTC), w.deps())
    facts = w.brain.seen["portfolio"]["facts"]
    assert (facts["holdings"], facts["candidates"]) == (["NA"], [])
    assert facts["NA.held.open_reasons"] == ["offering_filed"]
    assert facts["NA.held.short_shares_vs_entry"] == 1.0
    assert "catalyst" not in w.brain.seen
    # The same filing is not put to the manager a second time.
    w.brain = Brain()
    r = await run_team(datetime(2026, 12, 5, 0, 5, tzinfo=UTC), w.deps())
    assert (r.status, w.brain.stages) == ("ok", [])


async def test_new_shares_are_not_mistaken_for_covering(tmp_path: Path) -> None:
    # Review finding: 50% more shares outstanding opened `shorts_covered`.
    w = World(tmp_path, bars=Bars({"NA": breakout_bars(), "NB": breakout_bars()}))
    await run_team(EVENING, w.deps())

    class Diluted(Sec):
        async def frame(self, year: int, quarter: int) -> pd.DataFrame:
            df = await super().frame(year, quarter)
            return df.assign(shares=df["shares"] * 2)

    w.sources.sec = Diluted()
    w.brain.stages.clear()
    r = await run_team(datetime(2026, 12, 4, 0, 5, tzinfo=UTC), w.deps())
    assert (r.status, w.brain.stages) == ("ok", [])


# --------------------------------------------------- an evening worth a retry
class DeafSec(Sec):
    """Serves the share counts and refuses every company page."""

    async def submissions(self, cik: int) -> Submissions:
        raise httpx.ConnectError("down")


async def test_without_filings_nobody_is_paid_and_the_evening_is_tried_again(w: World) -> None:
    # Review finding: the agents were paid, nothing could be bought, status ok.
    deaf, w.sources.sec = w.sources.sec, DeafSec()
    r = await run_team(EVENING, w.deps())
    assert (r.status, r.usd, w.brain.stages) == ("no_filings", 0, [])
    w.sources.sec = deaf
    assert (await run_team(EVENING, w.deps())).status == "ok"
    assert [o.ticker for o in w.store.orders()] == ["NA"]


async def test_a_holding_whose_filings_are_unread_keeps_the_evening_open(tmp_path: Path) -> None:
    w = World(tmp_path, bars=Bars({"NA": breakout_bars(), "NB": breakout_bars()}))
    await run_team(EVENING, w.deps())
    heard, w.sources.sec = w.sources.sec, DeafSec()
    later = datetime(2026, 12, 4, 0, 5, tzinfo=UTC)
    assert (await run_team(later, w.deps())).status == "no_filings"
    w.sources.sec = heard
    assert (await run_team(later, w.deps())).status == "ok"


class PartlyDeaf(Sec):
    """Refuses the pages of some companies."""

    def __init__(self, *deaf: int, sold: int | None = None) -> None:
        super().__init__()
        self.deaf, self.sold = set(deaf), sold

    async def submissions(self, cik: int) -> Submissions:
        if cik in self.deaf:
            raise httpx.ConnectError("down")
        s = await super().submissions(cik)
        told = [("424B5", "2026-12-03T15:00:00Z")] if cik == self.sold else []
        return replace(s, filings=filings(*told))


def two_breakouts(tmp_path: Path) -> World:
    return World(tmp_path, bars=Bars({"NA": breakout_bars(), "NB": breakout_bars()}))


async def test_what_can_be_judged_is_judged_once_and_the_rest_waits(tmp_path: Path) -> None:
    # Second review: a repeat for one unread name could hide or drop live orders.
    w = two_breakouts(tmp_path)
    w.sources.sec = PartlyDeaf(2)
    r = await run_team(EVENING, w.deps())
    assert (r.status, [o.ticker for o in w.store.orders()]) == ("ok", ["NA"])
    assert r.report_path is not None
    assert "| NB | 20% | ? | — | — | — | 不能买：查不到公告" in r.report_path.read_text()
    assert (await run_team(EVENING, w.deps())).status == "already_done"
    # The next evening NB can be read and is still a fresh breakout.
    w.sources.sec = PartlyDeaf()
    await run_team(datetime(2026, 12, 4, 0, 5, tzinfo=UTC), w.deps())
    assert [o.ticker for o in w.store.orders()] == ["NA", "NB"]


async def test_a_retry_keeps_a_sale_it_is_not_asked_about_again(tmp_path: Path) -> None:
    # Second review: the stored sale was replaced by the retry's empty answer.
    w = two_breakouts(tmp_path)
    w.sources.sec = PartlyDeaf(2)
    await run_team(EVENING, w.deps())  # buys NA

    class Seller(Brain):
        def holding(self, ticker: str) -> dict[str, Any]:
            return super().holding(ticker) | {"action": "exit", "code": "offering_filed"}

    later = datetime(2026, 12, 4, 0, 5, tzinfo=UTC)
    w.brain = Seller()
    w.ask_for_charts()
    w.brain.fail = {"technical"}  # so the evening is tried again
    w.sources.sec = PartlyDeaf(sold=1)
    assert (await run_team(later, w.deps())).status == "agents_failed"
    w.brain.fail = set()
    w.sources.sec = PartlyDeaf(1)
    r = await run_team(later, w.deps())
    assert r.status == "ok"
    sales = [o for o in w.store.orders() if o.action == "exit"]
    assert [(o.ticker, o.reason) for o in sales] == [("NA", "offering_filed")]
    assert r.report_path is not None
    assert "**卖出 NA**" in r.report_path.read_text()


async def test_a_quiet_evening_with_many_missing_prices_is_not_final(tmp_path: Path) -> None:
    calm = breakout_bars().assign(volume=1e6)
    table = finra(NA=0.2, NB=0.2, NC=0.2)
    w = World(tmp_path, finra=Finra(table), bars=Bars({"NA": calm, "NB": calm, "NC": calm[:50]}))
    r = await run_team(EVENING, w.deps())
    assert (r.status, w.brain.stages) == ("no_bars", [])
    w.sources.bars = Bars({"NA": calm, "NB": calm, "NC": breakout_bars()})
    assert (await run_team(EVENING, w.deps())).status == "ok"
    assert [o.ticker for o in w.store.orders()] == ["NC"]


async def test_a_sale_that_waits_for_trading_is_not_asked_about(tmp_path: Path) -> None:
    halted = breakout_bars().iloc[:87]  # bought on Dec 3, no bar after it
    w = World(tmp_path, bars=Bars({"NA": halted, "NB": breakout_bars()}))
    await run_team(EVENING, w.deps())
    # Sold by the manager on the evening of Dec 3; the stock never opens again.
    w.store.write_orders(D[86], [Order(D[86], "NA", "exit", "offering_filed")])

    class Selling(Sec):
        async def submissions(self, cik: int) -> Submissions:
            s = await super().submissions(cik)
            return replace(s, filings=filings(("424B5", "2026-12-03T15:00:00Z")))

    w.sources.sec = Selling()
    w.brain.stages.clear()
    await run_team(datetime(2026, 12, 5, 0, 5, tzinfo=UTC), w.deps())
    assert w.store.last_state()["holdings"][0]["sale_pending"]
    assert w.brain.stages == []


async def test_new_shares_during_a_halt_are_asked_about_while_half_a_sale_waits(
    tmp_path: Path,
) -> None:
    # Review of 2026-12-23: the other half is not decided yet.
    class Seller(Brain):
        def holding(self, ticker: str) -> dict[str, Any]:
            return super().holding(ticker) | {"action": "exit", "code": "offering_filed"}

    halted = breakout_bars().iloc[:87]  # bought on Dec 3, no bar after it
    w = World(tmp_path, bars=Bars({"NA": halted, "NB": breakout_bars()}))
    await run_team(EVENING, w.deps())
    w.store.write_orders(D[86], [Order(D[86], "NA", "trim", "shorts_covered")])
    w.sources.sec = PartlyDeaf(sold=1)  # a priced offering on Dec 3
    w.brain = Seller()
    waiting = []
    for day in (5, 8):
        await run_team(datetime(2026, 12, day, 0, 5, tzinfo=UTC), w.deps())
        waiting.append(w.store.last_state()["holdings"][0]["sale_pending"])
    sales = [(o.session, o.action, o.reason) for o in w.store.orders() if o.action != "buy"]
    assert sales == [(D[86], "trim", "shorts_covered"), (D[87], "exit", "offering_filed")]
    assert waiting == ["trim", "exit"]


async def test_the_records_of_the_first_evening_stay_readable(w: World) -> None:
    """Rows of version 1: other reasons, no `average_shares`, early opinions."""
    old = [
        {"session": D[80], "ticker": "NA", "reason": "breakout", "breakout_session": D[80]},
        {"session": D[80], "ticker": "NB", "reason": "score", "breakout_session": None},
    ]
    common = {"sic": 1000, "si_pct": 0.2, "si_age_days": 5, "volume": 1e6, "last_offering": None}
    more = {"volatility_60": 0.05, "as_traded_close": 10.0, "shown": True, "version": 1}
    rows = [r | common | more for r in old]
    w.store.records.write("team_radar", D[80], rows, dedup_keys=["ticker"])
    told = {"action": "buy", "reason": "r", "counter_argument": "c", "wrong_if": "w"}
    w.store.write_cards(D[80], [Card("portfolio", t, "ok", 0.19, told) for t in ("NA", "NB")])
    w.store.write_orders(D[80], [Order(D[80], "NA", "buy", "breakout")])
    w.store.write_run(D[80], "ok", "x", 0.0, "")
    r = await run_team(EVENING, w.deps())
    assert r.status == "ok"
    assert r.report_path is not None
    page = r.report_path.read_text()
    assert "组合经理要买的：还太早，不能下结论（满半年 0 次；进行中 1 次" in page


# ------------------------------------------------------ findings of the last review
class Silence(News):
    async def fetch(self, ticker: str) -> list[Headline]:
        return []


async def test_a_stock_without_news_is_judged_once(tmp_path: Path) -> None:
    # Silence was taken for an outage: the evening was paid for four times.
    w = World(tmp_path, borrow=Borrow(down=True))
    w.news = Silence()
    r = await run_team(EVENING, w.deps())
    assert (r.status, w.store.orders()) == ("ok", [])
    assert r.report_path is not None
    assert "没有上涨路线" in r.report_path.read_text()
    assert (await run_team(EVENING, w.deps())).status == "already_done"


async def test_a_sale_of_tonight_is_not_put_to_the_manager_again(tmp_path: Path) -> None:
    w = two_breakouts(tmp_path)
    w.sources.sec = PartlyDeaf(2)
    await run_team(EVENING, w.deps())  # buys NA

    class Wavering(Look):
        sell = True

        def holding(self, ticker: str) -> dict[str, Any]:
            now = {"action": "exit", "code": "offering_filed"} if self.sell else {}
            return super().holding(ticker) | now

    later = datetime(2026, 12, 4, 0, 5, tzinfo=UTC)
    w.brain = Wavering()
    w.ask_for_charts()
    w.brain.fail = {"technical"}
    w.sources.sec = PartlyDeaf(sold=1)
    assert (await run_team(later, w.deps())).status == "agents_failed"
    w.brain.fail, w.brain.sell = set(), False
    await run_team(later, w.deps())
    assert w.brain.seen["portfolio"]["facts"]["holdings"] == []
    assert [(o.ticker, o.action) for o in w.store.orders() if o.action != "buy"] == [("NA", "exit")]


@pytest.mark.parametrize("step", ["write_cards", "write_orders", "write_decision"])
async def test_a_crash_while_a_sale_is_written_does_not_lose_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    # An answer on disk closes the fact, so its order has to be there first.
    w = two_breakouts(tmp_path)
    w.sources.sec = PartlyDeaf(2)
    await run_team(EVENING, w.deps())  # buys NA

    class Seller(Brain):
        def holding(self, ticker: str) -> dict[str, Any]:
            return super().holding(ticker) | {"action": "exit", "code": "offering_filed"}

    def broken(*_: object) -> None:
        raise AttributeError("bug")

    later = datetime(2026, 12, 4, 0, 5, tzinfo=UTC)
    w.brain, w.sources.sec = Seller(), PartlyDeaf(sold=1)
    with monkeypatch.context() as m:
        m.setattr(TeamStore, step, broken)
        with pytest.raises(AttributeError):
            await run_team(later, w.deps())
    await run_team(later, w.deps())
    assert [(o.ticker, o.action) for o in w.store.orders() if o.action != "buy"] == [("NA", "exit")]


@pytest.mark.parametrize("step", ["write_cards", "write_orders", "write_decision"])
async def test_a_crash_while_half_a_sale_is_written_asks_nothing_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    # Review of 2026-12-23: asked again the next evening, it sold the other half.
    w = two_breakouts(tmp_path)
    w.sources.sec = PartlyDeaf(2)
    await run_team(EVENING, w.deps())  # buys NA

    class Seller(Brain):
        def holding(self, ticker: str) -> dict[str, Any]:
            return super().holding(ticker) | {"action": action, "code": "offering_filed"}

    def broken(*_: object) -> None:
        raise AttributeError("bug")

    action = "trim"
    w.brain, w.sources.sec = Seller(), PartlyDeaf(sold=1)
    later = datetime(2026, 12, 4, 0, 5, tzinfo=UTC)
    with monkeypatch.context() as m:
        m.setattr(TeamStore, step, broken)
        with pytest.raises(AttributeError):
            await run_team(later, w.deps())
    await run_team(later, w.deps())
    action = "exit"
    await run_team(datetime(2026, 12, 5, 0, 5, tzinfo=UTC), w.deps())
    sales = [(o.session, o.action) for o in w.store.orders() if o.action != "buy"]
    assert sales == [(D[86], "trim")]


async def test_a_broken_library_does_not_undo_the_evening(
    w: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: object) -> bool:
        raise OSError("disk")

    monkeypatch.setattr(pipeline, "refresh_library", broken)
    with pytest.raises(OSError, match="disk"):
        await run_team(EVENING, w.deps())
    assert w.store.runs().status.tolist() == ["ok"]
    assert not any("出错" in t for t in w.said)
    assert (await run_team(EVENING, w.deps())).status == "already_done"
