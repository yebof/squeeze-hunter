"""One automatic evening, end to end with fake sources and models
(spec 2026-12-22 §5, §9)."""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from squeeze_hunter.llm.client import LLMRequest, LLMResponse
from squeeze_hunter.team import pipeline
from squeeze_hunter.team.book import Order
from squeeze_hunter.team.clock import session_for
from squeeze_hunter.team.context import TeamDeps
from squeeze_hunter.team.owner import Event, append_event
from squeeze_hunter.team.pipeline import run_team
from squeeze_hunter.team.store import TeamStore
from tests.team.agent_helpers import REPO, reply, sent, team_settings
from tests.team.helpers import make_bars, sessions
from tests.team.test_collect import START, Bars, Finra, breakout_bars, world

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
        self.stages.append(request.stage)
        if request.stage in self.fail:
            raise TimeoutError
        facts = sent(request)["facts"]
        if request.stage == "technical":
            names = list(dict.fromkeys(k.split(".")[0] for k in facts))
            views = [
                {
                    "ticker": n,
                    "setup": "strong",
                    "timing": "now",
                    "extended": False,
                    "reason": "r",
                    "p_double": 0.3,
                    "cites": [],
                }
                for n in names
            ]
            return reply({"names": views})
        assert request.stage == "portfolio"
        buys = [
            {
                "ticker": n,
                "action": "buy",
                "p_double": 0.3,
                "reason": "r",
                "counter_argument": "c",
                "wrong_if": "w",
                "cites": [],
            }
            for n in facts["candidates"]
        ]
        return reply({"names": buys, "holdings": []})


class World:
    def __init__(self, tmp_path: Path, **over: Any) -> None:
        self.brain = Brain()
        self.sources = world(**over)
        self.said: list[str] = []
        self.settings = team_settings(data_root=str(tmp_path / "team"))

    def deps(self) -> TeamDeps:
        async def say(text: str) -> None:
            self.said.append(text)

        return TeamDeps(
            settings=self.settings,
            sources=self.sources,
            posts=None,
            client=self.brain,
            radar_file=REPO / "config" / "radar.yml",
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
    assert w.brain.stages == ["technical", "portfolio"]  # no posts, so no social call
    orders = w.store.orders()
    # NB filed an offering the day before; NA is clean.
    assert [(o.session, o.ticker, o.action) for o in orders] == [(TODAY, "NA", "buy")]
    cards = w.store.cards()
    assert sorted(set(cards.agent)) == ["portfolio", "social", "technical"]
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
    team = w.settings.team
    w.settings = team_settings(data_root=team.data_root, usd_per_session=1.1)
    r = await run_team(EVENING, w.deps())
    # The manager's worst case is held back first; the analyst has to go without.
    assert w.brain.stages == ["portfolio"]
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
    async def crash(_: object) -> list[str]:
        raise AttributeError("bug")

    with monkeypatch.context() as m:
        m.setattr(pipeline, "evolve", crash)
        with pytest.raises(AttributeError):
            await run_team(EVENING, w.deps())
    assert [o.ticker for o in w.store.orders()] == ["NA"]
    w.brain.stages.clear()


async def test_a_rerun_after_a_crash_keeps_the_decision_and_pays_nothing(
    w: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Review findings: a second set of buys; later, a failed rerun deleted them.
    await _crash_after_deciding(w, monkeypatch)
    w.brain.fail = {"portfolio", "technical"}
    r = await run_team(EVENING, w.deps())
    assert (r.status, w.brain.stages) == ("ok", [])
    assert [o.ticker for o in w.store.orders()] == ["NA"]
    assert r.report_path is not None
    page = r.report_path.read_text()
    assert "**买入 NA**：r" in page
    assert "| NA | 突破 | 20% | 没数据 | 强，可以进（30%） | 买（30%） |" in page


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


async def test_the_monthly_change_is_proposed_once_whatever_fails(
    w: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Review finding: four tries an evening made four paid proposals.
    asked: list[bool] = []

    async def note(x: Any) -> list[str]:
        asked.append(x.monthly)
        if x.monthly:
            x.versions.propose(x.versions.active(), "h", x.now)
        return []

    monkeypatch.setattr(pipeline, "evolve", note)
    w.brain.fail = {"portfolio"}
    await run_team(EVENING, w.deps())
    w.brain.fail = set()
    with monkeypatch.context() as m:

        async def broken(*_: object) -> Path:
            raise OSError("disk")

        m.setattr(pipeline, "_report", broken)
        with pytest.raises(OSError, match="disk"):
            await run_team(EVENING, w.deps())
    assert (await run_team(EVENING, w.deps())).status == "ok"
    await run_team(datetime(2026, 12, 4, 0, 5, tzinfo=UTC), w.deps())
    assert asked == [False, True, False, False]


async def test_no_analyst_is_paid_when_the_manager_cannot_be(w: World) -> None:
    team = w.settings.team
    w.settings = team_settings(data_root=team.data_root, usd_per_session=0.5)
    r = await run_team(EVENING, w.deps())
    assert (r.status, r.usd, w.brain.stages) == ("agents_failed", 0, [])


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
    w.brain.fail = {"technical"}
    assert (await run_team(EVENING, w.deps())).status == "agents_failed"
    assert w.store.orders() == []
    w.brain.fail = set()
    assert (await run_team(EVENING, w.deps())).status == "ok"
    assert [o.ticker for o in w.store.orders()] == ["NA"]


async def test_a_failed_retry_does_not_erase_views_or_sales(w: World) -> None:
    await run_team(EVENING, w.deps())
    # As if the first run had only been partly usable.
    sale = Order(TODAY, "HH", "exit", "story_broken")
    w.store.write_orders(TODAY, [sale])
    w.store.write_decision(TODAY, {}, "partial")
    w.store.write_run(TODAY, "agents_failed", "x", 0.0, "")
    w.brain.fail = {"portfolio", "technical"}
    assert (await run_team(EVENING, w.deps())).status == "agents_failed"
    assert w.store.orders() == [sale]
    assert set(w.store.cards().query("agent == 'technical'").status) == {"ok"}


def test_a_rerun_replaces_the_versions_lists(tmp_path: Path) -> None:
    store = TeamStore(tmp_path / "team")
    store.write_shadow(TODAY, {1: ["NB", "ZZ"]})
    store.write_shadow(TODAY, {1: ["NA"]})
    assert store.shadow().ticker.tolist() == ["NA"]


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
    assert w.store.shadow().empty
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


async def test_a_held_name_reaches_the_manager_with_its_facts(tmp_path: Path) -> None:
    w = World(tmp_path, bars=Bars({"NA": breakout_bars(), "NB": breakout_bars()}))
    await run_team(EVENING, w.deps())
    seen: dict[str, Any] = {}

    class Look(Brain):
        async def create(self, request: LLMRequest) -> LLMResponse:
            if request.stage == "portfolio":
                seen.update(sent(request)["facts"])
            return await super().create(request)

    w.brain = Look()
    await run_team(datetime(2026, 12, 4, 0, 5, tzinfo=UTC), w.deps())
    assert seen["holdings"] == ["NA"]
    assert "NA" not in seen["candidates"]
    assert seen["NA.held.si_pct_at_entry"] == pytest.approx(0.2)
    assert seen["scoreboard.technical"] == "too early to judge (0 counted, 2 running)"


async def test_the_monthly_step_runs_once_a_month_even_after_missed_days(w: World) -> None:
    first = await run_team(EVENING, w.deps())
    assert first.report_path is not None
    assert "历史数据不够" in first.report_path.read_text()  # it tried
    second = await run_team(datetime(2026, 12, 17, 0, 5, tzinfo=UTC), w.deps())
    assert second.report_path is not None
    assert "历史数据不够" not in second.report_path.read_text()


async def test_a_late_first_run_does_not_use_up_the_month(w: World) -> None:
    late = datetime(2026, 12, 3, 16, 0, tzinfo=UTC)
    assert (await run_team(late, w.deps())).status == "late"
    r = await run_team(datetime(2026, 12, 4, 0, 5, tzinfo=UTC), w.deps())
    assert r.report_path is not None
    assert "历史数据不够" in r.report_path.read_text()


async def test_the_active_versions_own_list_is_kept_for_scoring(w: World) -> None:
    await run_team(EVENING, w.deps())
    shadow = w.store.shadow()
    assert set(shadow.version) == {1}
    assert sorted(shadow.ticker) == ["NA", "NB"]
