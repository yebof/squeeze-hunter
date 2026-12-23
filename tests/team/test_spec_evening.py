"""The evening as a whole against its design (specs 2026-12-22, team §5, §6, §7,
§9, and the runbook): when it may buy, crashes at every step, outages, spending
caps, what the owner changed, and what the page has to say."""

# ruff: noqa: RUF001 - the page is in Chinese
from __future__ import annotations

import asyncio
import re
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, cast

import httpx
import pandas as pd
import pytest

from squeeze_hunter.budget.ledger import BudgetLedger
from squeeze_hunter.config import TeamMethodCfg
from squeeze_hunter.social.archive import SocialArchive
from squeeze_hunter.social.schema import SocialPost
from squeeze_hunter.team import judging, pipeline
from squeeze_hunter.team.agents.call import Card
from squeeze_hunter.team.agents.portfolio.agent import Decision
from squeeze_hunter.team.agents.technical.facts import Facts
from squeeze_hunter.team.book import BookState, Holding, Order
from squeeze_hunter.team.clock import session_for
from squeeze_hunter.team.context import RunContext
from squeeze_hunter.team.desk import Desk
from squeeze_hunter.team.inputs import (
    catalyst_input,
    filings_reader,
    holding_sheets,
    limit_context,
    social_input,
)
from squeeze_hunter.team.learning import Learning
from squeeze_hunter.team.owner import Event, append_event, effective_orders, owner_state
from squeeze_hunter.team.pipeline import RunResult, run_team
from squeeze_hunter.team.report import _STATUS, short_version
from squeeze_hunter.team.sources.heat import store_heat
from squeeze_hunter.team.sources.sec import Submissions
from squeeze_hunter.team.store import TeamStore
from squeeze_hunter.trading_calendar import NY
from tests.team.agent_helpers import REPO, team_settings
from tests.team.helpers import make_bars
from tests.team.test_collect import START, Bars, Borrow, Finra, Heat, Sec, breakout_bars, finra
from tests.team.test_pipeline import (
    EVENING,
    TODAY,
    D,
    News,
    PartlyDeaf,
    World,
    three_weeks_later,
    two_breakouts,
)
from tests.team.test_report import page as report_input
from tests.team.test_sec import filings


@pytest.fixture
def w(tmp_path: Path) -> World:
    return World(tmp_path)


def at(day: date, hour: int, minute: int = 0) -> datetime:
    return datetime.combine(day, time(hour, minute), tzinfo=NY).astimezone(UTC)


def evening(day: date) -> datetime:
    return at(day, 19, 5)


def page_of(r: RunResult) -> str:
    assert r.report_path is not None
    return r.report_path.read_text()


# --------------------------------------------------- when a run may still buy (§5)
@pytest.mark.parametrize(
    ("now", "session", "can_buy"),
    [
        (at(date(2026, 12, 22), 7, 59), date(2026, 12, 21), True),
        (at(date(2026, 12, 22), 8, 0), date(2026, 12, 21), False),
        # Christmas is a Friday: Thursday's evening stays open until Monday morning.
        (at(date(2026, 12, 25), 19, 5), date(2026, 12, 24), True),
        (at(date(2026, 12, 28), 7, 59), date(2026, 12, 24), True),
        (at(date(2026, 12, 28), 8, 0), date(2026, 12, 24), False),
        # Summer time ends on Sunday: 08:00 on Monday is 13:00 UTC and no longer 12:00.
        (datetime(2026, 11, 2, 12, 59, tzinfo=UTC), date(2026, 10, 30), True),
        (datetime(2026, 11, 2, 13, 0, tzinfo=UTC), date(2026, 10, 30), False),
    ],
)
def test_buying_ends_at_eight_before_the_next_open(
    now: datetime, session: date, can_buy: bool
) -> None:
    assert session_for(now) == (session, can_buy)


async def test_the_slowest_run_that_may_buy_ends_before_the_open(
    w: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed: list[float | None] = []
    real = asyncio.timeout

    def watched(delay: float | None) -> asyncio.Timeout:
        allowed.append(delay)
        return real(delay)

    monkeypatch.setattr(asyncio, "timeout", watched)
    await run_team(at(D[86], 7, 59), w.deps())
    assert w.store.orders() != []
    assert allowed[0] is not None
    assert allowed[0] <= 91 * 60  # until 09:30


@pytest.mark.parametrize("day", [date(2026, 12, 5), date(2026, 12, 6)])
async def test_a_weekend_start_after_a_finished_friday_touches_nothing(w: World, day: date) -> None:
    w.store.write_run(date(2026, 12, 4), "ok", "x", 0.0, "")
    d = w.deps()
    d.sources = cast(Any, None)  # any request would raise
    r = await run_team(at(day, 19, 5), d)
    assert (r.session, r.status, r.usd) == (date(2026, 12, 4), "already_done", 0.0)
    assert (w.said, w.brain.stages, len(w.store.runs())) == ([], [], 1)


async def test_missed_sessions_are_recorded_however_many(w: World) -> None:
    w.store.write_run(D[5], "ok", "x", 0.0, "")
    assert (await run_team(EVENING, w.deps())).status == "ok"
    runs = w.store.runs().sort_values("session")
    # Every session between, no weekend and no holiday, and nothing bought for them.
    assert runs.session.tolist() == D[5:86]
    assert set(runs.status.iloc[1:-1]) == {"not_run"}
    assert {o.session for o in w.store.orders()} == {TODAY}


# --------------------------------------------------- the machine dies at a step (§9)
class Killed(BaseException):
    """Not an error the evening could write down: the process is gone."""


def _dead(*_: object, **__: object) -> None:
    raise Killed


@pytest.fixture(scope="module")
def undisturbed(tmp_path_factory: pytest.TempPathFactory) -> tuple[World, RunResult]:
    calm = World(tmp_path_factory.mktemp("calm"))
    return calm, asyncio.run(run_team(EVENING, calm.deps()))


@pytest.mark.parametrize(
    ("where", "step", "paid_again"),
    [
        (pipeline, "collect", True),
        (pipeline, "replay", True),
        (pipeline, "build_radar", True),
        (pipeline, "look_back", True),
        (judging, "money_results", True),
        (judging, "decide", True),
        (TeamStore, "write_cards", True),
        (TeamStore, "write_orders", True),
        (TeamStore, "write_decision", True),
        (pipeline, "review", False),
        (TeamStore, "write_report", False),
        (TeamStore, "write_run", False),
    ],
)
async def test_a_retry_after_any_crash_ends_like_an_undisturbed_evening(
    w: World,
    undisturbed: tuple[World, RunResult],
    monkeypatch: pytest.MonkeyPatch,
    where: object,
    step: str,
    paid_again: bool,
) -> None:
    calm, expected = undisturbed
    with monkeypatch.context() as m:
        m.setattr(where, step, _dead)
        with pytest.raises(Killed):
            await run_team(EVENING, w.deps())
    assert w.store.runs().empty
    w.brain.stages.clear()
    r = await run_team(EVENING + timedelta(hours=2), w.deps())
    assert (r.session, r.status) == (TODAY, "ok")
    assert w.store.orders() == calm.store.orders() == [Order(TODAY, "NA", "buy", "breakout")]
    assert w.store.runs().status.tolist() == ["ok"]
    assert w.store.last_state() == calm.store.last_state()
    # A decision on disk is not paid for twice, and the page reads the same.
    assert w.brain.stages == (["catalyst", "portfolio"] if paid_again else [])
    scores = "## 成绩单"  # counts what is on disk already
    assert page_of(r).split(scores)[0] == page_of(expected).split(scores)[0]


async def test_the_copies_of_the_book_can_be_deleted(tmp_path: Path) -> None:
    """Runbook: the book is recomputed from the orders; `team_exits` and
    `state.json` are copies."""
    w = World(tmp_path, bars=Bars(three_weeks_later()))
    await run_team(EVENING, w.deps())
    await run_team(evening(D[90]), w.deps())
    state, exits = w.store.last_state(), w.store.exits()
    assert exits.ticker.tolist() == ["NA"]
    w.store.cache.path_for("team_exits", "team__all").unlink()
    (w.store.root / "state.json").unlink()
    await run_team(evening(D[91]), w.deps())
    pd.testing.assert_frame_equal(w.store.exits(), exits)
    assert w.store.last_state() == state | {"session": D[91].isoformat()}


# ------------------------------------------------------------- outages (§5.1, §9)
class DeadSec(Sec):
    async def frame(self, year: int, quarter: int) -> pd.DataFrame:
        raise httpx.ConnectError("down")

    async def average_frame(self, year: int, quarter: int) -> pd.DataFrame:
        raise httpx.ConnectError("down")

    async def submissions(self, cik: int) -> Submissions:
        raise httpx.ConnectError("down")


async def test_with_every_source_down_there_is_still_a_page_a_row_and_a_message(
    tmp_path: Path,
) -> None:
    w = World(
        tmp_path, finra=Finra(None), sec=DeadSec(), heat=Heat(down=True), borrow=Borrow(down=True)
    )
    r = await run_team(EVENING, w.deps())
    assert (r.status, r.usd, w.brain.stages) == ("no_radar", 0.0, [])
    assert w.store.runs().status.tolist() == ["no_radar"]
    page = page_of(r)
    for source in ("空头仓位", "股本", "季度平均股数", "讨论次数", "借券费率", "Reddit 帖子"):
        assert f"- {source}没取到（" in page
    assert "没有可用的空头数据，今天无法判断" in w.said[-1]


async def test_one_failed_analyst_does_not_stop_a_buy_it_is_not_needed_for(w: World) -> None:
    # Borrowing NA costs 12.5% a year: the squeeze route needs no news.
    w.brain.fail = {"catalyst"}
    r = await run_team(EVENING, w.deps())
    assert (r.status, [o.ticker for o in w.store.orders()]) == ("ok", ["NA"])
    assert set(w.store.cards().query("agent == 'catalyst'").status) == {"failed"}
    assert "| NA | 20% | 12.5% | 失败 |" in page_of(r)


class Many(Sec):
    """As many companies as asked for, each in an industry of its own."""

    def __init__(self, names: list[str]) -> None:
        super().__init__()
        self.names = dict(enumerate(names, start=1))

    async def frame(self, year: int, quarter: int) -> pd.DataFrame:
        rows = [(i, f"{n} Inc", date(2026, 10, 30), 10_000_000) for i, n in self.names.items()]
        full = pd.DataFrame(rows, columns=["cik", "name", "end", "shares"])
        return full if (year, quarter) == (2026, 4) else full.iloc[:0]

    async def submissions(self, cik: int) -> Submissions:
        name = self.names[cik]
        return Submissions(cik, name, [name], ["NYSE"], 2000 + 100 * cik, filings())


def market(tmp_path: Path, bars: dict[str, pd.DataFrame], si: float = 0.2) -> World:
    names = list(bars)
    table = Finra(finra(**dict.fromkeys(names, si)))
    return World(tmp_path, finra=table, sec=Many(names), bars=Bars(bars))


@pytest.mark.parametrize(("missing", "status"), [(1, "ok"), (2, "no_bars")])
async def test_a_quiet_evening_is_repeated_when_more_than_a_tenth_has_no_price(
    tmp_path: Path, missing: int, status: str
) -> None:
    calm = make_bars([10.0] * 90, start=START)
    names = ["NA", "NB", "NC", "ND", "NE", "NF", "NG", "NH", "NJ", "NK"]
    bars = {t: calm[:50] if i < missing else calm for i, t in enumerate(names)}
    r = await run_team(EVENING, market(tmp_path, bars).deps())
    assert (r.status, r.usd) == (status, 0.0)
    assert f"另有 {missing} 只没拿到行情" in page_of(r) or status == "no_bars"


async def test_a_held_stock_without_prices_is_frozen_and_its_stop_is_caught_up(
    tmp_path: Path,
) -> None:
    class Patchy(Bars):
        out = False

        async def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
            if self.out and ticker == "NA":
                raise ConnectionError("yahoo")
            return await super().fetch(ticker, start, end)

    bars = Patchy(three_weeks_later())  # bought at 11, opens at 5 on D[88]
    w = World(tmp_path, bars=bars)
    await run_team(EVENING, w.deps())
    await run_team(evening(D[87]), w.deps())
    bars.out = True
    r = await run_team(evening(D[88]), w.deps())
    assert w.store.exits().empty
    assert [(h["ticker"], h["frozen"]) for h in w.store.last_state()["holdings"]] == [("NA", True)]
    assert "没有新行情，暂时冻结" in page_of(r)
    bars.out = False
    await run_team(evening(D[89]), w.deps())
    sold = w.store.exits().iloc[0]
    assert (sold.reason, sold.exit_session) == ("stop", D[88])
    # Through the stop at 7.70 by a gap: filled at the open of 5, less 1% cost.
    assert sold.net_return == pytest.approx(5 / 11 - 1 - 0.01)


# ------------------------------------------------------------------ money (§9)
async def test_retries_share_one_cap_and_then_stop_paying(w: World) -> None:
    """A manager that times out keeps its reservation booked; all tries of one
    session together may not pass $3."""
    w.brain.fail = {"portfolio"}
    statuses = []
    for i in range(20):
        w.brain.stages.clear()
        r = await run_team(EVENING + timedelta(minutes=i), w.deps())
        statuses.append(r.status)
        assert r.usd <= 3
        if r.status == "no_budget":
            break
    assert statuses[0] == "agents_failed"
    assert statuses[-1] == "no_budget"
    assert w.brain.stages == []  # not even an analyst was asked


async def spend(w: World, now: datetime, session: date, usd: float) -> None:
    cfg = w.settings.team_budget().model_copy(update={"llm_usd_per_trading_session": 100.0})
    ledger = BudgetLedger(w.store.root, cfg, clock=lambda: now)
    res = await ledger.reserve(
        kind="llm", namespace="team", session=session, stage="portfolio", usd=usd
    )
    assert res is not None
    await ledger.settle(res, actual_usd=usd, detail={})


@pytest.mark.parametrize(
    ("day", "status"), [(date(2026, 12, 1), "no_budget"), (date(2026, 11, 30), "ok")]
)
async def test_the_monthly_cap_counts_the_month_and_no_other(
    w: World, day: date, status: str
) -> None:
    await spend(w, evening(day), day, 59.9)
    r = await run_team(EVENING, w.deps())
    assert r.status == status
    if status == "no_budget":
        assert (r.usd, w.brain.stages, w.store.orders()) == (0.0, [], [])
        assert "本月 $59.90" in page_of(r)
        assert "花费到上限了" in w.said[-1]


async def test_the_page_shows_the_month_that_the_cap_counts(w: World) -> None:
    # The evening of Nov 30, tried again on Dec 1 at 06:30.
    now = at(date(2026, 12, 1), 6, 30)
    await spend(w, now, date(2026, 11, 30), 0.5)
    r = await run_team(now, w.deps())
    assert r.session == date(2026, 11, 30)
    assert "今天 $0.50，本月 $0.50" in page_of(r)


# ------------------------------------------------------- learned limits (reasoning §7)
@pytest.mark.parametrize(("events", "bought"), [([], []), (["adopted"], ["NA"]), (["x"], [])])
async def test_the_agents_work_under_the_learned_limit(
    w: World, events: list[str], bought: list[str]
) -> None:
    """NA stands at 19.4%. The owner's bar of 25% stops it, an adopted 15% does not."""
    strict = TeamMethodCfg(min_probability=0.25, max_against=2)
    w.settings = team_settings(data_root=str(w.store.root), method=strict)
    learning = Learning(w.store.root)
    for _ in events:
        learning.append("adopted", D[80], limit="min_probability", value=0.15, before=0.25)
    if "x" in events:
        learning.append("undone", D[81], limit="min_probability", value=0.15)
    r = await run_team(EVENING, w.deps())
    assert (r.status, [o.ticker for o in w.store.orders()]) == ("ok", bought)
    assert ("成功率估计太低" in page_of(r)) is not bool(bought)


# ------------------------------------------------------------ the owner (§6)
MON, TUE = date(2026, 12, 14), date(2026, 12, 15)
BUY = Order(MON, "GME", "buy", "breakout")


@pytest.mark.parametrize(
    ("given", "session"),
    [
        (at(TUE, 9, 29), MON),
        (at(TUE, 9, 30), TUE),
        (at(date(2026, 12, 19), 12), date(2026, 12, 18)),  # Saturday: Monday's open
        (at(date(2026, 12, 25), 12), date(2026, 12, 24)),  # a holiday
        (datetime(2026, 11, 2, 14, 29, tzinfo=UTC), date(2026, 10, 30)),  # winter time since Sunday
        (datetime(2026, 11, 2, 14, 30, tzinfo=UTC), date(2026, 11, 2)),
    ],
)
def test_a_command_counts_for_the_next_open_after_it(given: datetime, session: date) -> None:
    assert effective_orders([], [Event(given, "close", "GME")]) == [
        Order(session, "GME", "exit", "owner")
    ]


def test_a_command_at_the_open_itself_is_too_late() -> None:
    # Runbook: "when it is given before 09:30 New York time".
    assert effective_orders([BUY], [Event(at(TUE, 9, 30), "pause")]) == [BUY]


def test_an_approval_does_not_cover_a_buy_that_was_not_decided_yet() -> None:
    """Meant for Monday's open and ten minutes late, it lets through whatever
    the agents choose on Monday evening."""
    events = [Event(at(MON, 7), "mode_approve"), Event(at(MON, 9, 40), "approve")]
    assert effective_orders([BUY], events) == []


def test_a_second_veto_starts_the_time_anew() -> None:
    first = Event(at(MON, 20), "veto", "GME")
    again = Event(at(date(2027, 3, 1), 20), "veto", "GME")
    late = Order(date(2027, 7, 1), "GME", "buy", "breakout")  # over 126 sessions after the first
    assert effective_orders([late], [first]) == [late]
    assert effective_orders([late], [first, again]) == []
    assert owner_state([first, again], at(MON, 21)).vetoed == {"GME": MON}  # not yet given


async def test_a_page_after_the_open_does_not_ask_for_an_approval(w: World) -> None:
    """The evening crashed after the decision and is finished at 11:00. The buy
    has lapsed; there is nothing left to approve."""
    append_event(w.store.owner_path, Event(at(TODAY, 7), "mode_approve"))
    await run_team(EVENING, w.deps())
    assert "等你同意：NA" in w.said[-1]
    w.store.write_run(TODAY, "failed:OSError", "x", 0.0, "")
    r = await run_team(at(D[86], 11), w.deps())
    assert r.status == "late"
    assert "NA" in w.said[-1]  # the page says what became of it
    assert "开盘前运行 team approve" not in w.said[-1]


def five_breakouts(tmp_path: Path) -> World:
    return market(tmp_path, {t: breakout_bars() for t in ("NA", "NB", "NC", "ND", "NE")})


async def test_a_vetoed_buy_is_judged_and_scored_and_takes_no_place(tmp_path: Path) -> None:
    w = five_breakouts(tmp_path)
    append_event(w.store.owner_path, Event(EVENING, "veto", "NA"))
    r = await run_team(EVENING, w.deps())
    chosen = [o.ticker for o in w.store.orders()]
    assert "NA" in chosen
    assert len(chosen) == 4  # three that fill, and the vetoed one for the score
    page = page_of(r)
    assert "你已否决，不会成交：NA" in page
    assert "**买入 NA**" not in page
    assert page.count("- **买入 ") == 3
    r = await run_team(evening(D[86]), w.deps())
    assert len(w.store.last_state()["holdings"]) == 3
    assert "你否决的：还太早，不能下结论（满半年 0 次；进行中 1 次" in page_of(r)


async def test_a_pause_is_not_scored_as_a_veto(w: World) -> None:
    """§6: every intervention is scored separately. The owner never used a veto."""
    append_event(w.store.owner_path, Event(EVENING, "pause"))
    await run_team(EVENING, w.deps())
    page = page_of(await run_team(evening(D[86]), w.deps()))
    assert "你否决的：" not in page


async def test_a_page_after_the_open_tells_what_stood_at_the_open(w: World) -> None:
    """Paused over the open and resumed at 10:00; the page is finished at 11:00."""
    append_event(w.store.owner_path, Event(EVENING, "pause"))
    await run_team(EVENING, w.deps())
    append_event(w.store.owner_path, Event(at(D[86], 10), "resume"))
    w.store.write_run(TODAY, "failed:OSError", "x", 0.0, "")
    await run_team(at(D[86], 11), w.deps())
    assert "你已暂停买入，没有成交：NA" in w.said[-1]
    assert "team resume" not in w.said[-1]


# --------------------------------------------------------------- the page (§7)
async def test_the_page_holds_everything_the_owner_needs(tmp_path: Path) -> None:
    w = two_breakouts(tmp_path)
    w.sources.sec = PartlyDeaf(2)  # NB cannot be read on the first evening
    await run_team(EVENING, w.deps())
    w.sources.sec = PartlyDeaf()
    page = page_of(await run_team(evening(D[86]), w.deps()))
    heads = re.findall(r"^## (.+)$", page, flags=re.M)
    assert heads == ["明天的操作", "持仓", "今天的突破", "错过与反思", "成绩单", "数据和花费"]
    actions, rest = page.split("## 持仓")
    assert "- **买入 NB**：r\n  - 最强的反对理由：c" in actions
    # Bought at 11 with $2,000 and half of the 1% cost: 100,000 - 10. Stop 7.70.
    assert "虚拟盘总值 $99,990，持有 1 只。" in rest
    assert "- NA：+0%，持有 1 天，离卖出线 -30%" in rest
    assert "| NB | 20% | ? | 临床或审批，削弱空头逻辑 |" in rest  # no fee known for NB
    assert "模型花费：今天 $" in rest
    # The phone gets the actions and the holdings.
    assert (
        w.said[-1].rstrip() == page.replace("# 逼空", "逼空", 1).split("## 今天的突破")[0].rstrip()
    )


def test_selling_half_is_not_announced_as_selling_all() -> None:
    d = Decision("ok", [Order(TODAY, "HH", "trim", "blow_off")])
    assert "- **卖出一半 HH**：五天内涨了一半以上" in short_version(report_input(decision=d))


async def test_the_page_names_the_limit_that_refused_a_buy(tmp_path: Path) -> None:
    w = five_breakouts(tmp_path)
    r = await run_team(EVENING, w.deps())
    assert len(w.store.orders()) == 3
    _, blocked = w.store.decision_of(TODAY)
    assert list(blocked.values()) == [["daily_limit"]] * 2
    table = page_of(r).split("## 今天的突破")[1].split("## ")[0]
    assert "今天已选满 3 只" in table
    chains = [line for line in table.splitlines() if "起点" in line and "买入" in line]
    assert [("被规则挡下" in c) for c in chains] == [False] * 3 + [True] * 2


async def _evening_with_a_stored_sale(tmp_path: Path, status: str) -> World:
    """Holds NA; the manager sold it, but the evening was left to be repeated."""
    w = two_breakouts(tmp_path)
    w.sources.sec = PartlyDeaf(2)
    await run_team(EVENING, w.deps())
    w.store.write_orders(D[86], [Order(D[86], "NA", "exit", "offering_filed")])
    w.store.write_decision(D[86], {}, "partial")
    w.store.write_run(D[86], status, "x", 0.0, "")
    return w


@pytest.mark.parametrize(
    ("status", "now"),
    [
        ("agents_failed", at(D[86], 21)),  # `team run --no-agents`
        ("failed:OSError", at(D[87], 11)),  # late, after a crashed retry
    ],
)
async def test_a_sale_that_will_fill_is_on_every_later_page(
    tmp_path: Path, status: str, now: datetime
) -> None:
    w = await _evening_with_a_stored_sale(tmp_path, status)
    d = w.deps()
    d.client = None
    r = await run_team(now, d)
    assert w.store.orders()[-1].action == "exit"  # it stands and fills at the open
    assert "**卖出 NA**" in page_of(r)


async def test_five_names_nearest_to_a_breakout_are_listed_and_only_those_that_could(
    tmp_path: Path,
) -> None:
    """The last close under a high of 10, on ordinary volume. NG is the nearest
    of all, but with 12% short interest it can never be a breakout."""
    last = {"NA": 9.0, "NB": 9.5, "NC": 9.8, "ND": 9.7, "NE": 9.6, "NF": 8.0, "NG": 9.9}
    w = market(tmp_path, {t: make_bars([10.0] * 85 + [c], start=START) for t, c in last.items()})
    si = dict.fromkeys(last, 0.2) | {"NG": 0.12}
    w.sources.finra = Finra(finra(**si))
    page = page_of(await run_team(EVENING, w.deps()))
    near = page.split("离突破最近的")[1].split("## ")[0]
    assert re.findall(r"^- (\w+)：离 60 日高点 (\S+?)，", near, flags=re.M) == [
        ("NC", "-2.0%"),
        ("ND", "-3.0%"),
        ("NE", "-4.0%"),
        ("NB", "-5.0%"),
        ("NA", "-10.0%"),
    ]


def test_every_status_of_the_runbook_has_words_on_the_page() -> None:
    text = (REPO / "docs" / "runbooks" / "agent-team.md").read_text()
    listed = text.split("Run statuses:")[1].split("## ")[0]
    # Those two never get a page: a missed evening, and one that crashed.
    named = set(re.findall(r"`([a-z_]+)`", listed)) - {"not_run"}
    assert {"ok", "late", "no_radar", "no_headlines", "no_budget"} <= named
    assert named == set(_STATUS)


# -------------------------------------------------- what the agents are given (§5.3)
def context(session: date, state: BookState | None = None) -> RunContext:
    ctx = RunContext(evening(session), session, True, "team-1")
    ctx.state = state
    return ctx


def _post(post_id: str, title: str) -> SocialPost:
    return SocialPost(
        post_id=post_id,
        platform="reddit",
        source="r/x",
        parent_id=None,
        created_at=EVENING,
        fetched_at=EVENING,
        fetched_by="ingest",
        author_hash="",
        title=title,
        text="",
        url="https://www.reddit.com/x",
        score=1,
        num_comments=0,
    )


def test_usual_posts_leave_tonight_out_and_unknown_mentions_are_not_zero(w: World) -> None:
    archive = SocialArchive(w.store.cache)
    archive.append(D[83], [_post(f"a{i}", "$NA to the moon") for i in range(3)])
    archive.append(D[84], [_post("b1", "$NB is quiet")])
    archive.append(TODAY, [_post(f"c{i}", "$NA again") for i in range(5)])

    def given() -> Any:
        ctx = context(TODAY)
        return social_input(ctx, w.deps(), w.store, ["NA", "NB"], {}, True, Desk(), [])

    x = given()
    assert x.usual_posts == {"NA": 1.5, "NB": 0.5}  # three and one posts in two runs
    assert {t: len(p) for t, p in x.posts.items()} == {"NA": 5}
    assert (x.mentions, x.mention_jump) == ({}, {})  # the counts were not fetched
    heat = {"ticker": ["NA"], "mentions": [50], "upvotes": [1], "mentions_24h_ago": [5]}
    store_heat(w.store.cache, TODAY, pd.DataFrame(heat))
    x = given()
    assert (x.mentions, x.mention_jump) == ({"NA": 50, "NB": 0}, {"NA": 10.0})


async def test_the_reason_agent_reads_ten_days_before_the_breakout_up_to_now(w: World) -> None:
    cache, ctx = w.store.cache, context(TODAY)
    monday = D[83]  # Nov 30: ten days before it is Friday the 20th
    told = filings(("8-K", "2026-11-19T15:00:00Z"), ("10-Q", "2026-11-20T15:00:00Z"))
    cache.write_partition("filings", "NA", told)
    cache.write_partition("filings", "NB", told)
    ctx.collected.failures["filings"] = "NB"  # tonight's request failed: old ones prove nothing
    keys = ("sessions_since_breakout", "breakout_day_return", "breakout_volume_ratio")
    fact: Facts = dict.fromkeys(keys, 1.0)
    w.news = News(down=True)
    x = await catalyst_input(
        ctx,
        w.deps(),
        {"NA": monday, "NB": monday},
        {"NA": fact, "NB": fact},
        filings_reader(ctx, w.store),
    )
    assert x.filings == {"NA": ["2026-11-20 10-Q: quarterly report"], "NB": None}
    assert x.failed == {"NA", "NB"}
    assert ctx.collected.failures["headlines"] == "NA, NB"


ENTRY, SOLD_SHORT, NEWEST = D[60], date(2026, 9, 30), date(2026, 10, 30)


def held(**over: Any) -> BookState:
    h = Holding("NA", ENTRY, 10.0, 2000.0, 1.0, 10.0, 2000.0, 21, 7.0, False)
    h = replace(h, **over)
    return BookState(D[80], 1e5, 9e4, {"NA": h}, [], [], 1e5, None, pd.Series(dtype=float))


def short_history(w: World, before: float, now: float) -> None:
    for day, shares in ((SOLD_SHORT, before), (NEWEST, now)):
        table = finra(NA=0.2).assign(si_shares=shares, settlement=day)
        w.store.cache.write_partition("short_interest", day.isoformat(), table)
    row = {"session": D[59], "ticker": "NA", "sic": 3500, "last_offering": None}
    age = (D[59] - SOLD_SHORT).days
    w.store.records.write("team_radar", D[59], [row | {"si_age_days": age}], dedup_keys=["ticker"])
    w.store.cache.write_partition("filings", "NA", filings())


def sheet_of(
    w: World, state: BookState, bars: pd.DataFrame, session: date = D[80]
) -> dict[str, Any]:
    ctx = context(session, state)
    ctx.bars = {"NA": bars[bars["session"] <= session].reset_index(drop=True)}
    return holding_sheets(ctx, w.settings.team, w.store, filings_reader(ctx, w.store))["NA"]


def reasons(w: World, state: BookState, bars: pd.DataFrame, session: date = D[80]) -> list[str]:
    return list(sheet_of(w, state, bars, session)["open_reasons"])


FLAT = make_bars([10.0] * 90, start=START)
SPLIT = make_bars([10.0] * 90, splits=[0.0] * 50 + [2.0] + [0.0] * 39, start=START)


@pytest.mark.parametrize(
    ("bars", "now", "expected"),
    [
        (FLAT, 700_000, ["shorts_covered"]),  # 70% of a million are left: at the limit
        (FLAT, 710_000, []),
        # Two for one between the reports: a million old shares are two million new.
        (SPLIT, 1_400_000, ["shorts_covered"]),
        (SPLIT, 1_420_000, []),
    ],
)
def test_covering_is_counted_in_shares_of_the_same_size(
    w: World, bars: pd.DataFrame, now: float, expected: list[str]
) -> None:
    short_history(w, 1_000_000, now)
    assert reasons(w, held(), bars) == expected


def _asked(w: World, session: date, *open_reasons: str, settled: bool = True) -> None:
    shown = {
        "open_reasons": list(open_reasons),
        "offering_priced_on": None,
        "short_shares_as_of": NEWEST.isoformat(),
    }
    w.store.write_cards(session, [Card("portfolio", "NA", "ok", None, {"shown": shown})])
    if settled:
        w.store.write_decision(session, {}, "ok")


def test_an_answered_fact_stays_closed(w: World) -> None:
    short_history(w, 1_000_000, 500_000)
    assert reasons(w, held(), FLAT) == ["shorts_covered"]
    _asked(w, D[79], "shorts_covered")
    assert reasons(w, held(), FLAT) == []


def test_a_fact_answered_tonight_is_not_asked_again_by_a_retry(w: World) -> None:
    # Review of 2026-12-23: four tries a night, and the first `exit` sold.
    short_history(w, 1_000_000, 500_000)
    _asked(w, D[80], "shorts_covered")
    assert reasons(w, held(), FLAT) == []


def test_an_answer_of_an_evening_that_broke_off_is_asked_for_again(w: World) -> None:
    short_history(w, 1_000_000, 500_000)
    _asked(w, D[79], "shorts_covered", settled=False)
    assert reasons(w, held(), FLAT) == ["shorts_covered"]


def bought(sheet: dict[str, Any]) -> dict[str, Any]:
    return {k.removeprefix("bought_"): v for k, v in sheet.items() if k.startswith("bought_")}


def test_the_manager_reads_what_a_holding_was_bought_on(w: World) -> None:
    # Review of 2026-12-23: it had to judge a reason it was never told.
    short_history(w, 1_000_000, 1_000_000)
    steps = {"fuel": "for", "ignition": "for"}
    then = {"action": "buy", "route": "rerating", "steps": steps, "reason": "新药获批"}
    news = {"cause": "trial", "short_thesis": "broken", "summary": "s"}
    evening_cards = [
        Card("portfolio", "NA", "ok", 0.2, then),
        Card("catalyst", "NA", "ok", None, news),
        Card("portfolio", "NB", "ok", 0.2, then | {"reason": "other"}),
    ]
    w.store.write_cards(D[59], evening_cards)
    _asked(w, D[70], "shorts_covered")  # a later card says nothing about the purchase
    assert bought(sheet_of(w, held(), FLAT)) == {
        "on": D[59].isoformat(),
        "route": "rerating",
        "steps": steps,
        "reason": "新药获批",
        "cause": "trial",
        "short_thesis": "broken",
    }


def test_a_holding_bought_under_an_older_version_keeps_what_was_written(w: World) -> None:
    # The first live position: no route, no steps and no card about the reason.
    short_history(w, 1_000_000, 1_000_000)
    unknown = dict.fromkeys(("route", "steps", "reason", "cause", "short_thesis"))
    assert bought(sheet_of(w, held(), FLAT)) == {"on": D[59].isoformat()} | unknown
    told = {"action": "buy", "reason": "放量突破", "counter_argument": "c", "wrong_if": "w"}
    w.store.write_cards(
        D[59],
        [
            Card("portfolio", "NA", "ok", 0.19, told),
            Card("social", "NA", "no_data", None, {"why": "source unavailable"}),
            Card("catalyst", "NA", "failed"),
        ],
    )
    expected = {"on": D[59].isoformat()} | unknown | {"reason": "放量突破"}
    assert bought(sheet_of(w, held(), FLAT)) == expected


def test_an_answer_about_an_earlier_position_does_not_count(w: World) -> None:
    short_history(w, 1_000_000, 500_000)
    _asked(w, D[59], "shorts_covered")  # NA was bought again on D[60]
    assert reasons(w, held(), FLAT) == ["shorts_covered"]


@pytest.mark.parametrize(("asked", "expected"), [(D[76], []), (D[75], ["blow_off"])])
def test_a_blow_off_is_asked_again_after_five_sessions(
    w: World, asked: date, expected: list[str]
) -> None:
    short_history(w, 1_000_000, 1_000_000)
    bars = make_bars([10.0] * 76 + [15.0] * 14, start=START)  # +50% within five sessions
    state = held(last_price=15.0, value=3000.0)  # and 1.5x the entry
    assert reasons(w, state, bars) == ["blow_off"]
    _asked(w, asked, "blow_off")
    assert reasons(w, state, bars) == expected
    assert reasons(w, held(last_price=15.0, share_left=0.5), bars) == []  # once


def test_the_industry_of_a_holding_outlives_its_place_in_the_pool(w: World) -> None:
    short_history(w, 1_000_000, 1_000_000)
    ctx = context(D[80], held())  # tonight's radar is empty
    limits = limit_context(ctx, w.settings.team, w.store)
    assert (dict(limits.sic_of), dict(limits.last_offering)) == ({"NA": 3500}, {})


# --------------------------------------------------------------- records
def test_what_is_written_is_read_back(w: World) -> None:
    store = w.store
    cards = [
        Card(
            "portfolio", "NA", "ok", 0.194, {"reason": "空头被困", "steps": {"fuel": "for"}}, ["a"]
        ),
        Card("social", "NA", "no_data"),
    ]
    store.write_cards(TODAY, cards)
    assert store.cards_of(TODAY) == cards
    assert store.cards_of(D[84]) == []
    first = [Order(TODAY, t, "buy", "breakout") for t in ("ZZ", "AA")]
    store.write_orders(TODAY, first)
    assert store.orders() == first  # in the order of choice, which decides who gets the cash
    store.write_orders(TODAY, [])
    assert store.orders() == []
    store.write_decision(TODAY, {"NA": ["book_full"]}, "partial", {"NA": []})
    store.write_decision(TODAY, {}, "ok", {"NA": ["paused"]})
    assert store.decision_of(TODAY) == ("ok", {})
    assert store.evening_rules() == ({TODAY: {"NA": ["paused"]}}, {TODAY: {}})
    assert store.decision_of(D[84]) == ("", {})
