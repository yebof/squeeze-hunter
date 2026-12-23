"""The look back inside an evening (spec 2026-12-22 reasoning §7)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from squeeze_hunter.llm.client import LLMRequest
from squeeze_hunter.team.learning import Learning, Trial
from squeeze_hunter.team.owner import Event, append_event
from squeeze_hunter.team.pipeline import run_team
from squeeze_hunter.team.reflecting import _trial_text
from tests.team.agent_helpers import sent
from tests.team.helpers import make_bars
from tests.team.test_collect import START, Bars
from tests.team.test_pipeline import EVENING, TODAY, Brain, World

NEXT = datetime(2026, 12, 15, 0, 5, tzinfo=UTC)  # eight sessions later


class Doubter(Brain):
    """Skips everything, then looks back as told."""

    change: dict[str, Any]

    def __init__(self, **change: Any) -> None:
        super().__init__()
        self.change = {
            "change": "none",
            "lesson_agent": None,
            "lesson_step": None,
            "lesson": None,
            "limit": None,
            "limit_value": None,
        } | change
        self.shown: dict[str, Any] = {}

    def answer(self, request: LLMRequest) -> dict[str, Any]:
        facts = sent(request)["facts"]
        if request.stage == "reviewer":
            self.shown = facts
            chain = {"known": "k", "decided_by": "d", "price": "p", "why": "消息被低估"}
            misses = [{"ticker": t, **chain, "kind": "misread"} for t in facts["misses"]]
            return {"misses": misses, **self.change}
        out = super().answer(request)
        if request.stage == "portfolio":
            for n in out["names"]:
                n["action"] = "skip"
        return out


def doubling_world(tmp_path: Path) -> World:
    """NA breaks out on Dec 2 at 11 and stands at 25 from Dec 8 on."""
    closes = [10.0] * 85 + [11.0] * 4 + [25.0] * 30
    na = make_bars(closes, volumes=[1e6] * 85 + [4e6] + [1e6] * 33, start=START)
    calm = make_bars([10.0] * 119, start=START)
    return World(tmp_path, bars=Bars({"NA": na, "NB": calm}))


async def two_evenings(w: World, brain: Doubter) -> str:
    w.brain = brain
    assert (await run_team(EVENING, w.deps())).status == "ok"
    assert w.store.orders() == []
    r = await run_team(NEXT, w.deps())
    assert r.report_path is not None
    return r.report_path.read_text()


async def test_a_missed_winner_is_shown_with_what_stopped_it(tmp_path: Path) -> None:
    w = doubling_world(tmp_path)
    page = await two_evenings(w, Doubter())
    assert "已经翻倍的突破股有 1 只，买到了 0 只" in page
    assert f"错过 NA（{TODAY}，最高 2.3 倍）：组合经理自己不放心" in page
    assert "组合经理自己不放心：拦下的翻倍股 1 只，躲掉的止损股 0 只" in page
    assert "错过 NA（看错了）：消息被低估" in page
    # Audit 2026-12-23: the reviewer was called and paid beside "no AI was called".
    assert "今天没有需要判断的股票" in page
    assert "没有调用 AI" not in page


async def test_a_lesson_reaches_the_next_evenings_agents(tmp_path: Path) -> None:
    w = doubling_world(tmp_path)
    lesson = {"lesson_agent": "portfolio", "lesson_step": "ignition", "lesson": "先看公告再下结论"}
    brain = Doubter(change="lesson", **lesson)
    page = await two_evenings(w, brain)
    assert "记下一条经验：先看公告再下结论" in page
    learning = Learning(w.store.root)
    assert learning.lessons_for("portfolio", NEXT.date(), w.settings.team) == [
        "[ignition] 先看公告再下结论"
    ]
    # One miss is reflected on once.
    brain.stages.clear()
    await run_team(datetime(2026, 12, 23, 0, 5, tzinfo=UTC), w.deps())
    assert "reviewer" not in brain.stages


async def test_the_reviewer_sees_numbers_and_no_outside_text(tmp_path: Path) -> None:
    w = doubling_world(tmp_path)
    brain = Doubter()
    await two_evenings(w, brain)
    miss = brain.shown["NA.miss"]
    assert miss["evidence"]["reason"]["short_thesis"] == "weakened"
    assert (miss["verdicts"]["ignition"], miss["probability"]) == ("for", 0.194)
    assert (miss["highest_multiple"], miss["stopped_by"]) == (2.27, ["manager"])
    assert "wins approval" not in str(brain.shown)
    assert brain.shown["step_records.manager"]["dodged"] == 0


async def test_a_lesson_about_one_stock_is_not_kept(tmp_path: Path) -> None:
    w = doubling_world(tmp_path)
    brain = Doubter(change="lesson", lesson_agent="catalyst", lesson_step="x", lesson="买 NA")
    await two_evenings(w, brain)
    assert Learning(w.store.root).lessons(NEXT.date(), w.settings.team) == []


async def test_a_looser_limit_without_proof_is_written_down_and_refused(tmp_path: Path) -> None:
    w = doubling_world(tmp_path)
    page = await two_evenings(w, Doubter(change="limit", limit="scarce_fee_pct", limit_value=9))
    assert "想把 scarce_fee_pct 放宽到 9" in page
    learning = Learning(w.store.root)
    assert learning.method(w.settings.team.method) == w.settings.team.method
    assert [e["event"] for e in learning.events()] == ["review", "proposed", "tested"]
    assert "还不够判断" in page


async def test_a_waiting_proposal_names_the_value_that_will_be_tested(tmp_path: Path) -> None:
    # Audit 2026-12-23: the page named the wish, a script allows a quarter of the way at most.
    w = doubling_world(tmp_path)
    young = {"limit": "fuel_loss", "value": 0.25, "before": 0.3}
    Learning(w.store.root).append("adopted", TODAY, **young)
    page = await two_evenings(w, Doubter(change="limit", limit="scarce_fee_pct", limit_value=2))
    assert "想把 scarce_fee_pct 放宽到 7.5，先记下" in page


async def test_a_failed_review_does_not_touch_the_evening(tmp_path: Path) -> None:
    w = doubling_world(tmp_path)
    brain = Doubter()
    brain.fail = {"reviewer"}
    page = await two_evenings(w, brain)
    assert "状态：正常" in page
    assert Learning(w.store.root).events() == []


def test_a_past_with_too_few_cases_promises_no_later_answer() -> None:
    # Audit 2026-12-23: one step of a chart limit adds 1 to 8 past buys, never 20.
    t = Trial("day_wild", 0.33, "history", 3, 0.0, -0.1, 5, 5, 0.14, enough=False, passed=False)
    assert "历史案例太少（只会多买 3 只），判断不了，不改" in _trial_text(t)
    assert "暂不改" in _trial_text(replace(t, source="own"))


async def test_no_miss_no_review(tmp_path: Path) -> None:
    w = World(tmp_path)
    await run_team(EVENING, w.deps())
    assert "reviewer" not in w.brain.stages


async def test_an_answer_that_was_paid_and_useless_is_not_bought_again_tomorrow(
    tmp_path: Path,
) -> None:
    # Review finding: it was asked, and paid, every evening.
    w = doubling_world(tmp_path)
    brain = Doubter(change="revolution")  # not an answer
    page = await two_evenings(w, brain)
    assert "复盘的回答不合格，下周再试" in page
    brain.stages.clear()
    await run_team(datetime(2026, 12, 16, 0, 5, tzinfo=UTC), w.deps())
    assert "reviewer" not in brain.stages
    await run_team(datetime(2026, 12, 22, 0, 5, tzinfo=UTC), w.deps())
    assert "reviewer" in brain.stages


async def test_the_owners_veto_is_not_the_teams_miss(tmp_path: Path) -> None:
    w = doubling_world(tmp_path)
    assert (await run_team(EVENING, w.deps())).status == "ok"
    assert [o.ticker for o in w.store.orders()] == ["NA"]
    append_event(w.store.owner_path, Event(EVENING + timedelta(hours=1), "veto", "NA"))
    w.brain.stages.clear()
    r = await run_team(NEXT, w.deps())
    assert r.report_path is not None
    page = r.report_path.read_text()
    assert f"你取消的 NA（{TODAY}，最高 2.3 倍）：后来翻倍了" in page
    assert "错过 NA" not in page
    assert "已经翻倍的突破股" not in page
    assert "reviewer" not in w.brain.stages


async def test_a_stricter_limit_is_not_taken_for_a_looser_one(tmp_path: Path) -> None:
    w = doubling_world(tmp_path)
    page = await two_evenings(w, Doubter(change="limit", limit="scarce_fee_pct", limit_value=12))
    assert "这不是放宽，没有采用" in page
    assert [e["event"] for e in Learning(w.store.root).events()] == ["review"]
