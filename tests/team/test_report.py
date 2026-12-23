"""The daily page (spec 2026-12-22 §7)."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from typing import Any

import pandas as pd
import pytest

from squeeze_hunter.team.agents.call import Card
from squeeze_hunter.team.agents.portfolio.agent import Decision
from squeeze_hunter.team.book import BookState, Holding, Order
from squeeze_hunter.team.collect import CollectReport
from squeeze_hunter.team.limits import BLOCK_CODES
from squeeze_hunter.team.method import STEPS
from squeeze_hunter.team.misses import Case, StepRecord, reflect
from squeeze_hunter.team.owner import OwnerState
from squeeze_hunter.team.report import (
    BLOCK_WORDS,
    ReportInput,
    gap_text,
    rate_text,
    render,
    short_version,
)
from squeeze_hunter.team.report_reasoning import STOP_WORDS, stop_text
from squeeze_hunter.team.score import Gap, Rate, TooEarly
from squeeze_hunter.team.scoreboard import AgentRow, BookRecord, Scoreboard
from tests.team.helpers import sessions

S = date(2026, 12, 14)
D = sessions(100)
EARLY = TooEarly(3, 12, 4)
RATE = Rate(40, 10, 2, 0.25, 0.1, 0.05, 0.16, 0.35, 0.08, -0.31)
BOOK = BookRecord(0.123, -0.2, 0.01, 5, 3)


def board(**over: Any) -> Scoreboard:
    base: dict[str, Any] = {
        "through": S,
        "breakouts": EARLY,
        "breakout_controls": EARLY,
        "agents": {"technical": AgentRow(EARLY, EARLY, EARLY, None)},
        "steps": {"supply": AgentRow(EARLY, EARLY, EARLY, None)},
        "overridden": EARLY,
        "portfolio": EARLY,
        "portfolio_controls": EARLY,
        "owner_vetoes": TooEarly(0, 0, 0),
        "book": BOOK,
        "book_scripted": BOOK,
        "all_breakouts": BOOK,
    }
    return Scoreboard(**(base | over))


def radar(*names: str, breakout: date | None = S) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ticker": t,
                "reason": "breakout" if breakout else "pool",
                "si_pct": 0.21,
                "near_high": 0.985,
                "breakout_session": breakout,
            }
            for t in names
        ]
    )


def card(ticker: str, action: str = "skip", reason: str = "太晚了") -> Card:
    payload = {"action": action, "reason": reason, "counter_argument": "可能增发"}
    return Card("portfolio", ticker, "ok", 0.2, payload)


def page(**over: Any) -> ReportInput:
    base: dict[str, Any] = {
        "session": S,
        "status": "ok",
        "radar": radar("AA", "BB"),
        "decision": Decision("ok", cards=[card("AA"), card("BB")]),
        "state": BookState(S, 1e5, 9e4, {}, [], [], 1e5, None, pd.Series(dtype=float)),
        "board": board(),
        "collected": CollectReport(date(2026, 11, 30), 400),
        "candidates": ["AA", "BB"],
        "rules": {"AA": [], "BB": []},
    }
    return ReportInput(**(base | over))


def test_every_block_code_has_chinese_words() -> None:
    assert set(BLOCK_WORDS) == set(BLOCK_CODES)


def test_a_buy_shows_its_reason_and_the_case_against_it() -> None:
    d = Decision("ok", [Order(S, "AA", "buy", "breakout")], cards=[card("AA", "buy", "空头被困")])
    text = render(page(decision=d))
    assert "**买入 AA**：空头被困" in text
    assert "最强的反对理由：可能增发" in text
    assert "没有新的买入" not in text


def owner(paused: bool = False, mode: Any = "auto", **vetoed: date) -> OwnerState:
    return OwnerState(paused, mode, vetoed)


@pytest.mark.parametrize(
    ("state", "text"),
    [
        (owner(paused=True), "你已暂停买入，不会成交：AA"),
        (owner(AA=S), "你已否决，不会成交：AA"),
        (owner(mode="approve"), "等你同意：AA"),
    ],
)
def test_a_buy_the_owner_stopped_is_not_announced(state: OwnerState, text: str) -> None:
    buy = Order(S, "AA", "buy", "breakout")
    d = Decision("ok", [buy], cards=[card("AA", "buy")])
    page_text = render(page(decision=d, cancelled=[buy], owner=state))
    assert "**买入 AA**" not in page_text
    assert text in page_text


def test_a_paused_owner_in_approve_mode_learns_both_steps() -> None:
    buy = Order(S, "AA", "buy", "breakout")
    d = Decision("ok", [buy], cards=[card("AA", "buy")])
    text = render(page(decision=d, cancelled=[buy], owner=owner(paused=True, mode="approve")))
    assert "team resume" in text
    assert "team approve" in text


def test_a_late_page_does_not_speak_of_tomorrow() -> None:
    text = render(page(status="late"))
    assert "## 明天的操作" not in text
    assert "## 最近一次开盘的操作" in text


def test_the_owners_own_sale_is_listed() -> None:
    h = {"HH": Holding("HH", S, 10.0, 2000.0, 1.0, 11.0, 2200.0, 5, 7.0, False)}
    state = BookState(S, 1e5, 9e4, h, [], [], 1e5, None, pd.Series(dtype=float))
    text = render(page(state=state, owner_sales=[Order(S, "HH", "exit", "owner")]))
    assert "**卖出 HH**：你要求卖出" in text


def test_the_owners_sale_is_told_once_and_only_of_what_is_held() -> None:
    h = {"HH": Holding("HH", S, 10.0, 2000.0, 1.0, 11.0, 2200.0, 5, 7.0, False)}
    state = BookState(S, 1e5, 9e4, h, [], [], 1e5, None, pd.Series(dtype=float))
    mine = Decision("ok", [Order(S, "HH", "exit", "shorts_covered")], {}, cards=[])
    asked = [Order(S, "HH", "exit", "owner"), Order(S, "GONE", "exit", "owner")]
    text = render(page(state=state, decision=mine, owner_sales=asked))
    assert text.count("**卖出 HH**") == 1
    assert "GONE" not in text


def test_a_winner_that_was_bought_is_not_called_missed() -> None:
    def case(ticker: str, bought: bool, **over: Any) -> Case:
        c = Case(ticker, S, bought, True, False, False, 2.4, 1.0, S)
        return replace(c, seen_doubled_on=S, **over)

    r = reflect([case("OURS", True, bought_on=S), case("LOST", False, stopped_by=["fuel"])], {})
    r = replace(r, steps={"fuel": StepRecord(1, 5, 6, 0.17, -0.12)})
    text = render(page(reflection=r))
    assert "买到了 1 只" in text
    assert "错过 LOST" in text
    assert "错过 OURS" not in text
    # Never the winners alone: the losers and the money stand beside them.
    assert "拦下的翻倍股 1 只，躲掉的止损股 5 只；满半年 6 只，成功率 17%，平均 -12%" in text


def passed_over(ticker: str, day: date, *stopped: str, **over: Any) -> Case:
    c = Case(ticker, D[0], False, True, False, False, 2.4, 1.0, day, list(stopped))
    return replace(c, seen_doubled_on=day, **over)


def test_a_miss_is_listed_for_five_sessions_and_counted_for_ever() -> None:
    # Audit 2026-12-23: the list only grew, and a new miss did not stand out.
    late = Case("LATE", D[0], True, False, False, False, 1.5, 0.4, None, bought_on=D[2])
    cases = [
        passed_over("OLD", D[5], "fuel"),
        passed_over("NEW", D[6], "fuel"),
        replace(late, seen_doubled_on=D[5]),
    ]
    text = render(page(session=D[10], reflection=reflect(cases, {})))
    assert "已经翻倍的突破股有 3 只，买到了 0 只" in text
    assert "错过 NEW" in text
    assert "错过 OLD" not in text
    assert "买晚了" not in text
    assert "空头压力不利：拦下的翻倍股 2 只" in text
    text = render(page(session=D[9], reflection=reflect(cases, {})))
    assert "错过 OLD" in text
    assert "买晚了 LATE" in text


def test_a_winner_the_owner_cancelled_is_not_called_missed() -> None:
    text = render(page(session=D[6], reflection=reflect([passed_over("X", D[5], "owner")], {})))
    assert "你取消的 X（" in text
    assert "错过 X" not in text
    assert "跟踪中的突破股" not in text  # there is none of the team's own


@pytest.mark.parametrize(
    ("finished", "words"),
    [
        (0, "只因为没有上涨路线而没买的：翻倍 1 只，跌到止损 1 只；满半年 0/30 只"),
        (4, "满半年 4/30 只，成功率 25%，平均 -10%"),
        (30, "满半年 30/30 只，成功率 3%，平均 -22%。已满 30 只，可以重新决定这条规则了"),
    ],
)
def test_the_group_stopped_by_no_route_alone_is_always_shown(finished: int, words: str) -> None:
    # Audit 2026-12-23: the open question "no news, no buy" waits for 30 of these.
    lost = passed_over("L", D[5], "no_route", doubled=False, stopped_out=True)
    lost = replace(lost, scripted_return=-0.2333)
    won = passed_over("W", D[5], "no_route", scripted_return=0.3)
    mixed = passed_over("M", D[5], "no_route", "supply")
    if finished:
        won = replace(won, finished=True)
    cases = [won, mixed, *[replace(lost, finished=True)] * (finished - 1)] if finished else []
    text = render(page(session=D[80], reflection=reflect(cases or [won, mixed, lost], {})))
    assert words in text
    assert ("可以重新决定" in text) is (finished >= 30)
    assert "只因为没有上涨路线" not in render(page(reflection=reflect([mixed], {})))


def test_every_stop_code_has_chinese_words() -> None:
    codes = ("no_route", "capped", *STEPS, "low_probability", "no_start", "reason_unknown")
    assert set(codes) <= set(STOP_WORDS)
    assert stop_text(["capped"], {}) == "收购价封顶"


def test_a_breakout_no_agent_judged_shows_its_rule() -> None:
    x = page(candidates=["BB"], rules={"AA": ["offering_filed", "paused"], "BB": []})
    text = render(x)
    assert "AA：最近 10 个交易日内提交过增发文件；回撤太大，暂停买入" in text
    assert "| AA | 21% | ? | — | — | — | 不能买：最近 10 个交易日内提交过增发文件；" in text


@pytest.mark.parametrize(("sale", "words"), [("exit", "卖出待成交"), ("trim", "卖出一半待成交")])
def test_a_waiting_sale_is_marked(sale: Any, words: str) -> None:
    h = {"HH": Holding("HH", S, 10.0, 2000.0, 1.0, 9.0, 1800.0, 5, 7.0, True, sale)}
    state = BookState(S, 1e5, 9e4, h, [], [], 1e5, None, pd.Series(dtype=float))
    assert f"**{words}**" in render(page(state=state))


def test_no_trade_names_three_breakouts_and_what_stopped_them() -> None:
    d = Decision("ok", blocked={"AA": ["offering_filed", "industry_full"]}, cards=[card("BB")])
    names = ["AA", "BB", "CC", "DD"]
    x = page(radar=radar(*names), decision=d, candidates=names, rules={t: [] for t in names})
    text = render(x)
    assert "AA：最近 10 个交易日内提交过增发文件；同一行业已有 4 只" in text
    assert "BB：组合经理选择不买：太晚了" in text
    assert "CC：组合经理没有给出意见" in text
    assert "DD：" not in text.split("## 持仓")[0]


def test_an_evening_without_a_breakout_says_so_and_shows_what_is_close() -> None:
    quiet = radar("AA", "BB", breakout=None)
    quiet.loc[1, "near_high"] = 1.01
    x = page(radar=quiet, decision=Decision("ok"), candidates=[], rules={}, watch=quiet)
    text = render(x)
    assert "没有新的买入：今天没有放量突破的股票" in text
    assert "今天没有需要判断的股票，没有调用 AI" in text
    assert "- AA：离 60 日高点 -1.5%，空头占股本 21%" in text
    assert "- BB：已过 60 日高点，成交量不够" in text


def test_scoreboard_says_too_early_below_thirty() -> None:
    text = rate_text(EARLY)
    assert "还太早，不能下结论" in text
    assert "%" not in text
    assert "12 次" in text


def test_scoreboard_shows_the_range_and_the_money() -> None:
    assert rate_text(RATE) == (
        "2 倍 25%（可能范围 16%–35%），3 倍 10%，5 倍 5%；平均每笔 +8%，中位 -31%；共 40 次"
    )


@pytest.mark.parametrize(
    ("gap", "text"),
    [
        (None, "还太早，不能下结论"),
        (Gap(0.1, 0.02, 0.18), "+10 个百分点（可能范围 +2 到 +18）"),
        (Gap(0.04, -0.05, 0.13), "+4 个百分点（可能范围 -5 到 +13），还分不出高下"),
    ],
)
def test_the_gap_says_when_it_proves_nothing(gap: Gap | None, text: str) -> None:
    assert gap_text(gap) == text


def test_an_agent_with_enough_cases_gets_its_comparison() -> None:
    row = AgentRow(RATE, RATE, RATE, Gap(0.1, 0.02, 0.18))
    text = render(page(board=board(agents={"portfolio": row, "catalyst": row})))
    assert "组合经理要买的：2 倍 25%" in text
    assert "突破原因看好的：2 倍 25%" in text
    assert "同月相差：+10 个百分点" in text
    assert "之前没有跌到 -30%" in text


def test_missing_sources_and_spend_are_listed() -> None:
    c = CollectReport(None, 0, ["AA"], {"heat": "ConnectError", "posts": "没有配置"})
    text = render(page(collected=c, usd=0.42, month_usd=7.0))
    assert "讨论次数没取到（ConnectError）" in text
    assert "Reddit 帖子没取到（没有配置）" in text
    assert "1 只没有当天行情：AA" in text
    assert "今天 $0.42，本月 $7.00" in text


def test_holdings_are_sorted_and_frozen_ones_are_marked() -> None:
    h = {
        "LOW": Holding("LOW", S, 10.0, 2000.0, 1.0, 8.0, 1600.0, 5, 7.0, True),
        "TOP": Holding("TOP", S, 10.0, 2000.0, 0.5, 30.0, 3000.0, 60, 18.0, False),
    }
    state = BookState(S, 1.1e5, 9e4, h, [], [], 1.1e5, date(2027, 1, 4), pd.Series(dtype=float))
    text = render(page(state=state))
    assert text.index("TOP：+200%") < text.index("LOW：-20%")
    assert "离卖出线 -40%，已卖一半" in text
    assert "暂时冻结" in text
    assert "暂停买入到 2027-01-04" in text


def judged(ticker: str, action: str, **more: Any) -> Card:
    steps = dict.fromkeys(("fuel", "pressure", "demand", "room"), "neutral")
    steps |= {"ignition": "for", "supply": "against"}
    base = {"steps": steps, "start": 0.19, "route": "rerating", "action": action, "reason": "r"}
    return Card("portfolio", ticker, "ok", 0.19, base | more)


def test_every_agents_view_and_the_chain_are_on_the_page() -> None:
    cause = {"cause": "trial", "short_thesis": "weakened", "lasting": "yes", "capped": True}
    cards = [
        Card("catalyst", "AA", "ok", None, cause),
        Card("catalyst", "BB", "no_data", payload={"why": "nothing published"}),
        Card("social", "AA", "ok", None, {"stage": "euphoric", "origin": "coordinated"}),
        Card("technical", "AA", "ok", None, {"setup": "strong"}),
        Card("technical", "BB", "failed"),
    ]
    d = Decision("ok", cards=[judged("AA", "buy"), judged("BB", "skip", stopped_by=["no_route"])])
    text = render(page(cards=cards, fees={"AA": 65.82, "BB": None}, decision=d))
    assert (
        "| AA | 21% | 65.8% | 临床或审批，削弱空头逻辑，涨幅受限 | 狂热，有人带节奏 "
        "| 强 | 买（19%） |"
    ) in text
    assert "| BB | 21% | ? | 没有消息 | 没数据 | 失败 | 不买（19%） |" in text
    assert (
        "- AA：起点 19%；空头压力– 借券– 讨论– 走势空间– 消息✓ 增发风险✗ → 19%，重新定价，买入"
    ) in text
    assert "不买（没有上涨路线）" in text


def test_each_step_says_too_early_until_it_can_be_judged() -> None:
    assert "每一步判断有没有用：还太早" in render(page())
    row = AgentRow(RATE, RATE, RATE, Gap(0.1, 0.02, 0.18))
    # Audit 2026-12-23: a step without one of the three verdicts says so.
    names = ("fuel", "supply", "room")
    text = render(page(board=board(steps=dict.fromkeys(names, row))))
    for yes, no in (
        ("空头压力判为有利的", "没有判为有利的"),
        ("增发风险没有判为不利的", "判为不利的"),
        ("走势空间判为有利的", "判为不利的"),
    ):
        assert f"- {yes}：2 倍 25%" in text
        assert f"  - {no}：2 倍 25%" in text.split(yes)[1].splitlines()[1]


@pytest.mark.parametrize("status", ["late", "no_radar", "agents_failed", "no_bars", "no_agents"])
def test_unusual_evenings_still_give_a_page(status: str) -> None:
    text = render(
        page(status=status, radar=pd.DataFrame(), decision=Decision("ok"), candidates=[], rules={})
    )
    assert "没有新的买入" in text
    assert "没有名单" in text


def test_the_phone_gets_actions_and_holdings_only() -> None:
    text = short_version(page())
    assert "## 明天的操作" in text
    assert "## 持仓" in text
    assert "成绩单" not in text


def test_owner_vetoes_appear_once_there_are_any() -> None:
    assert "你否决的" not in render(page())
    assert "你否决的" in render(page(board=board(owner_vetoes=EARLY)))


@pytest.mark.parametrize(
    "status", ["agents_failed", "no_bars", "no_filings", "no_headlines", "no_client"]
)
def test_a_retry_is_promised_only_while_one_is_planned(status: str) -> None:
    # Audit 2026-12-23: the run at 06:30 spoke of another one before the open.
    text = short_version(page(status=status, decision=Decision("ok")))
    assert "纽约时间早上 6:30 前会自动再试；之后到开盘日 8:00 前可以手动运行 team run" in text


def test_a_quiet_evening_says_no_ai_was_called_only_when_nothing_was_paid() -> None:
    assert "没有需要判断的股票，没有调用 AI" in render(page(usd=0.0))
    text = render(page(usd=0.05))
    assert "今天没有需要判断的股票" in text
    assert "没有调用 AI" not in text


@pytest.mark.parametrize("status", ["no_bars", "no_radar", "no_filings", "no_budget"])
def test_an_outage_is_not_reported_as_a_quiet_market(status: str) -> None:
    # Review finding: with FINRA or Yahoo down the phone said "no breakout today".
    x = page(status=status, radar=pd.DataFrame(), decision=Decision("ok"), candidates=[], rules={})
    text = short_version(x)
    assert "今天没有放量突破" not in text
    assert "没有新的买入：" in text


def test_missing_prices_stand_beside_the_claim_that_nothing_broke_out() -> None:
    c = CollectReport(S, 400, pool_missing=12)
    x = page(collected=c, decision=Decision("ok"), candidates=[], rules={})
    assert "今天没有放量突破的股票（另有 12 只没拿到行情）" in short_version(x)


def test_a_breakout_beyond_the_nightly_limit_says_why_it_was_not_judged() -> None:
    text = render(page(candidates=["BB"], rules={"AA": [], "BB": []}))
    assert "| AA | 21% | ? | — | — | — | 今天名额已满，AI 没有看 |" in text


def test_comparison_names_wait_until_their_group_counts() -> None:
    assert "对照" not in render(page(board=board(breakout_controls=RATE)))
    assert "对照" in render(page(board=board(breakouts=RATE, breakout_controls=RATE)))


def test_the_look_back_is_never_empty() -> None:
    assert "- 还没有可以回看的突破。" in render(page(reflection=reflect([], {})))
