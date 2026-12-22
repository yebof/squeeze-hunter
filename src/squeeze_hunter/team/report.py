"""The daily page for the owner, in Chinese (spec 2026-12-22 §7)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd

from squeeze_hunter.team.agents.call import Card
from squeeze_hunter.team.agents.portfolio.agent import Decision
from squeeze_hunter.team.book import BookState, Holding, Order
from squeeze_hunter.team.collect import CollectReport
from squeeze_hunter.team.owner import OwnerState
from squeeze_hunter.team.score import Rate, TooEarly
from squeeze_hunter.team.scoreboard import BookRecord, Scoreboard

BLOCK_WORDS = {
    "no_breakout": "还没有放量突破",
    "short_interest_low": "空头不到股本的 15%",
    "short_interest_stale": "空头数据太旧",
    "offering_filed": "最近 10 个交易日内提交过增发文件",
    "not_traded": "当天没有成交",
    "already_held": "已经持有",
    "book_full": "持仓已满 15 只",
    "industry_full": "同一行业已有 4 只",
    "paused": "回撤太大，暂停买入",
    "daily_limit": "今天已选满 3 只",
    "not_on_radar": "不在今天的名单里",
    "no_technical_card": "技术面分析没有结果",
    "no_fuel_sheet": "查不到公告，不知道有没有增发",
    "no_counter_argument": "没有写出反对理由",
}
_REASONS = {
    "offering_filed": "公司提交了增发文件",
    "shorts_covered": "空头已经大幅回补",
    "story_broken": "买入的理由不成立了",
    "blow_off": "急涨放巨量，先卖一半",
    "owner": "你要求卖出",
}
_STATUS = {
    "ok": "正常",
    "late": "启动太晚，只更新数据，没有新的判断",
    "no_radar": "没有可用的空头数据，今天没有名单",
    "agents_failed": "AI 没有给出完整的结果，开盘前会再试",
    "no_bars": "大部分股票没拿到当天行情，今天没有判断",
    "no_agents": "这次没有让 AI 参与",
}
_WHY = {"breakout": "突破", "heat": "讨论变热", "score": "分数高", "held": "已持有"}
_STAGE = {
    "early": "萌芽",
    "spreading": "扩散",
    "euphoric": "狂热",
    "fading": "退潮",
    "none": "没人讨论",
}
_ORIGIN = {"organic": "自然讨论", "coordinated": "有人带节奏", "unclear": "看不清"}
_SETUP = {"strong": "强", "fair": "一般", "weak": "弱"}
_SOURCES = {
    "short_interest": "空头仓位",
    "shares": "股本",
    "companies": "公司目录",
    "filings": "公告",
    "heat": "讨论次数",
    "posts": "Reddit 帖子",
}


@dataclass
class ReportInput:
    session: date
    status: str
    radar: pd.DataFrame
    decision: Decision
    state: BookState
    board: Scoreboard
    collected: CollectReport
    cards: list[Card] = field(default_factory=list)
    usd: float = 0.0
    month_usd: float = 0.0
    notes: list[str] = field(default_factory=list)  # e.g. a radar change
    cancelled: list[Order] = field(default_factory=list)  # buys the owner stopped
    owner: OwnerState = field(default_factory=lambda: OwnerState(False, "auto", {}))
    owner_sales: list[Order] = field(default_factory=list)


def _pct(x: float, digits: int = 0) -> str:
    return f"{x * 100:+.{digits}f}%"


def block_text(codes: list[str]) -> str:
    return "；".join(BLOCK_WORDS[c] for c in codes)


# ------------------------------------------------------------------ sections
def _actions(x: ReportInput) -> list[str]:
    late = x.status == "late"  # that open is over, or about to be
    out = ["## 最近一次开盘的操作" if late else "## 明天的操作", ""]
    views = {c.ticker: c.payload for c in x.decision.cards}
    orders = [o for o in x.decision.orders if o not in x.cancelled]
    sold = {o.ticker for o in orders if o.action == "exit"}
    orders += [o for o in x.owner_sales if o.ticker in x.state.holdings and o.ticker not in sold]
    for o in orders:
        if o.action == "buy":
            v = views.get(o.ticker, {})
            out.append(f"- **买入 {o.ticker}**：{v.get('reason', '')}")
            out.append(f"  - 最强的反对理由：{v.get('counter_argument', '')}")
            out.append(f"  - 什么情况说明错了：{v.get('wrong_if', '')}")
        else:
            verb = "卖出一半" if o.action == "trim" else "卖出"
            out.append(f"- **{verb} {o.ticker}**：{_REASONS.get(o.reason, o.reason)}")
    out += _stopped(x)
    if any(o.action == "buy" for o in x.decision.orders):
        return out
    out.append("- 没有新的买入。")
    for ticker, why in _closest(x):
        out.append(f"  - {ticker}：{why}")
    return out


def _stopped(x: ReportInput) -> list[str]:
    """Buys that will not happen because of the owner, or need them first."""
    names = "、".join(o.ticker for o in x.cancelled)
    if not names:
        return []
    if x.owner.paused:
        then = "，再运行 team approve" if x.owner.mode == "approve" else ""
        return [f"- 你已暂停买入，不会成交：{names}（恢复：team resume{then}）"]
    vetoed = [o.ticker for o in x.cancelled if o.ticker in x.owner.vetoed]
    waiting = [o.ticker for o in x.cancelled if o.ticker not in x.owner.vetoed]
    out = [f"- 你已否决，不会成交：{'、'.join(vetoed)}"] if vetoed else []
    if waiting:
        out.append(
            f"- 等你同意：{'、'.join(waiting)}。纽约时间 09:30 开盘前运行 team approve，否则作废"
        )
    return out


def _closest(x: ReportInput) -> list[tuple[str, str]]:
    """The three names nearest to a buy and what stopped each."""
    if x.radar.empty:
        return []
    views = {c.ticker: c for c in x.decision.cards}
    out = []
    shown = x.radar[x.radar["shown"] & (x.radar["reason"] != "held")]
    for _, row in shown.head(3).iterrows():
        t = str(row["ticker"])
        rules = x.decision.blocked.get(t) or x.decision.rules.get(t)
        if rules:
            why = block_text(rules)
        elif pd.isna(row["breakout_session"]):
            why = BLOCK_WORDS["no_breakout"]
        elif t in views and views[t].status == "ok":
            why = f"组合经理选择不买：{views[t].payload.get('reason', '')}"
        else:
            why = "组合经理没有给出意见"
        out.append((t, why))
    return out


def _holding(h: Holding) -> str:
    gain = _pct(h.last_price / h.entry_price - 1)
    room = _pct(h.stop_level / h.last_price - 1)
    extra = "，**没有新行情，暂时冻结**" if h.frozen else ""
    half = "，已卖一半" if h.share_left < 1 else ""
    half += "，**卖出待成交**" if h.sale_pending else ""
    return f"- {h.ticker}：{gain}，持有 {h.sessions} 天，离卖出线 {room}{half}{extra}"


def _holdings(x: ReportInput) -> list[str]:
    s = x.state
    out = ["## 持仓", "", f"虚拟盘总值 ${s.equity:,.0f}，持有 {len(s.holdings)} 只。"]
    if s.paused_until is not None:
        out.append(f"回撤超过 20%，暂停买入到 {s.paused_until}。")
    ranked = sorted(s.holdings.values(), key=lambda h: h.last_price / h.entry_price, reverse=True)
    return out + [_holding(h) for h in ranked]


def _view(card: Card | None, kind: str) -> str:
    if card is None or card.status != "ok":
        return {"no_data": "没数据", "rejected": "回答不合格"}.get(
            card.status if card else "no_data", "失败"
        )
    p = f"{(card.p_double or 0) * 100:.0f}%"
    v: dict[str, Any] = card.payload
    if kind == "social":
        return (
            f"{_STAGE.get(v.get('stage', ''), '')}，{_ORIGIN.get(v.get('origin', ''), '')}（{p}）"
        )
    if kind == "technical":
        when = "可以进" if v.get("timing") == "now" else "再等等"
        return f"{_SETUP.get(v.get('setup', ''), '')}，{when}（{p}）"
    return f"{'买' if v.get('action') == 'buy' else '不买'}（{p}）"


def _radar(x: ReportInput) -> list[str]:
    out = ["## 今天的雷达", ""]
    if x.radar.empty:
        return [*out, "没有名单。"]
    by = {(c.agent, c.ticker): c for c in [*x.cards, *x.decision.cards]}
    out += [
        "| 股票 | 入选原因 | 空头占股本 | 社交 | 技术面 | 组合经理 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for _, row in x.radar[x.radar["shown"]].iterrows():
        t = str(row["ticker"])
        si = "?" if pd.isna(row["si_pct"]) else f"{row['si_pct'] * 100:.0f}%"
        views = [
            _view(by.get(("social", t)), "social"),
            _view(by.get(("technical", t)), "technical"),
            "持有中" if row["reason"] == "held" else _view(by.get(("portfolio", t)), "portfolio"),
        ]
        out.append(f"| {t} | {_WHY[row['reason']]} | {si} | {' | '.join(views)} |")
    return out


def rate_text(r: Rate | TooEarly) -> str:
    if isinstance(r, TooEarly):
        return (
            f"还太早，不能下结论（满半年 {r.n} 次；进行中 {r.running} 次，"
            f"其中 {r.doubled_so_far} 次已翻倍）"
        )
    return (
        f"2 倍 {r.x2:.0%}（可能范围 {r.low:.0%}–{r.high:.0%}），3 倍 {r.x3:.0%}，"
        f"5 倍 {r.x5:.0%}，共 {r.n} 次"
    )


def _book(name: str, b: BookRecord) -> str:
    return (
        f"- {name}：{_pct(b.total_return, 1)}，最大回撤 {_pct(b.worst_drawdown, 1)}，"
        f"去掉最好的一笔 {_pct(b.without_best, 1)}（已平仓 {b.trades}，持有 {b.open}）"
    )


def _scores(x: ReportInput) -> list[str]:
    b = x.board
    out = ["## 成绩单", "", "成功 = 半年（126 个交易日）内收盘价涨到买入价的 2 倍。", ""]
    out.append(f"- 实际买入：{rate_text(b.portfolio)}")
    out.append(f"- 同类没突破的股票（对照）：{rate_text(b.portfolio_controls)}")
    out.append(f"- 所有突破股：{rate_text(b.breakouts)}")
    out.append(f"- 雷达高分股：{rate_text(b.top_scores)}")
    names = {"social": "社交", "technical": "技术面", "portfolio": "组合经理"}
    for agent, row in b.agents.items():
        who = names.get(agent.removesuffix("_early"), agent)
        if agent.endswith("_early"):
            who += "在突破前就"
        out.append(f"- {who}看好的：{rate_text(row.picked)}")
        out.append(f"- {who}不看好的：{rate_text(row.rest)}")
    if not (
        isinstance(b.owner_vetoes, TooEarly) and b.owner_vetoes.n + b.owner_vetoes.running == 0
    ):
        out.append(f"- 你否决的：{rate_text(b.owner_vetoes)}")
    out += ["", "虚拟盘："]
    out.append(_book("AI 团队", b.book))
    out.append(_book("同样的买入，用旧的卖出规则", b.book_old_exits))
    out.append(_book("不用 AI，合格的突破全买", b.all_breakouts))
    out.append(_book("不用 AI，每天随机买一只", b.random_breakout))
    return out


def _data(x: ReportInput) -> list[str]:
    c = x.collected
    out = ["## 数据和花费", "", f"- 状态：{_STATUS.get(x.status, x.status)}"]
    out.append(f"- 空头数据截至 {c.settlement or '无'}，候选池 {c.pool_size} 只")
    for source, why in c.failures.items():
        out.append(f"- {_SOURCES.get(source, source)}没取到（{why}）")
    if c.missing_bars:
        some = "、".join(c.missing_bars[:10])
        out.append(f"- {len(c.missing_bars)} 只没有当天行情：{some}")
    out.append(f"- 模型花费：今天 ${x.usd:.2f}，本月 ${x.month_usd:.2f}")
    return out + [f"- {n}" for n in x.notes]


def render(x: ReportInput) -> str:
    parts = [_actions(x), _holdings(x), _radar(x), _scores(x), _data(x)]
    return f"# 逼空猎手 {x.session}\n\n" + "\n\n".join("\n".join(p) for p in parts) + "\n"


def short_version(x: ReportInput) -> str:
    """What is pushed to the phone: actions and holdings."""
    return f"逼空猎手 {x.session}\n\n" + "\n\n".join(
        "\n".join(p) for p in (_actions(x), _holdings(x))
    )
