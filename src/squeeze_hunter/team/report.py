"""The daily page for the owner, in Chinese (spec 2026-12-22 §7)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd

from squeeze_hunter.config import TeamLearningCfg
from squeeze_hunter.team.agents.call import NOTHING_PUBLISHED, Card
from squeeze_hunter.team.agents.portfolio.agent import Decision
from squeeze_hunter.team.book import BookState, Holding, Order
from squeeze_hunter.team.collect import CollectReport
from squeeze_hunter.team.misses import Reflection
from squeeze_hunter.team.owner import OwnerState
from squeeze_hunter.team.report_reasoning import (
    STEP_WORDS,
    chain_line,
    reflection_lines,
    stop_text,
)
from squeeze_hunter.team.score import Gap, Rate, TooEarly
from squeeze_hunter.team.scoreboard import NEUTRAL_AS, AgentRow, BookRecord, Scoreboard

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
    "offering_filed": "公司正在增发股票",
    "shorts_covered": "空头已经大幅回补",
    "blow_off": "五天内涨了一半以上，先卖一半",
    "owner": "你要求卖出",
}
_AGAIN = "纽约时间早上 6:30 前会自动再试；之后到开盘日 8:00 前可以手动运行 team run"
_STATUS = {
    "ok": "正常",
    "late": "启动太晚，只更新数据，没有新的判断",
    "no_radar": "没有可用的空头数据，今天无法判断",
    "agents_failed": f"AI 没有给出完整的结果，{_AGAIN}",
    "no_bars": f"很多股票没拿到当天行情，还不能判断，{_AGAIN}",
    "no_filings": f"有股票的 SEC 公告没查到，{_AGAIN}",
    "no_budget": "花费到上限了，没有调用 AI",
    "no_headlines": f"新闻源没有响应，查不到突破原因，{_AGAIN}",
    "no_agents": "这次没有让 AI 参与",
    "no_client": f"AI 没有接上（缺密钥），{_AGAIN}",
}
_CAUSE = {
    "earnings": "业绩",
    "business": "业务消息",
    "trial": "临床或审批",
    "deal": "并购",
    "financing": "融资",
    "holder": "大股东动作",
    "sector": "行业消息",
    "unexplained": "原因不明",
}
_THESIS = {"broken": "推翻空头逻辑", "weakened": "削弱空头逻辑", "untouched": "没动摇空头"}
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
    "average_shares": "季度平均股数",
    "borrow": "借券费率",
    "headlines": "新闻标题",
    "money": "公司现金数据",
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
    candidates: list[str] = field(default_factory=list)  # breakouts the agents judged
    rules: dict[str, list[str]] = field(default_factory=dict)  # every breakout and its blocks
    watch: pd.DataFrame = field(default_factory=pd.DataFrame)  # nearest to a breakout
    fees: dict[str, float | None] = field(default_factory=dict)  # yearly borrow fee in percent
    reflection: Reflection | None = None
    notes: list[str] = field(default_factory=list)  # what was learned tonight
    cancelled: list[Order] = field(default_factory=list)  # buys the owner stopped
    owner: OwnerState = field(default_factory=lambda: OwnerState(False, "auto", {}))
    owner_sales: list[Order] = field(default_factory=list)
    opened: bool = False  # the open that tonight's orders fill at is over
    learning: TeamLearningCfg = field(default_factory=TeamLearningCfg)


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
        else:
            verb = "卖出一半" if o.action == "trim" else "卖出"
            out.append(f"- **{verb} {o.ticker}**：{_REASONS.get(o.reason, o.reason)}")
    out += _stopped(x)
    if any(o.action == "buy" for o in x.decision.orders):
        return out
    if x.status != "ok":  # the phone shows this section only
        out.append(f"- 没有新的买入：{_STATUS.get(x.status, x.status)}。")
        return out
    if not x.rules:
        missing = x.collected.pool_missing
        rest = f"（另有 {missing} 只没拿到行情）" if missing else ""
        out.append(f"- 没有新的买入：今天没有放量突破的股票{rest}。")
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
    fate = "没有成交" if x.opened else "不会成交"
    if x.owner.paused:
        then = "，再运行 team approve" if x.owner.mode == "approve" else ""
        how = "" if x.opened else f"（恢复：team resume{then}）"
        return [f"- 你已暂停买入，{fate}：{names}{how}"]
    vetoed = [o.ticker for o in x.cancelled if o.ticker in x.owner.vetoed]
    waiting = [o.ticker for o in x.cancelled if o.ticker not in x.owner.vetoed]
    out = [f"- 你已否决，{fate}：{'、'.join(vetoed)}"] if vetoed else []
    if waiting and x.opened:
        out.append(f"- 开盘前没有得到你的同意，已作废：{'、'.join(waiting)}")
    elif waiting:
        out.append(
            f"- 等你同意：{'、'.join(waiting)}。纽约时间 09:30 开盘前运行 team approve，否则作废"
        )
    return out


def _closest(x: ReportInput) -> list[tuple[str, str]]:
    """Up to three breakouts and what stopped each, the judged ones first."""
    views = {c.ticker: c for c in x.decision.cards}
    judged = [t for t in x.rules if t in x.candidates]
    out = []
    for t in [*judged, *(t for t in x.rules if t not in judged)][:3]:
        rules = x.decision.blocked.get(t) or x.rules[t]
        stopped = views[t].payload.get("stopped_by") if t in views else None
        if rules:
            why = block_text(rules)
        elif stopped and stopped != ["manager"]:  # its text may argue for a buy
            why = stop_text(stopped, BLOCK_WORDS)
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
    if h.sale_pending:
        half += f"，**{'卖出一半' if h.sale_pending == 'trim' else '卖出'}待成交**"
    return f"- {h.ticker}：{gain}，持有 {h.sessions} 天，离卖出线 {room}{half}{extra}"


def _holdings(x: ReportInput) -> list[str]:
    s = x.state
    out = ["## 持仓", "", f"虚拟盘总值 ${s.equity:,.0f}，持有 {len(s.holdings)} 只。"]
    if s.paused_until is not None:
        out.append(f"回撤超过 20%，暂停买入到 {s.paused_until}。")
    ranked = sorted(s.holdings.values(), key=lambda h: h.last_price / h.entry_price, reverse=True)
    return out + [_holding(h) for h in ranked]


def _view(card: Card | None, kind: str) -> str:
    if card is not None and card.payload.get("why") == NOTHING_PUBLISHED:
        return "没有消息"
    if card is None or card.status != "ok":
        return {"no_data": "没数据", "rejected": "回答不合格"}.get(
            card.status if card else "no_data", "失败"
        )
    v: dict[str, Any] = card.payload
    if kind == "catalyst":
        if v.get("cause") == "unexplained":
            return "原因不明"
        capped = "，涨幅受限" if v.get("capped") else ""
        thesis = _THESIS.get(v.get("short_thesis", ""), "")
        return f"{_CAUSE.get(v.get('cause', ''), '')}，{thesis}{capped}"
    if kind == "social":
        return f"{_STAGE.get(v.get('stage', ''), '')}，{_ORIGIN.get(v.get('origin', ''), '')}"
    if kind == "technical":
        return _SETUP.get(v.get("setup", ""), "")
    p = "" if card.p_double is None else f"（{card.p_double * 100:.0f}%）"
    return f"{'买' if v.get('action') == 'buy' else '不买'}{p}"


def _refused(x: ReportInput, ticker: str) -> str:
    codes = x.decision.blocked.get(ticker)
    return f"，被规则挡下：{block_text(codes)}" if codes else ""


def _radar(x: ReportInput) -> list[str]:
    out = ["## 今天的突破", ""]
    if x.radar.empty:
        return [*out, "没有名单。"]
    if not x.rules:
        out.append("没有。")
    else:
        out += [
            "| 股票 | 空头占股本 | 借券年费率 | 突破原因 | 社交 | 技术面 | 组合经理 |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    by = {(c.agent, c.ticker): c for c in [*x.cards, *x.decision.cards]}
    short = dict(zip(x.radar["ticker"], x.radar["si_pct"], strict=True))
    for t, rules in x.rules.items():
        fee = x.fees.get(t)
        cells = [t, f"{short[t] * 100:.0f}%", "?" if fee is None else f"{fee:.1f}%"]
        if t in x.candidates:
            kinds = ("catalyst", "social", "technical", "portfolio")
            cells += [_view(by.get((k, t)), k) for k in kinds]
            cells[-1] += _refused(x, t)
        else:
            why = f"不能买：{block_text(rules)}" if rules else "今天名额已满，AI 没有看"
            cells += ["—", "—", "—", why]
        out.append(f"| {' | '.join(cells)} |")
    lines = [
        chain_line(c, _refused(x, t))
        for t in x.rules
        if (c := by.get(("portfolio", t))) is not None
    ]
    if any(lines):
        out += ["", "判断过程（✓ 有利，– 中性，✗ 不利）："]
        out += [line for line in lines if line is not None]
    if not x.watch.empty:
        out += ["", "离突破最近的（只供你参考，AI 不看）："]
        out += [_near(r) for _, r in x.watch.iterrows()]
    return out


def _near(row: pd.Series) -> str:
    gap = float(row["near_high"]) - 1
    where = "已过 60 日高点，成交量不够" if gap > 0 else f"离 60 日高点 {_pct(gap, 1)}"
    return f"- {row['ticker']}：{where}，空头占股本 {row['si_pct'] * 100:.0f}%"


def rate_text(r: Rate | TooEarly) -> str:
    if isinstance(r, TooEarly):
        return (
            f"还太早，不能下结论（满半年 {r.n} 次；进行中 {r.running} 次，"
            f"其中 {r.doubled_so_far} 次已翻倍）"
        )
    return (
        f"2 倍 {r.x2:.0%}（可能范围 {r.low:.0%}–{r.high:.0%}），3 倍 {r.x3:.0%}，"
        f"5 倍 {r.x5:.0%}；平均每笔 {_pct(r.mean_return)}，中位 {_pct(r.median_return)}；共 {r.n} 次"
    )


def _book(name: str, b: BookRecord) -> str:
    return (
        f"- {name}：{_pct(b.total_return, 1)}，最大回撤 {_pct(b.worst_drawdown, 1)}，"
        f"去掉最好的一笔 {_pct(b.without_best, 1)}（已平仓 {b.trades}，持有 {b.open}）"
    )


def gap_text(g: Gap | None) -> str:
    if g is None:
        return "还太早，不能下结论"
    points = [f"{v * 100:+.0f}" for v in (g.points, g.low, g.high)]
    verdict = "，还分不出高下" if g.low <= 0 <= g.high else ""
    return f"{points[0]} 个百分点（可能范围 {points[1]} 到 {points[2]}）{verdict}"


def _row(yes: str, no: str, row: AgentRow) -> list[str]:
    out = [f"- {yes}：{rate_text(row.picked)}", f"  - {no}：{rate_text(row.passed)}"]
    if isinstance(row.picked, Rate):
        out.append(f"  - 和它们同类但没突破的：{rate_text(row.controls)}")
        out.append(f"  - 同月相差：{gap_text(row.gap)}")
    return out


# What the two groups of a step hold, by the side its neutral cases stand on.
_SIDES = {
    None: ("判为有利的", "判为不利的"),
    "against": ("判为有利的", "没有判为有利的"),
    "for": ("没有判为不利的", "判为不利的"),
}


def _scores(x: ReportInput) -> list[str]:
    b = x.board
    out = ["## 成绩单", ""]
    out.append(
        "成功 = 半年（126 个交易日）内，收盘价先涨到买入价的 2 倍，之前没有跌到 -30%。"
        "收益按自动卖出规则计算。"
    )
    out.append("")
    out.append(f"- 实际买入：{rate_text(b.portfolio)}")
    if isinstance(b.portfolio, Rate):
        out.append(f"  - 同类没突破的股票（对照）：{rate_text(b.portfolio_controls)}")
    out.append(f"- 所有突破股：{rate_text(b.breakouts)}")
    if isinstance(b.breakouts, Rate):
        out.append(f"  - 同类没突破的股票（对照）：{rate_text(b.breakout_controls)}")
    names = {
        "catalyst": "突破原因",
        "social": "社交",
        "technical": "技术面",
        "portfolio": "组合经理",
    }
    for agent, row in b.agents.items():
        who, yes, no = names.get(agent, agent), "看好的", "不看好的"
        if agent == "portfolio":
            yes, no = "要买的", "不买的"
        out += _row(f"{who}{yes}", no, row)
    judged = {k: r for k, r in b.steps.items() if isinstance(r.picked, Rate)}
    for step, row in judged.items():
        yes, no = _SIDES[NEUTRAL_AS.get(step)]
        out += _row(f"{STEP_WORDS[step]}{yes}", no, row)
    if b.steps and not judged:
        out.append("- 每一步判断有没有用：还太早，不能下结论")
    if isinstance(b.overridden, Rate):
        out.append(f"- 规则说买、组合经理没买的：{rate_text(b.overridden)}")
    if not (
        isinstance(b.owner_vetoes, TooEarly) and b.owner_vetoes.n + b.owner_vetoes.running == 0
    ):
        out.append(f"- 你否决的：{rate_text(b.owner_vetoes)}")
    out += ["", "虚拟盘："]
    out.append(_book("AI 团队", b.book))
    out.append(_book("同样的买入，只按规则自动卖", b.book_scripted))
    out.append(_book("不用 AI，合格的突破全买", b.all_breakouts))
    return out


def _data(x: ReportInput) -> list[str]:
    c = x.collected
    out = ["## 数据和花费", "", f"- 状态：{_STATUS.get(x.status, x.status)}"]
    if x.status == "ok" and not x.cards:  # the weekly look back may have been paid for
        out.append("- 今天没有需要判断的股票" + ("" if x.usd else "，没有调用 AI"))
    rough = f"，其中 {c.average_shares} 只按季度平均股数估算" if c.average_shares else ""
    out.append(f"- 空头数据截至 {c.settlement or '无'}，候选池 {c.pool_size} 只{rough}")
    for source, why in c.failures.items():
        out.append(f"- {_SOURCES.get(source, source)}没取到（{why}）")
    if c.missing_bars:
        some = "、".join(c.missing_bars[:10])
        out.append(f"- {len(c.missing_bars)} 只没有当天行情：{some}")
    out.append(f"- 模型花费：今天 ${x.usd:.2f}，本月 ${x.month_usd:.2f}")
    return out


def render(x: ReportInput) -> str:
    back = reflection_lines(x.reflection, x.notes, BLOCK_WORDS, x.session, x.learning)
    parts = [_actions(x), _holdings(x), _radar(x), back, _scores(x), _data(x)]
    return f"# 逼空猎手 {x.session}\n\n" + "\n\n".join("\n".join(p) for p in parts) + "\n"


def short_version(x: ReportInput) -> str:
    """What is pushed to the phone: actions and holdings."""
    return f"逼空猎手 {x.session}\n\n" + "\n\n".join(
        "\n".join(p) for p in (_actions(x), _holdings(x))
    )
