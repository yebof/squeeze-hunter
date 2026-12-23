"""The parts of the daily page about how the agents thought and what was
missed, in Chinese (spec 2026-12-22 reasoning §7, §10)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import date
from typing import Any

from squeeze_hunter.config import TeamLearningCfg
from squeeze_hunter.team.agents.call import Card
from squeeze_hunter.team.limits import sessions_between
from squeeze_hunter.team.misses import OWNER, Case, Reflection, StepRecord

STEP_WORDS = {
    "fuel": "空头压力",
    "pressure": "借券",
    "ignition": "消息",
    "demand": "讨论",
    "supply": "增发风险",
    "room": "走势空间",
}
_MARK = {"for": "✓", "neutral": "–", "against": "✗"}
_ROUTE = {"squeeze": "逼空", "rerating": "重新定价", "none": "没有上涨路线"}
STOP_WORDS = {
    **{k: f"{v}不利" for k, v in STEP_WORDS.items()},
    "no_route": "没有上涨路线",
    "capped": "收购价封顶",
    "reason_unknown": "查不到突破原因",
    "owner": "你取消了",
    "low_probability": "成功率估计太低",
    "no_start": "缺数据，算不出起点",
    "manager": "组合经理自己不放心",
    "not_judged": "当晚没有判断",
    "not_filled": "没有成交",
}


def stop_text(codes: Sequence[str], block_words: Mapping[str, str]) -> str:
    words = STOP_WORDS | dict(block_words)
    return "、".join(words.get(c, c) for c in codes)


def chain_line(card: Card, refused: str = "") -> str | None:
    """One candidate's steps in one line; None for cards without a chain.
    `refused` names the limits that stopped the buy."""
    p: dict[str, Any] = card.payload
    steps = p.get("steps")
    if card.status != "ok" or not isinstance(steps, dict):
        return None
    marks = " ".join(f"{STEP_WORDS[k]}{_MARK[v]}" for k, v in steps.items() if k in STEP_WORDS)
    start = "?" if p.get("start") is None else f"{p['start'] * 100:.0f}%"
    end = "?" if card.p_double is None else f"{card.p_double * 100:.0f}%"
    ending = "买入" if p.get("action") == "buy" else "不买"
    if p.get("action") != "buy" and p.get("stopped_by"):
        ending += f"（{stop_text(p['stopped_by'], {})}）"
    return (
        f"- {card.ticker}：起点 {start}；{marks} → {end}，"
        f"{_ROUTE.get(p.get('route', 'none'), '')}，{ending}{refused}"
    )


def _outcome(r: StepRecord) -> str:
    if r.success is None or r.mean_return is None:
        return ""
    return f"，成功率 {r.success:.0%}，平均 {r.mean_return * 100:+.0f}%"


def _record(name: str, r: StepRecord) -> str:
    out = f"  - {name}：拦下的翻倍股 {r.missed} 只，躲掉的止损股 {r.dodged} 只"
    return out + (f"；满半年 {r.finished} 只{_outcome(r)}" if r.finished else "")


def _no_route_alone(r: StepRecord, needed: int) -> str:
    """The group that decides whether "no route, no buy" stays (reasoning spec §8)."""
    return (
        f"- 只因为没有上涨路线而没买的：翻倍 {r.missed} 只，跌到止损 {r.dodged} 只；"
        f"满半年 {r.finished}/{needed} 只{_outcome(r)}"
        + (f"。已满 {needed} 只，可以重新决定这条规则了" if r.finished >= needed else "")
    )


def _winner(c: Case, new: Callable[[date | None], bool], words: Mapping[str, str]) -> str | None:
    """A stock that doubled within the last sessions and was not caught."""
    if c.fate == "missed" and not c.bought and new(c.decided_on):
        at = f"{c.ticker}（{c.session}，最高 {c.multiple:.1f} 倍）"
        if OWNER in c.stopped_by:
            return f"  - 你取消的 {at}：后来翻倍了"
        return f"  - 错过 {at}：{stop_text(c.stopped_by, words)}"
    if c.bought and not c.doubled and new(c.seen_doubled_on):
        when = f"{c.session} 突破，{c.bought_on} 才决定买"
        return f"  - 买晚了 {c.ticker}（{when}）：从我们的买入价算还没有翻倍"
    return None


def reflection_lines(
    r: Reflection | None,
    notes: Sequence[str],
    block_words: Mapping[str, str],
    session: date,
    cfg: TeamLearningCfg,
) -> list[str]:
    """The totals are of all time, the winners by name those of the last week."""
    out = ["## 错过与反思", ""]
    if r is None:
        return [*out, "- 还没有可以回看的突破。"]

    def new(day: date | None) -> bool:
        return day is not None and sessions_between(day, session) < cfg.review_every_sessions

    team = [c for c in r.cases if OWNER not in c.stopped_by]
    if r.succeeded:
        out.append(f"- 已经翻倍的突破股有 {r.succeeded} 只，买到了 {r.caught} 只")
    elif team:
        out.append(f"- 跟踪中的突破股 {len(team)} 只，还没有一只翻倍")
    else:
        out.append("- 还没有可以回看的突破。")
    newest = sorted(r.cases, key=lambda c: c.session, reverse=True)
    if named := [line for c in newest if (line := _winner(c, new, block_words)) is not None]:
        out += [f"- 最近 {cfg.review_every_sessions} 个交易日翻倍而没抓到的：", *named]
    seen = {k: v for k, v in r.steps.items() if v.missed or v.dodged}
    if seen:
        out.append("- 每条理由拦下了什么（两边都要看）：")
        out += [_record(stop_text([k], block_words), v) for k, v in seen.items()]
    if "no_route" in r.alone:
        out.append(_no_route_alone(r.alone["no_route"], cfg.min_cases))
    if r.outside:
        low, quiet = r.outside.get("short_interest_low", 0), r.outside.get("no_breakout", 0)
        out.append(
            f"- 规则之外翻倍的：{low + quiet} 只（空头不够多 {low} 只，没有放量突破 {quiet} 只）"
        )
    return out + [f"- {n}" for n in notes]
