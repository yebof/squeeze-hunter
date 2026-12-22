"""The parts of the daily page about how the agents thought and what was
missed, in Chinese (spec 2026-12-22 reasoning §7, §10)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from squeeze_hunter.team.agents.call import Card
from squeeze_hunter.team.misses import Reflection, StepRecord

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


def _record(name: str, r: StepRecord) -> str:
    out = f"  - {name}：拦下的翻倍股 {r.missed} 只，躲掉的止损股 {r.dodged} 只"
    if r.success is not None and r.mean_return is not None:
        out += f"；满半年 {r.finished} 只，成功率 {r.success:.0%}，平均 {r.mean_return * 100:+.0f}%"
    return out


def reflection_lines(
    r: Reflection | None, notes: Sequence[str], block_words: Mapping[str, str]
) -> list[str]:
    out = ["## 错过与反思", ""]
    if r is None:
        return [*out, "- 还没有可以回看的突破。"]
    if r.succeeded:
        out.append(f"- 已经翻倍的突破股有 {r.succeeded} 只，买到了 {r.caught} 只")
    else:
        out.append(f"- 跟踪中的突破股 {len(r.cases)} 只，还没有一只翻倍")
    for c in sorted(r.cases, key=lambda c: c.session, reverse=True):
        if c.fate == "missed" and not c.bought:
            why = stop_text(c.stopped_by, block_words)
            out.append(f"  - 错过 {c.ticker}（{c.session}，最高 {c.multiple:.1f} 倍）：{why}")
        elif c.bought and c.seen_doubled and not c.doubled:
            when = f"{c.session} 突破，{c.bought_on} 才决定买"
            out.append(f"  - 买晚了 {c.ticker}（{when}）：从我们的买入价算还没有翻倍")
    seen = {k: v for k, v in r.steps.items() if v.missed or v.dodged}
    if seen:
        out.append("- 每条理由拦下了什么（两边都要看）：")
        out += [_record(stop_text([k], block_words), v) for k, v in seen.items()]
    if r.outside:
        low, quiet = r.outside.get("short_interest_low", 0), r.outside.get("no_breakout", 0)
        out.append(
            f"- 规则之外翻倍的：{low + quiet} 只（空头不够多 {low} 只，没有放量突破 {quiet} 只）"
        )
    return out + [f"- {n}" for n in notes]
