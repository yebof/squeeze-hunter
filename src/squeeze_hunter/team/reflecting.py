"""The look back of an evening: what was missed, what is learned from it
(spec 2026-12-22 reasoning §7)."""

from __future__ import annotations

import re
from datetime import date
from typing import get_args

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.team.agents.call import AgentDeps
from squeeze_hunter.team.agents.reviewer.agent import MOST_CASES, ReviewReport, review_misses
from squeeze_hunter.team.context import RunContext
from squeeze_hunter.team.learning import (
    Learning,
    LessonAgent,
    Trial,
    looser,
    retry_waiting,
    try_limit,
    undo_failed,
)
from squeeze_hunter.team.library import read_library
from squeeze_hunter.team.limits import sessions_between
from squeeze_hunter.team.misses import OWNER, Case, build_cases, outside_winners, reflect
from squeeze_hunter.team.owner import cancelled_buys
from squeeze_hunter.team.score import BASE_RATE
from squeeze_hunter.team.store import TeamStore

log = get_logger("team.reflect")

_KIND = {"misread": "看错了", "limit": "规则太严", "no_data": "缺数据", "luck": "当时看不出来"}


def look_back(ctx: RunContext, cfg: TeamCfg, store: TeamStore, learning: Learning) -> None:
    """Follow every breakout that was not bought, undo a change that failed and
    hand tonight's agents their lessons. No model."""
    assert ctx.state is not None
    radar = store.radar()
    if radar.empty:
        return
    hits = radar[radar["breakout_session"].notna() & (radar["reason"] != "held")]
    rules, blocked = store.evening_rules()
    opinions = store.opinions()
    judged = opinions[opinions["action"].isin(["buy", "skip"]) & opinions["evidence"].notna()]
    unfilled = ctx.state.unfilled
    cancelled = cancelled_buys(ctx.stored, ctx.events)
    filled = {
        (o.session, o.ticker)
        for o in ctx.orders
        if o.action == "buy" and (o.session, o.ticker) not in unfilled
    }
    cases = build_cases(
        hits[["session", "ticker"]],
        judged,
        rules,
        blocked,
        filled,
        ctx.bars,
        ctx.delisted,
        cfg,
        ctx.session,
        cancelled=cancelled,
    )
    outside = outside_winners(radar, hits["ticker"], ctx.bars, ctx.delisted, cfg, ctx.session)
    ctx.reflection = reflect(cases, outside)
    for change in undo_failed(learning, cases, BASE_RATE, cfg, ctx.session):
        ctx.notes.append(
            f"撤回放宽的规则 {change['limit']}：多买的股票成功率只有 {change['success']:.0%}"
        )
    library = read_library(store.cache)
    for trial in retry_waiting(learning, cases, library, BASE_RATE, cfg, ctx.session):
        ctx.notes.append(_trial_text(trial))
    ctx.lessons = {a: learning.lessons_for(a, ctx.session, cfg) for a in get_args(LessonAgent)}


def new_misses(ctx: RunContext, learning: Learning) -> list[Case]:
    """Missed winners nobody has thought about yet, newest first."""
    if ctx.reflection is None:
        return []
    seen = learning.reviewed()
    out = [
        c
        for c in ctx.reflection.cases
        if not c.bought
        and c.doubled
        and OWNER not in c.stopped_by  # their decision, not the team's miss
        and (c.ticker, c.session.isoformat()) not in seen
    ]
    return sorted(out, key=lambda c: c.decided_on or date.min, reverse=True)


async def review(
    ctx: RunContext, cfg: TeamCfg, store: TeamStore, agents: AgentDeps, learning: Learning
) -> None:
    """At most once a week, and only when something new was missed. A failed
    review costs nothing but its price: the evening is decided already."""
    misses = new_misses(ctx, learning)[:MOST_CASES]
    last = max(
        filter(None, (learning.last("review"), learning.last("review_failed"))), default=None
    )
    if ctx.reflection is None or not misses:
        return
    if (
        last is not None
        and sessions_between(last, ctx.session) < cfg.learning.review_every_sessions
    ):
        return
    method = learning.method(cfg.method)
    report, status = await review_misses(
        agents, misses, ctx.reflection, method, learning.lessons(ctx.session, cfg)
    )
    if report is None:
        log.warning("team_review_failed", status=status)
        if status == "rejected":  # it was paid; an outage is simply tried tomorrow
            learning.append("review_failed", ctx.session)
            ctx.notes.append("复盘的回答不合格，下周再试")
        return
    _write_down(ctx, cfg, store, learning, misses, report)


def _write_down(
    ctx: RunContext,
    cfg: TeamCfg,
    store: TeamStore,
    learning: Learning,
    misses: list[Case],
    report: ReviewReport,
) -> None:
    assert ctx.reflection is not None
    known = {c.ticker for c in misses}
    told = [r for r in report.misses if r.ticker in known]
    learning.append(
        "review",
        ctx.session,
        cases=[[c.ticker, c.session.isoformat()] for c in misses],
        found=[r.model_dump() for r in told],
        change=report.change,
    )
    ctx.notes += [f"错过 {r.ticker}（{_KIND[r.kind]}）：{r.why}" for r in told]
    text = (report.lesson or "").strip()
    if report.change == "lesson" and text and report.lesson_agent is not None:
        if any(re.search(rf"(?<![A-Za-z]){re.escape(t)}(?![A-Za-z])", text) for t in known):
            ctx.notes.append("复盘写的经验只适合一只股票，没有采用")
            return
        step = report.lesson_step or "all"
        learning.append("lesson", ctx.session, agent=report.lesson_agent, step=step, text=text)
        ctx.notes.append(f"记下一条经验：{text}")
    elif report.change == "limit" and report.limit is not None and report.limit_value is not None:
        name, value = report.limit, report.limit_value
        safe = looser(name, value, learning.method(cfg.method))
        if safe is None:
            ctx.notes.append(f"复盘想把 {name} 改成 {value:g}，这不是放宽，没有采用")
            return
        learning.append("proposed", ctx.session, limit=name, value=value)
        library = read_library(store.cache)
        trial = try_limit(
            learning, name, value, ctx.reflection.cases, library, BASE_RATE, cfg, ctx.session
        )
        ctx.notes.append(
            f"想把 {name} 放宽到 {safe:g}，先记下，条件够了再检验"
            if trial is None
            else _trial_text(trial)
        )


def _trial_text(t: Trial) -> str:
    where = "历史案例" if t.source == "history" else "自己的案例"
    if not t.enough and t.source == "history":  # it will not grow
        return (
            f"想把 {t.limit} 放宽到 {t.value:g}，但历史案例太少（只会多买 {t.added} 只），"
            "判断不了，不改"
        )
    if not t.enough or t.added_success is None or t.added_return is None:
        return (
            f"想把 {t.limit} 放宽到 {t.value:g}，但{where}还不够判断（多买 {t.added} 只），暂不改"
        )
    found = (
        f"{where}里会多买 {t.added} 只，成功率 {t.added_success:.0%}，"
        f"平均 {t.added_return * 100:+.0f}%，抓到的翻倍股 {t.caught_before} → {t.caught_after}"
    )
    verdict = "已放宽" if t.passed else "没有通过检验，不改"
    return f"{t.limit} 放宽到 {t.value:g}：{found}。{verdict}"
