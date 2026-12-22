"""The radar improves itself (spec 2026-12-22 §5.6): propose once a month,
test on history, adopt, and undo what does worse. Nobody is asked, unless the
owner switched to approve mode."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.team.agents.call import AgentDeps
from squeeze_hunter.team.agents.factor.agent import propose_change
from squeeze_hunter.team.book import Delisting
from squeeze_hunter.team.history import FIRST, extend_pool_history
from squeeze_hunter.team.improve import history_test, next_action, version_rates
from squeeze_hunter.team.radar import RadarCfg
from squeeze_hunter.team.score import Rate, TooEarly
from squeeze_hunter.team.versions import Versions
from squeeze_hunter.trading_calendar import NY

log = get_logger("team.evolve")

_MIN_WEEKS = 150  # about three years; less says nothing about years
_YEAR = timedelta(days=365)


@dataclass
class Evolution:
    agents: AgentDeps
    cache: ParquetCache
    versions: Versions
    session: date
    now: datetime
    monthly: bool
    mode: str  # auto or approve
    adopt_events: Sequence[datetime]  # when the owner allowed a waiting change
    scores: Mapping[str, str]
    shadow: pd.DataFrame  # session, version, ticker of both versions' lists
    bars: Mapping[str, pd.DataFrame]
    delisted: Mapping[str, Delisting]


def _difference(old: RadarCfg, new: RadarCfg) -> str:
    columns = sorted(set(old.weights) | set(new.weights))
    return "，".join(
        f"{c} 权重 {old.weights.get(c, 0):g} → {new.weights.get(c, 0):g}"
        for c in columns
        if old.weights.get(c, 0) != new.weights.get(c, 0)
    )


def _tested(versions: Versions, version: int) -> dict[str, Any]:
    return next(e for e in versions.events() if e["event"] == "tested" and e["version"] == version)


def _result_text(e: Mapping[str, Any]) -> str:
    return (
        f"历史检验：翻倍率 {e['x2_old']:.1%} → {e['x2_new']:.1%}，"
        f"{e['years_better']}/{e['years']} 年更好，p={e['p_value']:.4f}（要求 <{e['alpha']:.4f}）"
    )


async def _propose(x: Evolution) -> list[str]:
    history = extend_pool_history(x.cache, x.agents.cfg, FIRST, x.session)
    if history.empty or history["session"].nunique() < _MIN_WEEKS:
        return ["历史数据不够，这个月没有检验选股规则（先运行 team backfill）"]
    v, active = x.versions, x.versions.active()
    trials = [
        f"v{e['version']}: {_difference(active, v.load(e['version']))} -> "
        f"{'passed' if e['passed'] else 'failed'}"
        for e in v.events()
        if e["event"] == "tested"
    ]
    change = await propose_change(x.agents, history, active, x.scores, trials)
    if change is None:
        return []
    proposed = active.model_copy(update={"weights": change.weights})
    n = v.propose(proposed, change.hypothesis, x.now)  # on disk before its test
    new = v.load(n)
    r = history_test(active, new, history, trials_12m=v.trials_since(x.now - _YEAR))
    detail = {
        "passed": r.passed,
        "x2_old": round(r.x2_old, 4),
        "x2_new": round(r.x2_new, 4),
        "years_better": r.years_better,
        "years": r.years,
        "p_value": round(r.p_value, 5),
        "alpha": r.alpha,
        "against": active.version,
    }
    v.record("tested", n, x.now, **detail)
    log.info("team_radar_tested", version=n, **detail)
    if r.passed:
        return []  # what happens next is decided, and reported, below
    return [f"选股规则的修改没有通过（{_difference(active, new)}）。{_result_text(detail)}"]


async def evolve(x: Evolution) -> list[str]:
    """Returns lines for the daily page."""
    notes = await _propose(x) if x.monthly else []
    v = x.versions
    new: Rate | TooEarly = TooEarly(0, 0, 0)
    old: Rate | TooEarly = TooEarly(0, 0, 0)
    previous, since = v.previous(), v.adopted_at()
    if v.on_trial() and previous is not None and since is not None:
        new, old = version_rates(
            x.shadow,
            v.active().version,
            previous.version,
            since.astimezone(NY).date(),
            x.bars,
            x.delisted,
            x.agents.cfg,
            x.session,
        )
    queue = [n for n in v.queued() if _tested(v, n)["against"] == v.active().version]
    allowed = bool(queue) and any(
        at >= datetime.fromisoformat(_tested(v, queue[0])["at"]) for at in x.adopt_events
    )
    action = next_action(
        on_trial=v.on_trial(),
        queued=bool(queue),
        mode=x.mode,
        owner_allowed=allowed,
        new=new,
        old=old,
    )
    now = v.active()
    if action == "adopt":
        n = queue[0]
        v.record("adopted", n, x.now)
        notes.append(
            f"选股规则换成第 {n} 版：{_difference(now, v.load(n))}。"
            f"{_result_text(_tested(v, n))}。想撤回就运行 team revert"
        )
    elif action == "wait" and queue and not v.on_trial():
        notes.append(
            f"有一个通过检验的规则修改在等你同意（{_difference(now, v.load(queue[0]))}），"
            "运行 team adopt 生效"
        )
    elif action in ("confirm", "roll_back"):
        assert isinstance(new, Rate)
        assert isinstance(old, Rate)
        v.record("confirmed" if action == "confirm" else "rolled_back", now.version, x.now)
        verb = "正式保留" if action == "confirm" else "效果变差，已自动撤回"
        notes.append(
            f"选股规则第 {now.version} 版{verb}（翻倍率 {new.x2:.0%}，上一版 {old.x2:.0%}）"
        )
    return notes
