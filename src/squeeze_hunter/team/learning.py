"""How a missed chance changes later evenings (spec 2026-12-22 reasoning §7).

Two ways only. A lesson is a sentence an agent reads beside its facts; it
changes no rule. A looser limit is replayed by script and adopted only if what
it adds would have paid. Every step is one line in an append-only ledger."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from squeeze_hunter.config import TeamCfg, TeamMethodCfg
from squeeze_hunter.team.limits import sessions_between
from squeeze_hunter.team.method import STEPS, Evidence, replay
from squeeze_hunter.team.misses import Case
from squeeze_hunter.team.start import FACTS, StartModel, fit

LimitName = Literal[
    "min_probability",
    "max_against",
    "need_route",
    "fuel_si",
    "fuel_loss",
    "scarce_fee_pct",
    "mention_jump",
    "cash_low_months",
    "volatility_calm",
    "volatility_lively",
    "volatility_wild",
    "day_quiet",
    "day_wild",
    "extended",
]
LessonAgent = Literal["catalyst", "social", "portfolio"]
# The way in which each limit lets more in.
_LOOSER: dict[str, int] = {
    "min_probability": -1,
    "max_against": 1,
    "need_route": -1,
    "fuel_si": -1,
    "fuel_loss": -1,
    "scarce_fee_pct": -1,
    "mention_jump": -1,
    "cash_low_months": -1,
    "volatility_calm": -1,
    "volatility_lively": 1,
    "volatility_wild": 1,
    "day_quiet": -1,
    "day_wild": 1,
    "extended": 1,
}
# Limits whose facts the past breakouts carry.
_ON_HISTORY = frozenset(
    {"min_probability", "fuel_si", "day_quiet", "day_wild", "extended"}
    | {"volatility_calm", "volatility_lively", "volatility_wild"}
)
_MAX_STEP = 0.25  # of the old value, in one change
_FLOOR = {"min_probability": 0.08}
_CEILING = {"max_against": 2}
_HISTORY_CASES = 20  # additional buys a change must have had in the past
_OWN_ADDED = 10  # additional buys among our own finished cases
_NEWS = ("no_route", "low_probability")
# What stops a stock that a looser limit would let in: `_bears_on`.
_STOPS: dict[str, tuple[str, ...]] = {
    "min_probability": ("low_probability",),
    "need_route": ("no_route",),
    "fuel_loss": ("low_probability",),
    "scarce_fee_pct": _NEWS,
    "mention_jump": ("low_probability",),
    "cash_low_months": ("supply", "low_probability"),
    "max_against": STEPS,
}


@dataclass(frozen=True)
class Trial:
    """A changed limit against the one in force."""

    limit: str
    value: float
    source: Literal["history", "own"]
    added: int  # buys that only the change allows
    added_success: float | None
    added_return: float | None
    caught_before: int
    caught_after: int
    base: float
    enough: bool  # cases to decide on
    passed: bool


# --------------------------------------------------------------------- ledger
class Learning:
    def __init__(self, root: Path) -> None:
        self._path = root / "learning.jsonl"

    def events(self) -> list[dict[str, Any]]:
        if not self._path.exists():
            return []
        return [json.loads(x) for x in self._path.read_text(encoding="utf-8").splitlines()]

    def append(self, event: str, session: date, **detail: Any) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        row = {"event": event, "session": session.isoformat()} | detail
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def last(self, event: str) -> date | None:
        days = [e["session"] for e in self.events() if e["event"] == event]
        return date.fromisoformat(max(days)) if days else None

    # ------------------------------------------------------------------ limits
    def changes(self) -> list[dict[str, Any]]:
        return _in_force(self.events())

    def method(self, cfg: TeamMethodCfg) -> TeamMethodCfg:
        return _changed(cfg, self.changes())

    # ----------------------------------------------------------------- lessons
    def lessons(self, session: date, cfg: TeamCfg) -> list[dict[str, Any]]:
        """The active ones, newest first. The same lesson learned again lives on."""
        seen: dict[tuple[str, str], dict[str, Any]] = {}
        for e in self.events():
            if e["event"] == "lesson":
                seen[e["agent"], e["text"]] = e
        live = [
            e
            for e in seen.values()
            if 0
            <= sessions_between(date.fromisoformat(e["session"]), session)
            <= cfg.learning.lesson_sessions
        ]
        live.sort(key=lambda e: e["session"], reverse=True)
        return live[: cfg.learning.lessons]

    def lessons_for(self, agent: str, session: date, cfg: TeamCfg) -> list[str]:
        """The manager reads all of them, an analyst its own."""
        return [
            f"[{e['step']}] {e['text']}"
            for e in self.lessons(session, cfg)
            if agent in (e["agent"], "portfolio")
        ]

    def reviewed(self) -> set[tuple[str, str]]:
        """(ticker, session) of every miss that was reflected on."""
        return {(t, d) for e in self.events() if e["event"] == "review" for t, d in e["cases"]}


def _in_force(events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Adopted changes that were not undone, oldest first. Undoing one takes the
    later steps of the same limit with it: they were built on it. A change to a
    limit that no longer exists stays in the ledger and does nothing."""
    out: list[dict[str, Any]] = []
    for e in events:
        if e["event"] == "adopted" and e["limit"] in TeamMethodCfg.model_fields:
            out.append(dict(e))
        elif e["event"] == "undone":
            same = [(c["limit"], c["value"]) == (e["limit"], e["value"]) for c in out]
            at = same.index(True) if any(same) else len(out)
            out = out[:at] + [c for c in out[at:] if c["limit"] != e["limit"]]
    return out


def _changed(cfg: TeamMethodCfg, changes: Sequence[Mapping[str, Any]]) -> TeamMethodCfg:
    over = {c["limit"]: c["value"] for c in changes}
    return TeamMethodCfg.model_validate(cfg.model_dump() | over)


# --------------------------------------------------------------------- trials
def looser(name: str, value: float, m: TeamMethodCfg) -> float | None:
    """The proposed value made safe, or None if it would not let more in."""
    if name not in _LOOSER:
        return None
    old = float(getattr(m, name))
    if name == "need_route":
        return 0.0 if m.need_route and value < 1 else None
    if name == "max_against":
        new = min(_CEILING[name], int(old) + 1)
        return float(new) if new > old and value > old else None
    way = _LOOSER[name]
    if (value - old) * way <= 0:
        return None
    limit = old * (1 + way * _MAX_STEP)
    new = max(value, limit) if way < 0 else min(value, limit)
    new = max(new, _FLOOR.get(name, 0.0))
    return round(new, 4) if (new - old) * way > 0 else None


def with_limit(m: TeamMethodCfg, name: str, value: float) -> TeamMethodCfg:
    return TeamMethodCfg.model_validate(m.model_dump() | {name: value})


def _judge(
    name: str,
    value: float,
    source: Literal["history", "own"],
    before: np.ndarray,
    after: np.ndarray,
    won: np.ndarray,
    returns: np.ndarray,
    base: float,
    enough: bool,
) -> Trial:
    added = after & ~before
    n = int(added.sum())
    success = float(won[added].mean()) if n else None
    mean = float(returns[added].mean()) if n else None
    caught = int((before & won).sum()), int((after & won).sum())
    passed = (
        enough
        and success is not None
        and mean is not None
        and success >= base
        and mean > 0
        and caught[1] > caught[0]
    )
    return Trial(
        name, value, source, n, success, mean, caught[0], caught[1], round(base, 3), enough, passed
    )


def _unseen_starts(library: pd.DataFrame) -> list[float | None]:
    """The start score of each case from a model that never saw its year."""
    years = library["session"].map(lambda d: d.year)
    models: dict[int, StartModel] = {int(y): fit(library[years != y]) for y in sorted(set(years))}
    return [
        models[int(y)].probability({k: float(r[k]) for k in FACTS})
        for y, r in zip(years, library.to_dict("records"), strict=True)
    ]


def history_trial(library: pd.DataFrame, m: TeamMethodCfg, name: str, value: float) -> Trial | None:
    """On the past breakouts, with everything the past does not carry neutral.
    None if the past cannot answer, for this limit or for want of cases."""
    if name not in _ON_HISTORY or library.empty:
        return None
    known = library.dropna(subset=list(FACTS))
    try:
        starts = _unseen_starts(known)
    except ValueError:  # too few cases without one of the years
        return None
    new = with_limit(m, name, value)
    quiet = {"cause": "business", "short_thesis": "weakened", "lasting": "unclear"}
    reason = {**quiet, "supply": "unclear", "capped": False}
    items = [
        Evidence(start=p, si_pct=float(r["si_pct"]), reason=reason, chart=_numbers(r))
        for p, r in zip(starts, known.to_dict("records"), strict=True)
    ]
    won = known["doubled"].to_numpy(bool)
    before = np.array([replay(e, m).buy for e in items])
    after = np.array([replay(e, new).buy for e in items])
    return _judge(
        name,
        value,
        "history",
        before,
        after,
        won,
        known["scripted"].to_numpy(float),
        float(won.mean()),
        int((after & ~before).sum()) >= _HISTORY_CASES,
    )


def _numbers(row: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("daily_volatility_60", "breakout_day_return", "above_average_20")
    return {k: None if pd.isna(row[k]) else float(row[k]) for k in keys}


def own_trial(
    cases: Sequence[Case], m: TeamMethodCfg, name: str, value: float, base: float, cfg: TeamCfg
) -> Trial:
    """On our own finished breakouts, as they were judged."""
    done = [c for c in cases if c.finished and c.evidence is not None]
    items = [read_evidence(c.evidence or {}) for c in done]
    new = with_limit(m, name, value)
    before = np.array([replay(e, m).buy for e in items], dtype=bool)
    after = np.array([replay(e, new).buy for e in items], dtype=bool)
    stopped = [c for c in done if not c.bought and _bears_on(name, set(c.stopped_by), m)]
    added = int((after & ~before).sum())
    return _judge(
        name,
        value,
        "own",
        before,
        after,
        np.array([c.doubled for c in done], dtype=bool),
        np.array([c.scripted_return for c in done], dtype=float),
        base,
        len(stopped) >= cfg.learning.min_cases and added >= _OWN_ADDED,
    )


def _bears_on(name: str, stops: set[str], m: TeamMethodCfg) -> bool:
    """Whether this limit helped to stop the case and nothing else would have. A
    step is named only beside others: cash answers for a group too big by itself."""
    if name == "cash_low_months" and "supply" in stops:
        others = stops - set(_STOPS[name])
        return others <= set(STEPS) and len(others) <= m.max_against
    return stops <= set(_STOPS[name])


def read_evidence(raw: Mapping[str, Any]) -> Evidence:
    names = {f.name for f in fields(Evidence)}
    return Evidence(**{k: v for k, v in raw.items() if k in names})


def try_limit(
    learning: Learning,
    name: str,
    value: float,
    cases: Sequence[Case],
    library: pd.DataFrame,
    base: float,
    cfg: TeamCfg,
    session: date,
) -> Trial | None:
    """Test one proposal and adopt it if it passes. None when it would not let
    more in, or while the last change is too young: then it waits."""
    last = learning.last("adopted")
    if last is not None and sessions_between(last, session) < cfg.learning.change_every_sessions:
        return None
    m = learning.method(cfg.method)
    safe = looser(name, value, m)
    if safe is None:
        return None
    trial = history_trial(library, m, name, safe) if name in _ON_HISTORY else None
    if trial is None:
        if name not in _STOPS:
            return None  # a number of the chart, and no past cases on disk
        trial = own_trial(cases, m, name, safe, base, cfg)
    learning.append("tested", session, **asdict(trial))
    if trial.passed:
        kept = with_limit(m, name, safe).model_dump()[name]
        learning.append("adopted", session, limit=name, value=kept, before=m.model_dump()[name])
    return trial


def waiting(learning: Learning) -> list[tuple[str, float, int]]:
    """Proposals without a verdict yet: (limit, value, buys added when it was
    last tested). With enough cases it has had its verdict, and so it has when the
    past was asked: that gives the same answer again."""
    open_: dict[str, tuple[str, float, int]] = {}
    for e in learning.events():
        if e["event"] == "proposed":
            open_[e["limit"]] = (e["limit"], e["value"], -1)
        elif e["event"] == "tested" and e["limit"] in open_:
            if e["enough"] or e["source"] == "history":
                del open_[e["limit"]]
            else:
                open_[e["limit"]] = (*open_[e["limit"]][:2], e["added"])
    return list(open_.values())


def retry_waiting(
    learning: Learning,
    cases: Sequence[Case],
    library: pd.DataFrame,
    base: float,
    cfg: TeamCfg,
    session: date,
) -> list[Trial]:
    """Look again at a proposal once ten more of our own cases bear on it, not
    every evening: who looks often enough finds a lucky day."""
    out = []
    for name, value, before in waiting(learning):
        m = learning.method(cfg.method)
        safe = looser(name, value, m)
        if safe is None:
            continue
        if before >= 0 and own_trial(cases, m, name, safe, base, cfg).added < before + _OWN_ADDED:
            continue
        trial = try_limit(learning, name, value, cases, library, base, cfg, session)
        if trial is not None:
            out.append(trial)
    return out


def undo_failed(
    learning: Learning, cases: Sequence[Case], base: float, cfg: TeamCfg, session: date
) -> list[dict[str, Any]]:
    """Take back a change once the purchases that only it allowed do worse than
    an average breakout."""
    out = []
    events = learning.events()
    done = [c for c in cases if c.bought and c.finished]
    for change in learning.changes():
        if change not in learning.changes():
            continue  # it went with an earlier step
        mine = [c for c in done if _let_in(change, c, events, cfg.method)]
        if len(mine) < cfg.learning.min_cases:
            continue
        success = sum(c.doubled for c in mine) / len(mine)
        if success < base:
            detail = {"limit": change["limit"], "value": change["value"], "success": success}
            learning.append("undone", session, **detail, cases=len(mine))
            out.append(detail)
    return out


def _let_in(
    change: Mapping[str, Any], c: Case, events: Sequence[Mapping[str, Any]], cfg: TeamMethodCfg
) -> bool:
    """Whether only this step allowed the purchase, under the limits of its
    evening. When a limit has two steps, each answers for what it let in."""
    evening = (c.bought_on or c.session).isoformat()
    then = _in_force([e for e in events if e["session"] <= evening])
    if c.evidence is None or change not in then:
        return False
    e, m = read_evidence(c.evidence), _changed(cfg, then)
    old, new = (with_limit(m, change["limit"], change[k]) for k in ("before", "value"))
    return replay(e, new).buy and not replay(e, old).buy
