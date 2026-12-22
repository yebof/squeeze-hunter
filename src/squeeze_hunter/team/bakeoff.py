"""Which model judges breakouts best? (owner request 2026-12-22)

Past breakouts are shown without name, date or price level, so a model can
hardly recognise a stock and has to judge the numbers. Even years choose the
model; odd years are read once, at the end, for the chosen one."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.agents.call import AgentDeps
from squeeze_hunter.team.agents.technical.agent import technical_cards
from squeeze_hunter.team.agents.technical.facts import Facts, technical_facts, weekly_closes
from squeeze_hunter.team.desk import Desk
from squeeze_hunter.team.score import BASE_RATE
from squeeze_hunter.team.sources.money import UNKNOWN
from squeeze_hunter.team.start import FACTS, chance_by_luck, fit, similar_cases

Effort = Literal["low", "medium", "high", "xhigh", "max"]
BATCH = 10
_DRAWS = 1000
_RIDGE = 5.0
_MIN_FIT = 40


@dataclass(frozen=True)
class Case:
    alias: str
    session: date  # never sent; only for splitting and scoring
    facts: Facts
    doubled: bool  # before the stop
    known: dict[str, float] = field(default_factory=dict)  # for the start score, never sent
    closes: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class ModelScore:
    model: str
    n: int
    auc: float  # chance that a doubler is ranked above a non-doubler of the same year
    low: float  # 90% interval, resampling months
    high: float
    brier: float
    x2_top_third: float
    x2_rest: float
    missing: int
    usd: float
    seconds: float


def blind_cases(
    library: pd.DataFrame, bars: Mapping[str, pd.DataFrame], *, seed: int = 0
) -> list[Case]:
    """`library`: the finished breakouts with their facts."""
    order = np.random.default_rng(seed).permutation(len(library))
    rows = library.to_dict("records")
    out: list[Case] = []
    for i, k in enumerate(order):
        row = rows[int(k)]
        session: date = row["session"]
        b = bars[str(row["ticker"])]
        facts = technical_facts(b, session, session)
        facts["short_interest_pct"] = round(float(row["si_pct"]), 3)
        known = {k: float(row[k]) for k in FACTS}
        out.append(
            Case(
                f"X{i:04d}", session, facts, bool(row["doubled"]), known, weekly_closes(b, session)
            )
        )
    return out


def unseen_starts(cases: Sequence[Case]) -> dict[str, float]:
    """The start score of each case from a model that never saw its year."""
    table = pd.DataFrame([{**c.known, "session": c.session, "doubled": c.doubled} for c in cases])
    years = np.array([c.session.year for c in cases])
    out: dict[str, float] = {}
    for year in sorted(set(years)):
        model = fit(table[years != year])
        for c in cases:
            if c.session.year == year:
                out[c.alias] = model.probability(c.known) or model.base
    return out


def blind_desk(cases: Sequence[Case], library: pd.DataFrame, cfg: TeamCfg) -> Desk:
    """What `similar_breakouts` says, without anything that ended later."""
    desk = Desk()
    desk.results["similar_breakouts"] = {
        c.alias: similar_cases(library, c.known, c.session) or dict(UNKNOWN) for c in cases
    }
    desk.results["start_probability"] = {
        c.alias: {
            "start_probability": None,  # fitted on these very cases
            "chance_by_luck": chance_by_luck(
                c.known["daily_volatility_60"], sessions=cfg.score.horizon, stop=cfg.exits.stop
            ),
        }
        for c in cases
    }
    return desk


def judge(cases: Sequence[Case]) -> tuple[list[Case], list[Case]]:
    """(cases that choose the model, cases kept for the last look)."""
    return (
        [c for c in cases if c.session.year % 2 == 0],
        [c for c in cases if c.session.year % 2 == 1],
    )


# ------------------------------------------------------------------- answers
async def run_model(
    deps: AgentDeps,
    model: str,
    effort: Effort,
    cases: Sequence[Case],
    desk: Desk,
    starts: Mapping[str, float],
) -> dict[str, float]:
    """The start score moved by the agent's setup, by alias: it is worth its
    price only if this beats the start score alone. Failed batches are left out."""
    agents = deps.cfg.agents
    technical = agents.technical.model_copy(update={"model": model, "effort": effort})
    asked = agents.model_copy(update={"technical": technical, "chart_by_script": False})
    cfg = deps.cfg.model_copy(update={"agents": asked})
    mine = replace(deps, cfg=cfg)
    move = {"strong": cfg.method.points, "fair": 0.0, "weak": -cfg.method.points}

    async def one(batch: Sequence[Case]) -> dict[str, float]:
        cards = await technical_cards(
            mine,
            {c.alias: c.facts for c in batch},
            desk,
            closes={c.alias: c.closes for c in batch},
        )
        return {
            t: starts[t] + move[c.payload["setup"]] for t, c in cards.items() if c.status == "ok"
        }

    batches = [cases[i : i + BATCH] for i in range(0, len(cases), BATCH)]
    out: dict[str, float] = {}
    for part in await asyncio.gather(*map(one, batches)):
        out |= part
    return out


def _matrix(cases: Sequence[Case]) -> np.ndarray:
    names = sorted({k for c in cases for k in c.facts})
    x = pd.DataFrame([{k: c.facts.get(k) for k in names} for c in cases], dtype=float)
    return x.to_numpy()


def scripted_twin(cases: Sequence[Case]) -> dict[str, float]:
    """A ridge logistic regression on the same numbers, fitted for each year
    on earlier years only. An agent that cannot beat it adds nothing."""
    x, y = _matrix(cases), np.array([c.doubled for c in cases], dtype=float)
    years = np.array([c.session.year for c in cases])
    out: dict[str, float] = {}
    for year in sorted(set(years)):
        now, past = years == year, years < year
        p = np.full(int(now.sum()), BASE_RATE)
        if past.sum() >= _MIN_FIT and 0 < y[past].sum() < past.sum():
            mean, std = np.nanmean(x[past], axis=0), np.nanstd(x[past], axis=0)
            std[~(std > 0)] = 1.0

            def scaled(rows: np.ndarray, m: np.ndarray = mean, s: np.ndarray = std) -> np.ndarray:
                z = np.clip(np.nan_to_num((rows - m) / s), -4, 4)
                return np.column_stack([np.ones(len(z)), z])

            w = _fit(scaled(x[past]), y[past])
            p = 1 / (1 + np.exp(-scaled(x[now]) @ w))
        aliases = [c.alias for c, here in zip(cases, now, strict=True) if here]
        out |= dict(zip(aliases, map(float, p), strict=True))
    return out


def _fit(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    w = np.zeros(z.shape[1])
    penalty = np.eye(z.shape[1]) * _RIDGE
    penalty[0, 0] = 0.0
    for _ in range(50):
        p = 1 / (1 + np.exp(-z @ w))
        step = np.linalg.solve(
            z.T @ (z * (p * (1 - p))[:, None]) + penalty, z.T @ (y - p) - penalty @ w
        )
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


# ------------------------------------------------------------------- scoring
def _auc(p: np.ndarray, y: np.ndarray, year: np.ndarray) -> float:
    """Pairs are compared inside a year: nobody can know from the numbers that
    2020 was a good one."""
    wins = pairs = 0.0
    for k in np.unique(year):
        a, b = p[(year == k) & y], p[(year == k) & ~y]
        if len(a) and len(b):
            diff = a[:, None] - b[None, :]
            wins += (diff > 0).sum() + 0.5 * (diff == 0).sum()
            pairs += diff.size
    return float(wins / pairs) if pairs else float("nan")


def score_predictions(
    model: str,
    cases: Sequence[Case],
    predicted: Mapping[str, float],
    *,
    usd: float,
    seconds: float,
    seed: int = 0,
) -> ModelScore:
    have = [c for c in cases if c.alias in predicted]
    p = np.array([predicted[c.alias] for c in have])
    y = np.array([c.doubled for c in have], dtype=bool)
    year = np.array([c.session.year for c in have])
    month = np.array([c.session.year * 12 + c.session.month for c in have])
    groups = [np.flatnonzero(month == m) for m in np.unique(month)]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(_DRAWS):
        pick = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        draws.append(_auc(p[pick], y[pick], year[pick]))
    low, high = np.nanpercentile(draws, [5, 95])
    # Ties are broken by alias, which is random.
    top = np.argsort(-p, kind="stable")[: max(1, len(p) // 3)]
    rest = np.setdiff1d(np.arange(len(p)), top)
    return ModelScore(
        model=model,
        n=len(have),
        auc=_auc(p, y, year),
        low=float(low),
        high=float(high),
        brier=float(((p - y) ** 2).mean()),
        x2_top_third=float(y[top].mean()),
        x2_rest=float(y[rest].mean()),
        missing=len(cases) - len(have),
        usd=usd,
        seconds=seconds,
    )


def choose_model(scores: Sequence[ModelScore]) -> ModelScore | None:
    """The cheapest one that is not clearly worse than the best, among those
    that answered (almost) every case; None when no model did."""
    whole = [
        s
        for s in scores
        if np.isfinite([s.auc, s.low, s.high]).all() and s.missing <= 0.05 * (s.n + s.missing)
    ]
    if not whole:
        return None
    best = max(whole, key=lambda s: s.auc)
    return min((s for s in whole if s.high >= best.low), key=lambda s: (s.usd, -s.auc))


async def timed(
    deps: AgentDeps,
    model: str,
    effort: Effort,
    cases: Sequence[Case],
    desk: Desk,
    starts: Mapping[str, float],
) -> tuple[dict[str, float], float, float]:
    """(predictions, dollars, seconds) of one model over `cases`."""
    before, start = (
        deps.ledger.session_spent(deps.session, "llm", deps.records.namespace),
        (time.monotonic()),
    )
    predicted = await run_model(deps, model, effort, cases, desk, starts)
    after = deps.ledger.session_spent(deps.session, "llm", deps.records.namespace)
    return predicted, after - before, time.monotonic() - start
