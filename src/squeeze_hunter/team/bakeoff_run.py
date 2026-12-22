"""Runs the blinded model comparison with real calls (`team bakeoff`)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import astuple, fields
from datetime import datetime, timedelta
from typing import get_args

import pandas as pd

from squeeze_hunter.budget.evaluation import RunCappedLedger
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.records import RecordStore
from squeeze_hunter.team.agents.call import AgentDeps
from squeeze_hunter.team.backfill import study_inputs
from squeeze_hunter.team.bakeoff import (
    Effort,
    ModelScore,
    blind_cases,
    choose_model,
    judge,
    score_predictions,
    scripted_twin,
    timed,
)
from squeeze_hunter.team.clock import last_completed_session
from squeeze_hunter.team.live import build_client
from squeeze_hunter.team.study import PRODUCTION, run_study


def _effort(text: str) -> Effort:
    for value in get_args(Effort):
        if value == text:
            return value
    raise ValueError(f"unknown effort {text!r}")


async def run_bakeoff(
    cache: ParquetCache,
    settings: Settings,
    models: Sequence[tuple[str, str]],
    max_usd: float,
    holdout: bool,
    clock: Callable[[], datetime],
) -> str:
    bars, si = study_inputs(cache)
    newest = max(b["session"].iloc[-1] for b in bars.values())
    history = run_study(
        bars, si, settings.team, PRODUCTION, still_trading=newest - timedelta(days=20)
    ).cases
    cases = blind_cases(history, bars)
    twin = scripted_twin(cases)
    select, kept = judge(cases)
    scored = kept if holdout else select
    now = clock()
    run_id = f"sim-bakeoff-{now:%Y%m%dT%H%M%S}"
    ledger = RunCappedLedger(cache.root, settings.budget, clock=clock, max_usd=max_usd)
    llm, close = build_client(settings)
    deps = AgentDeps(
        client=llm,
        ledger=ledger,
        records=RecordStore(cache, run_id),
        session=last_completed_session(now),
        run_id=run_id,
        cfg=settings.team,
    )
    scores: list[ModelScore] = [
        score_predictions("(scripted twin)", scored, twin, usd=0, seconds=0)
    ]
    answers = {"(scripted twin)": twin}
    try:
        for model, effort in models:
            predicted, usd, seconds = await timed(deps, model, _effort(effort), scored)
            name = f"{model}:{effort}"
            answers[name] = predicted
            if predicted:
                scores.append(score_predictions(name, scored, predicted, usd=usd, seconds=seconds))
    finally:
        if close is not None:
            await close()
    table = pd.DataFrame(
        [
            {
                "alias": c.alias,
                "session": c.session,
                "doubled": c.doubled,
                **{n: a.get(c.alias) for n, a in answers.items()},
            }
            for c in scored
        ]
    )
    cache.write_partition("bakeoff", run_id, table)
    text = pd.DataFrame(map(astuple, scores), columns=[f.name for f in fields(ModelScore)])
    lines = [f"{run_id}: {len(scored)} cases, {'odd' if holdout else 'even'} years"]
    # The technical prompt quotes success rates by volatility from these cases.
    lines.append("models can be compared with each other only, not with the twin or a coin")
    lines.append(text.round(3).to_string(index=False))
    agents = scores[1:]
    if agents and not holdout:
        best = choose_model(agents)
        lines.append(f"chosen: {best.model}" if best else "chosen: none, no model answered enough")
    return "\n".join(lines)
