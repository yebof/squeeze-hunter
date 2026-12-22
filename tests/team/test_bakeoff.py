"""Comparing models on blinded breakouts (plan phase 2, task 4b)."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from squeeze_hunter.budget.evaluation import RunCappedLedger
from squeeze_hunter.config import TeamCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.llm.client import LLMRequest, LLMResponse
from squeeze_hunter.records import RecordStore
from squeeze_hunter.team.agents.technical.facts import technical_facts
from squeeze_hunter.team.bakeoff import (
    Case,
    ModelScore,
    blind_cases,
    choose_model,
    judge,
    run_model,
    score_predictions,
    scripted_twin,
    unseen_starts,
)
from squeeze_hunter.team.desk import Desk
from squeeze_hunter.team.start import FACTS, fit
from squeeze_hunter.team.study import COMPAT, run_study
from tests.team.agent_helpers import NOW, duty, make_deps, reply, sent, step, team_settings
from tests.team.synthetic import synthetic_market
from tests.team.test_start import library

CFG = TeamCfg()


def history() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    bars, si = synthetic_market()
    cases = run_study(bars, si, CFG, COMPAT, still_trading=date(2023, 10, 1)).cases
    facts = [technical_facts(bars[c.ticker], c.session, c.session) for c in cases.itertuples()]
    known = pd.DataFrame(facts)[["daily_volatility_60", "breakout_day_return"]]
    return cases.assign(doubled=cases["multiple"] >= 2, as_traded_close=9.0).join(known), bars


def made_up(n: int, signal: float, seed: int = 0) -> list[Case]:
    """Cases whose fact `return_20` predicts a double with strength `signal`."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        x = float(rng.normal())
        p = 1 / (1 + np.exp(1.7 - signal * x))
        out.append(
            Case(
                f"X{i:04d}",
                date(2018 + i % 8, 1 + i % 12, 3),
                {"return_20": round(x, 4), "short_interest_pct": 0.2},
                bool(rng.random() < p),
            )
        )
    return out


def test_cases_carry_no_name_date_or_price() -> None:
    cases, bars = history()
    blind = blind_cases(cases, bars, seed=0)
    assert len(blind) == len(cases)
    text = json.dumps([{c.alias: c.facts} for c in blind])
    assert all(re.fullmatch(r"X\d{4}", c.alias) for c in blind)
    assert not any(t in text for t in bars)
    assert not re.search(r"20[12]\d-\d\d", text)
    prices = {round(float(p), 4) for b in bars.values() for p in b.close}
    values = {v for c in blind for v in c.facts.values() if isinstance(v, float) and v > 5}
    assert not values & prices
    assert [c.session for c in blind] != sorted(c.session for c in blind)  # shuffled


def test_facts_come_from_the_technical_agent_plus_short_interest() -> None:
    cases, bars = history()
    c = blind_cases(cases, bars, seed=0)[0]
    assert {"return_20", "breakout_volume_ratio", "short_interest_pct"} <= set(c.facts)
    assert c.facts["sessions_since_breakout"] == 0


class Echo:
    """Answers with p = a function of the fact, and records batches."""

    def __init__(self, fail_from: int = 999) -> None:
        self.batches: list[list[str]] = []
        self.models: list[str] = []
        self.fail_from = fail_from

    async def create(self, request: LLMRequest) -> LLMResponse:
        if len(self.batches) >= self.fail_from:
            raise TimeoutError
        calls = duty(request)
        if calls is not None:
            return calls
        facts = sent(request)["facts"]
        names = list(
            dict.fromkeys(k.split(".")[0] for k in facts if "." in k and "limits." not in k)
        )
        self.batches.append(names)
        self.models.append(request.model)
        steps = ("volatility", "breakout_day", "follow_through", "extension", "shape")
        views = []
        for n in names:
            liked = "for" if facts[f"{n}.return_20"] > 0 else "against"
            views.append(
                {"ticker": n, **{k: step(liked) for k in steps}, "reason": "x", "cites": []}
            )
        return reply({"names": views})


async def ask(d: Any, model: str, effort: Any, cases: list[Case]) -> dict[str, float]:
    return await run_model(d, model, effort, cases, Desk(), {c.alias: 0.14 for c in cases})


def rich(tmp_path: Path, client: Any) -> Any:
    return make_deps(tmp_path, client, usd_per_session=500.0, usd_per_month=500.0)


async def test_every_model_sees_the_same_cases_in_the_same_batches(tmp_path: Path) -> None:
    cases = made_up(25, 1.0)
    a, b = Echo(), Echo()
    await ask(rich(tmp_path / "a", a), "gpt-6.2-sol", "medium", cases)
    await ask(rich(tmp_path / "b", b), "gpt-6.3-astra", "low", cases)
    assert sorted(a.batches) == sorted(b.batches)
    assert sorted(map(len, a.batches)) == [5, 10, 10]
    assert set(b.models) == {"gpt-6.3-astra"}


async def test_failed_batches_are_missing_not_guessed(tmp_path: Path) -> None:
    cases = made_up(30, 1.0)
    p = await ask(rich(tmp_path, Echo(fail_from=2)), "gpt-6.2-sol", "medium", cases)
    assert len(p) == 20


def test_a_better_forecaster_scores_higher() -> None:
    cases = made_up(400, 2.0)
    good = {c.alias: 0.5 + 0.1 * float(c.facts["return_20"] or 0) for c in cases}
    rng = np.random.default_rng(1)
    noise = {c.alias: float(rng.random()) for c in cases}
    a = score_predictions("good", cases, good, usd=1.0, seconds=1.0)
    b = score_predictions("noise", cases, noise, usd=1.0, seconds=1.0)
    assert a.auc > 0.75 > b.auc
    assert a.low < a.auc < a.high
    assert a.x2_top_third > a.x2_rest
    assert b.low < 0.5 < b.high


def test_the_twin_never_sees_a_later_year() -> None:
    cases = made_up(400, 2.0)
    p = scripted_twin(cases)
    changed = [
        c if c.session.year < 2024 else Case(c.alias, c.session, c.facts, not c.doubled)
        for c in cases
    ]
    q = scripted_twin(changed)
    early = [c.alias for c in cases if c.session.year <= 2024]
    assert [p[a] for a in early] == [q[a] for a in early]
    assert score_predictions("twin", cases, p, usd=0, seconds=0).auc > 0.7


def test_odd_years_are_not_scored_during_selection() -> None:
    select, hold = judge(made_up(200, 1.0))
    assert {c.session.year % 2 for c in select} == {0}
    assert {c.session.year % 2 for c in hold} == {1}


def score(model: str, auc: float, half: float, usd: float) -> ModelScore:
    return ModelScore(model, 200, auc, auc - half, auc + half, 0.13, 0.2, 0.1, 0, usd, 1.0)


def test_a_model_that_hardly_answered_cannot_win() -> None:
    full = score("full", 0.62, 0.05, 4)
    few = replace(score("few", 0.60, 0.30, 0.3), n=20, missing=170)
    empty = replace(score("empty", float("nan"), 0.1, 0.1), n=5, missing=185)
    best = choose_model([empty, few, full])
    assert best is not None
    assert best.model == "full"
    assert choose_model([few, empty]) is None


@pytest.mark.parametrize(
    ("scores", "best"),
    [
        ([score("cheap", 0.60, 0.05, 1), score("dear", 0.63, 0.05, 5)], "cheap"),
        ([score("cheap", 0.50, 0.03, 1), score("dear", 0.63, 0.03, 5)], "dear"),
    ],
)
def test_the_cheapest_model_that_is_not_clearly_worse_wins(
    scores: list[ModelScore], best: str
) -> None:
    chosen = choose_model(scores)
    assert chosen is not None
    assert chosen.model == best


async def test_the_run_stops_at_its_dollar_cap(tmp_path: Path) -> None:
    client = Echo()
    d = make_deps(tmp_path, client)
    ledger = RunCappedLedger(tmp_path, team_settings().budget, clock=lambda: NOW, max_usd=0.2)
    d = replace(d, ledger=ledger, records=RecordStore(ParquetCache(root=tmp_path), "sim-bake"))
    p = await ask(d, "gpt-6.2-sol", "medium", made_up(200, 1.0))
    assert 0 < len(p) < 200
    assert ledger.run_usd <= 0.2
    assert ledger.grant_remaining() < 300  # evaluation money, not the daily cap


def test_a_case_is_never_scored_by_a_model_that_saw_its_year() -> None:
    lib = library(500)
    cases = [
        Case(f"X{i}", r["session"], {}, bool(r["doubled"]), {k: float(r[k]) for k in FACTS})
        for i, r in enumerate(lib.to_dict("records"))
    ]
    starts = unseen_starts(cases)
    year = lib["session"].map(lambda d: d.year)
    own = fit(lib[year != 2019])
    one = next(c for c in cases if c.session.year == 2019)
    assert starts[one.alias] == own.probability(one.known)


async def test_the_answer_is_the_start_score_moved_by_the_setup(tmp_path: Path) -> None:
    cases = made_up(10, 1.0)
    p = await ask(rich(tmp_path, Echo()), "gpt-6.2-sol", "medium", cases)
    assert {round(v, 2) for v in p.values()} <= {0.17, 0.14, 0.11}
