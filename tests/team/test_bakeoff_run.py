"""`team bakeoff` from the stored library to its table, with a made-up client
(spec 2026-12-22 §5.3, reasoning §8). No test here reaches a provider."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from squeeze_hunter.config import Settings, TeamCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.llm.client import LLMRequest, LLMResponse, Usage
from squeeze_hunter.team import bakeoff, bakeoff_run
from squeeze_hunter.team.bakeoff import (
    Case,
    ModelScore,
    blind_cases,
    blind_desk,
    choose_model,
    run_model,
    score_predictions,
    scripted_twin,
)
from squeeze_hunter.team.bakeoff_run import run_bakeoff
from squeeze_hunter.team.desk import Desk
from squeeze_hunter.team.start import FACTS
from tests.team.agent_helpers import NOW, duty, make_deps, reply, sent, step, team_settings
from tests.team.helpers import make_bars, sessions

DAYS = sessions(1750, date(2018, 1, 2))
TICKERS = ("QQAA", "QQBB")
STEPS = ("volatility", "breakout_day", "follow_through", "extension", "shape")


def market() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(3)
    return {
        t: make_bars(
            [float(x) for x in 7 * np.exp(rng.normal(0, 0.04, len(DAYS)).cumsum() / 4)],
            start=DAYS[0],
        )
        for t in TICKERS
    }


BARS = market()


def library() -> pd.DataFrame:
    """One breakout every six sessions of seven years; a quarter succeeds."""
    rng = np.random.default_rng(5)
    at = [d for d in DAYS[80::6] if d.year <= 2024]
    rows = []
    for i, day in enumerate(at):
        ticker = TICKERS[i % 2]
        rows.append(
            {
                "ticker": ticker,
                "session": day,
                "daily_volatility_60": float(rng.uniform(0.02, 0.1)),
                "breakout_day_return": float(rng.uniform(0, 0.4)),
                "si_pct": float(rng.uniform(0.15, 0.4)),
                "as_traded_close": float(rng.uniform(2, 80)),
                "doubled": i % 4 == 0,
                "scripted": 1.0 if i % 4 == 0 else -0.2,
            }
        )
    return pd.DataFrame(rows)


LIBRARY = library()


@dataclass
class Analyst:
    """Likes every name with a rising month; bills by the model asked."""

    tokens: int = 50
    fail: Callable[[LLMRequest], Exception | None] = lambda _: None
    requests: list[LLMRequest] = field(default_factory=list)
    closed: int = 0

    async def create(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        error = self.fail(request)
        if error is not None:
            raise error
        calls = duty(request)
        if calls is not None:
            return calls
        facts = sent(request)["facts"]
        views = []
        for t in names_in(request):
            liked = "for" if facts[f"{t}.return_20"] > 0 else "against"
            views.append(
                {"ticker": t, **{s: step(liked) for s in STEPS}, "reason": "r", "cites": []}
            )
        out = reply({"names": views})
        return replace(out, model=request.model, usage=Usage(1000, self.tokens))

    async def aclose(self) -> None:
        self.closed += 1


def names_in(request: LLMRequest) -> list[str]:
    facts = sent(request)["facts"]
    return sorted({k.split(".")[0] for k in facts if re.match(r"X\d{4}\.", k)})


_DONE: dict[str, Any] = {}


def once(name: str, work: Callable[..., Any]) -> Callable[..., Any]:
    """Every run reads the same library, so its slow parts are worked out once."""

    def run_once(*args: Any) -> Any:
        if name not in _DONE:
            _DONE[name] = work(*args)
        return _DONE[name]

    return run_once


@pytest.fixture(autouse=True)
def _quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bakeoff, "_DRAWS", 100)
    # Twenty thousand walks a case take seconds, and test_start checks them.
    monkeypatch.setattr(bakeoff, "chance_by_luck", lambda *_, **__: 0.1)
    for name in ("blind_cases", "unseen_starts", "blind_desk", "scripted_twin"):
        monkeypatch.setattr(bakeoff_run, name, once(name, getattr(bakeoff, name)))


@pytest.fixture
def cache(tmp_path: Path) -> ParquetCache:
    c = ParquetCache(root=tmp_path)
    c.write_partition("case_library", "all", LIBRARY)
    for t, b in BARS.items():
        c.write_partition("bars", t, b)
    return c


@pytest.fixture
def analyst(monkeypatch: pytest.MonkeyPatch) -> Analyst:
    client = Analyst()

    def build(_: Settings) -> tuple[Analyst, Any]:
        return client, client.aclose

    monkeypatch.setattr(bakeoff_run, "build_client", build)
    return client


SOL, ASTRA = ("gpt-6.2-sol", "medium"), ("gpt-6.3-astra", "low")


async def run(
    cache: ParquetCache, *models: tuple[str, str], usd: float = 200.0, holdout: bool = False
) -> str:
    return await run_bakeoff(cache, team_settings(), models, usd, holdout, lambda: NOW)


def table(cache: ParquetCache) -> pd.DataFrame:
    (key,) = cache.list_partitions("bakeoff")
    return cache.read_partition("bakeoff", key)


def pairs_won(stored: pd.DataFrame, name: str) -> float:
    """How often a success stands above a failure of the same year."""
    won: list[float] = []
    for _, rows in stored.groupby(stored["session"].map(lambda d: d.year)):
        for a in rows.loc[rows["doubled"], name]:
            won += [(a > b) + 0.5 * (a == b) for b in rows.loc[~rows["doubled"], name]]
    return sum(won) / len(won)


def spent(cache: ParquetCache) -> float:
    """What the ledger on disk says: settled amounts, else the reservation."""
    total = 0.0
    for key in cache.list_partitions("budget"):
        rows = cache.read_partition("budget", key)
        total += sum(rows.groupby("reservation_id")["usd"].last().tolist())
    return total


# ------------------------------------------------------------- the whole run
async def test_models_are_compared_on_the_even_years_only(
    cache: ParquetCache, analyst: Analyst
) -> None:
    text = await run(cache, ASTRA, SOL)
    even = int(sum(d.year % 2 == 0 for d in LIBRARY["session"]))
    assert text.startswith(f"sim-bakeoff-20261215T001000: {even} cases, even years")
    stored = table(cache)
    assert {d.year % 2 for d in stored["session"]} == {0}
    assert len(stored) == even
    # Each model was asked about each of them once, and about nothing else.
    for model, _ in (ASTRA, SOL):
        first = [r for r in analyst.requests if r.model == model and len(r.messages) == 1]
        assert sorted(t for r in first for t in names_in(r)) == sorted(stored["alias"])
        # The shape of the chart goes along, without its price.
        assert all(
            sent(r)["facts"][f"{t}.weekly_closes"][-1] == 100 for r in first for t in names_in(r)
        )
        assert {r.effort for r in first} == {dict([ASTRA, SOL])[model]}
    # Both baselines stand beside the models, and the outcome is the library's.
    names = ["(scripted twin)", "(start score)", "gpt-6.3-astra:low", "gpt-6.2-sol:medium"]
    assert set(names) <= set(stored.columns)
    assert all(n in text for n in names)
    # The table prints the score of the answers that were stored under a name.
    printed = {k: float(v) for k, v in re.findall(r"^ *(.+?) +\d+ +(0\.\d+)", text, re.M)}
    assert printed == {n: pytest.approx(pairs_won(stored, n), abs=6e-4) for n in names}
    assert printed["(start score)"] != printed["(scripted twin)"]
    truth = LIBRARY.set_index("session")["doubled"]
    assert all(truth[s] == y for s, y in zip(stored["session"], stored["doubled"], strict=True))
    # Equal answers: the cheaper model is chosen, wherever it stands in the list.
    assert text.splitlines()[-1] == "chosen: gpt-6.2-sol:medium"
    assert analyst.closed == 1


async def test_the_last_look_scores_the_odd_years_and_chooses_nothing(
    cache: ParquetCache, analyst: Analyst
) -> None:
    text = await run(cache, SOL, holdout=True)
    assert "odd years" in text
    assert "chosen" not in text
    assert {d.year % 2 for d in table(cache)["session"]} == {1}
    # No name, date or outcome in anything the model was sent, tool results included.
    said = json.dumps([r.messages for r in analyst.requests])
    assert "all_breakouts_succeeded" in said
    assert not any(t in said for t in TICKERS)
    assert not re.search(r"20[12]\d-\d\d", said)
    assert "doubled" not in said


async def test_a_run_stops_at_its_price_and_still_reports(
    cache: ParquetCache, analyst: Analyst
) -> None:
    analyst.tokens = 5000  # $0.05 an answer
    text = await run(cache, SOL, usd=0.6)
    stored = table(cache)
    answered = stored["gpt-6.2-sol:medium"].notna().sum()
    assert 0 < answered < len(stored)
    assert 0 < spent(cache) <= 0.6
    assert text.splitlines()[-1] == "chosen: none, no model answered enough"
    assert analyst.closed == 1


async def test_a_run_without_money_asks_nobody(cache: ParquetCache, analyst: Analyst) -> None:
    text = await run(cache, SOL, usd=0.001)
    assert analyst.requests == []
    assert "(start score)" in text
    assert "chosen: gpt" not in text


async def test_the_connection_is_closed_when_a_bug_ends_the_run(
    cache: ParquetCache, analyst: Analyst
) -> None:
    analyst.fail = lambda _: AttributeError("bug")
    with pytest.raises(AttributeError):
        await run(cache, SOL)
    assert analyst.closed == 1


async def test_without_a_library_the_run_says_what_to_do(tmp_path: Path, analyst: Analyst) -> None:
    text = await run(ParquetCache(root=tmp_path / "new"), SOL)
    assert "team fit" in text
    assert analyst.requests == []


async def test_a_misspelt_effort_costs_nothing(cache: ParquetCache, analyst: Analyst) -> None:
    with pytest.raises(ValueError, match="unknown effort"):
        await run(cache, SOL, ("gpt-6.3-astra", "hihg"))
    assert analyst.requests == []


# ------------------------------------------------------ what the tools reveal
def test_the_blind_desk_holds_no_start_score_and_no_later_result() -> None:
    cases = blind_cases(LIBRARY, BARS)
    # What ended after 2022 is turned round; nobody asked in 2021 may notice.
    late = LIBRARY["session"] > date(2021, 6, 30)
    turned = LIBRARY.assign(doubled=LIBRARY["doubled"] ^ late)
    one, two = (blind_desk(cases, lib, TeamCfg()) for lib in (LIBRARY, turned))
    early = [c for c in cases if c.session <= date(2021, 12, 31)]
    seen = [one.get("similar_breakouts", c.alias) for c in early]
    assert seen == [two.get("similar_breakouts", c.alias) for c in early]
    last = [c for c in cases if c.session.year == 2024]
    changed = [
        one.get("similar_breakouts", c.alias) != two.get("similar_breakouts", c.alias) for c in last
    ]
    assert any(changed)
    assert all(one.get("start_probability", c.alias)["start_probability"] is None for c in cases)
    assert one.bars == {}  # `price_on` would give the date away


# ------------------------------------------------------------- the arithmetic
def case(alias: str, year: int, month: int, doubled: bool) -> Case:
    return Case(alias, date(year, month, 3), {}, doubled, dict.fromkeys(FACTS, 1.0))


def test_a_ranking_is_scored_inside_each_year() -> None:
    cases = [
        case("a", 2020, 1, True),
        case("b", 2020, 2, False),
        case("c", 2020, 3, False),
        case("d", 2022, 1, True),
        case("e", 2022, 2, False),
        case("f", 2022, 3, False),
        case("g", 2022, 4, True),
    ]
    p = {"a": 0.9, "b": 0.8, "c": 0.9, "d": 0.3, "e": 0.1, "f": 0.4}
    s = score_predictions("m", cases, p, usd=2.0, seconds=3.0)
    # 2020: one win, one tie. 2022: one win, one loss. Across the years d would
    # lose to b and c as well, which says nothing about the model.
    assert s.auc == pytest.approx((1 + 0.5 + 1 + 0) / 4)
    assert (s.n, s.missing) == (6, 1)  # g was not answered
    squares = [0.1**2, 0.8**2, 0.9**2, 0.7**2, 0.1**2, 0.4**2]
    assert s.brier == pytest.approx(sum(squares) / 6)
    assert (s.x2_top_third, s.x2_rest) == (0.5, 0.25)  # a and c against b, d, e, f


def test_cases_of_one_month_are_one_draw() -> None:
    # Breakouts of a month rise and fall together: resampled one by one they
    # would promise an interval that is too narrow.
    p = {"a": 0.9, "b": 0.5, "c": 0.1, "d": 0.6}
    together = [case(k, 2022, 3, k in "ac") for k in p]
    s = score_predictions("m", together, p, usd=0, seconds=0)
    assert (s.auc, s.low, s.high) == (0.5, 0.5, 0.5)
    apart = [case(k, 2022, 3 + i, k in "ac") for i, k in enumerate(p)]
    s = score_predictions("m", apart, p, usd=0, seconds=0)
    assert s.low < 0.5 < s.high


async def test_a_strong_setup_adds_three_points_and_a_weak_one_takes_them(tmp_path: Path) -> None:
    chart = {"daily_volatility_60": 0.04, "breakout_day_return": 0.2}
    cases = [
        Case("X0001", date(2022, 3, 3), chart | {"return_20": 0.1}, True),
        Case("X0002", date(2022, 3, 4), chart | {"return_20": -0.1}, False),
    ]
    starts = {"X0001": 0.2, "X0002": 0.3}
    deps = make_deps(tmp_path, Analyst())
    got = await run_model(deps, "gpt-6.2-sol", "medium", cases, Desk(), starts)
    assert got == {"X0001": pytest.approx(0.23), "X0002": pytest.approx(0.27)}


def test_the_twin_says_the_base_rate_until_it_has_forty_cases() -> None:
    def year(y: int, n: int) -> list[Case]:
        return [
            Case(f"{y}-{i}", date(y, 1 + i % 12, 3), {"return_20": i % 4 / 10}, i % 4 == 3)
            for i in range(n)
        ]

    twin = scripted_twin([*year(2019, 39), *year(2020, 1), *year(2021, 8)])
    assert {v for k, v in twin.items() if k < "2021"} == {0.14}
    assert twin["2021-3"] > 0.5 > twin["2021-0"]  # by now it knows that 0.3 succeeds


def model(name: str, *, auc: float, usd: float, n: int = 190, missing: int = 10) -> ModelScore:
    return ModelScore(name, n, auc, auc - 0.05, auc + 0.05, 0.13, 0.2, 0.1, missing, usd, 1.0)


def test_one_answer_in_twenty_may_be_missing() -> None:
    dear = model("dear", auc=0.60, usd=5, missing=0)
    enough = model("enough", auc=0.60, usd=1)  # 10 of 200
    few = model("few", auc=0.60, usd=0.5, n=189, missing=11)
    best = choose_model([dear, enough, few])
    assert best is not None
    assert best.model == "enough"


def test_clearly_worse_means_intervals_that_do_not_touch() -> None:
    best = model("best", auc=0.65, usd=5)  # from 0.60
    touching = replace(model("touching", auc=0.55, usd=1), high=best.low)
    below = replace(touching, model="below", high=best.low - 0.001, usd=0.5)
    chosen = choose_model([best, touching, below])
    assert chosen is not None
    assert chosen.model == "touching"
