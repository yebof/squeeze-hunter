"""The start score, pure luck and similar cases (spec 2026-12-22 reasoning §2)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from squeeze_hunter.team.start import (
    FACTS,
    chance_by_luck,
    fit,
    load_model,
    save_model,
    similar_cases,
)

GOOD = {
    "daily_volatility_60": 0.045,
    "breakout_day_return": 0.2,
    "si_pct": 0.21,
    "as_traded_close": 6.0,
}
CALM = {
    "daily_volatility_60": 0.02,
    "breakout_day_return": 0.03,
    "si_pct": 0.16,
    "as_traded_close": 60.0,
}


def library(n: int = 400) -> pd.DataFrame:
    """Made-up cases in which only a big day matters."""
    rng = np.random.default_rng(0)
    day = rng.uniform(0, 0.4, n)
    return pd.DataFrame(
        {
            "session": [date(2018, 1, 2) + timedelta(days=5 * i) for i in range(n)],
            "daily_volatility_60": rng.uniform(0.02, 0.1, n),
            "breakout_day_return": day,
            "si_pct": rng.uniform(0.15, 0.4, n),
            "as_traded_close": rng.uniform(2, 80, n),
            "doubled": rng.random(n) < np.where(day > 0.2, 0.3, 0.05),
            "scripted": rng.normal(0, 0.5, n),
        }
    )


def test_the_shipped_score_knows_the_630_cases() -> None:
    m = load_model(Path("/nowhere"))
    assert (m.cases, round(m.base, 2)) == (630, 0.14)
    good, calm = m.probability(GOOD), m.probability(CALM)
    assert good is not None
    assert calm is not None
    assert good > 0.25
    assert calm < 0.03


def test_an_unknown_fact_gives_no_score() -> None:
    m = load_model(Path("/nowhere"))
    assert m.probability(GOOD | {"si_pct": None}) is None
    assert m.probability({}) is None


def test_the_fit_finds_what_mattered(tmp_path: Path) -> None:
    m = fit(library())
    assert m.weights["breakout_day_return"][3] > 0.3 > m.weights["breakout_day_return"][0]
    assert all(abs(w) < 0.5 for w in m.weights["as_traded_close"])
    save_model(m, tmp_path / "start_model.json")
    assert load_model(tmp_path) == m


def test_too_few_cases_are_refused() -> None:
    with pytest.raises(ValueError, match="too few"):
        fit(library(100))


@pytest.mark.parametrize(
    ("volatility", "low", "high"), [(0.02, 0, 0.005), (0.045, 0.08, 0.13), (0.12, 0.2, 0.24)]
)
def test_luck_alone_doubles_a_wild_stock_and_never_a_calm_one(
    volatility: float, low: float, high: float
) -> None:
    p = chance_by_luck(volatility, sessions=126, stop=0.30)
    assert p is not None
    assert low <= p <= high  # with endless time it would be 0.3 / 1.3 = 23%


def test_luck_needs_a_volatility() -> None:
    assert chance_by_luck(None, sessions=126, stop=0.3) is None


def test_similar_cases_are_finished_and_near() -> None:
    lib = library()
    lib.loc[lib["breakout_day_return"] > 0.2, "doubled"] = True
    lib.loc[lib["breakout_day_return"] <= 0.2, "doubled"] = False
    facts = {k: float(lib[k].median()) for k in FACTS} | {"breakout_day_return": 0.38}
    out = similar_cases(lib, facts, date(2030, 1, 2))
    assert out is not None
    assert (out["cases"], out["succeeded"]) == (60, 1.0)
    assert out["range_90"][0] < 1
    # Two years in, there are not enough cases whose end was known.
    assert similar_cases(lib, facts, date(2020, 6, 1)) is None
    assert similar_cases(pd.DataFrame(), facts, date(2030, 1, 2)) is None
