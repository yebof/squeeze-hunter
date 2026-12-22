"""Testing, adopting and undoing radar changes (spec 2026-12-22 §5.6)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.team.history import extend_pool_history, week_ends
from squeeze_hunter.team.improve import history_test, next_action, version_rates
from squeeze_hunter.team.radar import RadarCfg, load_radar
from squeeze_hunter.team.score import Rate, TooEarly
from tests.team.agent_helpers import REPO
from tests.team.helpers import make_bars, sessions
from tests.team.test_collect import finra

V1 = load_radar(REPO / "config" / "radar.yml")
CFG = TeamCfg()
COLUMNS = ["si_shares", "si_change", "days_to_cover", "volume_ratio", "near_high", "momentum_20"]
WEEKS = [date(2018, 1, 5) + timedelta(days=7 * i) for i in range(9 * 52)]


def weight(column: str, w: float) -> RadarCfg:
    return V1.model_copy(update={"version": 2, "weights": {**V1.weights, column: w}})


def market(seed: int, edge: dict[int, float] | None = None, names: int = 60) -> pd.DataFrame:
    """Weekly pools in which momentum_20 raises the chance to double by `edge`
    in the given years (all years when None gives a constant 0.0)."""
    rng = np.random.default_rng(seed)
    rows = []
    for day in WEEKS:
        x = rng.normal(size=(names, len(COLUMNS)))
        lift = (edge or {}).get(day.year, 0.0)
        p = np.clip(0.12 + lift * x[:, COLUMNS.index("momentum_20")], 0.01, 0.9)
        for i in range(names):
            rows.append(
                {
                    "session": day,
                    # a new name each half year, so that locks do not eat the sample
                    "ticker": f"T{i:02d}{(day - WEEKS[0]).days // 26}",
                    **dict(zip(COLUMNS, x[i], strict=True)),
                    "doubled": bool(rng.random() < p[i]),
                }
            )
    return pd.DataFrame(rows)


GOOD = market(1, dict.fromkeys(range(2018, 2027), 0.12))


def test_a_column_that_predicts_doubles_passes() -> None:
    r = history_test(V1, weight("momentum_20", 5), GOOD, trials_12m=1)
    assert r.passed
    assert r.x2_new > r.x2_old
    assert r.p_value < 0.05
    assert r.years_better >= r.years * 2 / 3


def test_noise_rarely_passes() -> None:
    passed = [
        history_test(V1, weight("momentum_20", 5), market(s), trials_12m=1).passed
        for s in range(10, 22)
    ]
    assert sum(passed) <= 2


def test_more_trials_make_the_bar_higher() -> None:
    r = history_test(V1, weight("momentum_20", 5), GOOD, trials_12m=10)
    assert r.alpha == pytest.approx(0.005)


def test_one_lucky_year_is_not_enough() -> None:
    lucky = market(3, {2020: 0.5})
    r = history_test(V1, weight("momentum_20", 5), lucky, trials_12m=1)
    assert r.x2_new > r.x2_old
    assert not r.passed


def test_a_harmful_change_fails() -> None:
    bad = market(4, dict.fromkeys(range(2018, 2027), -0.12))
    assert not history_test(V1, weight("momentum_20", 5), bad, trials_12m=1).passed


def test_the_same_radar_never_passes() -> None:
    r = history_test(V1, V1, GOOD, trials_12m=1)
    assert (r.passed, r.x2_new) == (False, r.x2_old)


# ------------------------------------------------------------------- history
def test_week_ends_are_the_last_sessions_of_each_week() -> None:
    days = week_ends(date(2026, 11, 20), date(2026, 12, 11))
    assert days == [date(2026, 11, 20), date(2026, 11, 27), date(2026, 12, 4), date(2026, 12, 11)]
    assert week_ends(date(2026, 4, 1), date(2026, 4, 10))[0] == date(2026, 4, 2)  # Good Friday


def _stored(tmp_path: Path, jump_at: int) -> ParquetCache:
    start = date(2026, 1, 5)
    cache = ParquetCache(root=tmp_path)
    n = 240
    closes = [10.0] * jump_at + [30.0] * (n - jump_at)
    cache.write_partition("bars", "NA", make_bars(closes, start=start))
    settled = date(2026, 3, 13)
    cache.write_partition(
        "short_interest", settled.isoformat(), finra(NA=0.2).assign(settlement=settled)
    )
    shares = pd.DataFrame(
        {"cik": [1], "name": ["NA Inc"], "end": [date(2026, 2, 1)], "shares": [10_000_000]}
    )
    cache.write_partition("shares", "2026Q1", shares)
    return cache


def test_pool_rows_carry_their_outcome_and_are_computed_once(tmp_path: Path) -> None:
    cache = _stored(tmp_path, jump_at=100)
    days = sessions(240, date(2026, 1, 5))
    t = extend_pool_history(cache, CFG, date(2026, 3, 27), days[-1])
    assert set(t.ticker) == {"NA"}
    before = t[t.session < days[98]]
    assert before.doubled.all()
    assert set(COLUMNS) <= set(t.columns)
    # Only sessions whose 126-session window is over are in the table.
    assert max(t.session) <= days[-1] - timedelta(days=180)
    again = extend_pool_history(cache, CFG, date(2026, 3, 27), days[-1])
    pd.testing.assert_frame_equal(again, t)


def test_the_outcome_never_looks_past_its_window(tmp_path: Path) -> None:
    # Tripling 130 sessions after the last pool week does not count.
    cache = _stored(tmp_path, jump_at=225)
    days = sessions(240, date(2026, 1, 5))
    t = extend_pool_history(cache, CFG, date(2026, 3, 27), days[-1])
    early = t[t.session <= days[90]]
    assert len(early) > 0
    assert not early.doubled.any()


def test_a_stock_whose_bars_stopped_is_not_stored_as_a_failure(tmp_path: Path) -> None:
    # Review finding: it was kept as "did not double" for ever.
    cache = _stored(tmp_path, jump_at=100)
    days = sessions(240, date(2026, 1, 5))
    whole = cache.read_partition("bars", "NA")
    cache.write_partition("bars", "NA", whole.iloc[:98])
    assert extend_pool_history(cache, CFG, date(2026, 3, 27), days[-1]).empty
    cache.write_partition("bars", "NA", whole)
    assert extend_pool_history(cache, CFG, date(2026, 3, 27), days[-1]).doubled.any()


# -------------------------------------------------------------------- action
def rate(x2: float, n: int = 40) -> Rate:
    return Rate(n, 0, 0, x2, 0.0, 0.0, 0.0, 1.0)


EARLY = TooEarly(29, 5, 0)


@pytest.mark.parametrize(
    ("on_trial", "queued", "mode", "allowed", "new", "old", "expected"),
    [
        (False, False, "auto", False, EARLY, EARLY, "none"),
        (False, True, "auto", False, EARLY, EARLY, "adopt"),  # nobody is asked
        (False, True, "approve", False, EARLY, EARLY, "wait"),
        (False, True, "approve", True, EARLY, EARLY, "adopt"),
        (True, True, "auto", False, EARLY, rate(0.1), "wait"),  # one trial at a time
        (True, False, "auto", False, rate(0.1), EARLY, "wait"),
        (True, False, "auto", False, rate(0.10), rate(0.20), "roll_back"),
        (True, False, "auto", False, rate(0.20), rate(0.10), "confirm"),
        (True, False, "auto", False, rate(0.20), rate(0.20), "confirm"),
    ],
)
def test_what_happens_next(
    on_trial: bool, queued: bool, mode: str, allowed: bool, new, old, expected: str
) -> None:
    assert (
        next_action(
            on_trial=on_trial, queued=queued, mode=mode, owner_allowed=allowed, new=new, old=old
        )
        == expected
    )


def test_both_versions_are_scored_over_the_same_nights() -> None:
    d = sessions(400)
    shadow = pd.DataFrame(
        [(d[i], v, f"{v}T{i}") for i in range(0, 200, 5) for v in (1, 2)],
        columns=["session", "version", "ticker"],
    )
    bars = {
        t: make_bars([10.0] * 400 if t.startswith("1") else [10.0] * 210 + [30.0] * 190)
        for t in shadow.ticker
    }
    new, old = version_rates(shadow, 2, 1, d[0], bars, {}, CFG, d[399])
    assert isinstance(new, Rate)
    assert isinstance(old, Rate)
    assert (new.n, old.n) == (40, 40)
    assert new.x2 > old.x2 == 0
    later, _ = version_rates(shadow, 2, 1, d[150], bars, {}, CFG, d[399])
    assert isinstance(later, TooEarly)
