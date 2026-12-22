"""The one exit rule set used by the study, the book and the score (spec §5.4)."""

from __future__ import annotations

import pickle
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from squeeze_hunter.config import TeamCfg, TeamExitCfg
from squeeze_hunter.team.exits import ExitResult, best_multiple, net_return, run_exit
from tests.team.helpers import make_bars

WIDE = TeamCfg().exits
# The rules of the first system; the study compared both.
OLD = TeamExitCfg(stop=0.12, trail=0.20, trail_arm=0.0, max_sessions=21)
STUDY = Path("/home/yebo/squeeze-study/bars.pkl")


def test_gap_through_the_stop_fills_at_the_open() -> None:
    b = make_bars([10, 5], opens=[10, 6], lows=[10, 5])
    assert run_exit(b, b.session[0], WIDE) == ExitResult(b.session[1], 6.0, "stop", 2)


def test_stop_inside_the_day_fills_at_its_level_even_on_the_entry_day() -> None:
    b = make_bars([9], opens=[10], lows=[6.5])
    assert run_exit(b, b.session[0], WIDE) == ExitResult(b.session[0], 7.0, "stop", 1)


def test_trail_is_not_armed_at_exactly_plus_50_percent() -> None:
    b = make_bars([15, 8], opens=[10, 9], lows=[10, 8])
    assert run_exit(b, b.session[0], WIDE) is None


def test_trail_uses_the_previous_closes_not_todays() -> None:
    b = make_bars([10, 20, 13], opens=[10, 11, 13], lows=[10, 11, 12])
    assert run_exit(b.iloc[:2], b.session[0], WIDE) is None  # day 2 does not trail its own close
    assert run_exit(b, b.session[0], WIDE) == ExitResult(b.session[2], 12.0, "trail", 3)


def test_old_trail_works_as_soon_as_the_peak_is_above_entry() -> None:
    b = make_bars([11, 9.5], opens=[10, 10], lows=[10, 8.8])
    assert run_exit(b, b.session[0], OLD) == ExitResult(b.session[1], 8.8, "stop", 2)
    b = make_bars([12, 9.7], opens=[10, 10], lows=[10, 9.6])
    assert run_exit(b, b.session[0], OLD) == ExitResult(
        b.session[1], pytest.approx(9.6), "trail", 2
    )


def test_time_exit_is_the_close_of_the_last_allowed_session() -> None:
    b = make_bars([10.0] * 125 + [11.0, 99.0])
    assert run_exit(b, b.session[0], WIDE) == ExitResult(b.session[125], 11.0, "time", 126)
    assert run_exit(b.iloc[:125], b.session[0], WIDE) is None


def test_net_return_charges_one_round_trip() -> None:
    assert net_return(10, 20, 0.01) == pytest.approx(0.99)


@pytest.mark.skipif(not STUDY.exists(), reason="the study's price data is not in the repository")
def test_wide_and_old_rules_match_the_study_on_gme() -> None:
    raw = pickle.loads(STUDY.read_bytes())["GME"]
    b = pd.DataFrame(
        {
            "session": [t.date() for t in raw.index],
            **{k.lower(): raw[k].to_numpy(float) for k in ("Open", "High", "Low", "Close")},
        }
    )
    entry = date(2020, 9, 1)
    opened = float(b.loc[b.session == entry, "open"].iloc[0])
    wide, old = run_exit(b, entry, WIDE), run_exit(b, entry, OLD)
    assert wide is not None
    assert old is not None
    assert net_return(opened, wide.price, 0.01) == pytest.approx(27.55, abs=0.01)
    assert net_return(opened, old.price, 0.01) == pytest.approx(-0.13, abs=0.001)


# --------------------------------------------------------------- did it double
def held(closes: list[float], lows: list[float] | None = None) -> pd.DataFrame:
    return make_bars(closes, opens=[10.0, *closes[1:]], lows=lows)


def test_a_double_before_the_stop_is_a_success_whatever_follows() -> None:
    assert best_multiple(held([10, 21, 5]), 0.30) == pytest.approx(2.1)


def test_a_stock_that_fell_to_the_stop_first_did_not_succeed() -> None:
    # Logic review 2026-12-22: 17 of 105 doublers had been sold at -30% before.
    assert best_multiple(held([10, 12, 6.9, 30]), 0.30) == pytest.approx(1.2)


def test_the_low_of_a_day_counts_before_its_close() -> None:
    assert best_multiple(held([10, 25], lows=[10, 7.0]), 0.30) == pytest.approx(1.0)


def test_a_stop_on_the_first_day_leaves_nothing() -> None:
    assert best_multiple(held([25], lows=[6.0]), 0.30) == pytest.approx(0.7)
