"""What was missed, and how it comes back in (spec 2026-12-22 reasoning §7)."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from squeeze_hunter.config import TeamCfg, TeamMethodCfg
from squeeze_hunter.team.learning import (
    Learning,
    history_trial,
    looser,
    own_trial,
    try_limit,
    undo_failed,
)
from squeeze_hunter.team.method import Evidence
from squeeze_hunter.team.misses import Case, build_cases, outside_winners, reflect
from tests.team.helpers import make_bars, sessions
from tests.team.test_method import why
from tests.team.test_start import library

CFG = TeamCfg()
M = TeamMethodCfg()
D = sessions(400)


# ----------------------------------------------------------- following a stock
def card(day: int, ticker: str, action: str, stopped: list[str] | None = None) -> dict[str, Any]:
    e = asdict(Evidence(start=0.2, reason=why()))
    return {
        "session": D[day],
        "ticker": ticker,
        "action": action,
        "stopped_by": stopped or [],
        "evidence": e,
    }


def cases(
    bars: dict[str, pd.DataFrame],
    judged: list[dict[str, Any]] | None = None,
    through: int = 200,
    **more: Any,
) -> dict[str, Case]:
    seen = more.pop("seen", [(0, t) for t in bars])
    out = build_cases(
        pd.DataFrame([(D[i], t) for i, t in seen], columns=["session", "ticker"]),
        pd.DataFrame(
            judged or [], columns=["session", "ticker", "action", "stopped_by", "evidence"]
        ),
        more.pop("rules", {}),
        more.pop("blocked", {}),
        more.pop("filled", set()),
        bars,
        {},
        CFG,
        D[through],
    )
    return {c.ticker: c for c in out}


WINNER = make_bars([10.0] * 5 + [22.0] * 300)
LOSER = make_bars([10.0] * 5 + [6.0] * 300)
LATE = make_bars([10.0] * 5 + [6.0] * 5 + [25.0] * 300)
FLAT = make_bars([10.0] * 305)


def test_a_winner_we_skipped_is_missed_and_a_loser_dodged() -> None:
    bars = {"WIN": WINNER, "LOSE": LOSER, "LATE": LATE, "FLAT": FLAT}
    c = cases(bars, [card(0, t, "skip", ["no_route"]) for t in bars])
    assert {t: x.fate for t, x in c.items()} == {
        "WIN": "missed",
        "LOSE": "dodged",
        "LATE": "dodged",  # doubled after -30%: we would have been stopped out
        "FLAT": "faded",
    }
    assert (c["WIN"].decided_on, c["WIN"].stopped_by) == (D[5], ["no_route"])


def test_a_miss_is_known_the_day_it_doubles() -> None:
    c = cases({"WIN": WINNER, "FLAT": FLAT}, [card(0, "WIN", "skip", ["supply"])], through=10)
    assert (c["WIN"].fate, c["WIN"].finished) == ("missed", False)
    assert c["FLAT"].fate == "open"


def test_a_name_skipped_first_and_bought_later_was_not_missed() -> None:
    judged = [card(0, "WIN", "skip", ["no_route"]), card(2, "WIN", "buy")]
    c = cases({"WIN": WINNER}, judged, filled={(D[2], "WIN")}, seen=[(0, "WIN"), (2, "WIN")])
    assert (c["WIN"].bought, c["WIN"].stopped_by) == (True, [])


@pytest.mark.parametrize(
    ("judged", "more", "stopped"),
    [
        ([], {"rules": {D[0]: {"WIN": ["offering_filed"]}}}, ["offering_filed"]),
        ([], {}, ["not_judged"]),
        ([card(0, "WIN", "buy")], {"blocked": {D[0]: {"WIN": ["book_full"]}}}, ["book_full"]),
        ([card(0, "WIN", "buy")], {}, ["not_filled"]),
    ],
)
def test_every_miss_has_a_cause(
    judged: list[dict[str, Any]], more: dict[str, Any], stopped: list[str]
) -> None:
    assert cases({"WIN": WINNER}, judged, **more)["WIN"].stopped_by == stopped


def test_winners_and_losers_of_one_step_stand_side_by_side() -> None:
    bars = {f"W{i}": WINNER for i in range(2)} | {f"L{i}": LOSER for i in range(5)}
    judged = [card(0, t, "skip", ["no_route"]) for t in bars] + [card(0, "B", "buy")]
    c = cases(bars | {"B": WINNER}, judged, filled={(D[0], "B")})
    r = reflect(list(c.values()), {})
    assert (r.caught, r.succeeded) == (1, 3)
    s = r.steps["no_route"]
    assert (s.missed, s.dodged, s.finished, s.success) == (2, 5, 7, round(2 / 7, 3))
    assert r.alone["no_route"] == s


def test_winners_that_never_broke_out_are_counted_by_reason() -> None:
    row = {"session": D[0], "reason": "pool"}
    radar = pd.DataFrame(
        [
            row | {"ticker": "LOW", "si_pct": 0.12},
            row | {"ticker": "QUIET", "si_pct": 0.3},
            row | {"ticker": "SEEN", "si_pct": 0.3},
            row | {"ticker": "FLAT", "si_pct": 0.3},
        ]
    )
    bars = {"LOW": WINNER, "QUIET": WINNER, "SEEN": WINNER, "FLAT": FLAT}
    out = outside_winners(radar, ["SEEN"], bars, {}, CFG, D[200])
    assert out == {"short_interest_low": 1, "no_breakout": 1}


# --------------------------------------------------------------------- lessons
def test_lessons_go_to_their_agent_and_the_manager_and_lapse(tmp_path: Path) -> None:
    x = Learning(tmp_path)
    x.append("lesson", D[0], agent="catalyst", step="ignition", text="look at the forecast")
    x.append("lesson", D[1], agent="technical", step="shape", text="a base can be wide")
    assert x.lessons_for("catalyst", D[2], CFG) == ["[ignition] look at the forecast"]
    assert len(x.lessons_for("portfolio", D[2], CFG)) == 2
    assert x.lessons_for("social", D[2], CFG) == []
    assert x.lessons_for("catalyst", D[127], CFG) == []
    # Learned again, it lives on, and only once.
    x.append("lesson", D[120], agent="catalyst", step="ignition", text="look at the forecast")
    assert len(x.lessons_for("catalyst", D[127], CFG)) == 1


def test_only_the_newest_eight_lessons_are_read(tmp_path: Path) -> None:
    x = Learning(tmp_path)
    for i in range(12):
        x.append("lesson", D[i], agent="social", step="stage", text=f"n{i}")
    assert [t[-3:].strip() for t in x.lessons_for("social", D[12], CFG)][:2] == ["n11", "n10"]
    assert len(x.lessons_for("social", D[12], CFG)) == 8


# ---------------------------------------------------------------------- limits
@pytest.mark.parametrize(
    ("name", "asked", "given"),
    [
        ("min_probability", 0.09, 0.09),
        ("min_probability", 0.01, 0.08),  # a quarter at most, never under 8%
        ("min_probability", 0.16, None),  # stricter is not a learned change
        ("day_wild", 0.30, 0.30),
        ("day_wild", 0.90, 0.3375),
        ("max_against", 5, 2.0),
        ("need_route", 0, 0.0),
        ("need_route", 1, None),
        ("points", 0.1, None),  # not on the list
    ],
)
def test_a_proposal_is_made_safe(name: str, asked: float, given: float | None) -> None:
    assert looser(name, asked, M) == given


def own(i: int, *, won: bool, gain: float, **over: Any) -> Case:
    evidence = asdict(Evidence(start=0.09, reason=why(lasting="unclear"), **over))
    return Case(
        ticker=f"T{i}",
        session=D[i],
        bought=False,
        doubled=won,
        stopped_out=not won,
        finished=True,
        multiple=2.0 if won else 1.0,
        scripted_return=gain,
        decided_on=None,
        stopped_by=["low_probability"],
        evidence=evidence,
    )


def test_own_cases_decide_only_when_there_are_thirty_and_they_pay() -> None:
    paying = [own(i, won=i % 5 == 0, gain=1.2 if i % 5 == 0 else -0.2) for i in range(30)]
    t = own_trial(paying, M, "min_probability", 0.085, 0.14, CFG)
    assert (t.added, t.added_success, t.passed) == (30, 0.2, True)
    assert (t.caught_before, t.caught_after) == (0, 6)
    assert not own_trial(paying[:29], M, "min_probability", 0.085, 0.14, CFG).passed
    losing = [replace(c, scripted_return=-0.3) for c in paying]
    assert not own_trial(losing, M, "min_probability", 0.085, 0.14, CFG).passed
    unlucky = [replace(c, doubled=i == 0) for i, c in enumerate(paying)]
    assert not own_trial(unlucky, M, "min_probability", 0.085, 0.14, CFG).passed


def past(gain_on_quiet_days: float) -> pd.DataFrame:
    """Past cases whose quiet breakout days were good or bad."""
    lib = library(1500)
    quiet = lib["breakout_day_return"].between(0.07, 0.09)
    rng = np.random.default_rng(2)
    lib.loc[quiet, "doubled"] = rng.random(int(quiet.sum())) < (
        0.6 if gain_on_quiet_days > 0 else 0
    )
    lib.loc[quiet, "scripted"] = gain_on_quiet_days
    return lib.assign(above_average_20=0.45)


def test_a_limit_on_numbers_is_tested_on_the_past() -> None:
    m = M.model_copy(update={"min_probability": 0.05, "max_against": 0})
    good = history_trial(past(0.5), m, "day_quiet", 0.07)
    bad = history_trial(past(-0.3), m, "day_quiet", 0.07)
    assert good is not None
    assert bad is not None
    assert (good.source, good.passed, bad.passed) == ("history", True, False)
    assert good.added >= 20
    assert history_trial(past(0.5), m, "scarce_fee_pct", 8) is None  # the past has no fees


def test_an_adopted_limit_is_in_force_until_it_fails(tmp_path: Path) -> None:
    x = Learning(tmp_path)
    paying = [own(i, won=i % 5 == 0, gain=1.2 if i % 5 == 0 else -0.2) for i in range(30)]
    t = try_limit(x, "scarce_fee_pct", 8, paying, pd.DataFrame(), 0.14, CFG, D[100])
    assert t is not None
    assert not t.passed  # nothing was stopped by the fee
    assert x.method(M) == M
    t = try_limit(x, "min_probability", 0.085, paying, pd.DataFrame(), 0.14, CFG, D[100])
    assert t is not None
    assert t.passed
    assert x.method(M).min_probability == 0.085
    # One change at a time.
    assert try_limit(x, "max_against", 2, paying, pd.DataFrame(), 0.14, CFG, D[120]) is None

    bad = [
        replace(own(i, won=False, gain=-0.3), bought=True, session=D[101 + i]) for i in range(30)
    ]
    assert undo_failed(x, bad[:29], 0.14, CFG, D[300]) == []
    (undone,) = undo_failed(x, bad, 0.14, CFG, D[300])
    assert undone["limit"] == "min_probability"
    assert x.method(M) == M
    assert undo_failed(x, bad, 0.14, CFG, D[301]) == []


def test_an_untouched_ledger_changes_nothing(tmp_path: Path) -> None:
    x = Learning(tmp_path)
    assert (x.method(M), x.reviewed(), x.last("review")) == (M, set(), None)
