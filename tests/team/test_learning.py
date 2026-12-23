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
    retry_waiting,
    try_limit,
    undo_failed,
    waiting,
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
        cancelled=more.pop("cancelled", ()),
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


def test_a_name_refused_first_and_bought_the_next_evening_was_not_missed() -> None:
    # Review finding: only the first evening's order was looked at.
    judged = [card(0, "WIN", "buy"), card(1, "WIN", "buy")]
    c = cases(
        {"WIN": WINNER},
        judged,
        blocked={D[0]: {"WIN": ["daily_limit"]}},
        filled={(D[1], "WIN")},
        seen=[(0, "WIN"), (1, "WIN")],
    )
    assert (c["WIN"].bought, c["WIN"].doubled, c["WIN"].stopped_by) == (True, True, [])


def test_a_purchase_after_the_double_caught_nothing() -> None:
    # Review finding: bought at 22 after the rise from 10, it counted as caught.
    late = make_bars([10.0] * 3 + [22.0] * 3 + [13.0] * 300)
    judged = [card(0, "X", "skip", ["no_route"]), card(4, "X", "buy")]
    c = cases({"X": late}, judged, filled={(D[4], "X")}, seen=[(0, "X"), (4, "X")])
    assert (c["X"].bought, c["X"].fate, c["X"].stopped_by) == (False, "missed", ["no_route"])


def test_a_purchase_is_judged_from_its_own_price() -> None:
    bars = make_bars([10.0] * 3 + [15.0] * 3 + [21.0] * 300)
    judged = [card(0, "X", "skip", ["no_route"]), card(3, "X", "buy")]
    c = cases({"X": bars}, judged, filled={(D[3], "X")}, seen=[(0, "X"), (3, "X")])
    assert (c["X"].bought, c["X"].doubled, c["X"].multiple) == (True, False, 1.4)


def test_a_buy_the_owner_stopped_is_theirs() -> None:
    c = cases({"WIN": WINNER}, [card(0, "WIN", "buy")], cancelled={(D[0], "WIN")})
    assert c["WIN"].stopped_by == ["owner"]


def test_winners_and_losers_of_one_step_stand_side_by_side() -> None:
    bars = {f"W{i}": WINNER for i in range(2)} | {f"L{i}": LOSER for i in range(5)}
    judged = [card(0, t, "skip", ["no_route"]) for t in bars] + [card(0, "B", "buy")]
    c = cases(bars | {"B": WINNER}, judged, filled={(D[0], "B")})
    r = reflect(list(c.values()), {})
    assert (r.caught, r.succeeded) == (1, 3)
    s = r.steps["no_route"]
    assert (s.missed, s.dodged, s.finished, s.success) == (2, 5, 7, round(2 / 7, 3))
    assert r.alone["no_route"] == s


def test_a_winner_the_owner_cancelled_does_not_lower_the_catch_rate() -> None:
    # Audit 2026-12-23: every veto of a later winner made the team look too strict.
    judged = [card(0, "WIN", "buy"), card(0, "B", "buy")]
    c = cases({"WIN": WINNER, "B": WINNER}, judged, cancelled={(D[0], "WIN")}, filled={(D[0], "B")})
    r = reflect(list(c.values()), {})
    assert (r.caught, r.succeeded) == (1, 1)
    assert r.steps["owner"].missed == 1  # their own decision keeps its record


def test_a_group_stopped_by_one_step_alone_is_followed_from_its_first_case() -> None:
    c = cases({"FLAT": FLAT}, [card(0, "FLAT", "skip", ["no_route"])], through=10)
    r = reflect(list(c.values()), {})
    assert (r.alone["no_route"].finished, r.alone["no_route"].success) == (0, None)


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
    x.append("lesson", D[1], agent="social", step="stage", text="talk can be early")
    assert x.lessons_for("catalyst", D[2], CFG) == ["[ignition] look at the forecast"]
    assert len(x.lessons_for("portfolio", D[2], CFG)) == 2
    assert x.lessons_for("social", D[2], CFG) == ["[stage] talk can be early"]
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


def paying(n: int = 30, **over: Any) -> list[Case]:
    return [own(i, won=i % 5 == 0, gain=1.2 if i % 5 == 0 else -0.2, **over) for i in range(n)]


def test_own_cases_decide_only_when_there_are_thirty_and_they_pay() -> None:
    t = own_trial(paying(), M, "min_probability", 0.085, 0.14, CFG)
    assert (t.added, t.added_success, t.enough, t.passed) == (30, 0.2, True, True)
    assert (t.caught_before, t.caught_after) == (0, 6)
    few = own_trial(paying(29), M, "min_probability", 0.085, 0.14, CFG)
    assert (few.enough, few.passed) == (False, False)
    losing = [replace(c, scripted_return=-0.3) for c in paying()]
    assert not own_trial(losing, M, "min_probability", 0.085, 0.14, CFG).passed
    unlucky = [replace(c, doubled=i == 0) for i, c in enumerate(paying())]
    assert not own_trial(unlucky, M, "min_probability", 0.085, 0.14, CFG).passed


def test_thirty_cases_stopped_by_the_step_and_ten_added_are_enough() -> None:
    # Review finding: thirty inside the narrow band between two limits take years.
    def stopped(i: int, fee: float) -> Case:
        silent = asdict(Evidence(start=0.2, reason=why(cause="unexplained"), fee_pct=fee))
        won = i % 3 == 0
        base = own(i, won=won, gain=1.0 if won else -0.3)
        return replace(base, stopped_by=["no_route"], evidence=silent)

    cases_ = [stopped(i, 8.0 if i < 10 else 1.0) for i in range(30)]
    t = own_trial(cases_, M, "scarce_fee_pct", 7.5, 0.14, CFG)
    assert (t.added, t.enough, t.passed) == (10, True, True)
    assert not own_trial(cases_[1:], M, "scarce_fee_pct", 7.5, 0.14, CFG).enough


def short_of_cash(i: int, stopped: list[str], **over: Any) -> Case:
    """Ten months of cash: a limit of nine lets it in."""
    money = {"months_of_cash": 10.0}
    evidence = asdict(Evidence(start=0.16, reason=why(lasting="unclear"), money=money, **over))
    won = i % 3 == 0
    base = own(i, won=won, gain=1.0 if won else -0.3)
    return replace(base, stopped_by=stopped, evidence=evidence)


@pytest.mark.parametrize(
    ("stopped", "counts"),
    [
        (["supply", "room"], True),
        (["supply", "room", "low_probability"], True),
        (["low_probability"], True),
        (["supply", "room", "demand"], False),  # one step too many without it
        (["no_route", "supply", "room"], False),
        (["capped", "supply", "room"], False),
        (["supply", "book_full"], False),
    ],
)
def test_a_cash_limit_is_judged_by_the_pairs_it_belongs_to(
    stopped: list[str], counts: bool
) -> None:
    # Audit 2026-12-23: a step is named only beside another one, so "stopped by
    # supply alone" never happened and the best evidence did not count.
    pairs = [short_of_cash(i, stopped, stricter={"room": "against"}) for i in range(30)]
    t = own_trial(pairs, M, "cash_low_months", 9, 0.14, CFG)
    assert (t.added, t.caught_before, t.caught_after) == (30, 0, 10)
    assert (t.enough, t.passed) == (counts, counts)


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


def test_a_change_to_a_limit_that_is_gone_stops_nothing(tmp_path: Path) -> None:
    x = Learning(tmp_path)
    x.append("adopted", D[100], limit="cash_ok_months", value=18.0, before=24.0)
    assert x.method(M) == M


def test_an_adopted_limit_is_in_force_until_it_fails(tmp_path: Path) -> None:
    x = Learning(tmp_path)
    none = pd.DataFrame()
    t = try_limit(x, "mention_jump", 2.5, paying(), none, 0.14, CFG, D[100])
    assert t is not None
    assert not t.passed  # nothing was stopped for want of talk
    assert x.method(M) == M
    t = try_limit(x, "max_against", 2, paying(), none, 0.14, CFG, D[100])
    assert t is not None
    assert not t.passed
    x.append("adopted", D[100], limit="min_probability", value=0.085, before=0.1)
    assert x.method(M).min_probability == 0.085
    # One change at a time.
    assert try_limit(x, "max_against", 2, paying(), none, 0.14, CFG, D[120]) is None

    bad = [
        replace(own(i, won=False, gain=-0.3), bought=True, session=D[101 + i]) for i in range(30)
    ]
    assert undo_failed(x, bad[:29], 0.14, CFG, D[300]) == []
    (undone,) = undo_failed(x, bad, 0.14, CFG, D[300])
    assert undone["limit"] == "min_probability"
    assert x.method(M) == M
    assert undo_failed(x, bad, 0.14, CFG, D[301]) == []


def test_a_proposal_waits_for_cases_and_is_not_forgotten(tmp_path: Path) -> None:
    # Review finding: with too few cases it was refused for good.
    def tight(n: int) -> list[Case]:
        out = []
        for c in paying(n):
            silent = asdict(Evidence(start=0.2, reason=why(cause="unexplained"), fee_pct=8.0))
            out.append(replace(c, stopped_by=["no_route"], evidence=silent))
        return out

    x = Learning(tmp_path)
    none = pd.DataFrame()
    x.append("proposed", D[50], limit="scarce_fee_pct", value=7.5)
    x.append("adopted", D[45], limit="max_against", value=2, before=1)  # a change is young
    assert retry_waiting(x, tight(12), none, 0.14, CFG, D[51]) == []
    (first,) = retry_waiting(x, tight(12), none, 0.14, CFG, D[70])
    assert (first.enough, first.added) == (False, 12)
    assert retry_waiting(x, tight(21), none, 0.14, CFG, D[71]) == []  # not every evening
    assert waiting(x) == [("scarce_fee_pct", 7.5, 12)]
    (second,) = retry_waiting(x, tight(30), none, 0.14, CFG, D[90])
    assert second.passed
    assert x.method(M).scarce_fee_pct == 7.5
    assert waiting(x) == []


def test_the_past_is_asked_once(tmp_path: Path) -> None:
    x = Learning(tmp_path)
    lib = past(-0.3)
    x.append("proposed", D[50], limit="day_quiet", value=0.089)
    assert len(retry_waiting(x, paying(12), lib, 0.14, CFG, D[51])) == 1
    assert waiting(x) == []  # audit 2026-12-23: with too few cases it "waited" for ever
    for day in range(52, 56):
        assert retry_waiting(x, paying(40), lib, 0.14, CFG, D[day]) == []


def test_an_untouched_ledger_changes_nothing(tmp_path: Path) -> None:
    x = Learning(tmp_path)
    assert (x.method(M), x.reviewed(), x.last("review")) == (M, set(), None)
