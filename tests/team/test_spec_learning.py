"""Looking back and learning, promise by promise (spec 2026-12-22 reasoning §7,
team §2 and §5.6). Prices are chosen so that every result can be read off."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from squeeze_hunter.config import TeamCfg, TeamLearningCfg, TeamMethodCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.llm.client import LLMRequest
from squeeze_hunter.team import library as library_module
from squeeze_hunter.team.agents.reviewer.agent import ReviewReport
from squeeze_hunter.team.book import Delisting
from squeeze_hunter.team.context import RunContext
from squeeze_hunter.team.learning import (
    Learning,
    LimitName,
    _unseen_starts,
    history_trial,
    looser,
    own_trial,
    retry_waiting,
    try_limit,
    undo_failed,
    waiting,
    with_limit,
)
from squeeze_hunter.team.library import build_library, refresh_library
from squeeze_hunter.team.method import (
    Evidence,
    Verdict,
    replay,
    scripted_steps,
    technical_steps,
)
from squeeze_hunter.team.misses import Case, build_cases, outside_winners, reflect
from squeeze_hunter.team.pipeline import run_team
from squeeze_hunter.team.reflecting import review
from squeeze_hunter.team.store import TeamStore
from squeeze_hunter.team.study import COMPAT, PRODUCTION, cases_for, run_study, summarise
from squeeze_hunter.trading_calendar import NY
from tests.team.agent_helpers import Dutiful, make_deps, reply, sent, team_settings
from tests.team.helpers import make_bars, sessions
from tests.team.test_collect import START, Bars
from tests.team.test_learning import card, own, paying
from tests.team.test_method import why
from tests.team.test_pipeline import EVENING, Brain, World
from tests.team.test_pipeline import D as EVENINGS
from tests.team.test_reflecting import Doubter
from tests.team.test_start import library

CFG = TeamCfg()
M = TeamMethodCfg()
D = sessions(420)
NONE = pd.DataFrame()


# ------------------------------------------------- what became of a breakout
def follow(
    bars: dict[str, pd.DataFrame],
    judged: Sequence[dict[str, Any]] = (),
    *,
    seen: Sequence[int] = (0,),
    through: int = 200,
    rules: dict[date, dict[str, list[str]]] | None = None,
    filled: set[tuple[date, str]] | None = None,
    delisted: dict[str, Delisting] | None = None,
) -> list[Case]:
    return build_cases(
        pd.DataFrame([(D[i], t) for t in bars for i in seen], columns=["session", "ticker"]),
        pd.DataFrame(judged, columns=["session", "ticker", "action", "stopped_by", "evidence"]),
        rules or {},
        {},
        filled or set(),
        bars,
        delisted or {},
        CFG,
        D[through],
    )


def path(*changes: tuple[int, float], n: int = 300) -> list[float]:
    """10 until the first change, then each price from its day on."""
    out = [10.0] * n
    for day, price in changes:
        out[day:] = [price] * (n - day)
    return out


@pytest.mark.parametrize(
    ("closes", "lows", "fate", "decided"),
    [
        (path((126, 20.0)), None, "missed", 126),  # exactly twice, on the last session
        (path((127, 20.0)), None, "faded", None),  # one session late
        (path((5, 19.99)), None, "faded", None),
        (path((5, 8.0), (6, 25.0)), {5: 7.0}, "dodged", 5),  # exactly the stop
        (path((5, 8.0), (6, 25.0)), {5: 7.01}, "missed", 6),
        (path((5, 25.0)), {5: 6.0}, "dodged", 5),  # both on one day: the low comes first
        (path((2, 25.0)), {1: 7.0}, "dodged", 1),  # on the very day of the entry
    ],
)
def test_a_breakout_ends_at_the_double_or_the_stop_whichever_is_first(
    closes: list[float], lows: dict[int, float] | None, fate: str, decided: int | None
) -> None:
    low = [(lows or {}).get(i, c) for i, c in enumerate(closes)]
    bars = {"X": make_bars(closes, lows=low)}
    (c,) = follow(bars, [card(0, "X", "skip", ["no_route"])])
    assert (c.fate, c.decided_on) == (fate, None if decided is None else D[decided])
    if decided is not None:  # known that evening, and not the one before
        (now,), (before,) = (follow(bars, through=decided - i) for i in (0, 1))
        assert (now.fate, now.decided_on, before.fate) == (fate, D[decided], "open")


def test_a_halt_does_not_lengthen_the_126_sessions() -> None:
    # Ten sessions without a bar; the stock falls on session 130, after its window.
    bars = make_bars(path((130, 6.0))).drop(index=range(50, 60)).reset_index(drop=True)
    (c,) = follow({"X": bars}, [card(0, "X", "skip", ["no_route"])])
    assert (c.finished, c.multiple) == (True, 1.0)
    assert (c.fate, c.decided_on) == ("faded", None)


def test_a_price_nobody_could_trade_at_decides_nothing() -> None:
    bars = make_bars(path((50, 6.0), (51, 10.0)))
    bars.loc[50, "volume"] = 0.0  # a halted day with a stray price
    (c,) = follow({"X": bars}, [card(0, "X", "skip", ["no_route"])])
    assert (c.fate, c.decided_on, c.multiple) == ("faded", None, 1.0)


@pytest.mark.parametrize(("judged_on", "stopped"), [(5, ["no_route"]), (6, ["offering_filed"])])
def test_only_what_was_said_while_the_breakout_was_fresh_stopped_it(
    judged_on: int, stopped: list[str]
) -> None:
    (c,) = follow(
        {"X": make_bars(path((20, 22.0)))},
        [card(judged_on, "X", "skip", ["no_route"])],
        rules={D[0]: {"X": ["offering_filed"]}},
    )
    assert c.stopped_by == stopped


@pytest.mark.parametrize(("bought_on", "bought"), [(4, True), (5, False)])
def test_a_buy_on_the_evening_of_the_double_caught_nothing(bought_on: int, bought: bool) -> None:
    (c,) = follow(
        {"X": make_bars(path((5, 20.0), (9, 50.0)))},
        [card(0, "X", "skip", ["supply"]), card(bought_on, "X", "buy")],
        filled={(D[bought_on], "X")},
        seen=(0, 4, 5),
    )
    assert (c.bought, c.stopped_by) == (bought, [] if bought else ["supply"])


def judged_at(day: int, ticker: str, action: str, start: float, *stopped: str) -> dict[str, Any]:
    return card(day, ticker, action, list(stopped)) | {"evidence": asdict(Evidence(start=start))}


def test_a_case_rests_on_the_evening_that_decided_it() -> None:
    """The evidence is what a changed limit is replayed on, so it has to be that
    of the buy, and of this stock."""
    flat = make_bars(path())
    judged = [
        judged_at(0, "OURS", "skip", 0.01, "no_route"),
        judged_at(1, "NOISE", "buy", 0.02),
        judged_at(1, "OURS", "buy", 0.11),
        judged_at(2, "OURS", "buy", 0.03),
        judged_at(0, "FULL", "skip", 0.04, "no_route"),
        judged_at(2, "FULL", "buy", 0.12),
    ]
    cases = build_cases(
        pd.DataFrame({"session": [D[0]] * 2, "ticker": ["FULL", "OURS"]}),
        pd.DataFrame(judged),
        {},
        {D[2]: {"FULL": ["book_full"]}},
        {(D[1], "OURS"), (D[2], "OURS"), (D[1], "NOISE")},
        {"FULL": flat, "OURS": flat},
        {},
        CFG,
        D[200],
    )
    found = {c.ticker: (c.bought, c.stopped_by, (c.evidence or {})["start"]) for c in cases}
    assert found == {"OURS": (True, [], 0.11), "FULL": (False, ["book_full"], 0.12)}


@pytest.mark.parametrize(("day", "bought"), [(126, True), (127, False)])
def test_a_later_buy_belongs_to_the_case_for_126_sessions(day: int, bought: bool) -> None:
    (c,) = follow({"X": make_bars(path())}, [card(day, "X", "buy")], filled={(D[day], "X")})
    assert c.bought == bought


def test_a_success_bought_too_late_lowers_the_catch_rate() -> None:
    # From 10 to 21; ours at 15, which made 1.4x. Caught "by its own price": no.
    cases = follow(
        {"X": make_bars(path((3, 15.0), (6, 21.0)))},
        [card(0, "X", "skip", ["no_route"]), card(3, "X", "buy")],
        filled={(D[3], "X")},
        seen=(0, 3),
    )
    r = reflect(cases, {})
    assert (r.caught, r.succeeded) == (0, 1)


def test_a_buy_that_doubled_is_a_success_whatever_the_first_price_was() -> None:
    # From 10 to 18; ours at 8, which made 2.25x.
    cases = follow(
        {"X": make_bars(path((3, 8.0), (6, 18.0)))},
        [card(0, "X", "skip", ["no_route"]), card(3, "X", "buy")],
        filled={(D[3], "X")},
        seen=(0, 3),
    )
    r = reflect(cases, {})
    assert (r.caught, r.succeeded, cases[0].bought_on) == (1, 1, D[3])


def test_a_delisted_stock_is_a_finished_case_at_half_its_last_price() -> None:
    bars = make_bars(path((30, 8.0), n=60))
    gone = {"X": Delisting(D[65])}
    skip = [card(0, "X", "skip", ["supply"])]
    (c,) = follow({"X": bars}, skip, delisted=gone)
    # 8 x 50% / 10 - 1 - 1% cost
    assert (c.fate, c.finished, c.scripted_return) == ("faded", True, -0.61)
    (unknown,) = follow({"X": bars}, skip)
    assert not unknown.finished  # bars that merely stop prove nothing


def test_a_step_is_charged_with_finished_cases_and_alone_only_when_alone() -> None:
    closes = {
        "WIN": path((5, 22.0)),  # sold after 126 sessions at 22: +119%
        "LOSE": path((5, 6.0)),  # gap through the stop, sold at the open of 6: -41%
        "BOTH": path((5, 6.0)),
    }
    judged = [card(0, t, "skip", ["supply"]) for t in ("WIN", "LOSE")]
    judged.append(card(0, "BOTH", "skip", ["supply", "low_probability"]))
    judged.append(card(100, "NEW", "skip", ["supply"]))
    done = follow({t: make_bars(c) for t, c in closes.items()}, judged)
    new = follow({"NEW": make_bars(path((105, 22.0)))}, judged, seen=(100,), through=110)
    r = reflect([*done, *new], {})
    s = r.steps["supply"]
    assert (s.missed, s.dodged, s.finished, s.success) == (2, 2, 3, 0.333)
    assert s.mean_return == pytest.approx((1.19 - 0.41 - 0.41) / 3, abs=1e-3)
    assert (r.alone["supply"].missed, r.alone["supply"].dodged) == (2, 1)
    assert "low_probability" not in r.alone
    assert (r.steps["low_probability"].missed, r.steps["low_probability"].dodged) == (0, 1)
    assert (r.caught, r.succeeded) == (0, 2)


def test_outside_winners_count_once_and_only_when_they_doubled_before_the_stop() -> None:
    rows = [("EDGE", 0.15, "pool"), ("LOW", 0.1499, "pool"), ("LOW2", 0.12, "pool")]
    rows.append(("CRASH", 0.3, "pool"))
    rows.append(("OURS", 0.3, "held"))
    radar = pd.DataFrame(
        [
            {"session": D[i], "ticker": t, "si_pct": si, "reason": reason}
            for i in range(3)
            for t, si, reason in rows
        ]
    )
    up, crash = make_bars(path((9, 21.0))), make_bars(path((5, 6.0), (9, 21.0)))
    bars = {"EDGE": up, "LOW": up, "LOW2": up, "CRASH": crash, "OURS": up}
    out = outside_winners(radar, [], bars, {}, CFG, D[20])
    assert out == {"no_breakout": 1, "short_interest_low": 2}
    assert outside_winners(NONE, [], {}, {}, CFG, D[20]) == {}


# -------------------------------------------------------------------- lessons
@pytest.mark.parametrize(("day", "n"), [(9, 0), (10, 1), (136, 1), (137, 0)])
def test_a_lesson_lives_126_sessions_from_its_evening(tmp_path: Path, day: int, n: int) -> None:
    x = Learning(tmp_path)
    x.append("lesson", D[10], agent="social", step="stage", text="t")
    assert len(x.lessons_for("portfolio", D[day], CFG)) == n


@pytest.mark.parametrize(
    "bad",
    [
        {"lesson_agent": "technical"},  # the script reads the chart
        {"limit": "max_positions"},  # hard limits are not on offer
        {"limit": "stop"},
        {"limit": "points"},
        {"change": "both"},
    ],
)
def test_the_reviewer_cannot_even_name_what_it_may_not_change(bad: dict[str, Any]) -> None:
    answer = no_change([])
    ReviewReport.model_validate(answer)
    with pytest.raises(ValidationError):
        ReviewReport.model_validate(answer | bad)


# --------------------------------------------------------------------- limits
Near = tuple[tuple[float, float, float], dict[str, Any], tuple[str, Verdict, Verdict]]
# limit: (asked, given, asked in the strict direction), a stock just beyond the
# old limit, (its step, verdict before, verdict after)
NEAR_MISSES: dict[str, Near] = {
    "fuel_si": ((0.17, 0.17, 0.2), {"si_pct": 0.18}, ("fuel", "neutral", "for")),
    "fuel_loss": ((0.1, 0.225, 0.4), {"shorts_loss": 0.27}, ("fuel", "neutral", "for")),
    "scarce_fee_pct": ((1, 7.5, 11), {"fee_pct": 8.0}, ("pressure", "neutral", "for")),
    "mention_jump": ((2.5, 2.5, 4), {"mention_jump": 2.7}, ("demand", "neutral", "for")),
    "cash_low_months": (
        (6, 9.0, 13),
        {"money": {"months_of_cash": 10}},
        ("supply", "against", "neutral"),
    ),
    "volatility_calm": (
        (0.025, 0.025, 0.04),
        {"daily_volatility_60": 0.027},
        ("volatility", "against", "for"),
    ),
    "volatility_lively": (
        (0.07, 0.07, 0.06),
        {"daily_volatility_60": 0.068},
        ("volatility", "neutral", "for"),
    ),
    "volatility_wild": (
        (0.2, 0.1, 0.07),
        {"daily_volatility_60": 0.09},
        ("volatility", "against", "neutral"),
    ),
    "day_quiet": (
        (0.07, 0.07, 0.1),
        {"breakout_day_return": 0.08},
        ("breakout_day", "against", "for"),
    ),
    "day_wild": (
        (0.3, 0.3, 0.2),
        {"breakout_day_return": 0.28},
        ("breakout_day", "neutral", "for"),
    ),
    "extended": (
        (0.45, 0.45, 0.3),
        {"above_average_20": 0.42},
        ("extension", "against", "neutral"),
    ),
}


@pytest.mark.parametrize("name", NEAR_MISSES)
def test_looser_lets_in_the_stock_that_stood_just_beyond(name: str) -> None:
    (asked, given, strict), facts, (step, before, after) = NEAR_MISSES[name]
    assert looser(name, strict, M) is None
    assert looser(name, float("nan"), M) is None
    safe = looser(name, asked, M)
    assert safe == pytest.approx(given)
    assert safe is not None

    def verdict(m: TeamMethodCfg) -> Verdict:
        chart = technical_steps(facts, m)
        return chart[step] if step in chart else scripted_steps(Evidence(**facts), m)[step]

    assert (verdict(M), verdict(with_limit(M, name, safe))) == (before, after)


def test_looser_rules_let_in_the_stock_they_stopped() -> None:
    # Two against; no route; 9%. Each is let in by its own rule and no other.
    crowd = {"stage": "euphoric", "origin": "organic"}
    stopped = {
        "max_against": (2, Evidence(start=0.3, reason=why(supply="yes"), talk=crowd)),
        "need_route": (0, Evidence(start=0.3, reason=why(cause="unexplained"))),
        "min_probability": (0.09, Evidence(start=0.09, reason=why(lasting="unclear"))),
    }
    for name, (value, _) in stopped.items():
        safe = looser(name, value, M)
        assert safe is not None
        let_in = {k for k, (_, e) in stopped.items() if replay(e, with_limit(M, name, safe)).buy}
        assert let_in == {name}
    # Every limit the reviewer can name is proved here or above.
    assert set(get_args(LimitName)) == {*stopped, *NEAR_MISSES}


def test_repeated_loosening_stops_at_the_floor() -> None:
    m = with_limit(with_limit(M, "min_probability", 0.08), "max_against", 2)
    assert looser("min_probability", 0.07, m) is None
    assert looser("max_against", 3, m) is None
    assert looser("max_against", 1, M) is None  # what is in force already


def test_the_ledger_cannot_carry_a_hard_limit_into_the_method(tmp_path: Path) -> None:
    x = Learning(tmp_path)
    x.append("adopted", D[1], limit="max_positions", value=50, before=15)
    x.append("adopted", D[1], limit="stop", value=0.9, before=0.3)
    assert x.method(M) == M


def tried(n: int = 30, *, added: int, won: int, win: float, loss: float) -> list[Case]:
    """`n` finished cases stopped at 10% alone; `added` stand at 9%, the others
    at 8.1%. The first `won` doubled."""
    out = []
    for i in range(n):
        c = own(i, won=i < won, gain=win if i < won else loss)
        start = 0.09 if i < added else 0.081
        evidence = asdict(Evidence(start=start, reason=why(lasting="unclear")))
        out.append(replace(c, evidence=evidence))
    return out


@pytest.mark.parametrize(
    ("cases", "base", "enough", "passed"),
    [
        (tried(added=10, won=2, win=1.0, loss=-0.2), 0.2, True, True),  # just as often as usual
        (tried(added=10, won=2, win=1.0, loss=-0.2), 0.21, True, False),
        (tried(added=10, won=2, win=1.0, loss=-0.25), 0.2, True, False),  # a mean of zero
        (tried(added=9, won=2, win=1.0, loss=-0.2), 0.2, False, False),
        (tried(29, added=10, won=2, win=1.0, loss=-0.2), 0.2, False, False),
        (tried(added=10, won=0, win=1.0, loss=0.1), 0.0, True, False),  # catches nothing more
        ([], 0.14, False, False),
    ],
)
def test_a_looser_limit_must_pay_at_its_exact_boundaries(
    cases: list[Case], base: float, enough: bool, passed: bool
) -> None:
    t = own_trial(cases, M, "min_probability", 0.085, base, CFG)
    assert (t.enough, t.passed) == (enough, passed)


def test_a_case_that_something_else_stopped_or_that_runs_is_no_evidence() -> None:
    cases = tried(added=10, won=2, win=1.0, loss=-0.2)
    assert own_trial(cases, M, "min_probability", 0.085, 0.2, CFG).enough
    other = replace(cases[-1], stopped_by=["low_probability", "offering_filed"])
    assert not own_trial([*cases[:-1], other], M, "min_probability", 0.085, 0.2, CFG).enough
    # An early winner does not vouch for anything before its 126 sessions are over.
    running = replace(cases[0], finished=False)
    t = own_trial([running, *cases[1:]], M, "min_probability", 0.085, 0.2, CFG)
    assert (t.added, t.caught_after, t.enough) == (9, 1, False)


def test_every_adopted_change_is_written_down_with_its_test(tmp_path: Path) -> None:
    x = Learning(tmp_path)
    cases = tried(added=10, won=2, win=1.0, loss=-0.2)
    assert try_limit(x, "min_probability", 0.085, cases, NONE, 0.14, CFG, D[200]) is not None
    test, change = x.events()
    assert (test["event"], test["added"], test["added_success"]) == ("tested", 10, 0.2)
    assert test["added_return"] == pytest.approx(0.04)
    assert change == {
        "event": "adopted",
        "session": D[200].isoformat(),
        "limit": "min_probability",
        "value": 0.085,
        "before": 0.1,
    }


@pytest.mark.parametrize(("day", "allowed"), [(120, False), (121, True)])
def test_one_change_in_21_sessions(tmp_path: Path, day: int, allowed: bool) -> None:
    x = Learning(tmp_path)
    x.append("adopted", D[100], limit="fuel_si", value=0.17, before=0.19)
    t = try_limit(x, "min_probability", 0.085, paying(), NONE, 0.14, CFG, D[day])
    assert (t is not None and t.passed) == allowed
    assert len(x.changes()) == 1 + allowed


def test_two_ripe_proposals_bring_one_change_and_a_second_run_none(tmp_path: Path) -> None:
    x = Learning(tmp_path)
    routeless = []
    for i, c in enumerate(paying()):
        e = asdict(Evidence(start=0.2, reason=why(cause="unexplained"), fee_pct=8.0))
        routeless.append(replace(c, ticker=f"R{i}", stopped_by=["no_route"], evidence=e))
    cases = [*paying(), *routeless]
    x.append("proposed", D[150], limit="min_probability", value=0.085)
    x.append("proposed", D[155], limit="scarce_fee_pct", value=7.5)
    first = retry_waiting(x, cases, NONE, 0.14, CFG, D[160])
    assert [(t.limit, t.passed) for t in first] == [("min_probability", True)]
    assert [name for name, _, _ in waiting(x)] == ["scarce_fee_pct"]  # not forgotten
    before = x.events()
    assert retry_waiting(x, cases, NONE, 0.14, CFG, D[160]) == []
    assert x.events() == before
    (second,) = retry_waiting(x, cases, NONE, 0.14, CFG, D[181])
    assert (second.limit, second.passed) == ("scarce_fee_pct", True)


def test_a_waiting_limit_is_tested_again_after_ten_more_cases(tmp_path: Path) -> None:
    x = Learning(tmp_path)
    x.append("proposed", D[150], limit="min_probability", value=0.085)
    more = tried(10, added=10, won=2, win=1.0, loss=-0.2)
    for day, cases, tests in ((160, [], [0]), (161, more[:9], [0]), (162, more, [0, 10])):
        retry_waiting(x, cases, NONE, 0.14, CFG, D[day])
        assert [e["added"] for e in x.events() if e["event"] == "tested"] == tests


def test_a_refused_limit_is_not_tried_again_by_itself(tmp_path: Path) -> None:
    x = Learning(tmp_path)
    x.append("proposed", D[150], limit="min_probability", value=0.085)
    losing = tried(added=30, won=0, win=1.0, loss=-0.3)
    (t,) = retry_waiting(x, losing, NONE, 0.14, CFG, D[160])
    assert (t.enough, t.passed, waiting(x)) == (True, False, [])
    assert retry_waiting(x, paying(60), NONE, 0.14, CFG, D[161]) == []


# ----------------------------------------------------------------------- undo
def bought(i: int, *, won: bool, day: int, start: float = 0.09) -> Case:
    e = asdict(Evidence(start=start, reason=why(lasting="unclear")))
    c = own(i, won=won, gain=1.0 if won else -0.3)
    return replace(c, bought=True, session=D[day], stopped_by=[], evidence=e)


def test_a_change_stays_while_its_buys_do_as_well_as_any(tmp_path: Path) -> None:
    x = Learning(tmp_path)
    x.append("adopted", D[100], limit="min_probability", value=0.085, before=0.1)
    six = [bought(i, won=i < 6, day=100 + i) for i in range(30)]
    assert undo_failed(x, six, 0.2, CFG, D[300]) == []  # 6 of 30 is exactly the base rate
    five = [replace(six[5], doubled=False), *six[:5], *six[6:]]
    (undone,) = undo_failed(x, five, 0.2, CFG, D[300])
    assert undone["success"] == pytest.approx(5 / 30)
    assert x.events()[-1]["cases"] == 30


@pytest.mark.parametrize(
    "other",
    [
        {"evidence": asdict(Evidence(start=0.2, reason=why()))},  # the old limit bought it too
        {"session": D[99]},  # before the change
        {"finished": False},
        {"bought": False},
        {"evidence": None},
    ],
)
def test_only_finished_buys_that_the_change_allowed_speak_against_it(
    tmp_path: Path, other: dict[str, Any]
) -> None:
    x = Learning(tmp_path)
    x.append("adopted", D[100], limit="min_probability", value=0.085, before=0.1)
    losers = [bought(i, won=False, day=101 + i) for i in range(30)]
    spoiled = [*losers[:-1], replace(losers[-1], **other)]
    assert undo_failed(x, spoiled, 0.14, CFG, D[300]) == []
    assert len(undo_failed(x, losers, 0.14, CFG, D[300])) == 1


def test_undoing_the_second_step_goes_back_to_the_first(tmp_path: Path) -> None:
    x = Learning(tmp_path)
    x.append("adopted", D[100], limit="min_probability", value=0.09, before=0.1)
    x.append("adopted", D[130], limit="min_probability", value=0.08, before=0.09)
    losers = [bought(i, won=False, day=131 + i, start=0.085) for i in range(30)]
    (undone,) = undo_failed(x, losers, 0.14, CFG, D[300])
    assert undone["value"] == 0.08
    assert x.method(M).min_probability == 0.09


def test_a_failed_first_step_is_undone_although_a_second_followed(tmp_path: Path) -> None:
    x = Learning(tmp_path)
    x.append("adopted", D[100], limit="min_probability", value=0.09, before=0.1)
    x.append("adopted", D[130], limit="min_probability", value=0.08, before=0.09)
    # Bought at 9.5% while 9% was the only change there was, and all lost.
    losers = [bought(i, won=False, day=100 + i % 30, start=0.095) for i in range(60)]
    undo_failed(x, losers, 0.14, CFG, D[300])
    assert x.method(M).min_probability > 0.095


def test_each_step_of_a_limit_answers_for_what_it_let_in(tmp_path: Path) -> None:
    x = Learning(tmp_path)
    x.append("adopted", D[100], limit="min_probability", value=0.09, before=0.1)
    x.append("adopted", D[115], limit="mention_jump", value=2.5, before=3.0)
    x.append("adopted", D[130], limit="min_probability", value=0.08, before=0.09)
    # Bought after the second step, but the first one had let 9.5% in already.
    losers = [bought(i, won=False, day=131 + i, start=0.095) for i in range(30)]
    (undone,) = undo_failed(x, losers, 0.14, CFG, D[300])
    assert undone["value"] == 0.09
    # The second step stood on the first and went with it; another limit stays.
    assert [c["limit"] for c in x.changes()] == ["mention_jump"]
    assert x.method(M).min_probability == M.min_probability
    # Adopted anew, the limit is judged by new buys only.
    x.append("adopted", D[310], limit="min_probability", value=0.09, before=0.1)
    assert undo_failed(x, losers, 0.14, CFG, D[320]) == []


def test_a_buy_after_the_change_counts_though_the_stock_was_seen_before(tmp_path: Path) -> None:
    x = Learning(tmp_path)
    x.append("adopted", D[100], limit="min_probability", value=0.085, before=0.1)
    names = [f"T{i}" for i in range(30)]
    evidence = asdict(Evidence(start=0.09, reason=why(lasting="unclear")))
    judged = [card(99, t, "skip", ["low_probability"]) for t in names]
    judged += [card(101, t, "buy") | {"evidence": evidence} for t in names]
    crash = make_bars(path((110, 6.0)))
    cases = follow(
        dict.fromkeys(names, crash),
        judged,
        seen=(99, 101),
        through=300,
        filled={(D[101], t) for t in names},
    )
    if not all(c.bought and c.finished and not c.doubled for c in cases):
        raise RuntimeError("not the cases this test is about")
    assert len(undo_failed(x, cases, 0.14, CFG, D[300])) == 1


# ------------------------------------------------------- the past as a witness
@pytest.mark.parametrize("n", [150, 250])
def test_a_small_library_leaves_a_proposal_waiting(tmp_path: Path, n: int) -> None:
    x = Learning(tmp_path)
    x.append("proposed", D[50], limit="day_quiet", value=0.08)
    few = library(n).assign(above_average_20=0.1)
    for t in retry_waiting(x, [], few, 0.14, CFG, D[51]):
        assert not t.enough
    assert x.method(M) == M
    assert [name for name, _, _ in waiting(x)] == ["day_quiet"]
    # Once there are enough, the past is asked.
    many = library(600).assign(above_average_20=0.1)
    assert [t.source for t in retry_waiting(x, [], many, 0.14, CFG, D[52])] == ["history"]


def test_with_a_small_library_our_own_cases_answer_as_without_one(tmp_path: Path) -> None:
    x = Learning(tmp_path)
    x.append("proposed", D[50], limit="min_probability", value=0.085)
    few = library(150).assign(above_average_20=0.1)
    (first,) = retry_waiting(x, paying(12), few, 0.14, CFG, D[51])
    assert (first.source, first.enough) == ("own", False)
    (second,) = retry_waiting(x, paying(30), few, 0.14, CFG, D[52])  # it was not forgotten
    assert (second.source, second.passed) == ("own", True)


@pytest.mark.parametrize(
    ("quiet", "won", "gain", "enough", "passed"),
    [
        (20, 3, 0.01, True, True),  # 15% against 14%
        (19, 3, 0.01, False, False),
        (20, 2, 0.01, True, False),  # 10%
        (20, 3, 0.0, True, False),
    ],
)
def test_the_past_needs_twenty_more_buys_that_pay(
    quiet: int, won: int, gain: float, enough: bool, passed: bool
) -> None:
    # 600 cases, 84 successes, all bought but the ones that rose 8.5% on the day: with
    # the stretched price that is two faults of the chart, so no room.
    n, m = 600, M.model_copy(update={"min_probability": 0.005, "max_against": 0})
    lib = library(n).assign(
        daily_volatility_60=0.05, breakout_day_return=0.15, above_average_20=0.45, scripted=-0.1
    )
    lib.loc[: quiet - 1, ["breakout_day_return", "scripted"]] = [0.085, gain]
    lib["doubled"] = [i < won or quiet <= i < quiet + 84 - won for i in range(n)]
    t = history_trial(lib, m, "day_quiet", 0.08)
    assert t is not None
    assert (t.added, t.added_success, t.base) == (quiet, won / quiet, 0.14)
    assert (t.caught_before, t.caught_after) == (84 - won, 84)
    assert (t.enough, t.passed) == (enough, passed)


@pytest.mark.parametrize(("limit", "value"), [("day_quiet", 0.08), ("min_probability", 0.085)])
def test_a_past_with_too_few_cases_is_not_asked_every_evening(
    tmp_path: Path, limit: str, value: float
) -> None:
    x = Learning(tmp_path)
    x.append("proposed", D[50], limit=limit, value=value)
    # All alike, with a start near the average of 17%: neither limit adds one.
    alike = {"daily_volatility_60": 0.05, "breakout_day_return": 0.15, "as_traded_close": 9.0}
    past = library(600).assign(**alike, si_pct=0.2, above_average_20=0.1)
    for day in (51, 52, 80):
        retry_waiting(x, paying(40), past, 0.14, CFG, D[day])
    assert [(e["event"], e.get("enough"), e.get("added")) for e in x.events()] == [
        ("proposed", None, None),
        ("tested", False, 0),
    ]


def test_a_past_case_is_scored_without_its_own_year() -> None:
    lib = library(1500)
    year = np.array([d.year for d in lib["session"]])
    known = np.array(_unseen_starts(lib), dtype=float)
    lib.loc[year == 2020, "doubled"] = True
    after = np.array(_unseen_starts(lib), dtype=float)
    assert (known[year == 2020] == after[year == 2020]).all()
    assert (known[year == 2021] < after[year == 2021]).all()


# ----------------------------------------------------------------- the review
def no_change(tickers: Sequence[str], kind: str = "luck") -> dict[str, Any]:
    chain = {"known": "k", "decided_by": "d", "price": "p", "why": "w"}
    return {
        "misses": [{"ticker": t, **chain, "kind": kind} for t in tickers],
        "change": "none",
        **dict.fromkeys(("lesson_agent", "lesson_step", "lesson", "limit", "limit_value")),
    }


def missed(name: str, seen: int, doubled_on: int, **over: Any) -> Case:
    # 12% at the start, plus fuel, minus the unexplained move: 12%, no route.
    e = asdict(Evidence(start=0.12, si_pct=0.2, reason=why(cause="unexplained")))
    c = Case(name, D[seen], False, True, False, False, 2.4, 0.9, D[doubled_on], ["no_route"], e)
    return replace(c, **over)


class Night:
    """One evening's review with a scripted reviewer."""

    def __init__(self, tmp_path: Path, **team: Any) -> None:
        self.root, self.team = tmp_path, team
        self.learning = Learning(tmp_path)
        self.client = Dutiful([])

    async def on(self, day: int, cases: list[Case], *answers: Any) -> RunContext:
        self.client = Dutiful([a if isinstance(a, Exception) else reply(a) for a in answers])
        deps = make_deps(self.root, self.client, session=D[day], **self.team)
        ctx = RunContext(datetime(2025, 1, 1, tzinfo=UTC), D[day], True, "r")
        ctx.reflection = reflect(cases, {})
        await review(ctx, deps.cfg, TeamStore(self.root), deps, self.learning)
        return ctx

    @property
    def facts(self) -> dict[str, Any]:
        return sent(self.client.requests[0])["facts"]

    def kinds(self) -> list[str]:
        return [e["event"] for e in self.learning.events()]


async def test_the_reviewer_reads_the_evening_as_it_was_and_the_price_of_the_step(
    tmp_path: Path,
) -> None:
    night = Night(tmp_path)
    night.learning.append("adopted", D[5], limit="fuel_si", value=0.18, before=0.19)
    loser = missed("LOSE", 1, 9, doubled=False, stopped_out=True, finished=True)
    cases = [missed("WIN", 2, 12), loser, missed("OURS", 2, 12, bought=True, stopped_by=[])]
    await night.on(20, cases, no_change(["WIN"]))
    f = night.facts
    assert f["misses"] == ["WIN"]
    assert (f["breakouts_that_succeeded"], f["of_these_bought"]) == (2, 1)
    assert f["limits"]["fuel_si"] == 0.18  # the one in force
    # What a success is stands in the config, not in the prompt.
    assert (f["limits.horizon"], f["limits.stop"]) == (126, 0.30)
    miss = f["WIN.miss"]
    assert (miss["evening"], miss["sessions_until_double"]) == (D[2].isoformat(), 10)
    assert (miss["stopped_by"], miss["highest_multiple"]) == (["no_route"], 2.4)
    both = {k: f["alone.no_route"][k] for k in ("missed", "dodged")}
    assert both == {"missed": 1, "dodged": 1}


async def test_six_misses_a_week_newest_first_and_the_rest_next_week(tmp_path: Path) -> None:
    night = Night(tmp_path)
    cases = [missed(f"M{i}", i, 10 + i) for i in range(8)]
    await night.on(30, cases, no_change([]))
    assert night.facts["misses"] == ["M7", "M6", "M5", "M4", "M3", "M2"]
    await night.on(34, cases)
    assert night.client.requests == []  # four sessions later is the same week
    await night.on(35, cases, no_change([]))
    assert night.facts["misses"] == ["M1", "M0"]
    await night.on(60, cases)
    assert night.client.requests == []  # nothing new


async def test_a_reviewer_without_money_costs_nothing_and_is_asked_tomorrow(
    tmp_path: Path,
) -> None:
    poor = Night(tmp_path, usd_per_session=0.001)
    ctx = await poor.on(30, [missed("M", 1, 5)], no_change(["M"]))
    assert (poor.client.requests, poor.kinds(), ctx.notes) == ([], [], [])
    rich = Night(tmp_path)
    await rich.on(31, [missed("M", 1, 5)], no_change(["M"]))
    assert rich.kinds() == ["review"]


async def test_an_answer_about_another_stock_is_dropped(tmp_path: Path) -> None:
    night = Night(tmp_path)
    ctx = await night.on(30, [missed("M", 1, 5)], no_change(["M", "GME"]))
    (event,) = night.learning.events()
    assert event["cases"] == [["M", D[1].isoformat()]]
    assert [r["ticker"] for r in event["found"]] == ["M"]
    assert not any("GME" in n for n in ctx.notes)


@pytest.mark.parametrize(
    "half",
    [
        {"change": "lesson", "lesson_agent": "social", "lesson": "  "},
        {"change": "lesson", "lesson": "look twice"},
        {"change": "limit", "limit": "scarce_fee_pct"},
        {"change": "limit", "limit_value": 8},
        # What was not chosen as the one change does not count.
        {"change": "none", "limit": "scarce_fee_pct", "limit_value": 8},
        {"change": "none", "lesson_agent": "social", "lesson": "look twice"},
    ],
)
async def test_half_a_change_is_no_change(tmp_path: Path, half: dict[str, Any]) -> None:
    night = Night(tmp_path)
    await night.on(30, [missed("M", 1, 5)], no_change(["M"], "misread") | half)
    assert night.kinds() == ["review"]


async def test_a_review_brings_one_change_at_most(tmp_path: Path) -> None:
    night = Night(tmp_path)
    greedy = {"lesson_agent": "social", "lesson": "看人数", "limit": "scarce_fee_pct"}
    answer = no_change(["M"], "misread") | greedy | {"limit_value": 8.0}
    await night.on(30, [missed("M", 1, 5)], answer | {"change": "lesson"})
    assert night.kinds() == ["review", "lesson"]


async def test_a_proposal_that_proves_itself_is_in_force_at_once(tmp_path: Path) -> None:
    night = Night(tmp_path)
    ask = {"change": "limit", "limit": "min_probability", "limit_value": 0.085}
    cases = [*paying(), missed("M", 200, 210)]
    ctx = await night.on(220, cases, no_change(["M"], "limit") | ask)
    assert night.kinds() == ["review", "proposed", "tested", "adopted"]
    assert night.learning.method(M).min_probability == 0.085
    # Six of thirty at +120%, the others at -20%.
    told = "自己的案例里会多买 30 只，成功率 20%，平均 +8%，抓到的翻倍股 0 → 6。已放宽"  # noqa: RUF001
    assert any(told in n for n in ctx.notes)


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("看NA的公告", False),
        ("NA", False),
        ("NASDAQ 的公告先看", True),  # the ticker inside another word is not the stock
        ("看公告的日期", True),
    ],
)
async def test_a_lesson_that_names_the_stock_is_dropped(
    tmp_path: Path, text: str, kept: bool
) -> None:
    night = Night(tmp_path)
    lesson = {"change": "lesson", "lesson_agent": "catalyst", "lesson": text}
    await night.on(30, [missed("NA", 1, 5)], no_change(["NA"], "misread") | lesson)
    assert ("lesson" in night.kinds()) == kept


@pytest.mark.parametrize(
    ("limit", "value", "source"),
    [("day_quiet", 0.08, "history"), ("cash_low_months", 10, "own")],
)
async def test_numbers_are_tested_on_the_past_and_news_on_our_own_cases(
    tmp_path: Path, limit: str, value: float, source: str
) -> None:
    night = Night(tmp_path)
    past = library(600).assign(above_average_20=0.1)
    TeamStore(tmp_path).cache.write_partition("case_library", "all", past)
    ask = {"change": "limit", "limit": limit, "limit_value": value}
    await night.on(30, [missed("M", 1, 5)], no_change(["M"], "limit") | ask)
    assert night.learning.events()[2]["source"] == source


class Listener(Brain):
    """Keeps the facts every agent was shown."""

    def __init__(self) -> None:
        super().__init__()
        self.shown: dict[str, dict[str, Any]] = {}

    def answer(self, request: LLMRequest) -> dict[str, Any]:
        self.shown[request.stage] = sent(request)["facts"]
        return super().answer(request)


async def test_lessons_and_learned_limits_are_in_the_packets_that_evening(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.brain = Listener()
    x = Learning(w.store.root)
    x.append("lesson", EVENINGS[80], agent="catalyst", step="ignition", text="先看公告")
    x.append("lesson", EVENINGS[81], agent="social", step="stage", text="看人数")
    x.append("adopted", EVENINGS[82], limit="scarce_fee_pct", value=8.0, before=10.0)
    assert (await run_team(EVENING, w.deps())).status == "ok"
    shown = w.brain.shown
    assert shown["catalyst"]["lessons"] == ["[ignition] 先看公告"]
    assert shown["portfolio"]["lessons"] == ["[stage] 看人数", "[ignition] 先看公告"]
    assert shown["portfolio"]["limits.scarce_fee_pct"] == 8.0
    assert w.settings.team.method.scarce_fee_pct == 10.0  # the owner's file stays


async def test_an_evening_undoes_what_failed_and_looks_again_at_what_waits(tmp_path: Path) -> None:
    # NA stands at 19.4%. The owner's bar is 25%, the learned one 19%: bought, and it crashes.
    days = sessions(230, START)
    closes, volumes = [10.0] * 85 + [11.0] * 5 + [5.0] * 140, [1e6] * 85 + [4e6] + [1e6] * 144
    na = make_bars(closes, volumes=volumes, start=START)
    w = World(tmp_path, bars=Bars({"NA": na, "NB": make_bars([10.0] * 230, start=START)}))
    strict = TeamMethodCfg(min_probability=0.25, max_against=2)
    w.settings = team_settings(
        data_root=str(w.store.root), method=strict, learning=TeamLearningCfg(min_cases=1)
    )
    x = Learning(w.store.root)
    x.append("adopted", days[80], limit="min_probability", value=0.19, before=0.25)
    x.append("proposed", days[80], limit="scarce_fee_pct", value=9.0)
    await run_team(EVENING, w.deps())
    assert [o.ticker for o in w.store.orders()] == ["NA"]
    # The last session of NA's 126 is the 211th from the start.
    for day, kinds in ((210, []), (211, ["undone"])):
        late = datetime.combine(days[day], time(19, 5), tzinfo=NY).astimezone(UTC)
        r = await run_team(late, w.deps())
        assert r.session == days[day]
        assert [e["event"] for e in x.events()] == ["adopted", "proposed", "tested", *kinds]
    assert x.method(strict) == strict
    assert r.report_path is not None
    assert "撤回放宽的规则 min_probability" in r.report_path.read_text()


async def test_a_buy_that_the_gap_prevented_is_a_miss_and_says_so(tmp_path: Path) -> None:
    # Decided at 11, opened at 13 (+18%), and 27 a week later.
    closes, volumes = [10.0] * 85 + [11.0] + [13.0] * 3 + [27.0] * 30, [1e6] * 85 + [4e6]
    na = make_bars(closes, volumes=volumes + [1e6] * 33, start=START)
    # NB doubles without any volume, so it never was a breakout.
    quiet = make_bars([10.0] * 88 + [21.0] * 31, start=START)
    w = World(tmp_path, bars=Bars({"NA": na, "NB": quiet}))
    await run_team(EVENING, w.deps())
    assert [o.ticker for o in w.store.orders()] == ["NA"]
    w.brain = later = Doubter()
    r = await run_team(datetime(2026, 12, 15, 0, 5, tzinfo=UTC), w.deps())
    assert r.report_path is not None
    page = r.report_path.read_text()
    assert "已经翻倍的突破股有 1 只，买到了 0 只" in page  # noqa: RUF001
    assert "规则之外翻倍的：1 只" in page  # noqa: RUF001
    assert later.shown["misses"] == ["NA"]
    assert later.shown["NA.miss"]["stopped_by"] == ["not_filled"]


# ---------------------------------------------------------- the study's cases
def rising(
    *after: tuple[int, float], n: int = 197, again: int | None = None, split: float = 0.0
) -> pd.DataFrame:
    """9 for 70 sessions, a breakout to 10 on session 70, then as told."""
    closes = [9.0] * 70 + path(*[(d - 70, p) for d, p in after], n=n - 70)
    volumes = [1e6] * n
    for hit in (70, again):
        if hit is not None:
            volumes[hit] = 4e6
    splits = [0.0] * n
    if split:
        splits[90] = split
    return make_bars(closes, volumes=volumes, splits=splits)


def short(settlement: date = D[50], si_pct: float = 0.2) -> pd.DataFrame:
    row = {"ticker": "X", "settlement": settlement, "si_pct": si_pct, "days_to_cover": 3.0}
    return pd.DataFrame([row])


def study(
    bars: pd.DataFrame, si: pd.DataFrame | None = None, *, compat: bool = False, trading: int = 0
) -> list[dict[str, Any]]:
    mode = COMPAT if compat else PRODUCTION
    return cases_for("X", bars, short() if si is None else si, CFG, mode, D[trading])


def test_a_past_breakout_is_bought_at_the_next_open_and_sold_by_the_exits() -> None:
    (won,) = study(rising((80, 20.0)))
    assert (won["session"], won["multiple"]) == (D[70], 2.0)
    assert won["scripted"] == pytest.approx(0.99)  # sold at 20 after 126 sessions, 1% cost
    # It opens 20% higher the next day: a double is counted from there.
    gap = rising((71, 12.0), (80, 20.0), (90, 24.0))
    (from_open,) = study(gap)
    assert (from_open["multiple"], from_open["scripted"]) == (2.0, pytest.approx(0.99))
    crash = rising((75, 7.0), (76, 30.0))  # exactly at the stop, then three times the price
    (lost,) = study(crash)
    assert (lost["multiple"], lost["scripted"]) == (1.0, pytest.approx(-0.31))
    (any_time,) = study(crash, compat=True)
    assert any_time["multiple"] == 3.0


@pytest.mark.parametrize(
    ("si", "n"),
    [
        (short(si_pct=0.15), 1),
        (short(si_pct=0.1499), 0),
        (short(si_pct=float("nan")), 0),
        (short(D[62]), 1),  # public on its eighth business day, the day of the breakout
        (short(D[63]), 0),
        (short(D[70] - timedelta(days=50)), 1),
        (short(D[70] - timedelta(days=51)), 0),
        (short().iloc[:0], 0),
        # The newest one counts, but not before it was public.
        (pd.concat([short(D[50], 0.1), short(D[40])]), 0),
        (pd.concat([short(D[63], 0.1), short(D[40])]), 1),
    ],
)
def test_a_past_breakout_needs_short_interest_that_was_public_and_fresh(
    si: pd.DataFrame, n: int
) -> None:
    assert len(study(rising(), si)) == n


@pytest.mark.parametrize(
    ("split", "n"),
    # 10 in today's prices was 2.00 and 1.90 before a later reverse split.
    [(0.2, 1), (0.19, 0)],
)
def test_the_two_dollar_floor_uses_the_price_people_saw(split: float, n: int) -> None:
    assert len(study(rising(split=split))) == n


@pytest.mark.parametrize(
    ("n_bars", "trading", "cases"),
    [
        (197, 0, 1),  # the 126th session after the breakout is the last bar
        (196, 0, 0),  # not over yet
        (100, 150, 1),  # it stopped trading: kept, or only survivors would count
        (71, 150, 0),  # it never opened again
    ],
)
def test_an_unfinished_window_counts_only_if_the_stock_is_gone(
    n_bars: int, trading: int, cases: int
) -> None:
    assert len(study(rising(n=n_bars), trading=trading)) == cases


@pytest.mark.parametrize(("again", "n"), [(196, 1), (197, 2)])
def test_the_study_too_counts_a_stock_once_in_126_sessions(again: int, n: int) -> None:
    bars = rising((again, 12.0), n=again + 127, again=again)
    si = pd.concat([short(), short(D[again - 15])], ignore_index=True)
    assert len(study(bars, si)) == n


def test_the_rates_of_the_study_count_from_exactly_2x_3x_and_5x() -> None:
    row = {"ticker": "X", "si_pct": 0.2, "days_to_cover": 3.0, "scripted": 0.1}
    cases = pd.DataFrame(
        [row | {"session": date(y, 3, 1), "multiple": m} for y in (2020, 2021) for m in (2, 3, 5)]
        + [row | {"session": date(2021, 3, 1), "multiple": m} for m in (1.99, 2.99)]
    )
    r = summarise(cases)
    assert (r.n, r.x2, r.x3, r.x5) == (8, 7 / 8, 4 / 8, 2 / 8)
    assert r.by_year["x2"].to_dict() == {2020: 1.0, 2021: 0.8}


def test_a_stock_without_short_interest_or_without_bars_is_no_case() -> None:
    si = pd.concat([short(), short().assign(ticker="NO_BARS")])
    r = run_study({"X": rising(), "NO_SI": rising()}, si, CFG, PRODUCTION, still_trading=D[0])
    assert r.cases["ticker"].tolist() == ["X"]


# ----------------------------------------------------------------- the library
def built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bars: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    monkeypatch.setattr(library_module, "study_inputs", lambda _: (bars, short()))
    return build_library(ParquetCache(root=tmp_path), CFG)


def test_the_library_knows_the_evening_and_not_what_came_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = built(tmp_path, monkeypatch, {"X": rising((80, 20.0), split=4.0)}).iloc[0]
    bad = built(tmp_path, monkeypatch, {"X": rising((75, 6.0), split=4.0)}).iloc[0]
    assert (good["doubled"], bad["doubled"]) == (True, False)
    assert good["as_traded_close"] == pytest.approx(40.0)  # before the 4:1 split
    assert good["breakout_day_return"] == pytest.approx(10 / 9 - 1, abs=1e-3)
    # The mean of nineteen days at 9 and one at 10 is 9.05.
    assert good["above_average_20"] == pytest.approx(10 / 9.05 - 1, abs=1e-3)
    ending = ["multiple", "doubled", "scripted"]
    pd.testing.assert_series_equal(good.drop(ending), bad.drop(ending), check_names=False)


def with_settlements(tmp_path: Path) -> ParquetCache:
    cache = ParquetCache(root=tmp_path)
    for i in range(100):
        day = date(2024, 1, 15) - timedelta(days=15 * i)
        cache.write_partition("short_interest", day.isoformat(), pd.DataFrame({"ticker": ["A"]}))
    return cache


def test_too_few_past_cases_keep_the_score_that_is_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(library_module, "build_library", lambda *_: library(199))
    cache = with_settlements(tmp_path)
    old = tmp_path / "start_model.json"
    old.write_text(json.dumps({"kept": True}))
    assert not refresh_library(cache, CFG, tmp_path, D[0])
    assert json.loads(old.read_text()) == {"kept": True}


def test_a_history_without_any_breakout_is_nothing_to_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(library_module, "study_inputs", lambda _: ({}, short()))
    assert not refresh_library(with_settlements(tmp_path), CFG, tmp_path, D[0])
    flat = {"X": make_bars([10.0] * 300)}  # prices, but no breakout
    monkeypatch.setattr(library_module, "study_inputs", lambda _: (flat, short()))
    cache = with_settlements(tmp_path)
    assert not refresh_library(cache, CFG, tmp_path, D[0])
    assert not cache.path_for("case_library", "all").exists()  # looked at again tomorrow
