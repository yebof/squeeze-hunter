"""Phase 2 Task 10: agent position meta (spec 2026-12-12 §6.1-§6.3)."""

from __future__ import annotations

import math
from datetime import date

import pytest

from squeeze_hunter.config import Settings
from squeeze_hunter.execution.agent_meta import (
    position_source,
    rescale_for_split,
    validate_agent_meta,
)
from squeeze_hunter.execution.book import new_position_meta, position_meta_from_decision
from squeeze_hunter.execution.decisions import (
    EntryDecision,
    MarkSnapshot,
    StopParams,
    decide_exit,
)

D9 = date(2026, 6, 9)


def _agent_meta(**over):
    m = new_position_meta(ticker="GME", qty=100, entry_price=100.0, score=0.8, setup_type="CAR")
    m.update(
        source="agent",
        agent_stop_price=85.0,
        horizon_sessions=10,
        run_id="run-1",
        report_id="rep-1",
        agent_trimmed=False,
    )
    m.update(over)
    return m


def test_validate_agent_meta_drops_invalid_fields() -> None:
    m = _agent_meta(
        agent_stop_price=float("nan"),
        horizon_sessions=2.5,
        agent_trimmed="yes",
        run_id=7,
        agent_action={"action": "sell", "session": "2026-06-09", "run_id": "r"},
        last_review_session="no",
    )
    dropped = validate_agent_meta(m)
    assert sorted(dropped) == [
        "agent_action",
        "agent_stop_price",
        "agent_trimmed",
        "horizon_sessions",
        "last_review_session",
        "run_id",
    ]
    assert not set(dropped) & m.keys()
    for bad in (0.0, -5.0, float("inf"), True, "85"):
        assert validate_agent_meta(_agent_meta(agent_stop_price=bad)) == ["agent_stop_price"]


def test_validate_agent_meta_parses_iso_action_session() -> None:
    m = _agent_meta(
        agent_action={"action": "exit", "session": "2026-06-09", "run_id": "run-2"},
        horizon_sessions=10.0,
        last_review_session="2026-06-08",
    )
    assert validate_agent_meta(m) == []
    assert m["agent_action"] == {"action": "exit", "session": D9, "run_id": "run-2"}
    assert m["horizon_sessions"] == 10
    assert type(m["horizon_sessions"]) is int
    assert m["last_review_session"] == date(2026, 6, 8)
    stale = {"action": "trim", "session": D9, "run_id": "r", "reason": "agent_review_stale"}
    assert validate_agent_meta(_agent_meta(agent_action=stale)) == []
    bad = {**stale, "reason": "because"}
    assert validate_agent_meta(_agent_meta(agent_action=bad)) == ["agent_action"]


def test_non_agent_positions_lose_agent_keys() -> None:
    f = new_position_meta(ticker="GME", qty=10, entry_price=100.0, score=9.0, setup_type="CAR")
    assert validate_agent_meta(f) == []
    assert position_source(f) == "factor"
    f.update(
        source="factor",
        agent_stop_price=85.0,
        agent_action={"action": "exit", "session": D9, "run_id": "r"},
    )
    assert sorted(validate_agent_meta(f)) == ["agent_action", "agent_stop_price"]
    weird = _agent_meta(source="robot")
    assert "source" in validate_agent_meta(weird)
    assert weird["source"] == "adopted"
    assert "agent_stop_price" not in weird


def test_non_finite_scores_are_neutralised() -> None:
    m = _agent_meta(current_score=float("nan"), entry_score=float("inf"))
    assert sorted(validate_agent_meta(m)) == ["current_score", "entry_score"]
    assert "current_score" not in m
    assert m["entry_score"] == 0.0


def test_position_meta_from_decision_factor_matches_new_position_meta() -> None:
    d = EntryDecision("GME", 9.0, "CAR", True, None, 5000.0)
    got = position_meta_from_decision(d, qty=50, entry_price=100.0, entry_commission_per_share=0.01)
    want = new_position_meta(
        ticker="GME",
        qty=50,
        entry_price=100.0,
        score=9.0,
        setup_type="CAR",
        entry_commission_per_share=0.01,
    )
    assert got == {**want, "source": "factor"}


def test_position_meta_from_decision_agent_sets_stop_horizon_and_ids() -> None:
    d = EntryDecision(
        "GME",
        0.8,
        "CAR",
        True,
        None,
        4000.0,
        source="agent",
        run_id="run-1",
        report_id="rep-1",
        invalidation_price=85.0,
        horizon_sessions=10,
        target_weight=0.04,
    )
    got = position_meta_from_decision(d, qty=40, entry_price=100.0)
    keys = (
        "source",
        "agent_stop_price",
        "horizon_sessions",
        "run_id",
        "report_id",
        "agent_trimmed",
        "entry_score",
    )
    assert {k: got[k] for k in keys} == {
        "source": "agent",
        "agent_stop_price": 85.0,
        "horizon_sessions": 10,
        "run_id": "run-1",
        "report_id": "rep-1",
        "agent_trimmed": False,
        "entry_score": 0.8,
    }


def test_nan_horizon_dropped_by_meta_helper() -> None:
    d = EntryDecision(
        "GME",
        0.8,
        "CAR",
        True,
        None,
        4000.0,
        source="agent",
        run_id="run-1",
        invalidation_price=float("nan"),
        horizon_sessions=None,
        target_weight=0.04,
    )
    got = position_meta_from_decision(d, qty=40, entry_price=100.0)
    assert "agent_stop_price" not in got
    assert "horizon_sessions" not in got


# --- Phase 4 Task 23: rescale a held agent position when its ticker splits ---

_SPLIT_DAY = date(2026, 12, 10)
_PARAMS = StopParams.from_settings(Settings())


def _held(**over):
    m = new_position_meta(
        ticker="ABCD",
        qty=1000,
        entry_price=1.0,
        score=0.7,
        setup_type="CAR",
        entry_commission_per_share=0.01,
    )
    return m | {"source": "agent", "peak_price": 1.2, "agent_stop_price": 0.9} | over


def test_rescale_for_reverse_split_keeps_stops_live() -> None:
    meta = _held()
    rescale_for_split(meta, 0.1, session=_SPLIT_DAY)  # 1-for-10 reverse split
    assert meta["qty"] == 100
    assert meta["entry_price"] == pytest.approx(10.0)
    # Without post-split bars a reverse-split peak is ambiguous (it may
    # already hold ex-date marks), so it falls back to the rescaled entry.
    assert meta["peak_price"] == pytest.approx(10.0)
    assert meta["agent_stop_price"] == pytest.approx(9.0)
    assert meta["entry_commission_per_share"] == pytest.approx(0.1)
    assert meta["split_adjusted"] == [{"ratio": 0.1, "session": "2026-12-10", "split_dates": []}]
    # The hard stop is live again at post-split prices.
    assert decide_exit(meta, MarkSnapshot.from_quote(8.0), _PARAMS).action == "exit"


def test_rescale_for_forward_split_does_not_trip_agent_stop() -> None:
    meta = _held(qty=100, entry_price=20.0, peak_price=22.0, agent_stop_price=18.0)
    assert decide_exit(dict(meta), MarkSnapshot.from_quote(10.5), _PARAMS).action == "exit"
    rescale_for_split(meta, 2.0, session=_SPLIT_DAY)
    assert decide_exit(meta, MarkSnapshot.from_quote(10.5), _PARAMS).action == "hold"
    assert meta["qty"] == 200


def test_rescale_rounds_qty_down_within_one_share_of_value() -> None:
    meta = _held(qty=1005)
    value = meta["qty"] * meta["entry_price"]
    rescale_for_split(meta, 0.1, session=_SPLIT_DAY)
    assert meta["qty"] == 100
    assert 0 <= value - meta["qty"] * meta["entry_price"] < meta["entry_price"]


def test_rescale_appends_to_the_split_history_and_can_leave_qty_to_the_broker() -> None:
    meta = _held()
    rescale_for_split(meta, 0.5, session=_SPLIT_DAY, rescale_qty=False)
    rescale_for_split(meta, 0.5, session=date(2026, 12, 11), rescale_qty=False)
    assert meta["qty"] == 1000
    assert meta["entry_price"] == pytest.approx(4.0)
    assert [s["ratio"] for s in meta["split_adjusted"]] == [0.5, 0.5]


@pytest.mark.parametrize("ratio", [0.0, -2.0, math.nan, math.inf])
def test_rescale_rejects_a_bad_ratio(ratio: float) -> None:
    meta = _held()
    before = dict(meta)
    with pytest.raises(ValueError, match="split ratio"):
        rescale_for_split(meta, ratio, session=_SPLIT_DAY)
    assert meta == before


def test_reverse_split_peak_already_in_new_units_is_not_divided_again() -> None:
    # Review F13: the ex-date ticks wrote post-split marks into peak_price
    # before the evening rescale; dividing it again armed the trailing stop.
    meta = _held(qty=100, peak_price=10.0)  # ex-date marks ~10 in new units
    rescale_for_split(meta, 0.1, session=_SPLIT_DAY, rescale_qty=False)
    assert meta["entry_price"] == pytest.approx(10.0)
    assert meta["peak_price"] == pytest.approx(10.0)
    assert decide_exit(meta, MarkSnapshot.from_quote(10.0), _PARAMS).action == "hold"


def test_post_split_peak_from_bars_wins_when_given() -> None:
    meta = _held(peak_price=1.2)  # old units: no ex-date ticks
    rescale_for_split(meta, 0.1, session=_SPLIT_DAY, post_split_peak=11.5)
    assert meta["peak_price"] == pytest.approx(11.5)


def test_rescale_records_the_split_dates_it_applied() -> None:
    meta = _held()
    rescale_for_split(meta, 0.1, session=_SPLIT_DAY, split_dates=[date(2026, 12, 9)])
    assert meta["split_adjusted"] == [
        {"ratio": 0.1, "session": "2026-12-10", "split_dates": ["2026-12-09"]}
    ]
