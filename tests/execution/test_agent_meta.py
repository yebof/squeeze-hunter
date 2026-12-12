"""Phase 2 Task 10: agent position meta (spec 2026-12-12 §6.1-§6.3)."""

from __future__ import annotations

from datetime import date

from squeeze_hunter.execution.agent_meta import position_source, validate_agent_meta
from squeeze_hunter.execution.book import new_position_meta, position_meta_from_decision
from squeeze_hunter.execution.decisions import EntryDecision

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
