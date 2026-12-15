"""Phase 2 Task 17: plan slots and the decision seam (spec 2026-12-12 §6.1)."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from squeeze_hunter.decision.source import (
    PlanSlot,
    PositionAction,
    SourceOutput,
    agent_action_from,
    plan_slot_problem,
    slot_from_output,
)

D = date(2026, 6, 9)
ROW = {
    "ticker": "GME",
    "score": 0.8,
    "setup_type": "CAR",
    "target_weight": 0.04,
    "run_id": "run-1",
    "report_id": "rep-1",
    "invalidation_price": 85.0,
    "horizon_sessions": 10,
}
ACT = PositionAction("AMC", "exit", "thesis broken", "run-1", D)


def test_plan_slot_rejects_rows_on_non_ok_status() -> None:
    with pytest.raises(ValueError, match="status"):
        PlanSlot(
            source="agent", session=D, status="budget_exhausted", score_threshold=0.6, rows=[ROW]
        )
    PlanSlot(
        source="agent",
        session=D,
        status="budget_exhausted",
        score_threshold=0.6,
        rows=[],
        position_actions=[ACT],
    )


def test_plan_slot_round_trips_through_json() -> None:
    slot = PlanSlot(
        source="agent",
        session=D,
        status="ok",
        score_threshold=0.6,
        rows=[ROW],
        position_actions=[ACT],
    )
    assert PlanSlot.from_dict(json.loads(json.dumps(slot.to_dict()))) == slot
    with pytest.raises((KeyError, TypeError, ValueError)):
        PlanSlot.from_dict({"source": "agent"})


def test_plan_slot_problem_reports_stale_and_status() -> None:
    ok = PlanSlot(source="factor", session=D, status="ok", score_threshold=8.0, rows=[])
    assert plan_slot_problem(None, D) == "missing"
    assert plan_slot_problem(ok, D) is None
    assert plan_slot_problem(ok, date(2026, 6, 10)) == "stale:2026-06-09"
    killed = PlanSlot(source="factor", session=D, status="killswitch", score_threshold=8.0, rows=[])
    assert plan_slot_problem(killed, D) == "status:killswitch"


def test_slot_from_output_keeps_plan_columns_only() -> None:
    frame = pd.DataFrame(
        [
            {
                "ticker": "GME",
                "score": np.float64(9.1),
                "setup_type": "CAR",
                "rank": 1,
                "as_of": pd.Timestamp("2026-06-09", tz="UTC"),
                "f1_si_pct": 1.2,
            }
        ]
    )
    out = SourceOutput(
        source="factor",
        status="ok",
        candidates=frame,
        position_actions={},
        held_scores={},
        gate_universe=frozenset({"GME"}),
        score_threshold=8.0,
    )
    slot = slot_from_output(out, D)
    assert slot.rows == [{"ticker": "GME", "score": 9.1, "setup_type": "CAR"}]
    assert type(slot.rows[0]["score"]) is float
    assert slot_from_output(out, D, status="killswitch").rows == []


def test_slot_from_output_keeps_agent_row_columns() -> None:
    row = {
        "ticker": "HTZ",
        "score": 0.7,
        "conviction": 0.7,
        "setup_type": "CAR",
        "target_weight": 0.04,
        "run_id": "r1",
        "report_id": "rep1",
        "invalidation_price": 9.0,
        "horizon_sessions": 10,
        "decision_close": 10.0,
        "limit_price": 10.3,
        "rationale": "x",
        "recheck": "keep",
    }
    out = SourceOutput(
        source="agent",
        status="ok",
        candidates=pd.DataFrame([row]),
        position_actions={},
        held_scores={},
        gate_universe=frozenset({"HTZ"}),
        score_threshold=0.6,
    )
    slot = slot_from_output(out, D)
    assert slot.rows == [row]
    assert PlanSlot.from_dict(json.loads(json.dumps(slot.to_dict()))) == slot


def test_agent_action_from_maps_trim_exit_and_ignores_hold() -> None:
    assert agent_action_from(ACT) == {"action": "exit", "session": D, "run_id": "run-1"}
    assert agent_action_from(PositionAction("GME", "hold", "fine", "run-1", D)) is None
    stale = agent_action_from(PositionAction("GME", "trim", "agent_review_stale", "run-1", D))
    assert stale == {
        "action": "trim",
        "session": D,
        "run_id": "run-1",
        "reason": "agent_review_stale",
    }
