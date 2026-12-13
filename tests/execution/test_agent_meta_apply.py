"""apply_position_actions: recorded actions reach agent positions only (P5 Task 5)."""

from __future__ import annotations

from datetime import date

from squeeze_hunter.decision.source import PositionAction
from squeeze_hunter.execution.agent_meta import apply_position_actions
from tests.fakes.fake_source import position


def _act(t: str, a: str, why: str = "x") -> PositionAction:
    return PositionAction(ticker=t, action=a, reason=why, run_id="r1", session=date(2026, 12, 14))  # type: ignore[arg-type]


def test_apply_position_actions_touches_agent_positions_only_and_never_softens_an_exit():
    exit_b = {"action": "exit", "session": "2026-12-11", "run_id": "old"}
    pos = {
        "A": position("A", source="factor", score=9.1),
        "B": position("B", source="agent", score=0.7) | {"agent_action": dict(exit_b)},
        "C": position("C", source="agent", score=0.7),
        "E": position("E", source="adopted", score=0.0),
    }
    changed = apply_position_actions(
        pos,
        [
            _act("A", "exit"),
            _act("B", "trim"),
            _act("C", "trim", "agent_review_stale"),
            _act("E", "exit"),
            _act("Z", "exit"),
        ],
    )
    assert changed == ["C"]
    assert "agent_action" not in pos["A"]
    assert "agent_action" not in pos["E"]
    assert pos["B"]["agent_action"] == exit_b
    assert pos["C"]["agent_action"] == {
        "action": "trim",
        "session": date(2026, 12, 14),
        "run_id": "r1",
        "reason": "agent_review_stale",
    }
    assert apply_position_actions(pos, [_act("C", "trim", "agent_review_stale")]) == []


def test_apply_position_actions_escalates_trim_to_exit_and_ignores_hold():
    pos = {"C": position("C", source="agent", score=0.7)}
    assert apply_position_actions(pos, [_act("C", "hold")]) == []
    assert "agent_action" not in pos["C"]
    assert apply_position_actions(pos, [_act("C", "trim"), _act("C", "exit")]) == ["C"]
    assert pos["C"]["agent_action"]["action"] == "exit"
    assert "reason" not in pos["C"]["agent_action"]
