"""P6 Task 2: premarket decision inputs round-trip and reproduce exactly."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd

from squeeze_hunter.config import Settings
from squeeze_hunter.execution.decision_inputs import (
    DecisionInputs,
    decisions_equal,
    decode_decision_inputs,
    encode_decision_inputs,
    reproduce_entries,
)
from squeeze_hunter.execution.decisions import SetupStats, propose_entries
from squeeze_hunter.risk.gates import GateContext, PortfolioState


def _inputs() -> DecisionInputs:
    state = PortfolioState(100_000.0, 60_000.0, 0.4, {"HTZ": 300}, 0)
    ctx = GateContext(
        datetime(2026, 6, 9, 23, 59, 59, 999999, tzinfo=UTC),
        False,
        {"GME": 5e7, "CAR": 9e7},
        {"GME": 365, "CAR": 365},
        frozenset(),
        frozenset({"GME", "CAR"}),
        {"GME": False, "CAR": True},
        {"GME": 0.0, "CAR": 0.0},
    )
    candidates = pd.DataFrame(
        [
            {
                "ticker": "GME",
                "score": 0.72,
                "setup_type": "GME",
                "target_weight": 0.04,
                "run_id": "r1",
                "report_id": "p1",
                "invalidation_price": 20.0,
                "horizon_sessions": 10,
            },
            {
                "ticker": "CAR",
                "score": 0.65,
                "setup_type": "CAR",
                "target_weight": 0.03,
                "run_id": "r1",
                "report_id": "p2",
                "invalidation_price": 90.0,
                "horizon_sessions": 15,
            },
        ]
    )
    settings = Settings()
    stats = {s: SetupStats(0, 0, None) for s in ("GME", "CAR")}
    decisions = propose_entries(
        candidates,
        state,
        ctx,
        settings,
        score_threshold=0.6,
        stats_for_setup=stats.__getitem__,
        agent_max_weight=0.04,
    )
    return DecisionInputs(
        date(2026, 6, 9),
        "agent",
        state,
        ctx,
        candidates,
        0.6,
        0.04,
        stats,
        settings.risk,
        settings.universe.min_days_listed,
        decisions,
    )


def test_decision_inputs_round_trip_reproduces_propose_entries_exactly():
    inputs = _inputs()
    assert [d.size_usd for d in inputs.decisions] == [4000.0, 1500.0]  # CAR halved: earnings
    back = decode_decision_inputs(encode_decision_inputs(inputs))
    assert back.ctx == inputs.ctx
    assert back.state == inputs.state
    assert back.risk == inputs.risk
    assert reproduce_entries(back) == inputs.decisions


def test_reproduction_ignores_sh_env_overrides(monkeypatch):
    inputs = _inputs()  # recorded before the override exists
    monkeypatch.setenv("SH_RISK__MAX_NEW_PER_DAY", "1")
    back = decode_decision_inputs(encode_decision_inputs(inputs))
    assert reproduce_entries(back) == inputs.decisions
    assert sum(d.accepted for d in reproduce_entries(back)) == 2


def test_reproduction_matches_with_invalid_score_row():
    inputs = _inputs()
    bad = pd.concat(
        [
            inputs.candidates,
            pd.DataFrame([{"ticker": "AMC", "score": float("nan"), "setup_type": "CAR"}]),
        ],
        ignore_index=True,
    )
    decisions = propose_entries(
        bad,
        inputs.state,
        inputs.ctx,
        Settings(),
        score_threshold=0.6,
        stats_for_setup=inputs.setup_stats.__getitem__,
        agent_max_weight=0.04,
    )
    assert any(d.reason == "invalid_score" for d in decisions)
    rec = DecisionInputs(**{**inputs.__dict__, "candidates": bad, "decisions": decisions})
    back = decode_decision_inputs(encode_decision_inputs(rec))
    assert decisions_equal(reproduce_entries(back), decisions)
