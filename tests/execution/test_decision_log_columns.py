"""Phase 2 Task 9: additive DecisionLog columns (spec 2026-12-12 §9)."""

from __future__ import annotations

import math
from datetime import UTC, datetime

from squeeze_hunter.execution.decision_log import DecisionLog
from squeeze_hunter.execution.decisions import EntryDecision

LEGACY = ["date", "ticker", "score", "setup_type", "accepted", "reason", "size_usd", "source"]


def test_decision_log_records_run_id_conviction_and_target_weight() -> None:
    log = DecisionLog()
    log.record(
        datetime(2026, 6, 9, tzinfo=UTC),
        [
            EntryDecision(
                "GME",
                0.8,
                "CAR",
                True,
                None,
                4000.0,
                source="agent",
                run_id="run-1",
                target_weight=0.04,
            ),
            EntryDecision("AMC", 9.0, "CAR", False, "kelly_zero", 0.0),
        ],
        source="backtest",
    )
    f = log.to_frame()
    assert list(f.columns) == [*LEGACY, "run_id", "conviction", "target_weight"]
    agent, factor = f.iloc[0], f.iloc[1]
    assert (agent["run_id"], agent["conviction"], agent["target_weight"]) == ("run-1", 0.8, 0.04)
    assert factor["run_id"] is None
    assert math.isnan(factor["conviction"])
    assert math.isnan(factor["target_weight"])
