"""Phase 2 Task 8: agent rows in propose_entries (spec 2026-12-12 §6.2)."""

from __future__ import annotations

import pandas as pd
import pytest

from squeeze_hunter.config import Settings
from squeeze_hunter.execution.decisions import SetupStats, propose_entries
from squeeze_hunter.risk.gates import PortfolioState
from tests.execution.test_decisions import _ctx, _ranked


def _agent(*rows) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ticker": t,
                "score": c,
                "setup_type": s,
                "target_weight": w,
                "run_id": "run-1",
                "report_id": f"rep-{t}",
                "invalidation_price": 80.0,
                "horizon_sessions": 10,
            }
            for t, c, s, w in rows
        ]
    )


def _propose(frame, ctx=None, **kw):
    return propose_entries(
        frame,
        PortfolioState(100_000, 100_000, 0.0),
        ctx or _ctx(),
        Settings(),
        score_threshold=0.6,
        stats_for_setup=lambda s: SetupStats(0, 0, None),
        **({"agent_max_weight": 0.04} | kw),
    )


def test_agent_row_sized_by_weight_capped_at_max_position_weight() -> None:
    out = _propose(_agent(("GME", 0.8, "CAR", 0.10), ("AMC", 0.7, "Mixed", 0.02)))
    assert [(d.ticker, d.accepted, d.size_usd) for d in out] == [
        ("GME", True, pytest.approx(4_000.0)),
        ("AMC", True, pytest.approx(2_000.0)),
    ]
    g = out[0]
    assert (
        g.source,
        g.run_id,
        g.report_id,
        g.invalidation_price,
        g.horizon_sessions,
        g.target_weight,
    ) == ("agent", "run-1", "rep-GME", 80.0, 10, 0.10)


def test_agent_row_still_runs_every_gate() -> None:
    out = _propose(
        _agent(("GME", 0.8, "CAR", 0.04), ("AMC", 0.5, "CAR", 0.04)),
        _ctx(earnings_within_3_days={"GME": True}),
    )
    assert out[0].size_usd == pytest.approx(2_000.0)
    assert (out[1].accepted, out[1].reason) == (False, "score_below_threshold")


def test_agent_row_nan_weight_rejected_invalid_size_cap() -> None:
    for w in (float("nan"), None, float("inf"), 0.0, -0.01):
        d = _propose(_agent(("GME", 0.8, "CAR", w)))[0]
        assert (d.accepted, d.reason, d.size_usd, d.source) == (
            False,
            "invalid_size_cap",
            0.0,
            "agent",
        )


def test_unknown_setup_label_rejected_invalid_setup() -> None:
    for label in ("Weak", "car", "Squeeze", ""):
        assert _propose(_agent(("GME", 0.8, label, 0.04)))[0].reason == "invalid_setup"


def test_nan_score_rejected_invalid_score() -> None:
    d = _propose(_agent(("GME", float("nan"), "Squeeze", float("nan"))))[0]
    assert d.reason == "invalid_score"


def test_factor_rows_keep_kelly_and_default_agent_fields() -> None:
    def run(**kw):
        return propose_entries(
            _ranked(("GME", 9.0, "CAR")),
            PortfolioState(100_000, 100_000, 0.0),
            _ctx(),
            Settings(),
            score_threshold=8.0,
            stats_for_setup=lambda s: SetupStats(0, 0, None),
            **kw,
        )

    plain, with_cap = run(), run(agent_max_weight=0.04)
    assert with_cap == plain
    assert (plain[0].source, plain[0].run_id, plain[0].target_weight) == ("factor", None, None)


def test_agent_rows_require_agent_max_weight() -> None:
    with pytest.raises(ValueError, match="agent_max_weight"):
        _propose(_agent(("GME", 0.8, "CAR", 0.04)), agent_max_weight=None)
