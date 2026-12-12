"""Phase 2 Task 11: agent stop arms in decide_exit (spec 2026-12-12 §6.3)."""

from __future__ import annotations

from datetime import UTC, datetime

from squeeze_hunter.config import Settings
from squeeze_hunter.data.schema import Bar
from squeeze_hunter.execution.agent_meta import validate_agent_meta
from squeeze_hunter.execution.book import new_position_meta
from squeeze_hunter.execution.decisions import MarkSnapshot, StopParams, decide_exit

P = StopParams.from_settings(Settings())


def q(px: float) -> MarkSnapshot:
    return MarkSnapshot.from_quote(px)


def _bar(o: float, h: float, lo: float, c: float) -> Bar:
    return Bar(
        ticker="GME",
        ts=datetime(2026, 6, 10, 4, tzinfo=UTC),
        open=o,
        high=h,
        low=lo,
        close=c,
        volume=1_000_000,
    )


def _factor_meta(**over):
    m = new_position_meta(ticker="GME", qty=100, entry_price=100.0, score=9.0, setup_type="CAR")
    return m | {"source": "factor"} | over


def _agent_meta(**over):
    m = new_position_meta(ticker="GME", qty=100, entry_price=100.0, score=0.8, setup_type="CAR")
    return m | {"source": "agent", "agent_trimmed": False, "run_id": "run-1"} | over


def test_agent_invalidation_is_price_triggered_and_fills_at_low() -> None:
    m = _agent_meta(agent_stop_price=95.0)
    d = decide_exit(m, MarkSnapshot.from_bar(_bar(99, 100, 94, 98)), P)
    assert (d.action, d.reason, d.price_triggered, d.fill_reference) == (
        "exit",
        "agent_invalidation",
        True,
        94.0,
    )
    assert decide_exit(m, MarkSnapshot.from_bar(_bar(99, 100, 96, 98)), P).action == "hold"


def test_agent_stop_below_hard_stop_level_never_fires_before_hard_stop() -> None:
    m = _agent_meta(agent_stop_price=80.0)  # hard-stop level is 88
    assert decide_exit(m, q(87.0), P).reason == "hard_stop"
    assert decide_exit(m, q(89.0), P).action == "hold"


def test_agent_trailing_uses_agents_trailing_for_every_label() -> None:
    for label in ("CAR", "GME", "Mixed"):
        m = _agent_meta(setup_type=label, peak_price=150.0)
        assert decide_exit(m, q(118.5), P).reason == "trailing_stop"
    f = _factor_meta(setup_type="GME", peak_price=150.0)
    assert decide_exit(f, q(118.5), P).action == "hold"


def test_agent_horizon_shortens_time_stop() -> None:
    assert (
        decide_exit(_agent_meta(horizon_sessions=5, bars_held=5), q(100.0), P).reason == "time_stop"
    )
    assert decide_exit(_agent_meta(horizon_sessions=5, bars_held=4), q(100.0), P).action == "hold"
    m = _agent_meta(horizon_sessions=30, bars_held=21)
    assert decide_exit(m, q(100.0), P).reason == "time_stop"


def test_nan_horizon_falls_back_to_global_time_stop() -> None:
    m = _agent_meta(horizon_sessions=float("nan"), bars_held=20)
    assert decide_exit(m, q(100.0), P).action == "hold"  # an unvalidated NaN is ignored by the core
    validate_agent_meta(m)
    assert "horizon_sessions" not in m
    m["bars_held"] = 21
    assert decide_exit(m, q(100.0), P).reason == "time_stop"


def test_factor_position_ignores_agent_keys() -> None:
    f = _factor_meta(agent_stop_price=99.0, horizon_sessions=1, bars_held=3)
    assert decide_exit(f, q(98.0), P).action == "hold"
