"""Phase 2 Task 11: agent stop arms in decide_exit (spec 2026-12-12 §6.3)."""

from __future__ import annotations

from datetime import UTC, date, datetime

from squeeze_hunter.config import Settings
from squeeze_hunter.data.schema import Bar
from squeeze_hunter.execution.agent_meta import validate_agent_meta
from squeeze_hunter.execution.book import new_position_meta
from squeeze_hunter.execution.decisions import (
    MarkSnapshot,
    StopParams,
    apply_exit_decision,
    apply_exit_fill,
    decide_exit,
)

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


TRIM = {"action": "trim", "session": date(2026, 6, 9), "run_id": "run-2"}
EXIT = {"action": "exit", "session": date(2026, 6, 9), "run_id": "run-2"}


def test_agent_hold_never_suppresses_a_stop() -> None:
    assert decide_exit(_agent_meta(), q(87.0), P).reason == "hard_stop"  # no action == hold
    assert decide_exit(_agent_meta(agent_action=TRIM), q(87.0), P).reason == "hard_stop"


def test_agent_exit_outranks_same_step_decay_halve() -> None:
    d = decide_exit(_agent_meta(current_score=0.4, agent_action=EXIT), q(100.0), P)  # 50% decay
    assert (d.action, d.reason, d.qty) == ("exit", "agent_exit", 100)


def test_agent_trim_after_decay_halve() -> None:
    d = decide_exit(_agent_meta(halved=True, qty=50, agent_action=TRIM), q(100.0), P)
    assert (d.action, d.reason, d.qty) == ("trim", "agent_trim", 25)


def test_decay_halve_after_agent_trim() -> None:
    d = decide_exit(_agent_meta(agent_trimmed=True, qty=50, current_score=0.4), q(100.0), P)
    assert (d.action, d.reason, d.qty) == ("halve", "signal_decay_50", 25)


def test_agent_action_fills_at_open_reference() -> None:
    bar = _bar(101, 103, 99, 102)
    d = decide_exit(_agent_meta(agent_action=EXIT), MarkSnapshot.at_open(101.0, bar), P)
    assert (d.action, d.fill_reference, d.price_triggered) == ("exit", 101.0, False)
    d2 = decide_exit(_agent_meta(agent_action=EXIT), MarkSnapshot.from_bar(bar), P)
    assert d2.fill_reference == 102.0


def test_review_stale_reason_is_kept() -> None:
    d = decide_exit(_agent_meta(agent_action=TRIM | {"reason": "agent_review_stale"}), q(100.0), P)
    assert (d.action, d.reason) == ("trim", "agent_review_stale")


def test_one_share_trim_is_consumed_without_an_order() -> None:
    m = _agent_meta(qty=1, agent_action=TRIM)
    d = decide_exit(m, q(100.0), P)
    assert (d.action, d.agent_trimmed) == ("hold", True)
    apply_exit_decision(m, d)
    assert m["agent_trimmed"] is True
    assert "agent_action" not in m


def test_apply_exit_fill_consumes_trim_only_on_fill() -> None:
    m = _agent_meta(qty=50, agent_action=TRIM)
    d = decide_exit(m, q(100.0), P)
    apply_exit_decision(m, d)
    assert m["agent_trimmed"] is False
    assert "agent_action" in m
    assert apply_exit_fill(m, d, 25) is False
    assert (m["qty"], m["agent_trimmed"], "agent_action" in m) == (25, True, False)
    assert decide_exit(m, q(100.0), P).action == "hold"
