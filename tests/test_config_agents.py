"""Phase 2 Task 2: agent-layer config sections (spec 2026-12-12 §11)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from squeeze_hunter.config import Settings, load_settings

REPO = Path(__file__).resolve().parents[1]


def test_agent_defaults_spend_nothing() -> None:
    s = Settings()
    assert (s.decision.source, s.agents.enabled, s.social.x.enabled) == ("factor", False, False)
    b = s.budget
    assert (
        b.llm_usd_per_trading_session,
        b.x_usd_per_trading_session,
        b.monthly_usd,
        b.evaluation.initial_grant_usd,
        b.prices.models,
    ) == (0.0, 0.0, 0.0, 0.0, {})


def test_agent_source_requires_agents_enabled() -> None:
    with pytest.raises(ValidationError, match=r"agents\.enabled"):
        Settings(decision={"source": "agent"})  # type: ignore[arg-type]


def test_enabled_agents_need_a_price_for_every_model() -> None:
    with pytest.raises(ValidationError, match=r"budget\.prices\.models"):
        Settings(agents={"enabled": True})  # type: ignore[arg-type]


def test_effort_rejects_values_the_strong_model_refuses() -> None:
    for bad in ("none", "minimal"):
        with pytest.raises(ValidationError):
            Settings(agents={"effort": {"research": bad}})  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Settings(agents={"provider": "anthropic"})  # type: ignore[arg-type]


def test_agent_weight_cannot_exceed_position_cap() -> None:
    with pytest.raises(ValidationError, match="max_position_weight"):
        Settings(agents={"enabled": True, "max_position_weight": 0.09})  # type: ignore[arg-type]


def test_tight_position_cap_still_loads_while_agents_are_off() -> None:
    """Merge review of PR #18: an operator who lowered risk.position_cap below
    the agent default (0.04) could no longer start the factor-only daemon."""
    s = Settings(risk={"position_cap": 0.03})  # type: ignore[arg-type]
    assert s.risk.position_cap == 0.03


def test_deadlines_must_be_hh_mm() -> None:
    with pytest.raises(ValidationError):
        Settings(agents={"deadline_et": "9:30pm"})  # type: ignore[arg-type]


def test_example_yaml_pins_agent_and_budget_values() -> None:
    s = load_settings(REPO / "config" / "settings.example.yml")
    a, b = s.agents, s.budget
    assert (a.enabled, s.decision.source) == (False, "factor")
    assert (a.min_conviction, a.max_position_weight, a.trailing_stop, a.no_data_exit_sessions) == (
        0.6,
        0.04,
        0.20,
        5,
    )
    assert (a.discovery.input_rows, a.discovery.max_candidates, a.research.max_tool_calls) == (
        40,
        10,
        12,
    )
    assert (a.evidence.rel_tolerance, a.review.max_stale_sessions, a.recheck.max_gap_up) == (
        0.01,
        2,
        0.15,
    )
    assert (a.recheck.deadline_et, a.universe.dynamic_ttl_days, a.deadline_et) == (
        "07:58",
        10,
        "21:30",
    )
    assert (
        a.provider,
        a.client.timeout_s,
        a.client.verbosity,
        a.research.output_token_ceiling,
    ) == ("openai", 180.0, "low", 16000)
    assert a.models.triage == "gpt-6-luna"
    assert {
        a.models.discovery,
        a.models.research,
        a.models.review,
        a.models.portfolio,
        a.models.recheck,
    } == {"gpt-6.1-sol"}
    assert (a.effort.triage, a.effort.research, a.effort.portfolio) == ("low", "medium", "high")
    assert (
        b.llm_usd_per_trading_session,
        b.x_usd_per_trading_session,
        b.monthly_usd,
        b.evaluation.initial_grant_usd,
    ) == (9, 5, 350, 300)
    sol, luna = b.prices.models["gpt-6.1-sol"], b.prices.models["gpt-6-luna"]
    assert (sol.input, sol.output, sol.cache_read, sol.cache_write) == (2.0, 10.0, 0.10, 2.50)
    assert (luna.input, luna.output, luna.cache_read, luna.cache_write) == (0.10, 0.50, 0.01, 0.125)
    assert set(b.prices.models) == {"gpt-6.1-sol", "gpt-6-luna"} | {
        "gpt-6.2-sol",
        "gpt-6.2-astra",
        "gpt-6.3-astra",
    }
    assert b.prices.x_post_read_usd == 0.005
    # The risk values the agent layer must not move.
    assert (s.risk.position_cap, s.risk.max_positions, s.risk.max_new_per_day) == (0.08, 6, 3)
    assert (s.stops.hard_stop, s.stops.time_stop_days) == (-0.12, 21)


def test_shadow_equity_is_off_in_code_and_set_in_the_example_yaml() -> None:
    assert Settings().agents.shadow_equity_usd == 0.0
    example = load_settings(REPO / "config" / "settings.example.yml")
    assert example.agents.shadow_equity_usd == 100_000.0


def test_shadow_equity_cannot_be_negative() -> None:
    with pytest.raises(ValidationError, match="shadow_equity_usd"):
        Settings(agents={"shadow_equity_usd": -1.0})  # type: ignore[arg-type]
