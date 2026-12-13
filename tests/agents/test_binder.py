"""Phase 4 Task 17: every plan row is bound to its accepted report."""

from __future__ import annotations

import math
from datetime import date
from typing import Any

import pytest

from squeeze_hunter.agents.binder import SEVERITY, bind_plan, more_severe
from squeeze_hunter.agents.schemas import PlanEntry, PositionReview, ResearchReport, TradePlan
from squeeze_hunter.config import AgentsCfg
from squeeze_hunter.decision.source import PositionAction

S = date(2026, 12, 11)
CFG = AgentsCfg()
CLOSES = {"GME": 10.0, "BAD": 10.0, "AMC": 5.0}


def _report(ticker: str = "GME", report_id: str = "R1", **over: Any) -> ResearchReport:
    return ResearchReport.model_validate(
        {
            "ticker": ticker,
            "no_trade": False,
            "setup_type": "CAR",
            "conviction": 0.7,
            "thesis": "t",
            "bull_points": [],
            "bear_points": [],
            "catalysts": [],
            "invalidation_price": 9.0,
            "horizon_sessions": 10,
            "evidence": [],
            "report_id": report_id,
            "session": S,
            **over,
        }
    )


REPORTS = {
    "R1": _report(),
    "RB": _report("BAD", "RB"),
    "RN": _report(
        "AMC", "RN", no_trade=True, setup_type=None, invalidation_price=None, horizon_sessions=None
    ),
}


def entry(**over: Any) -> dict[str, Any]:
    return {
        "ticker": "GME",
        "report_id": "R1",
        "setup_type": "CAR",
        "conviction": 0.7,
        "target_weight": 0.03,
        "limit_price": None,
        "invalidation_price": 9.0,
        "horizon_sessions": 10,
        "rationale": "r",
        **over,
    }


def _entry_model(e: dict[str, Any]) -> PlanEntry:
    if any(isinstance(v, float) and not math.isfinite(v) for v in e.values()):
        return PlanEntry.model_construct(**e)  # skip validation so the binder sees NaN/inf
    return PlanEntry.model_validate(e)


def bind(
    *entries: dict[str, Any],
    actions: list[dict[str, Any]] | None = None,
    reviews: dict[str, PositionReview] | None = None,
    held_agent: set[str] | None = None,
):
    plan = TradePlan.model_validate({"entries": [], "position_actions": actions or []})
    plan = plan.model_copy(update={"entries": [_entry_model(e) for e in entries]})
    return bind_plan(
        plan,
        REPORTS,
        reviews or {},
        held_agent=held_agent or set(),
        eligible=lambda t: t != "BAD",
        last_close=CLOSES.get,
        cfg=CFG,
        time_stop_days=21,
        run_id="r1",
        session=S,
    )


def test_inflated_conviction_and_loose_terms_are_bound_to_the_report() -> None:
    b = bind(
        entry(
            conviction=0.95,
            invalidation_price=8.0,
            horizon_sessions=30,
            target_weight=0.08,
            limit_price=10.2,
        )
    )
    (row,) = b.rows
    assert row["conviction"] == row["score"] == 0.7
    assert row["invalidation_price"] == 9.0
    assert row["horizon_sessions"] == 10
    assert row["target_weight"] == 0.04
    assert row["decision_close"] == 10.0
    assert (row["ticker"], row["setup_type"], row["run_id"], row["report_id"]) == (
        "GME",
        "CAR",
        "r1",
        "R1",
    )
    assert row["limit_price"] == 10.2
    assert set(row) == {
        "ticker",
        "score",
        "conviction",
        "setup_type",
        "target_weight",
        "run_id",
        "report_id",
        "invalidation_price",
        "horizon_sessions",
        "limit_price",
        "decision_close",
        "rationale",
    }


@pytest.mark.parametrize(
    ("over", "reason"),
    [
        ({"setup_type": "GME"}, "setup_mismatch"),
        ({"report_id": "nope"}, "unknown_report"),
        ({"ticker": "AMC"}, "report_ticker_mismatch"),
        ({"ticker": "AMC", "report_id": "RN"}, "report_no_trade"),
        ({"ticker": "gme!"}, "invalid_ticker"),
        ({"target_weight": float("nan")}, "invalid_weight"),
        ({"target_weight": 0.0}, "zero_weight"),
        ({"target_weight": -0.5}, "zero_weight"),
        ({"invalidation_price": 10.5}, "invalid_invalidation"),
        ({"horizon_sessions": 0}, "invalid_horizon"),
        ({"conviction": float("nan")}, "invalid_conviction"),
        ({"limit_price": -1.0}, "invalid_limit"),
        ({"limit_price": float("inf")}, "invalid_limit"),
    ],
)
def test_bad_rows_are_dropped_with_reason(over: dict[str, Any], reason: str) -> None:
    b = bind(entry(**over))
    assert b.rows == []
    assert b.dropped[0][1] == reason


def test_no_last_close_is_dropped() -> None:
    reports = {**REPORTS, "RK": _report("KOSS", "RK")}
    plan = TradePlan.model_validate(
        {"entries": [entry(ticker="KOSS", report_id="RK")], "position_actions": []}
    )
    b = bind_plan(
        plan,
        reports,
        {},
        held_agent=set(),
        eligible=lambda t: True,
        last_close=CLOSES.get,
        cfg=CFG,
        time_stop_days=21,
        run_id="r1",
        session=S,
    )
    assert b.dropped == [("KOSS", "no_last_close")]


def test_duplicate_ticker_keeps_the_first() -> None:
    b = bind(entry(), entry(target_weight=0.01))
    assert [r["target_weight"] for r in b.rows] == [0.03]
    assert b.dropped == [("GME", "duplicate")]


def test_ineligible_today_is_dropped() -> None:
    b = bind(entry(ticker="BAD", report_id="RB"))
    assert b.rows == []
    assert b.dropped == [("BAD", "ineligible")]


def _rev(ticker: str, action: str) -> PositionReview:
    return PositionReview.model_validate(
        {
            "ticker": ticker,
            "action": action,
            "conviction": 0.5,
            "reason": "r",
            "evidence": [],
            "session": S,
        }
    )


def test_plan_escalates_reviews_but_never_softens() -> None:
    b = bind(
        actions=[
            {"ticker": t, "action": a, "reason": "p"}
            for t, a in (("GME", "hold"), ("AMC", "exit"), ("KOSS", "trim"))
        ],
        reviews={"GME": _rev("GME", "exit"), "AMC": _rev("AMC", "trim")},
        held_agent={"GME", "AMC", "IDLE"},
    )
    assert {(a.ticker, a.action) for a in b.position_actions} == {("GME", "exit"), ("AMC", "exit")}
    assert ("KOSS", "not_agent_held") in b.dropped
    assert all(a.run_id == "r1" and a.session == S for a in b.position_actions)


def test_more_severe_ties_keep_the_first() -> None:
    a = PositionAction("GME", "trim", "review", "r1", S)
    b = PositionAction("GME", "trim", "plan", "r1", S)
    assert more_severe(a, b) is a
    assert more_severe(None, b) is b
    assert more_severe(a, None) is a
    assert SEVERITY == {"hold": 0, "trim": 1, "exit": 2}
