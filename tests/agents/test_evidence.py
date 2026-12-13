"""Phase 4 Task 13: the evidence check binds every cited number and post to
the report's ticker."""

from __future__ import annotations

import math
from datetime import date
from typing import Any

import pytest

from squeeze_hunter.agents.evidence import EvidenceResult, check_report, check_review
from squeeze_hunter.agents.schemas import PositionReview, ResearchReport
from squeeze_hunter.agents.tools import ToolLedger
from squeeze_hunter.config import AgentsCfg

S = date(2026, 12, 11)
CFG = AgentsCfg()


def ledger_with() -> ToolLedger:
    led = ToolLedger()
    led.add(
        "get_technicals",
        {"ticker": "GME"},
        {"ticker": "GME", "close": 10.0, "rsi14": 61.0},
        "call_1",
    )
    led.add("get_technicals", {"ticker": "AMC"}, {"ticker": "AMC", "close": 50.0}, "call_2")
    led.add(
        "get_social_evidence",
        {"ticker": "GME", "limit": 5},
        {"ticker": "GME", "posts": [{"post_id": "p1"}], "features": None},
        "call_3",
    )
    led.add(
        "get_social_evidence",
        {"ticker": "AMC", "limit": 5},
        {"ticker": "AMC", "posts": [{"post_id": "p7"}], "features": None},
        "call_4",
    )
    return led


def metric(call_id: str, field: str, value: float) -> dict[str, Any]:
    return {"kind": "metric", "call_id": call_id, "field": field, "value": value}


def post(post_id: str) -> dict[str, Any]:
    return {"kind": "post", "post_id": post_id}


_BASE: dict[str, Any] = dict(
    ticker="GME",
    no_trade=False,
    setup_type="CAR",
    conviction=0.7,
    thesis="t",
    bull_points=[],
    bear_points=[],
    catalysts=[],
    invalidation_price=9.0,
    horizon_sessions=10,
    evidence=[metric("c1", "close", 10.0), post("p1")],
    report_id="2026-12-11_GME_r1",
    session=S,
)


def report(**over: Any) -> ResearchReport:
    if any(isinstance(v, float) and not math.isfinite(v) for v in over.values()):
        # model_copy skips validation so the script check sees the bad value.
        return ResearchReport.model_validate(_BASE).model_copy(update=over)
    return ResearchReport.model_validate({**_BASE, **over})


def _check(r: ResearchReport, candidate: str = "GME") -> EvidenceResult:
    return check_report(
        r, ledger_with(), candidate=candidate, last_close=10.0, cfg=CFG, time_stop_days=21
    )


def test_valid_report_passes() -> None:
    assert _check(report()) == EvidenceResult(True, None)


def test_fabricated_metric_value_rejected() -> None:
    assert _check(report(evidence=[metric("c1", "close", 10.5)])).reason == (
        "evidence_mismatch:value:c1.close"
    )
    assert _check(report(evidence=[metric("c1", "close", 10.09)])).ok


def test_evidence_from_another_tickers_call_rejected() -> None:
    assert _check(report(evidence=[metric("c2", "close", 50.0)])).reason == (
        "evidence_mismatch:other_ticker:c2"
    )


def test_unknown_call_id_and_field_rejected() -> None:
    assert _check(report(evidence=[metric("c9", "close", 10.0)])).reason == (
        "evidence_mismatch:unknown_call_id:c9"
    )
    assert _check(report(evidence=[metric("c1", "nope", 10.0)])).reason == (
        "evidence_mismatch:unknown_field:c1.nope"
    )


def test_post_id_not_returned_for_this_ticker_rejected() -> None:
    assert _check(report(evidence=[post("p7")])).reason == "evidence_mismatch:unknown_post:p7"


def test_evidence_inside_points_is_checked() -> None:
    bad = [{"text": "weak", "evidence": [metric("c1", "rsi14", 99.0)]}]
    assert _check(report(bear_points=bad)).reason == "evidence_mismatch:value:c1.rsi14"
    ok = [{"text": "ok", "evidence": [post("p1")]}]
    assert _check(report(catalysts=ok)).ok


def test_report_for_another_ticker_rejected() -> None:
    assert _check(report(), candidate="AMC").reason == "ticker_mismatch"


@pytest.mark.parametrize(
    ("over", "reason"),
    [
        ({"conviction": 1.2}, "invalid_conviction"),
        ({"conviction": float("nan")}, "invalid_conviction"),
        ({"invalidation_price": 10.0}, "invalid_invalidation"),
        ({"invalidation_price": -1.0}, "invalid_invalidation"),
        ({"invalidation_price": float("inf")}, "invalid_invalidation"),
        ({"horizon_sessions": 22}, "invalid_horizon"),
        ({"horizon_sessions": 0}, "invalid_horizon"),
    ],
)
def test_report_field_ranges(over: dict[str, Any], reason: str) -> None:
    assert _check(report(**over)).reason == reason


def test_no_trade_report_skips_trade_field_checks() -> None:
    r = report(no_trade=True, setup_type=None, invalidation_price=None, horizon_sessions=None)
    assert _check(r).ok


def test_non_finite_metric_value_rejected() -> None:
    r = report().model_copy(
        update={
            "evidence": [
                ResearchReport.model_validate(_BASE)
                .evidence[0]
                .model_copy(update={"value": float("nan")})
            ]
        }
    )
    assert _check(r).reason == "evidence_mismatch:value:c1.close"


def _review(**over: Any) -> PositionReview:
    data = {
        "ticker": "GME",
        "action": "hold",
        "conviction": 0.6,
        "reason": "r",
        "evidence": [metric("c1", "close", 10.0), post("p1")],
        "session": S,
        **over,
    }
    return PositionReview.model_validate(data)


def test_review_checks_ticker_binding_and_posts() -> None:
    led = ledger_with()
    assert check_review(_review(), led, ticker="GME", cfg=CFG) == EvidenceResult(True, None)
    assert (
        check_review(
            _review(evidence=[metric("c2", "close", 50.0)]), led, ticker="GME", cfg=CFG
        ).reason
        == "evidence_mismatch:other_ticker:c2"
    )
    assert (
        check_review(_review(evidence=[post("p7")]), led, ticker="GME", cfg=CFG).reason
        == "evidence_mismatch:unknown_post:p7"
    )
    assert check_review(_review(), led, ticker="AMC", cfg=CFG).reason == "ticker_mismatch"
    assert (
        check_review(_review(conviction=1.5), led, ticker="GME", cfg=CFG).reason
        == "invalid_conviction"
    )


def test_report_without_metric_evidence_is_rejected() -> None:
    # Review F4: a trade report citing nothing passed vacuously.
    assert _check(report(evidence=[])).reason == "evidence_missing"
    assert _check(report(evidence=[post("p1")])).reason == "evidence_missing"


def test_no_trade_report_needs_no_evidence() -> None:
    nt = report(
        no_trade=True, setup_type=None, invalidation_price=None, horizon_sessions=None, evidence=[]
    )
    assert _check(nt) == EvidenceResult(True, None)


def test_review_without_metric_evidence_is_rejected() -> None:
    led = ledger_with()
    assert (
        check_review(_review(evidence=[post("p1")]), led, ticker="GME", cfg=CFG).reason
        == "evidence_missing"
    )


def test_min_metric_evidence_is_configurable() -> None:
    cfg = AgentsCfg.model_validate({"evidence": {"min_metric_evidence": 0}})
    r = report(evidence=[])
    assert check_report(
        r, ledger_with(), candidate="GME", last_close=10.0, cfg=cfg, time_stop_days=21
    ).ok
