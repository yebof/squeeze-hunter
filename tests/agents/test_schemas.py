"""Phase 4 Task 1: strict agent schemas and the structured-output schema export."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import date
from typing import Any

import pytest
from pydantic import ValidationError

from squeeze_hunter.agents.schemas import (
    DiscoveryOutput,
    MetricEvidence,
    PositionReviewDraft,
    RecheckResult,
    ResearchReport,
    ResearchReportDraft,
    TradePlan,
    TriageBatch,
    api_schema,
    narrow_post_evidence,
)

_BASE: dict[str, Any] = dict(
    ticker="GME",
    no_trade=False,
    setup_type="CAR",
    conviction=0.7,
    thesis="t",
    bull_points=[],
    bear_points=[],
    catalysts=[],
    invalidation_price=9.5,
    horizon_sessions=10,
    evidence=[{"kind": "metric", "call_id": "c1", "field": "close", "value": 10.0}],
)
_FORBIDDEN = {
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "pattern",
    "oneOf",
    "discriminator",
    "default",
    "const",
}


def _walk(node: Any) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


def test_research_report_requires_trade_fields_unless_no_trade() -> None:
    r = ResearchReport.model_validate(
        {**_BASE, "report_id": "2026-12-11_GME_r1", "session": date(2026, 12, 11)}
    )
    assert isinstance(r.evidence[0], MetricEvidence)
    for bad in (
        {"setup_type": None},
        {"setup_type": "Weak"},
        {"bonus": 1},
        {"horizon_sessions": 10.5},
    ):
        with pytest.raises(ValidationError):
            ResearchReportDraft.model_validate({**_BASE, **bad})
    ResearchReportDraft.model_validate(
        {
            **_BASE,
            "no_trade": True,
            "setup_type": None,
            "invalidation_price": None,
            "horizon_sessions": None,
        }
    )


def test_api_schema_uses_only_structured_output_keywords() -> None:
    for model in (
        TriageBatch,
        DiscoveryOutput,
        ResearchReportDraft,
        PositionReviewDraft,
        TradePlan,
        RecheckResult,
    ):
        for node in _walk(api_schema(model)):
            assert not (_FORBIDDEN & node.keys()), (model.__name__, node)
            if node.get("type") == "object" and "properties" in node:
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
        root = api_schema(model)
        assert root["type"] == "object"
        assert "anyOf" not in root
    kinds = [
        n for n in _walk(api_schema(ResearchReportDraft)) if n.get("enum") in (["metric"], ["post"])
    ]
    assert len(kinds) == 2


def test_post_evidence_leaves_the_schema_when_no_post_was_returned() -> None:
    """Full sim 2026-12-14: 96 of 645 research reports were dropped for citing
    post ids no tool returned ("none", "p1", "placeholder"...) while every
    get_social_evidence call had returned zero posts. With no returned post the
    final-answer schema offers no post evidence at all."""
    base = api_schema(ResearchReportDraft)
    narrowed = narrow_post_evidence(base, set())
    assert "PostEvidence" not in json.dumps(narrowed)
    metric_only = {"$ref": "#/$defs/MetricEvidence"}
    assert narrowed["properties"]["evidence"]["items"] == metric_only
    assert narrowed["$defs"]["Point"]["properties"]["evidence"]["items"] == metric_only
    assert "PostEvidence" in json.dumps(base)  # the input schema is not mutated


def test_post_ids_in_the_schema_are_limited_to_returned_posts() -> None:
    narrowed = narrow_post_evidence(api_schema(PositionReviewDraft), {"t3_b", "t3_a"})
    post_id = narrowed["$defs"]["PostEvidence"]["properties"]["post_id"]
    assert post_id["enum"] == ["t3_a", "t3_b"]
    assert post_id["type"] == "string"


def test_evidence_fields_describe_how_to_cite() -> None:
    """Full sim 2026-12-14: 51 reports were dropped for unknown fields, mostly
    factor paths without their `factors.` prefix or a true/false `missing` flag."""
    defs = api_schema(ResearchReportDraft)["$defs"]
    field = defs["MetricEvidence"]["properties"]["field"]["description"]
    assert "factors.f1_si_pct.percentile" in field
    assert "top level" in field
    post_id = defs["PostEvidence"]["properties"]["post_id"]["description"]
    assert "get_social_evidence" in post_id
