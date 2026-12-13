"""Phase 4 Task 1: strict agent schemas and the structured-output schema export."""

from __future__ import annotations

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
