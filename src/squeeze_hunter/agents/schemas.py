"""Strict pydantic models for every agent output, and `api_schema`, which turns
one into a JSON schema OpenAI strict structured output accepts (spec 2026-12-12
§5, provider amendment). Models carry no range constraints: ranges are checked
by scripts, so a schema never depends on keywords a provider may reject."""

from __future__ import annotations

import copy
from collections.abc import Collection
from datetime import date
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SetupType = Literal["CAR", "GME", "Mixed"]
ReviewAction = Literal["hold", "trim", "exit"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Claim(_Strict):
    kind: Literal[
        "si_pct",
        "days_to_cover",
        "borrow_fee",
        "float",
        "catalyst",
        "options_flow",
        "price_target",
        "other",
    ]
    value_text: str


class PostLabel(_Strict):
    post_id: str
    tickers: list[str]
    squeeze_related: bool
    stance: Literal["bullish", "bearish", "neutral", "unclear"]
    claims: list[Claim]
    promo_flags: list[str]


class TriageBatch(_Strict):
    labels: list[PostLabel]


class ShortlistItem(_Strict):
    ticker: str
    reason: str


class DroppedItem(_Strict):
    ticker: str
    reason: str


class DiscoveryOutput(_Strict):
    shortlist: list[ShortlistItem]
    dropped: list[DroppedItem]


class MetricEvidence(_Strict):
    kind: Literal["metric"]
    call_id: str = Field(description="The call_id of the tool result that returned the number.")
    field: str = Field(
        description=(
            "Dot path from the top level of that tool result to a number, copied exactly"
            " (for example latest.si_pct_float, rows.-1.close or"
            " factors.f1_si_pct.percentile). Never a null or true/false field."
        )
    )
    value: float


class PostEvidence(_Strict):
    kind: Literal["post"]
    post_id: str = Field(
        description="A post_id that get_social_evidence returned for this ticker in this run."
    )


Evidence = Annotated[MetricEvidence | PostEvidence, Field(discriminator="kind")]


class Point(_Strict):
    text: str
    evidence: list[Evidence]


class ResearchReportDraft(_Strict):
    ticker: str
    no_trade: bool
    setup_type: SetupType | None
    conviction: float
    thesis: str
    bull_points: list[Point]
    bear_points: list[Point]
    catalysts: list[Point]
    invalidation_price: float | None
    horizon_sessions: int | None
    evidence: list[Evidence]

    @model_validator(mode="after")
    def _trade_fields(self) -> ResearchReportDraft:
        if not self.no_trade:
            missing = [
                name
                for name in ("setup_type", "invalidation_price", "horizon_sessions")
                if getattr(self, name) is None
            ]
            if missing:
                raise ValueError(f"trade report is missing {', '.join(missing)}")
        return self


class ResearchReport(ResearchReportDraft):
    """Script-assigned `report_id` and `session`; never written by the model."""

    report_id: str
    session: date


class PositionReviewDraft(_Strict):
    ticker: str
    action: ReviewAction
    conviction: float
    reason: str
    evidence: list[Evidence]


class PositionReview(PositionReviewDraft):
    session: date


class PlanEntry(_Strict):
    ticker: str
    report_id: str
    setup_type: SetupType
    conviction: float
    target_weight: float
    limit_price: float | None
    invalidation_price: float
    horizon_sessions: int
    rationale: str


class PlanAction(_Strict):
    ticker: str
    action: ReviewAction
    reason: str


class TradePlan(_Strict):
    entries: list[PlanEntry]
    position_actions: list[PlanAction]


class RecheckResult(_Strict):
    ticker: str
    decision: Literal["keep", "shrink", "cancel"]
    new_weight: float | None
    reason: str


# Keywords OpenAI strict mode rejects or ignores; dropped so the schema stays
# provider-portable (ranges are checked by scripts). `const` becomes a
# single-value `enum` and `oneOf` becomes `anyOf` instead of being dropped.
_DROP = frozenset(
    {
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
        "discriminator",
        "default",
    }
)


def _strictify(node: Any) -> Any:
    if isinstance(node, list):
        return [_strictify(v) for v in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in _DROP:
            continue
        if key == "const":
            out["enum"] = [value]
        elif key == "oneOf":
            out["anyOf"] = _strictify(value)
        elif key in ("properties", "$defs"):
            out[key] = {name: _strictify(sub) for name, sub in value.items()}
        else:
            out[key] = _strictify(value)
    if "properties" in out:
        out["additionalProperties"] = False
        out["required"] = list(out["properties"])
    return out


def api_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The model's JSON schema in the form OpenAI strict structured output
    accepts: object root, `additionalProperties: false` and every property
    required on every object, no `const`/`oneOf`/range keywords."""
    return _strictify(model.model_json_schema())


_POST_REF = "#/$defs/PostEvidence"


def _without_post_ref(node: Any) -> Any:
    if isinstance(node, list):
        return [_without_post_ref(v) for v in node]
    if not isinstance(node, dict):
        return node
    out = {k: _without_post_ref(v) for k, v in node.items()}
    union = out.get("anyOf")
    if isinstance(union, list) and {"$ref": _POST_REF} in union:
        kept = [v for v in union if v != {"$ref": _POST_REF}]
        del out["anyOf"]
        if len(kept) == 1 and isinstance(kept[0], dict):
            out.update(kept[0])
        else:
            out["anyOf"] = kept
    return out


def narrow_post_evidence(schema: dict[str, Any], post_ids: Collection[str]) -> dict[str, Any]:
    """A copy of an `api_schema` whose post evidence can only name `post_ids`
    (spec 2026-12-12 §5.7): an enum of them, or no post evidence at all when
    there are none. It narrows what the model can write; the evidence check
    still runs on the answer."""
    out = copy.deepcopy(schema)
    defs = out.get("$defs", {})
    if "PostEvidence" not in defs:
        return out
    if not post_ids:
        del defs["PostEvidence"]
        return _without_post_ref(out)
    defs["PostEvidence"]["properties"]["post_id"]["enum"] = sorted(set(post_ids))
    return out
