"""Evidence check (spec 2026-12-12 §5.7): a report or review passes only if
every cited number matches a tool result recorded in this run for the same
ticker, every cited post was returned for that ticker, and its trade fields
are in range. A failed report is logged and dropped, never repaired."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from squeeze_hunter.agents.schemas import (
    Evidence,
    MetricEvidence,
    PositionReview,
    PostEvidence,
    ResearchReport,
    narrow_post_evidence,
)
from squeeze_hunter.agents.tools import ToolLedger, resolve_field
from squeeze_hunter.config import AgentsCfg

_SETUPS = frozenset({"CAR", "GME", "Mixed"})
_ACTIONS = frozenset({"hold", "trim", "exit"})


@dataclass(frozen=True)
class EvidenceResult:
    ok: bool
    reason: str | None


_OK = EvidenceResult(True, None)


def _fail(reason: str) -> EvidenceResult:
    return EvidenceResult(False, reason)


def iter_evidence(item: ResearchReport | PositionReview) -> Iterator[Evidence]:
    """Top-level evidence plus every point's evidence."""
    yield from item.evidence
    if isinstance(item, ResearchReport):
        for points in (item.bull_points, item.bear_points, item.catalysts):
            for point in points:
                yield from point.evidence


def posts_for(ledger: ToolLedger, ticker: str) -> set[str]:
    """The post ids get_social_evidence returned for `ticker` in this run: the
    only posts a report or review may cite."""
    out: set[str] = set()
    for rec in ledger.entries.values():
        if rec.name == "get_social_evidence" and rec.args.get("ticker") == ticker:
            for p in rec.result.get("posts") or []:
                if isinstance(p, dict) and "post_id" in p:
                    out.add(str(p["post_id"]))
    return out


def answer_schema(schema: dict[str, Any], ledger: ToolLedger, ticker: str) -> dict[str, Any]:
    """The final-answer schema for this point of the loop: post evidence only
    for the posts returned so far (spec 2026-12-12 §5.7)."""
    return narrow_post_evidence(schema, posts_for(ledger, ticker))


def _check_evidence(
    item: ResearchReport | PositionReview, ledger: ToolLedger, ticker: str, cfg: AgentsCfg
) -> EvidenceResult:
    posts: set[str] | None = None
    for ev in iter_evidence(item):
        if isinstance(ev, MetricEvidence):
            rec = ledger.entries.get(ev.call_id)
            if rec is None:
                return _fail(f"evidence_mismatch:unknown_call_id:{ev.call_id}")
            if rec.args.get("ticker") != ticker:
                return _fail(f"evidence_mismatch:other_ticker:{ev.call_id}")
            recorded = resolve_field(rec.result, ev.field)
            if recorded is None:
                return _fail(f"evidence_mismatch:unknown_field:{ev.call_id}.{ev.field}")
            tolerance = max(cfg.evidence.rel_tolerance * abs(recorded), cfg.evidence.abs_tolerance)
            if not math.isfinite(ev.value) or abs(ev.value - recorded) > tolerance:
                return _fail(f"evidence_mismatch:value:{ev.call_id}.{ev.field}")
        elif isinstance(ev, PostEvidence):
            if posts is None:
                posts = posts_for(ledger, ticker)
            if ev.post_id not in posts:
                return _fail(f"evidence_mismatch:unknown_post:{ev.post_id}")
    return _OK


def _enough_metrics(item: ResearchReport | PositionReview, cfg: AgentsCfg) -> bool:
    """Cited metrics are already bound to this ticker by `_check_evidence`."""
    n = sum(isinstance(ev, MetricEvidence) for ev in iter_evidence(item))
    return n >= cfg.evidence.min_metric_evidence


def _conviction_ok(value: float) -> bool:
    return isinstance(value, int | float) and math.isfinite(value) and 0.0 <= value <= 1.0


def check_report(
    report: ResearchReport,
    ledger: ToolLedger,
    *,
    candidate: str,
    last_close: float,
    cfg: AgentsCfg,
    time_stop_days: int,
) -> EvidenceResult:
    if report.ticker != candidate:
        return _fail("ticker_mismatch")
    result = _check_evidence(report, ledger, report.ticker, cfg)
    if not result.ok or report.no_trade:
        return result
    if not _enough_metrics(report, cfg):
        return _fail("evidence_missing")
    if report.setup_type not in _SETUPS:
        return _fail("invalid_setup")
    if not _conviction_ok(report.conviction):
        return _fail("invalid_conviction")
    inv = report.invalidation_price
    if inv is None or not math.isfinite(inv) or inv <= 0 or inv >= last_close:
        return _fail("invalid_invalidation")
    horizon = report.horizon_sessions
    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, int)
        or not 1 <= horizon <= time_stop_days
    ):
        return _fail("invalid_horizon")
    return _OK


def check_review(
    review: PositionReview, ledger: ToolLedger, *, ticker: str, cfg: AgentsCfg
) -> EvidenceResult:
    if review.ticker != ticker:
        return _fail("ticker_mismatch")
    result = _check_evidence(review, ledger, ticker, cfg)
    if not result.ok:
        return result
    if not _enough_metrics(review, cfg):
        return _fail("evidence_missing")
    if review.action not in _ACTIONS:
        return _fail("invalid_action")
    if not _conviction_ok(review.conviction):
        return _fail("invalid_conviction")
    return _OK
