"""Record what premarket sized an entry plan from, and reproduce it exactly
(spec 2026-12-12 §10.2). One `decision_inputs` row per slot source, keyed by
the plan session."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import date, datetime
from typing import Any

import pandas as pd

from squeeze_hunter.config import RiskCfg, Settings, UniverseCfg
from squeeze_hunter.execution.decisions import EntryDecision, SetupStats, propose_entries
from squeeze_hunter.records import RecordStore
from squeeze_hunter.risk.gates import GateContext, PortfolioState

KIND = "decision_inputs"


@dataclass(frozen=True)
class DecisionInputs:
    plan_session: date
    slot_source: str
    state: PortfolioState
    ctx: GateContext
    candidates: pd.DataFrame
    score_threshold: float
    agent_max_weight: float | None
    setup_stats: dict[str, SetupStats]  # one entry per setup_type present in candidates
    risk: RiskCfg
    min_days_listed: int
    decisions: list[EntryDecision]


def _default(v: Any) -> Any:
    if isinstance(v, (frozenset, set)):
        return sorted(v)
    if isinstance(v, (datetime, date)):
        return v.isoformat()
    if hasattr(v, "item"):  # numpy scalars
        return v.item()
    if v is pd.NaT:
        return None
    raise TypeError(f"not JSON serialisable: {type(v).__name__}")


def _dumps(obj: Any) -> str:
    return json.dumps(obj, default=_default, allow_nan=True)


def _decisions_json(decisions: list[EntryDecision]) -> str:
    return _dumps([asdict(d) for d in decisions])


def encode_decision_inputs(inputs: DecisionInputs) -> dict[str, Any]:
    payload = {
        "state": asdict(inputs.state),
        "ctx": asdict(inputs.ctx),
        "candidates": {
            "columns": list(inputs.candidates.columns),
            "records": inputs.candidates.to_dict(orient="records"),
        },
        "score_threshold": inputs.score_threshold,
        "agent_max_weight": inputs.agent_max_weight,
        "setup_stats": {str(k): asdict(v) for k, v in inputs.setup_stats.items()},
        "risk": inputs.risk.model_dump(mode="json"),
        "min_days_listed": inputs.min_days_listed,
    }
    return {
        "plan_session": inputs.plan_session.isoformat(),
        "slot_source": inputs.slot_source,
        "inputs_json": _dumps(payload),
        "decisions_json": _decisions_json(inputs.decisions),
    }


def decode_decision_inputs(row: Mapping[str, Any]) -> DecisionInputs:
    p = json.loads(str(row["inputs_json"]))
    c = p["ctx"]
    ctx = GateContext(
        as_of=datetime.fromisoformat(c["as_of"]),
        kill_switch_active=bool(c["kill_switch_active"]),
        adv20_dollar_volume_by_ticker=dict(c["adv20_dollar_volume_by_ticker"]),
        days_listed_by_ticker=dict(c["days_listed_by_ticker"]),
        halted_tickers=frozenset(c["halted_tickers"]),
        universe_tickers=frozenset(c["universe_tickers"]),
        earnings_within_3_days=dict(c["earnings_within_3_days"]),
        portfolio_correlations=dict(c["portfolio_correlations"]),
    )
    cand = p["candidates"]
    return DecisionInputs(
        plan_session=date.fromisoformat(str(row["plan_session"])),
        slot_source=str(row["slot_source"]),
        state=PortfolioState(**p["state"]),
        ctx=ctx,
        candidates=pd.DataFrame(cand["records"], columns=cand["columns"]),
        score_threshold=float(p["score_threshold"]),
        agent_max_weight=p["agent_max_weight"],
        setup_stats={k: SetupStats(**v) for k, v in p["setup_stats"].items()},
        risk=RiskCfg.model_validate(p["risk"]),
        min_days_listed=int(p["min_days_listed"]),
        decisions=[EntryDecision(**d) for d in json.loads(str(row["decisions_json"]))],
    )


def reproduce_entries(inputs: DecisionInputs) -> list[EntryDecision]:
    """propose_entries on the recorded inputs. `model_construct` is
    deliberate: SH_* env overrides must not change a replayed decision."""
    settings = Settings.model_construct(
        risk=inputs.risk,
        universe=UniverseCfg.model_construct(min_days_listed=inputs.min_days_listed),
    )
    return propose_entries(
        inputs.candidates,
        inputs.state,
        inputs.ctx,
        settings,
        score_threshold=inputs.score_threshold,
        stats_for_setup=inputs.setup_stats.__getitem__,
        agent_max_weight=inputs.agent_max_weight,
    )


def decisions_equal(a: list[EntryDecision], b: list[EntryDecision]) -> bool:
    """Equality with NaN == NaN (an `invalid_score` decision keeps its NaN)."""
    return _decisions_json(a) == _decisions_json(b)


def reproduction_matches(records: RecordStore, session: date) -> bool | None:
    """True when every recorded slot of `session` reproduces exactly; None
    when nothing was recorded."""
    df = records.read(KIND, session)
    if df.empty:
        return None
    return all(
        decisions_equal(reproduce_entries(inputs := decode_decision_inputs(r)), inputs.decisions)
        for r in df.to_dict("records")
    )


__all__ = [
    "DecisionInputs",
    "decisions_equal",
    "decode_decision_inputs",
    "encode_decision_inputs",
    "reproduce_entries",
    "reproduction_matches",
]
