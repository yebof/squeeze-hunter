"""Agent position meta: ownership and validation (spec 2026-12-12 §6.1-§6.3).

Positions are plain dicts. `source` says which decision source owns one:
`factor` (missing counts as factor), `agent`, or `adopted` (found at the
broker; nobody rescores it and every stop still runs). Agent positions may
carry the agent keys below; `validate_agent_meta` drops anything invalid so a
corrupt or hand-edited snapshot can never disable a stop.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date
from numbers import Integral, Real
from typing import Any

POSITION_SOURCES = frozenset({"factor", "agent", "adopted"})
AGENT_META_KEYS = (
    "agent_stop_price",
    "agent_action",
    "agent_trimmed",
    "horizon_sessions",
    "run_id",
    "report_id",
    "last_review_session",
)
_ACTIONS = frozenset({"trim", "exit"})
_ACTION_REASONS = frozenset({"agent_review_stale"})
_MISSING = object()


def position_source(meta: Mapping[str, Any]) -> str:
    return str(meta.get("source", "factor"))


def _is_real(v: Any) -> bool:
    return isinstance(v, Real) and not isinstance(v, bool)


def _finite_real(v: Any) -> bool:
    return _is_real(v) and math.isfinite(float(v))


def _as_date(v: Any) -> Any:
    """A date (or ISO string) as `date`; `_MISSING` when it is neither."""
    if isinstance(v, date):
        return v
    if isinstance(v, str):
        try:
            return date.fromisoformat(v)
        except ValueError:
            return _MISSING
    return _MISSING


def _horizon(v: Any) -> Any:
    if isinstance(v, bool):
        return _MISSING
    if isinstance(v, Integral):
        return int(v) if int(v) >= 1 else _MISSING
    if _finite_real(v) and float(v).is_integer() and float(v) >= 1:
        return int(v)
    return _MISSING


def _action(v: Any) -> Any:
    if not isinstance(v, dict):
        return _MISSING
    if set(v) - {"action", "session", "run_id", "reason"}:
        return _MISSING
    if v.get("action") not in _ACTIONS:
        return _MISSING
    session = _as_date(v.get("session"))
    if session is _MISSING:
        return _MISSING
    run_id = v.get("run_id")
    if run_id is not None and not isinstance(run_id, str):
        return _MISSING
    out: dict[str, Any] = {"action": v["action"], "session": session, "run_id": run_id}
    if "reason" in v:
        if v["reason"] not in _ACTION_REASONS:
            return _MISSING
        out["reason"] = v["reason"]
    return out


def _agent_value(key: str, v: Any) -> Any:
    """The valid (possibly coerced) value of an agent key, or `_MISSING`."""
    if key == "agent_stop_price":
        return float(v) if _finite_real(v) and float(v) > 0 else _MISSING
    if key == "horizon_sessions":
        return _horizon(v)
    if key == "agent_action":
        return _action(v)
    if key == "agent_trimmed":
        return v if isinstance(v, bool) else _MISSING
    if key in ("run_id", "report_id"):
        return v if v is None or isinstance(v, str) else _MISSING
    if key == "last_review_session":
        return _as_date(v)
    raise KeyError(key)


def validate_agent_meta(meta: dict[str, Any]) -> list[str]:
    """Drop invalid agent fields in place; return the dropped names in key
    order. Conservative: an unknown `source` becomes `adopted`, a bad
    `entry_score` becomes 0.0 and a bad `current_score` is removed."""
    dropped: list[str] = []
    for key in list(meta):
        v = meta[key]
        if key == "source" and v not in POSITION_SOURCES:
            meta["source"] = "adopted"
            dropped.append(key)
        elif key == "entry_score" and not _finite_real(v):
            meta["entry_score"] = 0.0
            dropped.append(key)
        elif key == "current_score" and not _finite_real(v):
            del meta["current_score"]
            dropped.append(key)
    is_agent = position_source(meta) == "agent"
    for key in list(meta):
        if key not in AGENT_META_KEYS:
            continue
        if not is_agent:
            del meta[key]
            dropped.append(key)
            continue
        v = meta[key]
        if v is None and key in ("agent_stop_price", "horizon_sessions"):
            del meta[key]
            continue
        good = _agent_value(key, v)
        if good is _MISSING:
            del meta[key]
            dropped.append(key)
        else:
            meta[key] = good
    return dropped


_SPLIT_PRICE_KEYS = ("entry_price", "peak_price", "agent_stop_price", "entry_commission_per_share")


def rescale_for_split(
    meta: dict[str, Any], ratio: float, *, session: date, rescale_qty: bool = True
) -> None:
    """Put a held position into post-split units (Yahoo ratio: 2.0 = 2-for-1,
    0.1 = 1-for-10). Per-share prices divide by `ratio`; with `rescale_qty`
    the quantity multiplies by it, rounded down. Pass `rescale_qty=False`
    when a broker already reports the post-split quantity (reconcile owns
    it). The adjustment is appended to `meta["split_adjusted"]`."""
    if isinstance(ratio, bool) or not isinstance(ratio, Real) or not math.isfinite(ratio):
        raise ValueError(f"split ratio must be a finite number, got {ratio!r}")
    if ratio <= 0:
        raise ValueError(f"split ratio must be > 0, got {ratio!r}")
    for key in _SPLIT_PRICE_KEYS:
        v = meta.get(key)
        if isinstance(v, Real) and not isinstance(v, bool):
            meta[key] = float(v) / float(ratio)
    if rescale_qty:
        meta["qty"] = math.floor(int(meta["qty"]) * float(ratio) + 1e-9)
    history = list(meta.get("split_adjusted") or [])
    history.append({"ratio": float(ratio), "session": session.isoformat()})
    meta["split_adjusted"] = history
