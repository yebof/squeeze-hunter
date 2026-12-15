"""Agent position meta: ownership and validation (spec 2026-12-12 §6.1-§6.3).

Positions are plain dicts. `source` says which decision source owns one:
`factor` (missing counts as factor), `agent`, or `adopted` (found at the
broker; nobody rescores it and every stop still runs). Agent positions may
carry the agent keys below; `validate_agent_meta` drops anything invalid so a
corrupt or hand-edited snapshot can never disable a stop.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from numbers import Integral, Real
from typing import Any

from squeeze_hunter.decision.source import PositionAction, agent_action_from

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


_SPLIT_PRICE_KEYS = ("entry_price", "agent_stop_price", "entry_commission_per_share")


def rescale_for_split(
    meta: dict[str, Any],
    ratio: float,
    *,
    session: date,
    rescale_qty: bool = True,
    split_dates: Sequence[date] = (),
    post_split_peak: float | None = None,
) -> None:
    """Put a held position into post-split units (Yahoo ratio: 2.0 = 2-for-1,
    0.1 = 1-for-10). Entry, agent stop and commission per share divide by
    `ratio`; with `rescale_qty` the quantity multiplies by it, rounded down.
    Pass `rescale_qty=False` when a broker already reports the post-split
    quantity (reconcile owns it).

    Splits are detected after the ex-date session, whose ticks may already
    have written post-split marks into `peak_price`. A forward split leaves
    the old-unit peak above those marks, so dividing it is right. A reverse
    split makes the stored peak ambiguous, so it never exceeds its own value
    (dividing a new-unit peak again would arm the trailing stop). The peak
    from re-fetched post-split bars (`post_split_peak`) and the rescaled entry
    are floors. The adjustment is appended to `meta["split_adjusted"]`."""
    if isinstance(ratio, bool) or not isinstance(ratio, Real) or not math.isfinite(ratio):
        raise ValueError(f"split ratio must be a finite number, got {ratio!r}")
    if ratio <= 0:
        raise ValueError(f"split ratio must be > 0, got {ratio!r}")
    r = float(ratio)
    old_peak = meta.get("peak_price")
    for key in _SPLIT_PRICE_KEYS:
        v = meta.get(key)
        if isinstance(v, Real) and not isinstance(v, bool):
            meta[key] = float(v) / r
    peaks = [float(meta["entry_price"])]
    if isinstance(old_peak, Real) and not isinstance(old_peak, bool):
        peaks.append(float(old_peak) / r if r >= 1 else min(float(old_peak) / r, float(old_peak)))
    if post_split_peak is not None and math.isfinite(post_split_peak):
        peaks.append(float(post_split_peak))
    meta["peak_price"] = max(peaks)
    if rescale_qty:
        meta["qty"] = math.floor(int(meta["qty"]) * r + 1e-9)
    history = list(meta.get("split_adjusted") or [])
    history.append(
        {
            "ratio": r,
            "session": session.isoformat(),
            "split_dates": [d.isoformat() for d in split_dates],
        }
    )
    meta["split_adjusted"] = history


def applied_split_dates(meta: Mapping[str, Any]) -> set[str]:
    """ISO ex-dates already applied by `rescale_for_split`."""
    out: set[str] = set()
    for rec in meta.get("split_adjusted") or []:
        if isinstance(rec, Mapping):
            out.update(str(d) for d in rec.get("split_dates") or [])
    return out


# Mirrors agents.binder.SEVERITY; execution does not import the agent layer.
_SEVERITY = {"hold": 0, "trim": 1, "exit": 2}


def _plan_session(meta: dict[str, Any]) -> date | None:
    rid = meta.get("report_id")
    if not isinstance(rid, str):
        return None
    try:
        return date.fromisoformat(rid[:10])
    except ValueError:
        return None


def _session_of(value: object) -> date | None:
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            return None
    return None


def concerns_holding(meta: dict[str, Any], session: date) -> bool:
    """A record of `session` is about this holding only when it was decided
    after the plan that opened it (an older record of the same ticker was
    about an earlier holding). Unknown plan session: assume it is."""
    plan = _plan_session(meta)
    return plan is None or session > plan


def apply_position_actions(
    positions: dict[str, dict[str, Any]], actions: Iterable[PositionAction]
) -> list[str]:
    """Write recorded trim/exit actions onto agent-owned positions (P5
    CONTRACT NOTE 6). Factor and adopted positions are never touched, `hold`
    is a no-op, an action decided before the holding's plan is skipped, and a
    pending action is replaced only by a strictly more severe one, so
    re-applying a record changes nothing. Returns the tickers changed, in
    first-change order."""
    changed: list[str] = []
    for pa in actions:
        meta = positions.get(pa.ticker)
        if meta is None or position_source(meta) != "agent":
            continue
        if not concerns_holding(meta, pa.session):
            continue
        entry = agent_action_from(pa)
        if entry is None:
            continue
        pending = meta.get("agent_action")
        pending_sev = _SEVERITY.get(pending.get("action"), -1) if isinstance(pending, dict) else -1
        if _SEVERITY[pa.action] <= pending_sev:
            continue
        meta["agent_action"] = entry
        validate_agent_meta(meta)
        if pa.ticker not in changed:
            changed.append(pa.ticker)
    return changed


def apply_review_records(
    positions: dict[str, dict[str, Any]], rows: Iterable[dict[str, Any]], session: date
) -> list[str]:
    """Carry committed reviews of `session` (`agent_reviews` rows, possibly
    written by another process) onto agent-owned positions: the review stamp,
    and the conviction refresh when the evidence check passed (the lowest
    one when several runs reviewed the ticker). Positions already stamped on
    or after `session` are left alone, so re-applying changes nothing."""
    by_ticker: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_ticker.setdefault(str(r.get("ticker")), []).append(r)
    changed: list[str] = []
    for ticker, mine in by_ticker.items():
        meta = positions.get(ticker)
        if meta is None or position_source(meta) != "agent":
            continue
        if not concerns_holding(meta, session):
            continue
        last = _session_of(meta.get("last_review_session"))
        if last is not None and last >= session:
            continue
        verified = [
            float(r["conviction"])
            for r in mine
            if bool(r.get("evidence_ok"))
            and isinstance(r.get("conviction"), (int, float))
            and math.isfinite(float(r["conviction"]))
        ]
        meta["last_review_session"] = session.isoformat()
        if verified:
            meta["current_score"] = min(verified)
        validate_agent_meta(meta)
        changed.append(ticker)
    return changed
