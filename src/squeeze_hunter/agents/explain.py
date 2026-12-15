"""`squeeze-hunter explain` for agent decisions (spec 2026-12-12 §9): the
chain from discovery input to fills and exits for one ticker and session."""

from __future__ import annotations

import math
from datetime import date
from typing import Any

import pandas as pd

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.records import RecordStore
from squeeze_hunter.trading_calendar import next_session

TEXT_CHARS = 60
_OMIT = ("request", "response", "evidence")


def _shown(key: str) -> bool:
    return not key.endswith("_json") and key not in _OMIT


def _value(v: Any) -> str | None:
    if v is None or v is pd.NaT:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    text = str(v)
    return text[:TEXT_CHARS] if text else None


def _fmt(row: dict[str, Any]) -> str:
    parts = []
    for k, v in row.items():
        if not _shown(str(k)):
            continue
        shown = _value(v)
        if shown is not None:
            parts.append(f"{k}={shown}")
    return " ".join(parts)


def _rows_for(df: pd.DataFrame, ticker: str) -> list[dict[str, Any]]:
    if df.empty or "ticker" not in df.columns:
        return []
    return df[df["ticker"].astype(str) == ticker].to_dict("records")


def _later_rows(
    cache: ParquetCache, domain: str, namespace: str, after: date, ticker: str
) -> list[dict[str, Any]]:
    prefix = f"{namespace}__"
    out: list[dict[str, Any]] = []
    for key in cache.list_partitions(domain):
        if not key.startswith(prefix):
            continue
        try:
            d = date.fromisoformat(key[len(prefix) :])
        except ValueError:
            continue
        if d <= after:
            continue
        out += _rows_for(cache.read_partition(domain, key), ticker)
    return out


def explain_chain(
    cache: ParquetCache, *, ticker: str, session: date, namespace: str = "live"
) -> str | None:
    """None when the session has no agent record of any kind, so factor-only
    output stays as it is. Social features alone do not count: the archive
    is written every day whatever source decides."""
    rs = RecordStore(cache, namespace)
    t = ticker.upper()
    trade = next_session(session)
    reports = rs.read("agent_reports", session)
    reviews = rs.read("agent_reviews", session)
    drops = rs.read("agent_plan_drops", session)
    rechecks = rs.read("agent_rechecks", trade)
    plan = rs.read_terminal_plan(session)
    if plan is None and reports.empty and reviews.empty and drops.empty and rechecks.empty:
        return None

    lines = [f"agent chain {t} session {session.isoformat()} [{namespace}]"]

    lines.append("discovery input:")
    feats = _rows_for(rs.read("social_features", session), t)
    lines += [f"  {_fmt(r)}" for r in feats] or ["  not in social features"]

    lines.append("research:")
    mine = _rows_for(reports, t)
    if mine:
        calls = rs.read("agent_tool_calls", session)
        for r in mine:
            n = 0
            if not calls.empty and "loop_id" in calls.columns:
                n = int((calls["loop_id"] == r.get("loop_id")).sum())
            lines.append(f"  {_fmt(r)} tool_calls={n}")
    else:
        lines.append("  not shortlisted by discovery")

    lines.append("review:")
    lines += [f"  {_fmt(r)}" for r in _rows_for(reviews, t)] or ["  (none)"]

    lines.append("plan:")
    if plan is None:
        lines.append("  no terminal record")
    else:
        lines.append(f"  status={plan.status}")
        rows = [r for r in plan.rows if str(r.get("ticker")) == t]
        actions = [a for a in plan.position_actions if a.ticker == t]
        lines += [f"  {_fmt(r)}" for r in rows]
        lines += [f"  action={a.action} reason={_value(a.reason)}" for a in actions]
        if not rows and not actions:
            why = [str(r.get("reason")) for r in _rows_for(drops, t)]
            lines.append("  not in plan" + (f": {', '.join(why)}" if why else ""))

    lines.append("recheck:")
    rc_rows = [
        r for r in _rows_for(rechecks, t) if str(r.get("plan_session")) == session.isoformat()
    ]
    lines += [f"  {_fmt(r)}" for r in rc_rows] or ["  (none)"]

    lines.append("premarket:")
    if namespace != "live":
        lines.append("  (no decision log for namespace)")
    else:
        log = cache.read_partition("decisions", "live")
        pm: list[dict[str, Any]] = []
        if not log.empty and "date" in log.columns:
            pm = _rows_for(log[log["date"].astype(str) == trade.isoformat()], t)
        lines += [f"  {_fmt(r)}" for r in pm] or ["  (none)"]

    lines.append("fills/exits:")
    later = _later_rows(cache, "entry_fills", namespace, session, t)
    later += _later_rows(cache, "exit_decisions", namespace, session, t)
    lines += [f"  {_fmt(r)}" for r in later] or ["  (none)"]
    return "\n".join(lines)
