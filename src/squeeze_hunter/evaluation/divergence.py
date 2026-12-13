"""Replay-vs-live divergence (spec 2026-12-12 §10.2): which planned entries
live never filled, which live fills had no plan, and which tickers one side
held and the other did not, session by session."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal

import pandas as pd

from squeeze_hunter.execution.exit_log import EXIT_DOMAIN, duplicate_reconciled_flat
from squeeze_hunter.records import RecordStore
from squeeze_hunter.trading_calendar import next_session

DivergenceKind = Literal[
    "planned_not_filled_live",
    "filled_live_not_planned",
    "held_replay_not_live",
    "held_live_not_replay",
]
HEADER = (
    "Divergences from live (replay starts flat; live positions opened before --start "
    "show as held_live_not_replay)"
)


@dataclass(frozen=True, order=True)
class Divergence:
    session: date
    kind: DivergenceKind
    ticker: str


def live_agent_trades(live: RecordStore, sessions: Sequence[date]) -> pd.DataFrame:
    """Agent entry fills and exits of `sessions`, with a `session` column
    taken from the partition. Reconcile rows that duplicate a priced exit of
    the same lot are dropped (as `ExitLog.read_closed` does)."""
    frames: list[pd.DataFrame] = []
    exits: list[pd.DataFrame] = []
    for s in sessions:
        fills = live.read("entry_fills", s)
        if not fills.empty:
            frames.append(fills.assign(session=s))
        ex = live.cache.read_partition(EXIT_DOMAIN, f"{live.namespace}__{s.isoformat()}")
        if not ex.empty:
            exits.append(ex.assign(session=s))
    if exits:
        ex = pd.concat(exits, ignore_index=True)
        ex = ex[~duplicate_reconciled_flat(ex.assign(_session=ex["session"]))]
        frames.append(ex)
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=["ts", "ticker", "side", "qty", "source", "session"])
    df = pd.concat(frames, ignore_index=True)
    if "source" not in df.columns:
        return df.iloc[0:0]
    return df[df["source"] == "agent"].reset_index(drop=True)


def _day(value: Any) -> date:
    """The session date of a trade: a date as is, a timestamp's date part."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value)
    try:
        return date.fromisoformat(text[:10])  # ISO strings, numpy datetime64
    except ValueError:
        raise ValueError(f"trade without a usable timestamp: {value!r}") from None


def holdings_by_session(
    trades: pd.DataFrame, sessions: Sequence[date]
) -> dict[date, frozenset[str]]:
    """Tickers held at the end of each session: cumulative qty per ticker
    (buy +qty, sell -qty, never below 0) > 0. A trade's session is its
    `session` column when present, else `ts.date()` (the replay)."""
    if trades.empty:
        return {s: frozenset() for s in sessions}
    col = trades["session"] if "session" in trades.columns else trades["ts"]
    days = [_day(v) for v in col]
    rows = sorted(
        zip(days, range(len(days)), trades["ticker"], trades["side"], trades["qty"], strict=True)
    )
    qty: dict[str, int] = {}
    out: dict[date, frozenset[str]] = {}
    i = 0
    for s in sorted(sessions):
        while i < len(rows) and rows[i][0] <= s:
            _, _, t, side, q = rows[i]
            delta = int(q) if side == "buy" else -int(q)
            qty[str(t)] = max(0, qty.get(str(t), 0) + delta)
            i += 1
        out[s] = frozenset(t for t, q in qty.items() if q > 0)
    return out


def divergence_report(
    *,
    replay_trades: pd.DataFrame,
    planned: Mapping[date, Sequence[str]],
    live: RecordStore,
    sessions: Sequence[date],
) -> list[Divergence]:
    in_range = set(sessions)
    trades = live_agent_trades(live, sessions)
    fills = trades[trades["side"] == "buy"] if not trades.empty else trades
    out: list[Divergence] = []
    for d, tickers in planned.items():
        if next_session(d) not in in_range:
            continue
        mine = (
            set(fills.loc[fills["plan_session"].astype(str) == d.isoformat(), "ticker"].astype(str))
            if not fills.empty and "plan_session" in fills.columns
            else set()
        )
        plan = {str(t) for t in tickers}
        out += [Divergence(d, "planned_not_filled_live", t) for t in plan - mine]
        out += [Divergence(d, "filled_live_not_planned", t) for t in mine - plan]
    replay_held = holdings_by_session(replay_trades, sessions)
    live_held = holdings_by_session(trades, sessions)
    for s in sessions:
        out += [Divergence(s, "held_replay_not_live", t) for t in replay_held[s] - live_held[s]]
        out += [Divergence(s, "held_live_not_replay", t) for t in live_held[s] - replay_held[s]]
    return sorted(out)


def format_divergence(divergences: Sequence[Divergence]) -> str:
    lines = [f"{HEADER}: {len(divergences)}"]
    lines += [f"{d.session.isoformat()}  {d.kind}  {d.ticker}" for d in divergences]
    return "\n".join(lines)
