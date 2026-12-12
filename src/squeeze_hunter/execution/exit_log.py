"""Exit rows (spec 2026-12-12 §9): one shape for every sell the system makes,
using the backtest trade-log columns plus the owning source and run id."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Any

import pandas as pd

from squeeze_hunter.broker.base import BrokerOrder
from squeeze_hunter.budget.ledger import NAMESPACE_RE
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.execution.agent_meta import position_source
from squeeze_hunter.execution.book import realized_pnl
from squeeze_hunter.trading_calendar import NY, previous_session, session_on_or_before

EXIT_COLUMNS = [
    "ts",
    "ticker",
    "side",
    "qty",
    "price",
    "reason",
    "score",
    "setup_type",
    "realized",
    "pct_return",
    "partial",
    "source",
    "run_id",
]


def _num(v: Any) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return math.nan
    return f


def exit_row(
    meta: Mapping[str, Any],
    *,
    ts: datetime,
    ticker: str,
    qty: int,
    price: float | None,
    reason: str,
    partial: bool,
    sell_commission: float = 0.0,
    side: str = "sell",
) -> dict[str, Any]:
    px = math.nan if price is None else _num(price)
    realized = pct = math.nan
    if side == "sell" and math.isfinite(px) and px > 0 and "entry_price" in meta:
        realized, pct = realized_pnl(
            dict(meta), qty=int(qty), fill_price=px, sell_commission=sell_commission
        )
    return {
        "ts": ts,
        "ticker": ticker,
        "side": side,
        "qty": int(qty),
        "price": px,
        "reason": reason,
        "score": _num(meta.get("current_score", math.nan)),
        "setup_type": meta.get("setup_type"),
        "realized": realized,
        "pct_return": pct,
        "partial": bool(partial),
        "source": position_source(meta),
        "run_id": meta.get("run_id"),
    }


EXIT_DOMAIN = "exit_decisions"


class ExitLog:
    """Persists exit rows to `exit_decisions/{namespace}__{session}`, keyed by
    the ET trading session the exit belongs to."""

    def __init__(self, cache: ParquetCache, namespace: str) -> None:
        if not NAMESPACE_RE.match(namespace):
            raise ValueError(f"invalid exit-log namespace {namespace!r}")
        self.cache = cache
        self.namespace = namespace

    def record(self, row: dict[str, Any]) -> None:
        raw = row["ts"]
        ts = raw if isinstance(raw, datetime) else pd.Timestamp(raw).to_pydatetime()
        if not isinstance(ts, datetime) or ts.tzinfo is None:
            raise ValueError("exit row ts must be a timezone-aware timestamp")
        session = session_on_or_before(ts.astimezone(NY).date())
        frame = pd.DataFrame([row], columns=EXIT_COLUMNS)
        self.cache.append_partition(
            EXIT_DOMAIN,
            f"{self.namespace}__{session.isoformat()}",
            frame[EXIT_COLUMNS],
            dedup_keys=["ts", "ticker", "reason", "qty"],
        )

    def read_closed(self, limit: int, source: str | None = None) -> pd.DataFrame:
        """Full exits (not partial sells), newest first."""
        prefix = f"{self.namespace}__"
        frames = []
        for key in self.cache.list_partitions(EXIT_DOMAIN):
            if not key.startswith(prefix):
                continue
            frame = self.cache.read_partition(EXIT_DOMAIN, key)
            if not frame.empty:
                frames.append(frame.assign(_session=date.fromisoformat(key[len(prefix) :])))
        if not frames:
            return pd.DataFrame(columns=EXIT_COLUMNS)
        df = pd.concat(frames, ignore_index=True)
        df = df[(df["side"] == "sell") & ~df["partial"].astype(bool)]
        df = df[~_duplicate_reconciled_flat(df)]
        if source is not None:
            df = df[df["source"] == source]
        df = df.assign(_ts=pd.to_datetime(df["ts"], utc=True))
        df = df.sort_values("_ts", ascending=False, kind="mergesort")
        return df.drop(columns=["_ts", "_session"]).head(limit).reset_index(drop=True)


def _duplicate_reconciled_flat(df: pd.DataFrame) -> pd.Series:
    """Review I2: a `reconciled_flat` row is the reconcile noticing a lot that
    an earlier priced exit (an emergency flatten, a filled exit) already
    closed. It is a duplicate when the same ticker has another full exit in
    the same or the previous session."""
    priced = df[df["reason"] != "reconciled_flat"]
    seen = {(str(t), s) for t, s in zip(priced["ticker"], priced["_session"], strict=True)}
    return pd.Series(
        [
            reason == "reconciled_flat"
            and ((str(t), s) in seen or (str(t), previous_session(s)) in seen)
            for t, s, reason in zip(df["ticker"], df["_session"], df["reason"], strict=True)
        ],
        index=df.index,
        dtype=bool,
    )


def flatten_exit_rows(
    book: Mapping[str, Mapping[str, Any]], orders: Sequence[BrokerOrder], now: datetime
) -> list[dict[str, Any]]:
    """One `manual_flatten` row per order an emergency flatten submitted. A
    holding the book did not know is recorded as `adopted` with no P&L."""
    rows: list[dict[str, Any]] = []
    for order in orders:
        meta = book.get(order.ticker) or {"source": "adopted", "current_score": math.nan}
        rows.append(
            exit_row(
                meta,
                ts=now,
                ticker=order.ticker,
                qty=order.qty,
                price=order.avg_fill_price,
                reason="manual_flatten",
                partial=False,
                sell_commission=order.commission_usd,
                side=order.side,
            )
        )
    return rows
