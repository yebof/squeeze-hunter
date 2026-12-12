"""Exit rows (spec 2026-12-12 §9): one shape for every sell the system makes,
using the backtest trade-log columns plus the owning source and run id."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from squeeze_hunter.execution.agent_meta import position_source
from squeeze_hunter.execution.book import realized_pnl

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
