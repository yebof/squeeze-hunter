"""Phase 2 Task 24: live entry fills build meta from the full decision
(spec 2026-12-12 §6.2)."""

from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime
from unittest.mock import MagicMock

from squeeze_hunter.broker.base import BrokerOrder
from squeeze_hunter.config import Settings
from squeeze_hunter.execution.book import new_position_meta, position_meta_from_decision
from squeeze_hunter.execution.decisions import EntryDecision
from squeeze_hunter.execution.entries import EntryPath
from squeeze_hunter.execution.lifecycle import LifecycleState
from squeeze_hunter.execution.orders import OrderRecord
from squeeze_hunter.telemetry import PortfolioTelemetry

NOW = datetime(2026, 6, 10, 13, 36, tzinfo=UTC)
AGENT_D = EntryDecision(
    "GME",
    0.8,
    "CAR",
    True,
    None,
    4000.0,
    source="agent",
    run_id="run-1",
    report_id="rep-1",
    invalidation_price=85.0,
    horizon_sessions=10,
    target_weight=0.04,
)


def _path() -> EntryPath:
    return EntryPath(
        cache=MagicMock(),
        settings=Settings(),
        tickers=["GME"],
        book=LifecycleState(),
        telemetry=PortfolioTelemetry(),
    )


def _filled(meta) -> OrderRecord:
    order = BrokerOrder("b1", "GME", "buy", 40, 100.5, "filled", 40, 100.0, commission_usd=0.4)
    rec = OrderRecord.from_broker_order(order, "entry", NOW, meta=meta)
    # Survives a snapshot round trip.
    return OrderRecord.from_dict(json.loads(json.dumps(rec.to_dict(), default=str)))


def test_entry_meta_parity_runner_and_entry_path() -> None:
    for d in (AGENT_D, EntryDecision("GME", 9.0, "CAR", True, None, 4000.0)):
        path = _path()
        path._finish_entry(_filled(dataclasses.asdict(d)))
        runner_meta = position_meta_from_decision(
            d, qty=40, entry_price=100.0, entry_commission_per_share=0.4 / 40
        )
        assert path.book.positions["GME"] == runner_meta


def test_pending_entry_from_old_snapshot_meta_still_builds_position() -> None:
    path = _path()
    path._finish_entry(_filled({"score": 9.0, "setup_type": "CAR", "size_usd": 4000.0}))
    want = new_position_meta(
        ticker="GME",
        qty=40,
        entry_price=100.0,
        score=9.0,
        setup_type="CAR",
        entry_commission_per_share=0.01,
    ) | {"source": "factor"}
    assert path.book.positions["GME"] == want
