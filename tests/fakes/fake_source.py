"""Fakes for the P5 runner and runtime tests: a scripted decision source, a
scripted recheck, and the settings/stack/context builders they share. P5
tests never drive the real `AgentSource`."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd

from squeeze_hunter.agents.stack import AgentStack, RecheckPlanFn, RunIdIssuer
from squeeze_hunter.budget.watch import WatchedBudgetLedger
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.backtest import BacktestProvider, Clock
from squeeze_hunter.decision.source import (
    PlanSlot,
    PositionAction,
    SourceContext,
    SourceOutput,
)
from squeeze_hunter.execution.book import new_position_meta
from squeeze_hunter.execution.lifecycle import LifecycleState
from squeeze_hunter.monitor.metrics import MetricsRegistry
from squeeze_hunter.records import RecordStore

D = date(2026, 12, 14)  # Monday
NOW = datetime(2026, 12, 14, 23, 0, tzinfo=UTC)  # 18:00 ET
LATE = datetime(2026, 12, 15, 2, 31, tzinfo=UTC)  # 21:30 ET + 60 s
ROW_ABC: dict[str, Any] = {
    "ticker": "ABC",
    "score": 0.72,
    "conviction": 0.72,
    "setup_type": "CAR",
    "target_weight": 0.035,
    "run_id": "r",
    "report_id": "2026-12-14_ABC_r",
    "invalidation_price": 8.0,
    "horizon_sessions": 10,
    "limit_price": None,
    "decision_close": 10.0,
    "rationale": "SI 38% of float, borrow fee rising",
}


@dataclass
class ScriptedSource:
    output: SourceOutput | None = None
    raises: Exception | None = None
    block: bool = False
    on_enter: Callable[[date, SourceContext], Awaitable[None]] | None = None
    entered: asyncio.Event = field(default_factory=asyncio.Event)
    calls: list[date] = field(default_factory=list)
    contexts: list[SourceContext] = field(default_factory=list)

    async def decide(self, session: date, as_of: datetime, ctx: SourceContext) -> SourceOutput:
        self.calls.append(session)
        self.contexts.append(ctx)
        if self.on_enter is not None:
            await self.on_enter(session, ctx)
        self.entered.set()
        if self.block:
            await asyncio.Event().wait()
        if self.raises is not None:
            raise self.raises
        assert self.output is not None, "ScriptedSource needs an output"
        return self.output


@dataclass
class FakeRecheck:
    """Stands in for `AgentSource.recheck_plan`: returns `result` (default:
    the slot unchanged), or raises / blocks."""

    result: PlanSlot | None = None
    raises: Exception | None = None
    block: bool = False
    calls: list[tuple[PlanSlot, datetime, dict[str, float | None]]] = field(default_factory=list)
    entered: asyncio.Event = field(default_factory=asyncio.Event)

    async def __call__(
        self,
        slot: PlanSlot,
        now: datetime,
        ctx: SourceContext,
        *,
        ref_prices: Mapping[str, float | None],
    ) -> PlanSlot:
        self.calls.append((slot, now, dict(ref_prices)))
        self.entered.set()
        if self.block:
            await asyncio.Event().wait()
        if self.raises is not None:
            raise self.raises
        return self.result if self.result is not None else slot


def agent_output(
    rows: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    *,
    actions: dict[str, str] | None = None,
    status: str = "ok",
) -> SourceOutput:
    rows = list(rows)
    frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["ticker", "score", "setup_type"])
    return SourceOutput(
        source="agent",
        status=status,
        candidates=frame,
        position_actions={
            t: PositionAction(ticker=t, action=a, reason="test", run_id="r", session=D)  # type: ignore[arg-type]
            for t, a in (actions or {}).items()
        },
        held_scores={},
        gate_universe=frozenset(r["ticker"] for r in rows),
        score_threshold=0.6,
    )


def agent_settings(
    *,
    source: str = "agent",
    llm: float = 9.0,
    x: float = 5.0,
    monthly: float = 350.0,
    state_path: str = "",
) -> Settings:
    return Settings.model_validate(
        {
            "agents": {"enabled": True},
            "decision": {"source": source},
            "budget": {
                "llm_usd_per_trading_session": llm,
                "x_usd_per_trading_session": x,
                "monthly_usd": monthly,
                "prices": {
                    "models": {
                        "gpt-6.1-sol": {
                            "input": 2,
                            "output": 10,
                            "cache_read": 0.1,
                            "cache_write": 2.5,
                        },
                        "gpt-6-luna": {
                            "input": 0.1,
                            "output": 0.5,
                            "cache_read": 0.01,
                            "cache_write": 0.125,
                        },
                    },
                    "x_post_read_usd": 0.005,
                },
            },
            "data": {"state_path": state_path},
        }
    )


def make_stack(
    cache: ParquetCache,
    settings: Settings,
    source: Any,
    *,
    recheck: RecheckPlanFn | None = None,
    metrics: MetricsRegistry | None = None,
) -> AgentStack:
    return AgentStack(
        source=source,
        records=RecordStore(cache, "live"),
        ledger=WatchedBudgetLedger(cache.root, settings.budget, clock=lambda: NOW, metrics=metrics),
        run_ids=RunIdIssuer(),
        recheck=recheck if recheck is not None else FakeRecheck(),
    )


def source_ctx(
    cache: ParquetCache,
    settings: Settings,
    *,
    book: LifecycleState | None = None,
    equity: float = 100_000.0,
    kill: bool = False,
) -> SourceContext:
    return SourceContext(
        provider=BacktestProvider(
            cache=cache,
            clock=Clock(now=NOW),
            finra_publication_lag_bdays=settings.data.finra_publication_lag_bdays,
        ),
        cache=cache,
        settings=settings,
        static_tickers=[],
        book=book if book is not None else LifecycleState(),
        equity_usd=equity,
        kill_active=kill,
    )


def position(ticker: str, *, source: str, score: float) -> dict[str, Any]:
    return new_position_meta(
        ticker=ticker, qty=100, entry_price=10.0, score=score, setup_type="CAR"
    ) | {"source": source}
