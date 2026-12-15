"""Fakes for the P5 runner and runtime tests: a scripted decision source, a
scripted recheck, and the settings/stack/context builders they share. P5
tests never drive the real `AgentSource`."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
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
from squeeze_hunter.runtime import RuntimeContext
from squeeze_hunter.social.protocol import SocialSource
from squeeze_hunter.social.x_posts import XPostsSource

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
    as_of: list[datetime] = field(default_factory=list)

    async def decide(self, session: date, as_of: datetime, ctx: SourceContext) -> SourceOutput:
        self.calls.append(session)
        self.as_of.append(as_of)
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
    """Stands in for `AgentSource.recheck_plan`. With `keep` (ticker -> new
    weight) it returns only those rows, reweighted and stamped
    `recheck="keep"`; otherwise `result`, else the slot unchanged. It can
    also raise or block."""

    keep: dict[str, float] | None = None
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
        if self.keep is not None:
            keep = self.keep
            return replace(
                slot,
                rows=[
                    dict(r, target_weight=keep[r["ticker"]], recheck="keep")
                    for r in slot.rows
                    if r["ticker"] in keep
                ],
            )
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
    shadow_equity: float = 0.0,
) -> Settings:
    return Settings.model_validate(
        {
            "agents": {"enabled": True, "shadow_equity_usd": shadow_equity},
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


def agent_runtime(
    tmp_path: Any,
    source: Any,
    *,
    settings: Settings | None = None,
    recheck: RecheckPlanFn | None = None,
    social: tuple[SocialSource | None, XPostsSource | None] | None = None,
    mode: str = "paper",
    equity: float = 100_000.0,
) -> RuntimeContext:
    s = settings if settings is not None else agent_settings()
    cache = ParquetCache(root=tmp_path)
    stack = make_stack(cache, s, source, recheck=recheck)
    rc = RuntimeContext(
        cache=cache,
        settings=s,
        tickers=[],
        mode=mode,
        agent_stack=stack,
        budget_ledger=stack.ledger,
        social_sources=social if social is not None else (None, None),
    )
    rc.telemetry.record_equity(datetime(2026, 12, 14, 20, 0, tzinfo=UTC), equity)
    return rc


def agent_slot(
    *tickers: str, session: date = D, status: str = "ok", weight: float = 0.04
) -> PlanSlot:
    rows = (
        [
            dict(ROW_ABC, ticker=t, target_weight=weight, report_id=f"{session}_{t}_r")
            for t in tickers
        ]
        if status == "ok"
        else []
    )
    return PlanSlot(source="agent", session=session, status=status, score_threshold=0.6, rows=rows)


def seed_close(cache: ParquetCache, tickers: list[str], session: date, close: float) -> None:
    """One daily bar per ticker, stamped `session` 05:00 UTC."""
    from tests.agents.fakes import seed_bars

    for t in tickers:
        seed_bars(cache, t, session, 1, close=close)
