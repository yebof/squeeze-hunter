"""Prometheus metrics — single registry per process."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from prometheus_client import CollectorRegistry, Counter, Gauge, generate_latest


@dataclass
class MetricsRegistry:
    registry: CollectorRegistry = field(default_factory=CollectorRegistry)

    def __post_init__(self: MetricsRegistry) -> None:
        self.signals_computed = Counter(
            "sh_signals_computed_total",
            "Signals computed",
            ["factor"],
            registry=self.registry,
        )
        self.candidates = Counter(
            "sh_candidates_total",
            "Ranked candidates emitted",
            ["setup_type"],
            registry=self.registry,
        )
        self.orders_submitted = Counter(
            "sh_orders_submitted_total",
            "Orders submitted",
            ["side", "status"],
            registry=self.registry,
        )
        self.orders_filled = Counter(
            "sh_orders_filled_total",
            "Orders filled",
            ["side"],
            registry=self.registry,
        )
        self.position_count = Gauge(
            "sh_position_count",
            "Open positions",
            registry=self.registry,
        )
        self.gross_exposure = Gauge(
            "sh_gross_exposure_pct",
            "Gross exposure as fraction of equity",
            registry=self.registry,
        )
        self.equity = Gauge(
            "sh_equity_usd",
            "Total equity in USD",
            registry=self.registry,
        )
        self.daily_pnl = Gauge(
            "sh_daily_pnl_usd",
            "Realized + unrealized daily P&L",
            registry=self.registry,
        )
        self.drawdown = Gauge(
            "sh_drawdown_pct",
            "Current drawdown from rolling-30d peak",
            registry=self.registry,
        )
        self.kill_switch = Gauge(
            "sh_kill_switch_active",
            "Killswitch status (1=active)",
            ["reason"],
            registry=self.registry,
        )
        self.broker_connected = Gauge(
            "sh_broker_connected",
            "Broker connected (1=yes)",
            registry=self.registry,
        )
        self.db_connected = Gauge(
            "sh_db_connected",
            "Postgres connected (1=yes)",
            registry=self.registry,
        )
        # Agent layer (spec 2026-12-12 §9).
        self.llm_spend = Gauge(
            "sh_llm_spend_usd",
            "LLM spend in USD for the period",
            ["period"],
            registry=self.registry,
        )
        self.llm_calls = Counter(
            "sh_llm_calls_total",
            "LLM calls by stage, model and stop reason (error when raised)",
            ["stage", "model", "status"],
            registry=self.registry,
        )
        self.llm_tokens = Counter(
            "sh_llm_tokens_total",
            "LLM tokens by kind; input is inclusive of cache reads and writes",
            ["model", "kind"],
            registry=self.registry,
        )
        self.llm_over_reservation = Counter(
            "sh_llm_over_reservation_total",
            "LLM calls that settled above their reservation",
            ["stage"],
            registry=self.registry,
        )
        self.x_reads = Counter(
            "sh_x_reads_total",
            "X post reads charged",
            registry=self.registry,
        )
        self.agent_run_last_success = Gauge(
            "sh_agent_run_last_success_timestamp",
            "Unix time of the last agent run that ended ok",
            registry=self.registry,
        )

    def record_order_submitted(self: MetricsRegistry, side: str, status: str) -> None:
        self.orders_submitted.labels(side=side, status=status).inc()

    def record_order_filled(self: MetricsRegistry, side: str) -> None:
        self.orders_filled.labels(side=side).inc()

    def set_equity(self: MetricsRegistry, usd: float) -> None:
        self.equity.set(usd)

    def set_kill_switch_active(self: MetricsRegistry, reason: str) -> None:
        self.kill_switch.labels(reason=reason).set(1.0)

    def set_kill_switch_inactive(self: MetricsRegistry, reason: str) -> None:
        """R9.4: clear the killswitch gauge when the switch transitions back to
        inactive. Without this, the previously-set 1.0 sticks forever even
        after the underlying condition resolves, breaking Grafana state.

        Pass the same `reason` label that was used on the active transition
        so the same labeled time series is reset to 0.0.
        """
        self.kill_switch.labels(reason=reason).set(0.0)

    def record_llm_call(
        self: MetricsRegistry,
        stage: str,
        model: str,
        status: str,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read: int = 0,
        cache_write: int = 0,
        reasoning: int = 0,
    ) -> None:
        self.llm_calls.labels(stage=stage, model=model, status=status).inc()
        for kind, n in (
            ("input", input_tokens),
            ("output", output_tokens),
            ("cache_read", cache_read),
            ("cache_write", cache_write),
            ("reasoning", reasoning),
        ):
            if n > 0:
                self.llm_tokens.labels(model=model, kind=kind).inc(n)

    def add_over_reservation(self: MetricsRegistry, stage: str) -> None:
        self.llm_over_reservation.labels(stage=stage).inc()

    def set_llm_spend(
        self: MetricsRegistry, period: Literal["session", "month"], usd: float
    ) -> None:
        self.llm_spend.labels(period=period).set(usd)

    def add_x_reads(self: MetricsRegistry, n: int) -> None:
        if n > 0:
            self.x_reads.inc(n)

    def set_agent_run_success(self: MetricsRegistry, at: datetime) -> None:
        self.agent_run_last_success.set(at.timestamp())

    def render(self: MetricsRegistry) -> str:
        return generate_latest(self.registry).decode("utf-8")
