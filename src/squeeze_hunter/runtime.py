"""Top-level runtime — wires settings, broker, scheduler, monitor into one process."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
import math
import os
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import httpx
import pandas as pd

from squeeze_hunter.agents.digest import build_digest, collect_digest_input
from squeeze_hunter.agents.ondemand import OnDemandDeps, agent_ingest_for, live_ondemand_deps
from squeeze_hunter.agents.run import (
    DEADLINE_GRACE,
    SKIPPED_BUSY,
    SKIPPED_RECORDED,
    AgentRunResult,
    RunLock,
    agent_deadline,
    close_interrupted_sessions,
    plain_rows,
    run_agent_session,
)
from squeeze_hunter.agents.stack import AgentStack, build_live_agent_stack
from squeeze_hunter.agents.universe import sessions_after
from squeeze_hunter.backtest.cost_model import StockCostModel
from squeeze_hunter.broker.base import IBroker
from squeeze_hunter.broker.simulator import SimulatorBroker
from squeeze_hunter.budget.ledger import BudgetLedger
from squeeze_hunter.budget.watch import WatchedBudgetLedger
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.backtest import BacktestProvider, Clock
from squeeze_hunter.decision.factor_source import FactorModelSource
from squeeze_hunter.decision.source import (
    PlanSlot,
    SourceContext,
    plan_slot_problem,
    slot_from_output,
)
from squeeze_hunter.execution.agent_meta import (
    applied_split_dates,
    apply_position_actions,
    apply_review_records,
    position_source,
    rescale_for_split,
    validate_agent_meta,
)
from squeeze_hunter.execution.decisions import EntryDecision
from squeeze_hunter.execution.entries import EntryPath
from squeeze_hunter.execution.exit_log import ExitLog
from squeeze_hunter.execution.lifecycle import LifecycleState, manage_positions
from squeeze_hunter.execution.orders import OrderTracker
from squeeze_hunter.execution.reconcile import reconcile_book
from squeeze_hunter.ingest.eod import BarSource, EodIngestReport, ingest_eod
from squeeze_hunter.ingest.freshness import dataset_age_days, dataset_session_lag
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.monitor.alerts import AlertSender, Severity
from squeeze_hunter.monitor.http import MonitorServer, start_monitor_server
from squeeze_hunter.monitor.metrics import MetricsRegistry
from squeeze_hunter.records import RecordStore
from squeeze_hunter.risk.killswitch_controller import KillswitchController
from squeeze_hunter.social.archive import SocialArchive
from squeeze_hunter.social.ingest import SocialIngestReport, ingest_social, sources_from_env
from squeeze_hunter.social.protocol import SocialFetchIncomplete, SocialSource
from squeeze_hunter.social.schema import SocialPost
from squeeze_hunter.social.symbols import SymbolFetch, fetch_symbol_files
from squeeze_hunter.social.tickers import TICKER_RE, extract_candidates, make_blocklist
from squeeze_hunter.social.x_posts import XPostsSource, cashtag_query
from squeeze_hunter.store.state import JsonStateStore, StateStore
from squeeze_hunter.telemetry import PortfolioTelemetry
from squeeze_hunter.trading_calendar import (
    NY,
    is_regular_session,
    is_trading_day,
    next_session,
    previous_session,
    session_on_or_before,
    session_open_utc,
)

log = get_logger("runtime")

_ENTRY_DECISION_FIELDS = frozenset(f.name for f in fields(EntryDecision))


def _entry_decision_from_snapshot(d: dict[str, Any]) -> EntryDecision:
    """A planned entry from the snapshot: known fields only, and an
    integral-float horizon back to int."""
    kwargs = {k: v for k, v in d.items() if k in _ENTRY_DECISION_FIELDS}
    horizon = kwargs.get("horizon_sessions")
    if isinstance(horizon, float) and horizon.is_integer():
        kwargs["horizon_sessions"] = int(horizon)
    return EntryDecision(**kwargs)


# Alert delivery is best-effort: transport errors are logged, never raised.
_ALERT_ERRORS = (httpx.HTTPError, OSError, TimeoutError)


def _alert_sender_from_env() -> AlertSender | None:
    """Build the alert channel from TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID and
    SLACK_WEBHOOK_URL; None when nothing is configured (logged on first use)."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN") or None
    chat = os.environ.get("TELEGRAM_CHAT_ID") or None
    slack = os.environ.get("SLACK_WEBHOOK_URL") or None
    if not ((token and chat) or slack):
        return None
    return AlertSender(telegram_bot_token=token, telegram_chat_id=chat, slack_webhook_url=slack)


# R3.2 / P5: the session window lives in trading_calendar (single source of
# truth for live and backtest); the old private names stay as aliases.
_is_us_regular_session = is_regular_session
_session_open_utc = session_open_utc


_TRANSIENT_IO_ERRORS = (ConnectionError, TimeoutError, OSError)


@dataclass
class RuntimeContext:
    cache: ParquetCache
    settings: Settings
    tickers: list[str]
    mode: str = "paper"  # "paper" | "live" | "sim"
    broker: IBroker | None = None
    metrics_registry: MetricsRegistry | None = None
    lifecycle_state: LifecycleState = field(default_factory=LifecycleState)
    # P4: the killswitch state machine and its gauge bookkeeping live in
    # one controller; the facade properties below keep the old names.
    killswitch: KillswitchController = field(default_factory=KillswitchController)
    telemetry: PortfolioTelemetry = field(default_factory=PortfolioTelemetry)
    # Spec 2026-12-12 §6.1: one plan per decision source, keyed by the ET
    # session it was decided on. nightly_scan writes only "factor"; the agent
    # run writes only "agent". premarket_verify reads the configured source.
    plan_slots: dict[str, PlanSlot] = field(default_factory=dict)
    # R9.7: top-level guard against overlapping ticks. APScheduler's
    # IntervalTrigger fires every 60s; the lambda dispatches via create_task
    # and returns immediately, so a tick that takes >60s would otherwise be
    # joined by a parallel tick. LifecycleState.lock only serializes per-ticker
    # stop processing — broker.health, equity fetch, killswitch evaluation, and
    # telemetry recording would all race. We early-return when a tick is
    # already in flight; the next interval will catch up.
    _tick_in_progress: bool = False
    # Round-12: last known broker health (served by /health), the alert
    # channel (from env) and the /metrics + /health server — wired in setup().
    last_broker_healthy: bool = False
    alerts: AlertSender | None = None
    monitor_server: MonitorServer | None = None
    # P4: the live entry path (plan / execute / settle) owns planned and
    # pending entries; built in __post_init__ because it needs the book.
    entries: EntryPath = field(init=False, repr=False)
    exit_log: ExitLog = field(init=False, repr=False)
    # P2: snapshot store (None = no persistence). Built from data.state_path in
    # setup() unless injected.
    state_store: StateStore | None = None
    # Spec 2026-12-12 §5.1: social sources, the budget ledger and the symbol
    # fetcher are built lazily (tests inject them); sim never builds network
    # clients from the environment.
    social_sources: tuple[SocialSource | None, XPostsSource | None] | None = None
    budget_ledger: BudgetLedger | None = None
    symbol_fetch: SymbolFetch | None = None
    # P4: on-demand data sources for agent tickers (None builds live Yahoo /
    # FINRA deps lazily); tests inject fakes.
    ondemand_deps: OnDemandDeps | None = None
    # The EOD bar source (None: Yahoo); tests inject a fake.
    bar_source: BarSource | None = None
    # P5: the agent layer (spec 2026-12-12 §5, §6.1). None unless
    # agents.enabled; the CLI builds it, tests inject a scripted stack.
    agent_stack: AgentStack | None = None
    _agent_run_in_progress: bool = False
    _agent_recheck_in_progress: bool = False
    _agent_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    _agent_lock: RunLock = field(init=False, repr=False)
    # Persisted under the snapshot's "agents" section.
    agent_last_success_at: datetime | None = None
    budget_low_alerted_month: str | None = None
    last_digest: str | None = None

    def __post_init__(self: RuntimeContext) -> None:
        self.entries = EntryPath(
            cache=self.cache,
            settings=self.settings,
            tickers=self.tickers,
            book=self.lifecycle_state,
            telemetry=self.telemetry,
            mode=self.mode,
            records=RecordStore(self.cache, "live"),
        )
        # Spec 2026-12-12 §9: every lifecycle exit is persisted by session.
        self.exit_log = ExitLog(self.cache, "live")
        self.lifecycle_state.exit_sink = self.exit_log.record
        # Shared with `squeeze-hunter agents run` (a separate process).
        self._agent_lock = RunLock(self.cache.root / "agent_runs" / "live.lock")

    # ---- facade properties: the CLI, the monitor and the tests read these names
    @property
    def kill_switch_active(self: RuntimeContext) -> bool:
        return self.killswitch.active

    @kill_switch_active.setter
    def kill_switch_active(self: RuntimeContext, value: bool) -> None:
        self.killswitch.active = bool(value)

    @property
    def _kill_reason(self: RuntimeContext) -> str | None:
        return self.killswitch.reason

    @_kill_reason.setter
    def _kill_reason(self: RuntimeContext, value: str | None) -> None:
        self.killswitch.reason = value

    @property
    def _kill_first_tripped_at(self: RuntimeContext) -> datetime | None:
        return self.killswitch.first_tripped_at

    @_kill_first_tripped_at.setter
    def _kill_first_tripped_at(self: RuntimeContext, value: datetime | None) -> None:
        self.killswitch.first_tripped_at = value

    @property
    def _active_kill_reasons(self: RuntimeContext) -> set[str]:
        return self.killswitch.active_reasons

    @property
    def _kill_cooldown_days(self: RuntimeContext) -> int:
        return self.killswitch.cooldown_days

    @property
    def planned_entries(self: RuntimeContext) -> list[EntryDecision]:
        return self.entries.planned

    @planned_entries.setter
    def planned_entries(self: RuntimeContext, value: list[EntryDecision]) -> None:
        self.entries.planned = list(value)

    @property
    def last_candidates(self: RuntimeContext) -> pd.DataFrame | None:
        """Read-only view of the factor slot's rows (None without one)."""
        slot = self.plan_slots.get("factor")
        if slot is None:
            return None
        if not slot.rows:
            return pd.DataFrame(columns=["ticker", "score", "setup_type"])
        return pd.DataFrame(slot.rows)

    @property
    def pending_buys(self: RuntimeContext) -> OrderTracker:
        return self.entries.pending

    @pending_buys.setter
    def pending_buys(self: RuntimeContext, value: OrderTracker) -> None:
        self.entries.pending = value

    async def setup(
        self: RuntimeContext, connect_timeout_s: float = 30.0, *, now: datetime | None = None
    ) -> None:
        # R9.1: propagate YAML stops settings into the lifecycle state so the
        # paper/live stop evaluation uses the same thresholds the operator
        # configures in YAML. Trailing values are stored negative in YAML;
        # evaluate_stops expects positive magnitudes — convert with abs().
        self.lifecycle_state.hard_stop = self.settings.stops.hard_stop
        self.lifecycle_state.time_stop_bars = self.settings.stops.time_stop_days
        self.lifecycle_state.signal_decay_halve = self.settings.stops.signal_decay_halve
        self.lifecycle_state.signal_decay_exit = self.settings.stops.signal_decay_exit
        self.lifecycle_state.trailing_car = abs(self.settings.stops.trailing_car)
        self.lifecycle_state.trailing_gme = abs(self.settings.stops.trailing_gme)
        self.lifecycle_state.trailing_mixed = abs(self.settings.stops.trailing_mixed)
        self.lifecycle_state.agent_trailing = abs(self.settings.agents.trailing_stop)
        self.lifecycle_state.agent_action_delay_minutes = (
            self.settings.execution.entry_after_minutes
        )
        # P9: the sticky cooldown is a YAML knob, mirrored by the backtest runner.
        self.killswitch.cooldown_days = self.settings.risk.killswitch.cooldown_days
        if self.broker is None:
            if self.mode == "sim":
                self.broker = cast(
                    IBroker,
                    SimulatorBroker(
                        initial_cash=100_000.0,
                        cost_model=StockCostModel(),
                    ),
                )
            elif self.mode == "paper":
                from squeeze_hunter.broker.paper import PaperBroker

                self.broker = PaperBroker(client_id=int(os.environ.get("IBKR_CLIENT_ID", "42")))
                # R3.3: bound the connect attempt so a hung TWS doesn't freeze
                # the process forever with no diagnostic.
                # R4.4: clean up the broker on TimeoutError so we don't leak
                # a partial socket connection. Re-raise so the supervisor
                # learns about the failure.
                try:
                    await asyncio.wait_for(self.broker.connect(), timeout=connect_timeout_s)
                except TimeoutError:
                    log.error("paper_broker_connect_timeout", timeout_s=connect_timeout_s)
                    await self._try_cleanup_partial_broker()
                    raise
            elif self.mode == "live":
                from squeeze_hunter.broker.ibkr import IBKRBroker, require_live_port

                # Round-13: refuse the paper-port default in live mode.
                require_live_port()
                self.broker = IBKRBroker(client_id=int(os.environ.get("IBKR_CLIENT_ID", "42")))
                try:
                    await asyncio.wait_for(self.broker.connect(), timeout=connect_timeout_s)
                except TimeoutError:
                    log.error("live_broker_connect_timeout", timeout_s=connect_timeout_s)
                    await self._try_cleanup_partial_broker()
                    raise
            else:
                raise ValueError(f"unknown mode: {self.mode}")
        self.entries.broker = self.broker
        self.metrics_registry = MetricsRegistry()
        # P5: the agent stack and the watched ledger it shares with the
        # social jobs. A config error (missing key / extra) fails startup.
        if self.settings.agents.enabled and self.agent_stack is None and self.mode != "sim":
            self.budget_ledger = WatchedBudgetLedger(
                self.cache.root,
                self.settings.budget,
                clock=lambda: datetime.now(UTC),
                metrics=self.metrics_registry,
            )
            self.agent_stack = build_live_agent_stack(
                self.cache,
                self.settings,
                ledger=self.budget_ledger,
                social=self._social_sources(),
                metrics=self.metrics_registry,
                deps=self.ondemand_deps,
            )
        if self.agent_stack is not None:
            self.agent_stack.ledger.metrics = self.metrics_registry
            self.budget_ledger = self.agent_stack.ledger
        # R7: seed the broker heartbeat at setup so broker_disconnected_for_seconds
        # measures elapsed time correctly. Without this seed, a startup where the
        # broker is unreachable shows 0 disconnect-seconds forever (the killswitch
        # never trips because last_broker_heartbeat stays None).
        try:
            health = await self.broker.health()
            if health.connected:
                self.telemetry.record_broker_heartbeat(datetime.now(UTC))
                # Round-13: seed quote freshness too, so the data_stale arm
                # measures from startup instead of reading 0 ("no sources")
                # until the first fresh quote ever arrives.
                self.telemetry.record_data_freshness("ibkr_quotes", datetime.now(UTC))
        except _TRANSIENT_IO_ERRORS as e:
            # R7.I3: narrow to transient errors at setup. Programming bugs
            # (AttributeError etc.) should propagate so setup() callers see them.
            log.warning(
                "broker_health_unreachable_at_setup",
                err=str(e),
                err_type=type(e).__name__,
            )
            # Seed heartbeat anyway so disconnect timer measures from now.
            # If still down at next tick, broker_disconnected_for_seconds grows.
            self.telemetry.record_broker_heartbeat(datetime.now(UTC))
            self.telemetry.record_data_freshness("ibkr_quotes", datetime.now(UTC))
        # Round-12: alert channel (AlertSender had no caller — killswitch trips
        # only logged) and the /metrics + /health endpoint (Prometheus scraped
        # an empty port). Both were promised by spec §7.
        if self.alerts is None:  # an injected sender (tests, embedding) wins
            self.alerts = _alert_sender_from_env()
        if self.settings.monitor.http_port > 0 and self.monitor_server is None:
            self.monitor_server = start_monitor_server(
                self,
                port=self.settings.monitor.http_port,
                host=self.settings.monitor.http_host,
            )
        # P2: resume from the last snapshot, then let the broker correct it.
        if self.state_store is None and self.settings.data.state_path:
            self.state_store = JsonStateStore(Path(self.settings.data.state_path))
        if self.state_store is not None:
            snapshot = self.state_store.load()
            if snapshot:
                self._restore(snapshot)
        if self.agent_last_success_at is not None:
            self.metrics_registry.set_agent_run_success(self.agent_last_success_at)
        # P3: a buy that filled while we were down becomes a position with its
        # real meta BEFORE reconciliation could adopt it as an unknown lot.
        startup_now = now or datetime.now(UTC)
        await self.entries.settle_pending(startup_now)
        await self._reconcile_with_broker(startup_now, full=True, source="startup")
        if self.settings.agents.enabled and self.agent_stack is not None:
            # A run killed before its snapshot: its committed exits and reviews
            # are on disk only. Sessions before today only; today's may rerun.
            await self._catch_up_agent_records(startup_now.astimezone(NY).date())
        self._persist()

    async def _notify(
        self: RuntimeContext, text: str, *, severity: Severity = Severity.HIGH
    ) -> None:
        """Push an alert (HIGH by default); delivery failure must never break a tick."""
        if self.alerts is None:
            log.warning("alert_channel_not_configured", text=text)
            return
        try:
            await self.alerts.send(text, severity=severity)
        except _ALERT_ERRORS as e:
            log.warning("alert_send_failed", err=str(e), err_type=type(e).__name__)

    async def tick(self: RuntimeContext, now: datetime) -> None:
        """One intraday tick: manage positions + check killswitch.

        R3.2: skips work outside US regular trading hours (Mon-Fri 09:30-16:00 ET).
        Stops, mark-to-market, and killswitch evaluation only run during the
        regular session — preventing after-hours market orders from auto-exits
        that would otherwise route through AH liquidity (3-8% adverse slippage
        on thin stocks).
        """
        if self.broker is None or self.metrics_registry is None:
            raise RuntimeError("setup() not called")
        # R8.Q-I1: normalize tz-naive `now` to UTC so downstream comparisons
        # against tz-aware `_kill_first_tripped_at` and tz-aware telemetry
        # timestamps don't raise TypeError. Production schedules supply UTC,
        # but tests or future schedulers may pass naive.
        if now.tzinfo is None:
            now = now.replace(tzinfo=UTC)
        if not _is_us_regular_session(now):
            log.debug("tick_skipped_outside_session", now=now.isoformat())
            return

        # R9.7: top-level mutex. If the prior tick is still running, skip this
        # one — APScheduler will fire the next interval. We check-and-set
        # synchronously (no await between read and write) so two simultaneous
        # awaits don't both observe False. The flag is reset in `finally` so
        # an exception in the body (re-raised to tick_safe) still releases it.
        if self._tick_in_progress:
            log.warning("tick_overlapped_skipped", now=now.isoformat())
            return
        self._tick_in_progress = True
        try:
            await self._tick_body(now=now)
        finally:
            self._tick_in_progress = False

    async def _tick_body(self: RuntimeContext, now: datetime) -> None:
        """The real work of one tick. Wrapped by `tick()` with the
        `_tick_in_progress` mutex (R9.7). Tests can monkey-patch this to
        observe whether the body actually ran when ticks overlap.

        The killswitch evaluation and the snapshot run in a `finally`. Accepted
        consequence: the broker heartbeat is recorded after `manage_positions`,
        so if it raises on every tick for `broker_outage_max_seconds` the
        killswitch trips as `broker_outage` with a HIGH alert. Stops are then
        not running for the positions after the failing one, so blocking new
        entries is the conservative outcome; a single failing tick does not
        trip it.
        """
        # broker / metrics_registry already validated by tick()'s entry guard.
        assert self.broker is not None
        assert self.metrics_registry is not None
        # Round-12: outage timers count from today's open, not from the last
        # in-session tick of the previous day (see clamp_freshness_to).
        self.telemetry.clamp_freshness_to(_session_open_utc(now))
        # R3.1: capture position keys BEFORE manage_positions so we can detect
        # which positions were exited this tick and clear their stale telemetry
        # marks. Without this, worst_position_gap_pct keeps reading the last
        # mark of exited positions forever, permanently arming the killswitch
        # gap-through-stop trigger.
        positions_before = set(self.lifecycle_state.positions.keys())
        try:
            await self.entries.settle_pending(now)
            await self.entries.execute_planned(now, kill_active=self.kill_switch_active)
            try:
                await manage_positions(self.lifecycle_state, self.broker, now)
            finally:
                # Also on an exception: a position that exited earlier in this
                # tick must not leave a stale mark for gap_through_stop.
                for exited in positions_before - set(self.lifecycle_state.positions):
                    self.telemetry.clear_position(exited)

            # Update broker heartbeat if broker is still responsive.
            broker_healthy = False
            try:
                health = await self.broker.health()
                if health.connected:
                    self.telemetry.record_broker_heartbeat(now)
                    broker_healthy = True
            except _TRANSIENT_IO_ERRORS as e:
                # R7.I3: narrow to transient errors. AttributeError / TypeError
                # etc. are real bugs and must propagate to tick_safe.
                log.warning("broker_health_check_failed", err=str(e), err_type=type(e).__name__)

            # R5.C3: record data freshness UNCONDITIONALLY when the broker
            # responded — not only inside the position loop. Previously, an empty
            # portfolio meant ibkr_quotes never updated, so after 2 hours of flat
            # portfolio the data_stale killswitch arm tripped on a healthy broker.
            # Now: any successful broker.health() round-trip refreshes the source.
            # Round-13: a healthy socket refreshes quote freshness only when there
            # is nothing to quote (flat portfolio). With positions, freshness comes
            # from an actually-delivered quote in the mark loop below —
            # IB.isConnected() is pure socket state, so the data_stale arm could
            # never trip while the socket was up even with frozen market data.
            if broker_healthy and not self.lifecycle_state.positions:
                self.telemetry.record_data_freshness("ibkr_quotes", now)
            self.last_broker_healthy = broker_healthy
            # P2: 60 s reconcile — adopt the broker's quantities; positions with an
            # exit in flight are left to the daemon's own reconcile.
            if broker_healthy:
                await self._reconcile_with_broker(now, full=False, source="tick")

            # Mark to market: fetch quotes, record position marks, collect prices.
            # R7.Q-I2: skip the loop entirely when the broker is unhealthy — every
            # fetch_quote will likely raise the same connection issue. Compounds
            # tick latency for no benefit; quotes will refresh next tick anyway.
            marks: dict[str, float] = {}
            if broker_healthy:
                for ticker, meta in self.lifecycle_state.positions.items():
                    try:
                        q = await self.broker.fetch_quote(ticker)
                    except _TRANSIENT_IO_ERRORS as e:
                        # R7.I3: narrow exception; programming errors propagate.
                        log.debug(
                            "quote_fetch_transient",
                            ticker=ticker,
                            err=str(e),
                            err_type=type(e).__name__,
                        )
                        continue
                    price = q.last or q.bid or q.ask
                    if price > 0:
                        marks[ticker] = price
                        self.telemetry.record_position(ticker, meta["entry_price"], price)
                        self.telemetry.record_data_freshness("ibkr_quotes", now)

            # Update broker equity with current marks and record for telemetry.
            # Mark-to-market the simulator first so its `equity` field is fresh
            # before we query it through the unified get_equity_usd path.
            if isinstance(self.broker, SimulatorBroker):
                self.broker.mark_to_market(marks, now)

            # R4.1: query equity through IBroker.get_equity_usd in ALL modes.
            # R5.M2: record even when negative — a leveraged account NAV<0 is
            # exactly the catastrophic case the drawdown killswitch should catch.
            # Only skip when the broker returns None (snapshot not yet available).
            try:
                equity_usd = await self.broker.get_equity_usd()
            except _TRANSIENT_IO_ERRORS as e:
                # R7.I3: narrow exception; programming errors propagate.
                log.warning("equity_fetch_failed", err=str(e), err_type=type(e).__name__)
                equity_usd = None
            if equity_usd is not None:
                # R6.C1 made record_equity dedupe-by-day; safe to call every tick.
                self.telemetry.record_equity(now, equity_usd)
                # R6.I3: wire equity and basic state into the Prometheus metrics
                # registry. Most metric families were defined but never updated,
                # so Grafana dashboards would have shown all zeros.
                if self.metrics_registry is not None:
                    self.metrics_registry.set_equity(equity_usd)
            # Round-13: these two gauges do not depend on NAV; nesting them under
            # the equity check left sh_broker_connected at 0 on a healthy broker
            # whenever NetLiquidation was unavailable.
            if self.metrics_registry is not None:
                self.metrics_registry.position_count.set(len(self.lifecycle_state.positions))
                self.metrics_registry.broker_connected.set(1.0 if broker_healthy else 0.0)
        finally:
            # Spec 2026-12-12 §12 item 4 / §9: evaluate the killswitch and
            # persist even when the body raised, so the arms and the cooldown
            # never freeze. No `except`: the error still reaches tick_safe.
            await self._evaluate_killswitch(now)
            self._persist()

    async def _evaluate_killswitch(self: RuntimeContext, now: datetime) -> None:
        """Evaluate the killswitch for this tick; alert on a trip, log a clear."""
        # P4: verdict + sticky cooldown + gauges live in the controller; this
        # method only logs and alerts on the transition.
        prior_reason = self._kill_reason
        transition = self.killswitch.evaluate(
            self.telemetry.to_killswitch_inputs(as_of=now),
            self.settings,
            now,
            metrics=self.metrics_registry,
        )
        if transition == "tripped":
            log.warning("killswitch_tripped", reason=self._kill_reason)
            await self._notify(
                f"squeeze-hunter killswitch tripped: {self._kill_reason} "
                f"(mode={self.mode}, at={now.isoformat()})"
            )
        elif transition == "cleared":
            log.info("killswitch_cleared", prior_reason=prior_reason)

    def _data_freshness_problems(
        self: RuntimeContext, now: datetime, *, critical_only: bool = False
    ) -> list[str]:
        """Datasets whose newest point is older than its budget (or unknown).
        `critical_only` restricts to data.critical_datasets (the entry gate).

        Bars are judged in NYSE sessions behind the previous session (a
        wall-clock budget refused every Monday and passed a mid-week bar one
        session behind); the slow datasets keep their day budgets."""
        critical = set(self.settings.data.critical_datasets)
        problems: list[str] = []
        if not critical_only or "bars" in critical:
            max_lag = self.settings.data.bars_max_lag_sessions
            lag = dataset_session_lag(self.cache.root, "bars", now)
            if lag is None:
                problems.append(f"bars: never ingested (max lag {max_lag} sessions)")
            elif lag > max_lag:
                expected = previous_session(now.astimezone(NY).date())
                problems.append(
                    f"bars: {lag} session(s) behind {expected.isoformat()} (max {max_lag})"
                )
        budgets = {
            "short_interest": self.settings.data.short_interest_max_age_days,
            "earnings": self.settings.data.earnings_max_age_days,
        }
        for dataset, budget in budgets.items():
            if critical_only and dataset not in critical:
                continue
            age = dataset_age_days(self.cache.root, dataset, now)
            if age is None:
                problems.append(f"{dataset}: never ingested (max {budget:g}d)")
            elif age > budget:
                problems.append(f"{dataset}: {age:.1f}d old (max {budget:g}d)")
        return problems

    async def ingest_eod(self: RuntimeContext, now: datetime) -> None:
        """17:00 ET: bring bars / short interest / earnings up to date."""
        agent = None
        if self.settings.agents.enabled:
            agent = agent_ingest_for(
                self.cache,
                self.settings,
                now.astimezone(NY).date(),
                self.lifecycle_state.positions,
                self.tickers,
                self.ondemand_deps or live_ondemand_deps(),
            )
        report: EodIngestReport | None = None
        try:
            report = await ingest_eod(
                self.tickers, self.cache, self.settings, now, yahoo=self.bar_source, agent=agent
            )
        finally:
            # Runs even when ingest raised after recording a split (review
            # F9): the split log, not the report, says what is pending.
            await self._rescale_split_positions(
                now.astimezone(NY).date(), reported=report.splits_new if report else {}
            )
        if not report.ok:
            await self._notify(
                "squeeze-hunter EOD ingest problems: "
                f"bars_failed={report.bars_failed} finra={report.finra} "
                f"earnings={report.earnings} options_failed={report.options_failed}",
                severity=Severity.LOW,
            )
        await self.check_agent_bar_gaps(now)
        self._persist()

    async def check_agent_bar_gaps(self: RuntimeContext, now: datetime) -> list[str]:
        """Review Focus 5: one HIGH alert listing held agent tickers whose
        newest cached bar is `agents.no_bar_alert_sessions` sessions old, or
        that have none. Repeats at every EOD ingest while the gap lasts."""
        through = session_on_or_before(now.astimezone(NY).date())
        threshold = self.settings.agents.no_bar_alert_sessions
        items: list[str] = []
        for t in sorted(self.lifecycle_state.positions):
            if position_source(self.lifecycle_state.positions[t]) != "agent":
                continue
            bars = self.cache.read_partition("bars", t)
            if bars.empty or "ts" not in bars.columns:
                items.append(f"{t} (no bars cached)")
                continue
            newest = pd.to_datetime(bars["ts"], utc=True).dt.tz_convert(NY).dt.date.max()
            n = sessions_after(newest, through)
            if n >= threshold:
                items.append(f"{t} ({n} sessions since {newest.isoformat()})")
        if items:
            await self._notify(
                "squeeze-hunter: held agent tickers without bars: "
                + ", ".join(items)
                + "; stops run on broker quotes",
                severity=Severity.HIGH,
            )
        return items

    async def _rescale_split_positions(
        self: RuntimeContext,
        session: date,
        *,
        reported: dict[str, list[tuple[date, float]]],
    ) -> None:
        """Put held agent positions into post-split units (Phase 4 Task 23).
        The recorded split log is the source of truth: every split after the
        position's entry session that `split_adjusted` has not applied yet is
        applied once, so a split recorded by a failed ingest heals at the
        next one. With a real broker the quantity is left to reconcile (the
        broker reports it post-split); the operator is alerted HIGH."""
        # Lazy: agents.* pulls in the LLM stack, which the factor path never needs.
        from squeeze_hunter.agents.reference import known_splits
        from squeeze_hunter.agents.research import report_session

        rescale_qty = isinstance(self.broker, SimulatorBroker)
        held = sorted(
            t for t, m in self.lifecycle_state.positions.items() if position_source(m) == "agent"
        )
        for ticker in held:
            splits = known_splits(self.cache, ticker)
            if not splits:
                continue
            async with self.lifecycle_state.lock:
                meta = self.lifecycle_state.positions.get(ticker)
                if meta is None or position_source(meta) != "agent":
                    continue
                rid = meta.get("report_id")
                plan_session = report_session(rid) if isinstance(rid, str) else None
                if plan_session is None:
                    if ticker not in reported:
                        continue
                    text = (
                        f"squeeze-hunter: {ticker} split {reported[ticker]} but its entry "
                        "session is unknown; prices NOT rescaled, manual check against the "
                        "broker needed"
                    )
                else:
                    entry_session = next_session(plan_session)
                    done = applied_split_dates(meta)
                    pending = [
                        (d, r)
                        for d, r in splits
                        if entry_session < d <= session and d.isoformat() not in done
                    ]
                    if not pending:
                        continue
                    ratio = math.prod(r for _, r in pending)
                    rescale_for_split(
                        meta,
                        ratio,
                        session=session,
                        rescale_qty=rescale_qty,
                        split_dates=[d for d, _ in pending],
                        post_split_peak=self._bar_peak_since(ticker, entry_session, session),
                    )
                    validate_agent_meta(meta)
                    qty_note = "rescaled" if rescale_qty else "left to broker reconcile"
                    text = (
                        f"squeeze-hunter: {ticker} split ratio {ratio:g}; agent position rescaled "
                        f"(entry {meta['entry_price']:.4f}, peak {meta['peak_price']:.4f}, "
                        f"qty {meta['qty']} {qty_note}). Confirm against the broker."
                    )
                log.warning("agent_position_split", ticker=ticker, text=text)
            self._persist()
            await self._notify(text, severity=Severity.HIGH)

    def _bar_peak_since(self: RuntimeContext, ticker: str, first: date, last: date) -> float | None:
        """Highest open/close of the cached daily bars from `first` to `last`
        (ET session dates). After a split re-backfill they are all post-split;
        open and close are the prices the runner's peak tracking uses."""
        bars = self.cache.read_partition("bars", ticker)
        if bars.empty:
            return None
        days = pd.to_datetime(bars["ts"], utc=True).dt.tz_convert(NY).dt.date
        window = bars[(days >= first) & (days <= last)]
        if window.empty:
            return None
        peak = float(window[["open", "close"]].max().max())
        return peak if math.isfinite(peak) and peak > 0 else None

    async def ingest_eod_safe(self: RuntimeContext, now: datetime) -> bool:
        try:
            await self.ingest_eod(now=now)
        except Exception:
            log.exception("ingest_eod_failed", as_of=now.isoformat())
            return False
        return True

    # ------------------------------------------------------------ social (P3)
    def _social_sources(self: RuntimeContext) -> tuple[SocialSource | None, XPostsSource | None]:
        if self.social_sources is None:
            if self.mode == "sim":
                self.social_sources = (None, None)
            else:
                self.social_sources = sources_from_env(self.settings, self._budget())
        return self.social_sources

    def _budget(self: RuntimeContext) -> BudgetLedger:
        if self.budget_ledger is None:
            # Watched even with agents off: an X cap denial in social_ingest
            # still alerts (P5 Task 12).
            self.budget_ledger = WatchedBudgetLedger(
                self.cache.root,
                self.settings.budget,
                clock=lambda: datetime.now(UTC),
                metrics=self.metrics_registry,
            )
        return self.budget_ledger

    async def _check_budget_alerts(self: RuntimeContext, session: date, now: datetime) -> None:
        """HIGH once per job when a cap denied a reservation; LOW once per
        calendar month at `monthly_alert_fraction` of the monthly cap. The
        month is the ET month of `now` (the ledger keys spend months on its
        ET clock)."""
        ledger = self.budget_ledger
        if ledger is None:
            return
        cfg = self.settings.budget
        month = now.astimezone(NY)
        month_usd = ledger.month_spent(month.year, month.month)
        denials = ledger.drain_denials() if isinstance(ledger, WatchedBudgetLedger) else []
        if denials:
            stages = ", ".join(dict.fromkeys(f"{d.stage} ({d.kind})" for d in denials))
            await self._notify(
                f"squeeze-hunter budget cap stopped {stages} for session {session}; "
                f"session llm ${ledger.session_spent(session, 'llm'):.2f}"
                f"/${cfg.llm_usd_per_trading_session:.2f} "
                f"x ${ledger.session_spent(session, 'x'):.2f}"
                f"/${cfg.x_usd_per_trading_session:.2f}, "
                f"month ${month_usd:.2f}/${cfg.monthly_usd:.2f}",
                severity=Severity.HIGH,
            )
        key = f"{month.year:04d}-{month.month:02d}"
        cap = cfg.monthly_usd
        if (
            cap > 0
            and month_usd >= cfg.monthly_alert_fraction * cap
            and self.budget_low_alerted_month != key
        ):
            self.budget_low_alerted_month = key
            await self._notify(
                f"squeeze-hunter budget: month spend ${month_usd:.2f} is {month_usd / cap:.0%} "
                f"of the ${cap:.2f} monthly cap (alert at {cfg.monthly_alert_fraction:.0%})",
                severity=Severity.LOW,
            )

    async def social_ingest(self: RuntimeContext, now: datetime) -> SocialIngestReport:
        """17:30 ET: archive the day's Reddit / X posts (spec §5.1)."""
        reddit, x = self._social_sources()
        fetch = self.symbol_fetch
        if fetch is None and self.mode != "sim":
            fetch = fetch_symbol_files
        report = await ingest_social(
            self.cache,
            self.settings,
            now,
            reddit=reddit,
            x=x,
            ledger=self._budget(),
            symbol_fetch=fetch,
            expect_sources=self.mode != "sim",
        )
        if report.failures:
            await self._notify(
                f"squeeze-hunter social ingest problems (session {report.session}): "
                + "; ".join(report.failures),
                severity=Severity.LOW,
            )
        await self._check_budget_alerts(report.session, now)
        return report

    async def social_ingest_safe(self: RuntimeContext, now: datetime) -> bool:
        try:
            await self.social_ingest(now=now)
        except Exception:
            log.exception("social_ingest_failed", as_of=now.isoformat())
            return False
        return True

    async def social_premarket(self: RuntimeContext, now: datetime) -> None:
        """Pre-market: archive overnight posts about the agent's planned
        tickers as `premarket` rows (spec §5.1)."""
        today = now.astimezone(NY).date()
        if not is_trading_day(today):
            log.info("social_premarket_skipped_non_trading_day", day=today.isoformat())
            return
        # The terminal record when memory is stale: a manual `agents run` may
        # have written the plan while the daemon skipped as busy.
        slot = self._agent_slot_for(previous_session(today))
        if slot is None or slot.status != "ok" or not slot.rows:
            log.info("social_premarket_no_plan", day=today.isoformat())
            return
        raw = {str(r.get("ticker", "")) for r in slot.rows}
        tickers = sorted(t for t in raw if TICKER_RE.fullmatch(t))
        dropped = sorted(raw - set(tickers))
        if dropped:
            log.warning("social_premarket_tickers_dropped", tickers=dropped)
        if not tickers:
            return
        cfg = self.settings.social
        since = now - timedelta(hours=cfg.premarket_lookback_hours)
        archive = SocialArchive(self.cache)
        reddit, x = self._social_sources()
        failures: list[str] = []
        if reddit is not None:
            posts: list[SocialPost] = []
            try:
                posts = await reddit.fetch_posts(since, now)
            except SocialFetchIncomplete as e:
                posts = list(e.posts)
                failures.extend(f"reddit:{f}" for f in e.failures)
            except (httpx.HTTPError, TimeoutError, OSError) as e:
                failures.append(f"reddit:{type(e).__name__}")
            blocklist = make_blocklist(cfg.reddit.ticker_blocklist)
            wanted = set(tickers)
            kept = [
                p.model_copy(update={"fetched_by": "premarket"})
                for p in posts
                if wanted
                & extract_candidates(f"{p.title or ''} {p.text}", blocklist=blocklist).keys()
            ]
            archive.append(today, kept)
        if x is not None and cfg.x.enabled:
            for t in tickers:
                try:
                    found = await x.search(
                        cashtag_query(t, use_operator=cfg.x.use_cashtag_operator),
                        today,
                        cfg.x.reads_per_candidate,
                        "premarket",
                        since=since,
                        stage="social_premarket",
                    )
                except SocialFetchIncomplete as e:
                    archive.append(today, list(e.posts))
                    failures.extend(f"x:{t}:{f}" for f in e.failures)
                    break
                except (httpx.HTTPError, TimeoutError, OSError) as e:
                    failures.append(f"x:{t}:{type(e).__name__}")
                    break
                archive.append(today, found)
        if failures:
            await self._notify(
                f"squeeze-hunter premarket social problems ({today}): " + "; ".join(failures),
                severity=Severity.LOW,
            )
        await self._check_budget_alerts(today, now)

    async def social_premarket_safe(self: RuntimeContext, now: datetime) -> bool:
        try:
            await self.social_premarket(now=now)
        except Exception:
            log.exception("social_premarket_failed", as_of=now.isoformat())
            return False
        return True

    # ------------------------------------------------------------- agents (P5)
    async def _agent_equity(self: RuntimeContext) -> float | None:
        """Broker equity, else the last telemetry value, else (shadow mode
        with no broker at all) `agents.shadow_equity_usd`, else None."""
        if self.broker is not None:
            try:
                eq = await self.broker.get_equity_usd()
            except _TRANSIENT_IO_ERRORS as e:
                log.warning("agent_equity_fetch_failed", err_type=type(e).__name__)
                eq = None
            if eq is not None and math.isfinite(eq) and eq > 0:
                return float(eq)
        if self.telemetry.equity_history:
            eq = self.telemetry.equity_history[-1][1]
            if math.isfinite(eq) and eq > 0:
                return float(eq)
        # Shadow runs record only; a broker that cannot report equity is a
        # problem the fixed value must not hide (spec §6.1, 2026-12-15).
        shadow_equity = self.settings.agents.shadow_equity_usd
        if self.broker is None and self.settings.decision.source == "factor" and shadow_equity > 0:
            return float(shadow_equity)
        return None

    def _agent_ctx(self: RuntimeContext, now: datetime, equity: float) -> SourceContext:
        return SourceContext(
            provider=BacktestProvider(
                cache=self.cache,
                clock=Clock(now=now),
                finra_publication_lag_bdays=self.settings.data.finra_publication_lag_bdays,
            ),
            cache=self.cache,
            settings=self.settings,
            static_tickers=list(self.tickers),
            book=self._agent_book(),
            equity_usd=equity,
            kill_active=self.kill_switch_active,
        )

    def _agent_book(self: RuntimeContext) -> LifecycleState:
        """The live book when the agent owns decisions; a copy in shadow mode,
        so a shadow run can never mutate live positions (spec §6.1)."""
        if self.settings.decision.source == "agent":
            return self.lifecycle_state
        return self._shadow_book()

    def _shadow_book(self: RuntimeContext) -> LifecycleState:
        # deepcopy of the state itself would copy the loop-bound lock, and
        # exit_sink is the live exit log's writer.
        return dataclasses.replace(
            self.lifecycle_state,
            positions=copy.deepcopy(self.lifecycle_state.positions),
            exits=[],
            in_flight=set(),
            lock=asyncio.Lock(),
            exit_sink=None,
        )

    async def agent_run(self: RuntimeContext, now: datetime) -> AgentRunResult | None:
        """18:00 ET: the agent pipeline for the ET session of `now` (spec §5).
        Exactly one terminal plan record per session; the agent slot is
        published from it."""
        session = now.astimezone(NY).date()
        if not self.settings.agents.enabled:
            log.info("agent_run_skipped", reason="disabled")
            return None
        if not is_trading_day(session):
            log.info("agent_run_skipped", reason="non_trading_day", day=session.isoformat())
            return None
        if self._agent_run_in_progress:
            log.warning("agent_run_skipped", reason="in_progress", day=session.isoformat())
            return None
        stack = self.agent_stack
        if stack is None:
            raise RuntimeError("agent_stack missing")
        self._agent_run_in_progress = True
        task = asyncio.current_task()
        if task is not None:
            self._agent_tasks.add(task)
        try:
            equity = await self._agent_equity()
            result = await run_agent_session(
                stack,
                self._agent_ctx(now, equity or 0.0),
                session=session,
                now=now,
                backstop=agent_deadline(session, self.settings.agents.deadline_et) + DEADLINE_GRACE,
                lock=self._agent_lock,
                precheck_failure=None if equity else "failed:no_equity",
            )
            await self._after_agent_run(result, now)
            if result.error is not None:
                raise result.error
            return result
        finally:
            self._agent_run_in_progress = False
            if task is not None:
                self._agent_tasks.discard(task)
            self._persist()

    def _refresh_spend_metrics(self: RuntimeContext, session: date, now: datetime) -> None:
        """Session LLM spend and the month's cap-funded spend (LLM + X; the
        ledger keys months on the ET clock at reserve time, so the month comes
        from `now`, not from the session)."""
        if self.metrics_registry is None or self.budget_ledger is None:
            return
        month = now.astimezone(NY)
        self.metrics_registry.set_llm_spend(
            "session", self.budget_ledger.session_spent(session, "llm")
        )
        self.metrics_registry.set_llm_spend(
            "month", self.budget_ledger.month_spent(month.year, month.month)
        )

    async def _apply_recorded_actions(self: RuntimeContext, sessions: list[date]) -> None:
        """CONTRACT NOTE 6: apply the position actions of terminal records no
        in-process `decide` applied (a killed process may never have persisted
        them). Agent mode only; idempotent, never softens a pending exit."""
        if not sessions or self.settings.decision.source != "agent" or self.agent_stack is None:
            return
        async with self.lifecycle_state.lock:
            for s in sessions:
                record = self.agent_stack.records.read_terminal_plan(s)
                if record is None:
                    continue
                changed = apply_position_actions(
                    self.lifecycle_state.positions, record.position_actions
                )
                if changed:
                    log.warning(
                        "agent_recorded_actions_applied",
                        session=s.isoformat(),
                        status=record.status,
                        tickers=changed,
                    )

    async def _catch_up_agent_records(self: RuntimeContext, current: date) -> None:
        """Bring records of the sessions before `current` (the
        `not_run_lookback_sessions` window) into the book: close sessions a
        killed run left open, when no other process holds the run lock, then
        apply every terminal record's position actions and every committed
        review. Records written by another process (`agents run`) or by a
        run killed before its snapshot reach the book here, before the next
        open. Agent mode only for the book; idempotent and never softening."""
        stack = self.agent_stack
        if stack is None:
            return
        rs = stack.records
        acquired = not self._agent_lock.held and self._agent_lock.try_acquire()
        try:
            if acquired:
                close_interrupted_sessions(rs, current, self.settings)
        finally:
            if acquired:
                self._agent_lock.release()
        if self.settings.decision.source != "agent":
            return
        window: list[date] = []
        d = current
        for _ in range(self.settings.agents.not_run_lookback_sessions):
            d = previous_session(d)
            window.append(d)
        async with self.lifecycle_state.lock:
            for s in sorted(window):
                record = rs.read_terminal_plan(s)
                acted = (
                    apply_position_actions(self.lifecycle_state.positions, record.position_actions)
                    if record is not None
                    else []
                )
                reviews = rs.read("agent_reviews", s)
                reviewed = (
                    apply_review_records(
                        self.lifecycle_state.positions, reviews.to_dict("records"), s
                    )
                    if not reviews.empty
                    else []
                )
                if acted or reviewed:
                    log.warning(
                        "agent_records_caught_up",
                        session=s.isoformat(),
                        actions=acted,
                        reviews=reviewed,
                    )

    async def _after_agent_run(self: RuntimeContext, result: AgentRunResult, now: datetime) -> None:
        if result.slot is not None:
            self.plan_slots["agent"] = result.slot
        elif result.status == SKIPPED_RECORDED:
            # A manual `agents run` recorded this session: trade its plan, and
            # take its reviews and the sessions it closed into the book.
            self._agent_slot_for(result.session)
            await self._catch_up_agent_records(next_session(result.session))
        await self._apply_recorded_actions(result.closed)
        if result.status == "ok":
            self.agent_last_success_at = now
            if self.metrics_registry is not None:
                self.metrics_registry.set_agent_run_success(now)
        self._refresh_spend_metrics(result.session, now)
        await self._check_budget_alerts(result.session, now)
        if (
            result.status not in (SKIPPED_BUSY, SKIPPED_RECORDED)
            and self.agent_stack is not None
            and self.budget_ledger is not None
        ):
            self.last_digest = build_digest(
                collect_digest_input(
                    result,
                    records=self.agent_stack.records,
                    ledger=self.budget_ledger,
                    settings=self.settings,
                    now=now,
                )
            )
            await self._notify(self.last_digest, severity=Severity.LOW)
        log.info(
            "agent_run_complete",
            session=result.session.isoformat(),
            status=result.status,
            run_id=result.run_id,
            rows=0 if result.slot is None else len(result.slot.rows),
        )

    def _agent_slot_for(self: RuntimeContext, plan_session: date) -> PlanSlot | None:
        """The agent slot decided on `plan_session`: the in-memory one when it
        matches, else the terminal record (another process may have written
        it), whose position actions are applied in agent mode."""
        slot = self.plan_slots.get("agent")
        if slot is not None and slot.session == plan_session:
            return slot
        if self.agent_stack is None:
            return None
        record = self.agent_stack.records.read_terminal_plan(plan_session)
        if record is None:
            return None
        loaded = dataclasses.replace(record, rows=plain_rows(record.rows))
        self.plan_slots["agent"] = loaded
        changed: list[str] = []
        if self.settings.decision.source == "agent":
            # Synchronous: no other coroutine can interleave with the book.
            changed = apply_position_actions(
                self.lifecycle_state.positions, loaded.position_actions
            )
        log.info(
            "agent_slot_loaded_from_record",
            session=plan_session.isoformat(),
            status=loaded.status,
            rows=len(loaded.rows),
            actions_applied=changed,
        )
        return loaded

    async def _ref_prices(self: RuntimeContext, tickers: list[str]) -> dict[str, float | None]:
        """Broker reference quotes for the recheck: last, else bid, else ask,
        when positive; None when there is no broker or the fetch fails."""
        out: dict[str, float | None] = {}
        for t in tickers:
            price: float | None = None
            if self.broker is not None:
                try:
                    q = await self.broker.fetch_quote(t)
                except _TRANSIENT_IO_ERRORS as e:
                    log.warning("agent_recheck_quote_failed", ticker=t, err_type=type(e).__name__)
                else:
                    for v in (q.last, q.bid, q.ask):
                        if v is not None and math.isfinite(v) and v > 0:
                            price = float(v)
                            break
            out[t] = price
        return out

    def _recheck_fail_closed(self: RuntimeContext, slot: PlanSlot, reason: str) -> PlanSlot:
        closed = dataclasses.replace(slot, rows=[])
        self.plan_slots["agent"] = closed
        self._record_recheck_fail_closed(slot, reason)
        log.warning(
            "agent_recheck_failed_closed",
            session=slot.session.isoformat(),
            reason=reason,
            dropped=[r.get("ticker") for r in slot.rows],
        )
        return closed

    def _record_recheck_fail_closed(self: RuntimeContext, slot: PlanSlot, reason: str) -> None:
        """One recheck row per plan row, after any row that finished first:
        live enters nothing, and the replay (last row per ticker wins) must
        not buy a row whose recheck completed before the run failed."""
        stack = self.agent_stack
        if stack is None or not slot.rows:
            return
        trade_session = next_session(slot.session)
        run_id = f"{stack.run_ids.current or 'recheck'}-failed-closed"
        rows = [
            {
                "run_id": run_id,
                "ticker": r.get("ticker"),
                "plan_session": slot.session.isoformat(),
                "trade_session": trade_session.isoformat(),
                "status": f"failed_closed:{reason}",
                "decision": "",
                "new_weight": None,
                "reason": reason,
                "ref_price": None,
            }
            for r in slot.rows
        ]
        try:
            stack.records.write(
                "agent_rechecks", trade_session, rows, dedup_keys=["ticker", "run_id"]
            )
        except OSError as e:
            log.error("agent_recheck_fail_closed_record_failed", err=repr(e))

    async def agent_recheck(self: RuntimeContext, now: datetime) -> PlanSlot | None:
        """07:45 ET: recheck the previous session's agent entries before the
        open (spec §5.11). Fails closed: any error, cancellation, missing
        equity or the backstop leaves no agent entries."""
        today = now.astimezone(NY).date()
        if not self.settings.agents.enabled:
            log.info("agent_recheck_skipped", reason="disabled")
            return None
        if not is_trading_day(today):
            log.info("agent_recheck_skipped", reason="non_trading_day", day=today.isoformat())
            return None
        if self._agent_recheck_in_progress:
            log.warning("agent_recheck_skipped", reason="in_progress", day=today.isoformat())
            return None
        stack = self.agent_stack
        if stack is None:
            raise RuntimeError("agent_stack missing")
        self._agent_recheck_in_progress = True
        task = asyncio.current_task()
        if task is not None:
            self._agent_tasks.add(task)
        try:
            # Before the open: whatever a killed run or another process
            # recorded reaches the book now, not at the next 18:00 run.
            await self._catch_up_agent_records(today)
            slot = self._agent_slot_for(previous_session(today))
            if slot is None or slot.status != "ok" or not slot.rows:
                return slot
            stack.run_ids.issue(today, prefix="recheck")
            tickers = [str(r["ticker"]) for r in slot.rows]
            refs = await self._ref_prices(tickers)
            equity = await self._agent_equity()
            if equity is None:
                return self._recheck_fail_closed(slot, "no_equity")
            backstop = (
                agent_deadline(today, self.settings.agents.recheck.deadline_et) + DEADLINE_GRACE
            )
            try:
                async with asyncio.timeout(max(0.0, (backstop - now).total_seconds())) as cm:
                    new = await stack.recheck(
                        slot, now, self._agent_ctx(now, equity), ref_prices=refs
                    )
            except TimeoutError:
                if cm.expired():
                    return self._recheck_fail_closed(slot, "backstop")
                self._recheck_fail_closed(slot, "TimeoutError")
                raise
            except asyncio.CancelledError:
                self._recheck_fail_closed(slot, "interrupted")
                raise
            except Exception as e:
                self._recheck_fail_closed(slot, type(e).__name__)
                raise
            stored = dataclasses.replace(new, rows=plain_rows(new.rows))
            self.plan_slots["agent"] = stored
            log.info(
                "agent_recheck_complete",
                session=slot.session.isoformat(),
                kept=[r.get("ticker") for r in stored.rows],
            )
            return stored
        finally:
            self._agent_recheck_in_progress = False
            if not (task is not None and task.cancelling()):
                await self._check_budget_alerts(today, now)
            if task is not None:
                self._agent_tasks.discard(task)
            self._persist()

    async def agent_recheck_safe(self: RuntimeContext, now: datetime) -> bool:
        try:
            await self.agent_recheck(now=now)
        except Exception:
            log.exception("agent_recheck_failed", as_of=now.isoformat())
            return False
        return True

    async def agent_run_safe(self: RuntimeContext, now: datetime) -> bool:
        try:
            await self.agent_run(now=now)
        except Exception:
            log.exception("agent_run_failed", as_of=now.isoformat())
            return False
        return True

    # ------------------------------------------------------------------ P2
    def _snapshot(self: RuntimeContext) -> dict[str, Any]:
        return {
            "version": 1,
            "mode": self.mode,
            "positions": self.lifecycle_state.positions,
            "planned_entries": [asdict(d) for d in self.planned_entries],
            "planned_session": (
                None
                if self.entries.planned_session is None
                else self.entries.planned_session.isoformat()
            ),
            "pending_buys": self.pending_buys.to_snapshot(),
            "plan_slots": {k: s.to_dict() for k, s in self.plan_slots.items()},
            "agents": {
                "last_success_at": (
                    None
                    if self.agent_last_success_at is None
                    else self.agent_last_success_at.isoformat()
                ),
                "budget_low_alerted_month": self.budget_low_alerted_month,
            },
            "killswitch": self.killswitch.to_snapshot(),
            "telemetry": {
                "equity_history": [
                    [ts.isoformat(), eq] for ts, eq in self.telemetry.equity_history
                ],
                "equity_peak_per_day": {
                    d.isoformat(): peak for d, peak in self.telemetry.equity_peak_per_day.items()
                },
            },
        }

    def _persist(self: RuntimeContext) -> None:
        if self.state_store is None:
            return
        try:
            self.state_store.save(self._snapshot())
        except OSError as e:
            # Persistence must never take the trading loop down; the next job
            # retries. Programming errors (TypeError from an unserialisable
            # value) propagate so they surface in tick_safe's logs.
            log.error("state_persist_failed", err=str(e), err_type=type(e).__name__)

    def _restore(self: RuntimeContext, snap: dict[str, Any]) -> None:
        positions = snap.get("positions") or {}
        self.lifecycle_state.positions = {
            str(t): dict(meta) for t, meta in positions.items() if isinstance(meta, dict)
        }
        # Spec 2026-12-12 §6.3: the snapshot is JSON written with default=str,
        # so dates come back as strings; parse them and drop corrupt agent
        # fields before decide_exit ever reads them. The stops keep running.
        for t, meta in self.lifecycle_state.positions.items():
            dropped = validate_agent_meta(meta)
            if dropped:
                log.warning("state_restore_meta_dropped", ticker=t, dropped=dropped)
        for t, meta in self.lifecycle_state.positions.items():
            self.telemetry.record_position(
                t, float(meta["entry_price"]), float(meta["entry_price"])
            )
        self.planned_entries = [
            _entry_decision_from_snapshot(d)
            for d in (snap.get("planned_entries") or [])
            if isinstance(d, dict)
        ]
        raw_session = snap.get("planned_session")
        try:
            self.entries.planned_session = (
                date.fromisoformat(raw_session) if isinstance(raw_session, str) else None
            )
        except ValueError:
            self.entries.planned_session = None
        self.pending_buys = OrderTracker.from_snapshot(snap.get("pending_buys"))
        self.plan_slots = {}
        raw_slots = snap.get("plan_slots") or {}
        for key, raw in raw_slots.items() if isinstance(raw_slots, dict) else []:
            try:
                self.plan_slots[str(key)] = PlanSlot.from_dict(raw)
            except (KeyError, TypeError, ValueError) as e:
                log.warning("state_restore_plan_slot_dropped", source=key, err=str(e))
        self.killswitch.restore(snap.get("killswitch") or {})
        self._restore_agents(snap.get("agents"))
        tele = snap.get("telemetry") or {}
        self.telemetry.equity_history = [
            (datetime.fromisoformat(ts), float(eq)) for ts, eq in tele.get("equity_history") or []
        ]
        self.telemetry.equity_peak_per_day = {
            date.fromisoformat(d): float(peak)
            for d, peak in (tele.get("equity_peak_per_day") or {}).items()
        }
        log.info(
            "state_restored",
            positions=len(self.lifecycle_state.positions),
            planned_entries=len(self.planned_entries),
            kill_switch_active=self.kill_switch_active,
            saved_at=snap.get("saved_at"),
        )

    def _restore_agents(self: RuntimeContext, raw: Any) -> None:
        self.agent_last_success_at = None
        self.budget_low_alerted_month = None
        if raw is None:
            return
        if not isinstance(raw, dict):
            log.warning("state_restore_agents_dropped", err="not an object")
            return
        ts = raw.get("last_success_at")
        if ts is not None:
            try:
                parsed = datetime.fromisoformat(str(ts))
            except ValueError:
                log.warning("state_restore_agents_dropped", field="last_success_at")
            else:
                if parsed.tzinfo is not None:
                    self.agent_last_success_at = parsed
                else:
                    log.warning("state_restore_agents_dropped", field="last_success_at")
        month = raw.get("budget_low_alerted_month")
        if isinstance(month, str):
            self.budget_low_alerted_month = month
        elif month is not None:
            log.warning("state_restore_agents_dropped", field="budget_low_alerted_month")

    async def _reconcile_with_broker(
        self: RuntimeContext, now: datetime, *, full: bool, source: str
    ) -> None:
        """P2: make the local book agree with the broker.

        - A local position the broker does not hold is a phantom: dropped.
        - A quantity mismatch adopts the broker's quantity.
        - A broker holding we do not know is adopted with conservative meta
          (entry = avg cost, setup Mixed, score 0 so signal-decay never fires,
          bars_held 0) so the hard / trailing / time stops manage it.
        Positions with an exit in flight are skipped on the 60 s pass: the
        daemon's own pending-exit reconcile owns them. `full` (startup / EOD)
        pushes an alert on any drift; the tick pass only logs.
        """
        if self.broker is None:
            return
        if isinstance(self.broker, SimulatorBroker) and self.state_store is None:
            # Pure in-memory sim (tests, ad-hoc harnesses) seeds the book
            # directly; there is no external truth to reconcile against.
            # Paper / live always reconcile; sim does once persistence is on.
            return
        try:
            drift = await reconcile_book(
                self.broker,
                self.lifecycle_state,
                self.telemetry,
                full=full,
                now=now,
                # P3: a holding that a pending buy is about to explain is not "unknown".
                skip_tickers={r.ticker for r in self.pending_buys.open()},
            )
        except _TRANSIENT_IO_ERRORS as e:
            log.warning("reconcile_positions_unavailable", source=source, err=str(e))
            return
        if not drift:
            return
        log.warning("reconcile_drift", source=source, items=drift)
        if full:
            await self._notify(
                f"squeeze-hunter reconciliation ({source}, mode={self.mode}): " + "; ".join(drift)
            )

    def reset_killswitch(self: RuntimeContext) -> None:
        """R7.C1: explicit manual reset. Clears sticky cooldown state and
        un-trips the switch even if the cooldown window hasn't elapsed.

        The operator is responsible for verifying that the triggering
        condition has actually resolved before calling this.
        """
        log.warning(
            "killswitch_manual_reset",
            prior_reason=self._kill_reason,
            first_tripped_at=(
                self._kill_first_tripped_at.isoformat() if self._kill_first_tripped_at else None
            ),
        )
        self.killswitch.reset(metrics=self.metrics_registry)

    async def tick_safe(self: RuntimeContext, now: datetime) -> bool:
        """Run tick() and swallow any exception so the scheduler keeps firing.

        Returns True on success, False if an exception was caught and logged.
        Use this for fire-and-forget scheduler callbacks where an unhandled
        exception in a Task would otherwise be silently dropped by asyncio.
        """
        try:
            await self.tick(now=now)
        except Exception:
            log.exception("tick_failed", as_of=now.isoformat())
            return False
        return True

    async def nightly_scan(self: RuntimeContext, now: datetime) -> None:
        """Nightly: scan the universe, refresh current_score for held positions,
        persist the ranked candidates for tomorrow's premarket_verify.

        Uses BacktestProvider in all modes — it reads historical parquet. In
        paper/live mode the cache must be kept current by a separate ingest
        job (Phase 4); otherwise the scan operates on stale data and f5
        (call OI velocity) will be 0 for every ticker. We log this limitation
        explicitly when in paper/live so it shows up in structured logs.

        R9.9 (Phase 4 entry-path checklist): Phase 3 publishes candidates to
        self.plan_slots but does NOT auto-enter positions. When the
        Phase 4 entry path is wired, the implementation MUST:
          1. Apply evaluate_gates with the SAME args as
             backtest/runner.py's call site (score_threshold,
             max_new_per_day, max_positions, position_cap, max_gross_exposure,
             plus a GateContext that suppresses on kill_switch_active). Any
             divergence violates the "same code path" design rule.
          2. Initialize ALL meta keys in lifecycle_state.positions[t]:
             entry_price, peak_price=entry_price, entry_score, current_score,
             bars_held=0, setup_type, qty, entry_commission. Missing any key
             will KeyError in lifecycle._process_one_position the next tick.
          3. Call self.telemetry.record_position(t, entry, entry) so
             worst_position_gap_pct sees the new position; otherwise the
             gap-through-stop killswitch arm is dead for that lot.
        """
        from squeeze_hunter.data.providers.backtest import BacktestProvider, Clock
        from squeeze_hunter.scan import run_scan

        if self.mode in {"paper", "live"}:
            log.warning(
                "nightly_scan_using_cache_only",
                mode=self.mode,
                note="f5 OI velocity will be 0 until a live options ingest job is added (Phase 4)",
            )

        # R5.C2: when the killswitch is active, suppress new-candidate
        # emission so the operator can't accidentally open a position that
        # the killswitch would have rejected (the entry-time gate from the
        # backtest runner has no equivalent in Phase 3's manual review
        # workflow). Existing positions still run through their stops in
        # tick() — that's the spec's "no panic-flatten" behavior.
        clock = Clock(now=now)
        provider = BacktestProvider(
            cache=self.cache,
            clock=clock,
            finra_publication_lag_bdays=self.settings.data.finra_publication_lag_bdays,
        )
        stale = self._data_freshness_problems(now)
        if stale:
            log.warning("nightly_scan_on_stale_data", problems=stale)
        session = session_on_or_before(now.astimezone(NY).date())
        equity = self.telemetry.equity_history[-1][1] if self.telemetry.equity_history else 0.0
        out = await FactorModelSource(scan=run_scan).decide(
            session,
            now,
            SourceContext(
                provider=provider,
                cache=self.cache,
                settings=self.settings,
                static_tickers=self.tickers,
                book=self.lifecycle_state,
                equity_usd=equity,
                kill_active=self.kill_switch_active,
            ),
        )
        if self.kill_switch_active:
            # Round-12: the scan still runs so HELD positions get their
            # current_score refreshed below — the signal-decay stops read it,
            # and freezing it for the whole cooldown made them dead exactly
            # when a tripped portfolio needs them. Only candidate emission is
            # suppressed.
            log.warning(
                "nightly_scan_suppressed_killswitch_active",
                reason=self._kill_reason,
            )
        # Only the factor slot: an agent slot is never touched here.
        self.plan_slots["factor"] = slot_from_output(
            out, session, status="killswitch" if self.kill_switch_active else None
        )
        # held_scores are factor-owned positions only. A ticker missing from
        # the scan (e.g. dropped from the universe) keeps its prior score.
        for ticker, score in out.held_scores.items():
            meta = self.lifecycle_state.positions.get(ticker)
            if meta is not None and position_source(meta) == "factor":
                meta["current_score"] = float(score)
        log.info("nightly_scan_complete", n_candidates=len(out.candidates))
        self._persist()

    async def nightly_scan_safe(self: RuntimeContext, now: datetime) -> bool:
        """Run nightly_scan() and swallow any exception so the scheduler keeps firing.

        Returns True on success, False if an exception was caught and logged.
        Mirrors the tick_safe contract.
        """
        try:
            await self.nightly_scan(now=now)
        except Exception:
            log.exception("nightly_scan_failed", as_of=now.isoformat())
            return False
        return True

    async def eod_close(self: RuntimeContext, now: datetime) -> None:
        """End-of-day: increment bars_held for every open position.

        This is the counter that powers the 21-trading-day time stop.
        Optionally snapshot daily P&L here in a future iteration (Phase 4).

        R4.5: skip increment on US federal holidays. The scheduler fires on
        every weekday, but NYSE is closed on ~9 federal holidays per year.
        Counting those as trading days would force the time-stop ~2 calendar
        weeks earlier than intended.
        """
        et = now.astimezone(NY)
        if not is_trading_day(et.date()):
            log.info("eod_close_skipped_holiday", date=et.date().isoformat())
            return

        # P2: full EOD reconciliation; any drift alerts the operator.
        await self._reconcile_with_broker(now, full=True, source="eod")
        for meta in self.lifecycle_state.positions.values():
            meta["bars_held"] = int(meta.get("bars_held", 0)) + 1
        log.info(
            "eod_close_complete",
            positions=len(self.lifecycle_state.positions),
        )
        self._persist()

    async def eod_close_safe(self: RuntimeContext, now: datetime) -> bool:
        """Run eod_close() and swallow any exception so the scheduler keeps firing.

        Returns True on success, False if an exception was caught and logged.
        Mirrors the tick_safe contract.
        """
        try:
            await self.eod_close(now=now)
        except Exception:
            log.exception("eod_close_failed", as_of=now.isoformat())
            return False
        return True

    async def premarket_verify(self: RuntimeContext, now: datetime) -> None:
        """Premarket: re-check overnight news and the candidate list against fresh info.

        Phase 3 stub — logs intent so the cron actually fires and appears in
        structured logs. Phase 4 will add halt-list scraping, news scoring, and
        candidate-list filtering using the plan slot populated by nightly_scan.

        On a non-trading ET date it clears any planned entries (including a
        plan restored from the snapshot) and returns: the intraday tick is
        holiday-blind by design, so a surviving plan would buy at 09:35
        against a closed market.
        """
        et_day = now.astimezone(NY).date()
        if not is_trading_day(et_day):
            self.planned_entries = []
            log.info("premarket_verify_skipped_non_trading_day", date=et_day.isoformat())
            self._persist()
            return
        slot = self.plan_slots.get(self.settings.decision.source)
        n_candidates = len(slot.rows) if slot is not None else 0
        log.info(
            "premarket_verify",
            source=self.settings.decision.source,
            candidates_from_overnight=n_candidates,
        )
        self.planned_entries = []
        if not self.settings.execution.auto_enter:
            return
        # P6: never size entries off a stale cache.
        problems = self._data_freshness_problems(now, critical_only=True)
        if problems and self.settings.data.require_fresh_for_entries:
            log.warning("premarket_entries_refused_stale_data", problems=problems)
            await self._notify(
                "squeeze-hunter: automatic entries refused, data stale — " + "; ".join(problems)
            )
            self._persist()
            return
        # Spec 2026-12-12 §6.1 / §12 item 5: plan only from the configured
        # source's slot for the previous NYSE session, and only when it is ok.
        expected = previous_session(et_day)
        problem = plan_slot_problem(slot, expected)
        if problem is not None:
            log.warning(
                "premarket_plan_slot_unusable",
                source=self.settings.decision.source,
                problem=problem,
                expected_session=expected.isoformat(),
            )
            self._persist()
            return
        await self.entries.plan(
            now,
            slot,
            kill_active=self.kill_switch_active,
            kill_reason=self._kill_reason,
        )
        self._persist()

    async def premarket_verify_safe(self: RuntimeContext, now: datetime) -> bool:
        """Run premarket_verify() and swallow any exception so the scheduler keeps firing.

        Returns True on success, False if an exception was caught and logged.
        Mirrors the tick_safe contract.
        """
        try:
            await self.premarket_verify(now=now)
        except Exception:
            log.exception("premarket_verify_failed", as_of=now.isoformat())
            return False
        return True

    async def _try_cleanup_partial_broker(self: RuntimeContext) -> None:
        """R4.4: best-effort disconnect when setup fails mid-way (e.g., timeout).

        Doesn't raise — we're already in an error path. Logs failures.
        """
        if self.broker is None:
            return
        try:
            if hasattr(self.broker, "disconnect"):
                await self.broker.disconnect()
        except (ConnectionError, TimeoutError, OSError, RuntimeError) as e:
            # R8.Q-I2: narrow per CLAUDE.md. RuntimeError covers "event loop
            # closed" during shutdown. AttributeError / TypeError must still
            # propagate so a broker-impl bug surfaces.
            log.warning(
                "partial_broker_cleanup_failed",
                err=str(e),
                err_type=type(e).__name__,
            )
        finally:
            self.broker = None

    async def cancel_agent_jobs(self: RuntimeContext) -> None:
        """Graceful shutdown: cancel in-flight agent jobs and wait for them to
        record `failed:interrupted` and release the run lock."""
        tasks = [t for t in list(self._agent_tasks) if t is not asyncio.current_task()]
        for t in tasks:
            t.cancel()
        for t in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await t

    async def shutdown(self: RuntimeContext) -> None:
        self._persist()
        if self.agent_stack is not None and self.agent_stack.aclose is not None:
            try:
                await self.agent_stack.aclose()
            except _TRANSIENT_IO_ERRORS as e:
                log.warning("agent_llm_close_failed", err_type=type(e).__name__)
        if self.monitor_server is not None:
            await asyncio.to_thread(self.monitor_server.stop)
            self.monitor_server = None
        if self.broker is not None and hasattr(self.broker, "disconnect"):
            await self.broker.disconnect()
