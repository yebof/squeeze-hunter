"""The live entry path (P1 + P3, extracted in P4): plan premarket, buy after
the opening window, settle pending buys, all against one book.

Everything the backtest does with `propose_entries` the runtime does here
with the same function; this module only supplies the live inputs (gate
context from the cache, portfolio state from the broker) and the live
outputs (orders, positions, telemetry, the decision log).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd

from squeeze_hunter.agents.recheck import fill_time_check
from squeeze_hunter.broker.base import IBroker
from squeeze_hunter.broker.simulator import SimulatorBroker
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.backtest import BacktestProvider, Clock
from squeeze_hunter.decision.source import PlanSlot
from squeeze_hunter.execution.book import position_meta_from_decision
from squeeze_hunter.execution.context import build_gate_context
from squeeze_hunter.execution.decision_inputs import (
    KIND,
    DecisionInputs,
    encode_decision_inputs,
)
from squeeze_hunter.execution.decision_log import DecisionLog
from squeeze_hunter.execution.decisions import EntryDecision, SetupStats, propose_entries
from squeeze_hunter.execution.lifecycle import LifecycleState
from squeeze_hunter.execution.orders import OrderRecord, OrderState, OrderTracker
from squeeze_hunter.execution.pricing import round_to_tick
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.records import RecordStore
from squeeze_hunter.risk.gates import PortfolioState
from squeeze_hunter.telemetry import PortfolioTelemetry
from squeeze_hunter.trading_calendar import NY, SESSION_OPEN, previous_session

log = get_logger("execution.entries")


def _decision_from_order_meta(ticker: str, meta: Mapping[str, Any]) -> EntryDecision:
    """Rebuild the entry decision persisted on an order. Records written
    before the agent layer carry only score, setup_type and size_usd."""

    def opt(key: str) -> Any:
        return meta.get(key)

    def opt_float(key: str) -> float | None:
        # A bad value becomes None; validate_agent_meta then drops the field.
        try:
            return None if opt(key) is None else float(opt(key))
        except (TypeError, ValueError):
            return None

    horizon = opt("horizon_sessions")
    if isinstance(horizon, float) and horizon.is_integer():
        horizon = int(horizon)
    return EntryDecision(
        ticker=ticker,
        score=float(meta.get("score", 0.0)),
        setup_type=str(meta.get("setup_type", "Mixed")),
        accepted=True,
        reason=None,
        size_usd=float(meta.get("size_usd", 0.0)),
        source=str(meta.get("source", "factor")),
        run_id=None if opt("run_id") is None else str(opt("run_id")),
        report_id=None if opt("report_id") is None else str(opt("report_id")),
        invalidation_price=opt_float("invalidation_price"),
        horizon_sessions=horizon,
        target_weight=opt_float("target_weight"),
        limit_price=opt_float("limit_price"),
    )


_TRANSIENT_IO_ERRORS = (ConnectionError, TimeoutError, OSError)


@dataclass
class EntryPath:
    cache: ParquetCache
    settings: Settings
    tickers: list[str]
    book: LifecycleState
    telemetry: PortfolioTelemetry
    mode: str = "paper"
    broker: IBroker | None = None
    # Sized proposals produced by plan(); consumed once by execute_planned().
    planned: list[EntryDecision] = field(default_factory=list)
    # The ET session `planned` was made for. execute_planned drops a plan made
    # for any other session: a plan persisted on day D and restored by a
    # restart after the next premarket (a holiday, or the next session) must
    # never buy. None (a legacy snapshot) also drops.
    planned_session: date | None = None
    # Entry orders that did not fill on the submitting tick (P3).
    pending: OrderTracker = field(default_factory=OrderTracker)
    # P6: entry fills (and decision inputs) as records; None writes nothing.
    records: RecordStore | None = None

    # ------------------------------------------------------------------ plan
    async def plan(
        self,
        now: datetime,
        slot: PlanSlot | None,
        *,
        kill_active: bool,
        kill_reason: str | None,
    ) -> list[EntryDecision]:
        """Premarket: size last night's plan slot with the shared core.
        Returns every decision (accepted or not); `planned` keeps the
        accepted ones. The caller has already applied the freshness gate."""
        self.planned = []
        self.planned_session = now.astimezone(NY).date()
        if kill_active:
            log.warning("premarket_entries_suppressed_killswitch", reason=kill_reason)
            return []
        if self.broker is None or slot is None or not slot.rows:
            return []
        rows = slot.rows
        if slot.source == "agent":
            # Spec §5.11: only entries carrying a completed recheck stamp.
            stamped = [r for r in rows if r.get("recheck") in {"keep", "shrink"}]
            for r in rows:
                if r not in stamped:
                    log.warning("entry_dropped_no_recheck", ticker=r.get("ticker"))
            rows = stamped
            if not rows:
                return []
        candidates = pd.DataFrame(rows)
        # Agent tickers outside the static list are gated too; for factor
        # rows this is exactly self.tickers.
        static = set(self.tickers)
        gate_tickers = [
            *self.tickers,
            *dict.fromkeys(t for t in candidates["ticker"] if t not in static),
        ]
        provider = BacktestProvider(
            cache=self.cache,
            clock=Clock(now=now),
            finra_publication_lag_bdays=self.settings.data.finra_publication_lag_bdays,
        )
        # The gate context is built for the last NYSE session before today's
        # ET date (the bars the scan saw), which is what "today's" ADV20 /
        # price floor mean premarket. Not today minus one calendar day: on a
        # Monday that is Sunday and after a holiday the closed day, neither
        # of which has a bar.
        last_session = previous_session(now.astimezone(NY).date())
        as_of = datetime.combine(last_session, datetime.max.time(), tzinfo=UTC)
        ctx = await build_gate_context(
            provider, self.cache, gate_tickers, as_of, self.settings, kill_switch_active=False
        )
        try:
            equity = await self.broker.get_equity_usd()
        except _TRANSIENT_IO_ERRORS as e:
            log.warning("premarket_equity_unavailable", err=str(e))
            return []
        if equity is None or equity <= 0:
            log.warning("premarket_entries_skipped_no_equity")
            return []
        positions = {t: int(m["qty"]) for t, m in self.book.positions.items()}
        gross = 0.0
        for t, m in self.book.positions.items():
            mark = self.telemetry.position_marks.get(t, (m["entry_price"], m["entry_price"]))[1]
            gross += mark * m["qty"]
        state = PortfolioState(
            equity_usd=equity,
            cash_usd=equity - gross,
            gross_exposure_pct=gross / equity,
            positions=positions,
            opened_today=0,
        )
        # No realized-trade history is kept live yet: prior-only Kelly.
        setup_stats = {
            str(t): SetupStats(wins=0, trades=0, avg_payoff=None)
            for t in candidates.get("setup_type", pd.Series(dtype=object)).dropna().unique()
        }
        decisions = propose_entries(
            candidates,
            state,
            ctx,
            self.settings,
            score_threshold=slot.score_threshold,
            stats_for_setup=lambda s: setup_stats.setdefault(
                s, SetupStats(wins=0, trades=0, avg_payoff=None)
            ),
            agent_max_weight=self.settings.agents.max_position_weight,
        )
        for d in decisions:
            log.info(
                "premarket_entry_decision",
                ticker=d.ticker,
                accepted=d.accepted,
                reason=d.reason,
                size_usd=round(d.size_usd, 2),
            )
        # P8: append to the live decision log (parquet partition decisions/live).
        dlog = DecisionLog()
        dlog.record(now, decisions, source=f"premarket:{self.mode}")
        if dlog.rows:
            self.cache.append_partition(
                "decisions", "live", dlog.to_frame(), dedup_keys=["date", "ticker", "source"]
            )
        self.planned = [d for d in decisions if d.accepted]
        if self.records is not None:
            self._record_inputs(
                DecisionInputs(
                    plan_session=slot.session,
                    slot_source=slot.source,
                    state=state,
                    ctx=ctx,
                    candidates=candidates,
                    score_threshold=slot.score_threshold,
                    agent_max_weight=self.settings.agents.max_position_weight,
                    setup_stats=setup_stats,
                    risk=self.settings.risk,
                    min_days_listed=self.settings.universe.min_days_listed,
                    decisions=decisions,
                )
            )
        return decisions

    def _record_inputs(self, inputs: DecisionInputs) -> None:
        """P6: what this plan was sized from, for exact reproduction. Written
        after `planned` is set; a failed write never cancels the day's entries."""
        assert self.records is not None
        try:
            self.records.write(
                KIND,
                inputs.plan_session,
                [encode_decision_inputs(inputs)],
                dedup_keys=["slot_source"],
            )
        except OSError as e:
            log.error("decision_inputs_record_failed", err_type=type(e).__name__)

    # --------------------------------------------------------------- execute
    def _window_open(self, now: datetime) -> datetime:
        et = now.astimezone(NY)
        return datetime.combine(et.date(), SESSION_OPEN, tzinfo=NY) + timedelta(
            minutes=self.settings.execution.entry_after_minutes
        )

    async def execute_planned(self, now: datetime, *, kill_active: bool) -> None:
        """Buy the premarket proposals once, after the opening window: a
        marketable limit `entry_limit_bps` above the ask, snapped to the tick.
        A fill becomes a position through `position_meta_from_decision`; anything else
        is tracked in `pending` and settled by `settle_pending`."""
        if not self.planned or self.broker is None:
            return
        if now.astimezone(NY) < self._window_open(now):
            return
        planned, self.planned = self.planned, []
        today = now.astimezone(NY).date()
        if self.planned_session != today:
            log.warning(
                "planned_entries_dropped_stale_session",
                n=len(planned),
                planned_session=None if self.planned_session is None else str(self.planned_session),
                today=today.isoformat(),
            )
            return
        if kill_active:
            log.warning("planned_entries_dropped_killswitch", n=len(planned))
            return
        # premarket_verify plans only from the previous session's slot, so the
        # plan session follows from today (and survives a restart, unlike a field).
        plan_session = previous_session(today).isoformat()
        for d in planned:
            if d.ticker in self.book.positions:
                continue
            try:
                q = await self.broker.fetch_quote(d.ticker)
            except _TRANSIENT_IO_ERRORS as e:
                log.warning("entry_quote_failed", ticker=d.ticker, err=str(e))
                continue
            ref = q.ask or q.last or q.bid
            if (not ref or ref <= 0) and isinstance(self.broker, SimulatorBroker):
                # sim mode: the simulator only knows prices it has been marked
                # with; take the latest cached close, as the backtest would.
                ref = await self._latest_cached_close(d.ticker, now)
            if not ref or ref <= 0:
                log.warning("entry_skipped_no_quote", ticker=d.ticker)
                continue
            bps_limit = round_to_tick(
                ref * (1 + self.settings.execution.entry_limit_bps / 10_000), "buy"
            )
            if d.source == "agent":
                close = await self._decision_close(d.ticker, now)
                if close is None:
                    log.warning("entry_skipped_no_decision_close", ticker=d.ticker)
                    continue
                reason = fill_time_check(
                    asdict(d), ref, close, self.settings.agents.recheck.max_gap_up
                )
                if reason is not None:
                    log.warning(
                        "entry_skipped_fill_time_check",
                        ticker=d.ticker,
                        reason=reason,
                        ref=ref,
                        decision_close=close,
                    )
                    continue
                # The agent's limit snaps down (never above what it asked),
                # the bps cap snaps up; the lower one is sent.
                limit = (
                    min(round_to_tick(d.limit_price, "sell"), bps_limit)
                    if d.limit_price is not None
                    else bps_limit
                )
                qty = int(d.size_usd // max(ref, limit))
            else:
                limit = bps_limit
                qty = int(d.size_usd // ref)
            if qty <= 0:
                log.info("entry_skipped_size_below_one_share", ticker=d.ticker, ref=ref)
                continue
            order = await self.broker.submit_buy(
                ticker=d.ticker, qty=qty, limit_price=limit, ts=now
            )
            log.info(
                "entry_submitted",
                ticker=d.ticker,
                qty=qty,
                limit=limit,
                status=order.status,
                broker_order_id=order.broker_order_id,
            )
            rec = OrderRecord.from_broker_order(
                order,
                "entry",
                now,
                # The whole decision, so a fill after a restart keeps the
                # agent fields (spec 2026-12-12 §6.2).
                meta={**asdict(d), "plan_session": plan_session},
            )
            if rec.is_terminal:
                self._finish_entry(rec)
            else:
                self.pending.add(rec)
                log.info("entry_pending", ticker=d.ticker, broker_order_id=rec.order_id)

    async def _latest_cached_close(self, ticker: str, now: datetime) -> float:
        provider = BacktestProvider(cache=self.cache, clock=Clock(now=now))
        try:
            bars = await provider.fetch_bars(ticker, now - timedelta(days=7), now)
        except LookupError:
            return 0.0
        return float(bars[-1].close) if bars else 0.0

    async def _decision_close(self, ticker: str, now: datetime) -> float | None:
        """Close of the bar the plan was decided on: the last NYSE session
        before today's ET date. None when that bar is not cached."""
        session = previous_session(now.astimezone(NY).date())
        provider = BacktestProvider(cache=self.cache, clock=Clock(now=now))
        start = datetime.combine(session - timedelta(days=7), datetime.min.time(), tzinfo=UTC)
        try:
            bars = await provider.fetch_bars(ticker, start, now)
        except LookupError:
            return None
        # Daily bars are stamped at UTC midnight of their session date.
        for b in reversed(bars):
            if b.ts.astimezone(UTC).date() == session:
                return float(b.close)
        return None

    # ---------------------------------------------------------------- settle
    def _finish_entry(self, rec: OrderRecord) -> None:
        """Turn a terminal entry order into a position (or drop it)."""
        self.pending.forget(rec.order_id)
        filled = int(rec.filled_qty or (rec.qty if rec.state is OrderState.FILLED else 0))
        if filled <= 0:
            log.warning(
                "entry_not_filled",
                ticker=rec.ticker,
                status=rec.state.value,
                broker_order_id=rec.order_id,
            )
            return
        entry_px = float(rec.avg_fill_price or rec.limit_price or 0.0)
        if entry_px <= 0:
            log.error("entry_filled_without_price", ticker=rec.ticker, broker_order_id=rec.order_id)
            return
        existing = self.book.positions.get(rec.ticker)
        if existing is not None:
            # Two fills for one ticker (propose_entries rejects held names, so
            # this is defensive) — merge rather than lose either.
            total = int(existing["qty"]) + filled
            existing["entry_price"] = (
                float(existing["entry_price"]) * int(existing["qty"]) + entry_px * filled
            ) / total
            existing["qty"] = total
            existing["peak_price"] = max(float(existing["peak_price"]), entry_px)
            log.warning("entry_merged_into_existing_position", ticker=rec.ticker, qty=total)
        else:
            self.book.positions[rec.ticker] = position_meta_from_decision(
                _decision_from_order_meta(rec.ticker, rec.meta),
                qty=filled,
                entry_price=entry_px,
                entry_commission_per_share=rec.commission_usd / filled,
            )
        self.telemetry.record_position(rec.ticker, entry_px, entry_px)
        if self.records is not None:
            self._record_fill(rec, filled, entry_px)
        log.info(
            "entry_filled",
            ticker=rec.ticker,
            qty=filled,
            price=entry_px,
            status=rec.state.value,
            broker_order_id=rec.order_id,
        )

    def _record_fill(self, rec: OrderRecord, filled: int, entry_px: float) -> None:
        """One `entry_fills` row keyed by the ET session of the fill (P6). The
        fields come from the order meta, which survives a restart. A failed
        write never stops order handling."""
        assert self.records is not None
        meta = rec.meta
        row = {
            "ts": rec.updated_at,
            "ticker": rec.ticker,
            "side": "buy",
            "qty": filled,
            "price": entry_px,
            "reason": "entry",
            "source": meta.get("source"),
            "run_id": meta.get("run_id"),
            "plan_session": meta.get("plan_session"),
            "order_id": rec.order_id,
        }
        try:
            self.records.write(
                "entry_fills",
                rec.submitted_at.astimezone(NY).date(),
                [row],
                dedup_keys=["order_id"],
            )
        except OSError as e:
            log.error(
                "entry_fill_record_failed",
                ticker=rec.ticker,
                order_id=rec.order_id,
                err_type=type(e).__name__,
            )

    async def settle_pending(self, now: datetime) -> None:
        """P3: advance every open entry order through broker.get_order; fills
        become positions, anything still working past the entry window is
        cancelled and its filled part kept."""
        if self.broker is None:
            return
        open_records = self.pending.open()
        if not open_records:
            return
        et = now.astimezone(NY)
        window_end = self._window_open(now) + timedelta(
            minutes=self.settings.execution.entry_window_minutes
        )
        for rec in open_records:
            try:
                bo = await self.broker.get_order(rec.order_id)
            except _TRANSIENT_IO_ERRORS as e:
                log.warning("pending_buy_poll_failed", broker_order_id=rec.order_id, err=str(e))
                continue
            if bo is None:
                if now - rec.submitted_at > timedelta(days=1):
                    log.warning("pending_buy_unknown_to_broker", broker_order_id=rec.order_id)
                    self.pending.forget(rec.order_id)
                continue
            updated = self.pending.update(bo, now=now) or rec
            if updated.is_terminal:
                self._finish_entry(updated)
                continue
            past_window = et >= window_end or et.date() != rec.submitted_at.astimezone(NY).date()
            if not past_window:
                continue
            try:
                await self.broker.cancel_order(rec.order_id)
                bo = await self.broker.get_order(rec.order_id)
            except _TRANSIENT_IO_ERRORS as e:
                log.warning("pending_buy_cancel_failed", broker_order_id=rec.order_id, err=str(e))
                continue
            if bo is not None:
                updated = self.pending.update(bo, now=now) or updated
            if updated.is_terminal:
                self._finish_entry(updated)
            else:
                log.warning(
                    "pending_buy_cancel_not_acknowledged",
                    broker_order_id=rec.order_id,
                    status=updated.state.value,
                )
