"""Bar-based backtest loop. Reuses signals/score/risk/broker from production code.

P1 (architecture hardening): this loop no longer owns any position logic.
Exits come from `execution.decisions.decide_exit` and entries from
`execution.decisions.propose_entries` — the same pure core the live
lifecycle daemon and the premarket entry path call. The runner only turns
daily bars into `MarkSnapshot`s, fills decisions through the simulator, and
keeps the trade log / equity curve that Gate 1 reads.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from squeeze_hunter.agents.recheck import fill_time_check
from squeeze_hunter.backtest.cost_model import StockCostModel
from squeeze_hunter.broker.simulator import SimulatorBroker
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.backtest import BacktestProvider, Clock
from squeeze_hunter.data.schema import Bar
from squeeze_hunter.decision.factor_source import FactorModelSource
from squeeze_hunter.decision.source import (
    DecisionSource,
    PositionAction,
    SourceContext,
    agent_action_from,
)
from squeeze_hunter.execution.agent_meta import position_source, validate_agent_meta
from squeeze_hunter.execution.book import position_meta_from_decision, realized_pnl
from squeeze_hunter.execution.context import build_gate_context
from squeeze_hunter.execution.decision_log import COLUMNS as DECISION_COLUMNS
from squeeze_hunter.execution.decision_log import DecisionLog
from squeeze_hunter.execution.decisions import (
    AGENT_ACTION_REASONS,
    EntryDecision,
    MarkSnapshot,
    StopParams,
    apply_exit_decision,
    apply_exit_fill,
    decide_exit,
    propose_entries,
    setup_stats_from_trades,
)
from squeeze_hunter.execution.lifecycle import LifecycleState
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.risk.gates import PortfolioState
from squeeze_hunter.risk.killswitch import KillswitchState, advance_killswitch, evaluate_killswitch
from squeeze_hunter.scan import run_scan
from squeeze_hunter.telemetry import PortfolioTelemetry
from squeeze_hunter.trading_calendar import previous_session, trading_sessions

log = get_logger("backtest.runner")


def _apply_agent_queue(
    book: dict[str, dict[str, Any]],
    scores: dict[str, float],
    actions: dict[str, PositionAction],
) -> None:
    """Spec 2026-12-12 §6.3 item 3: fold the agent's session-T score
    refreshes and position actions into the book at T+1, before exits run.
    Only agent-owned positions are touched; an exit is never downgraded."""
    touched: set[str] = set()
    for ticker, score in scores.items():
        meta = book.get(ticker)
        if meta is None or position_source(meta) != "agent":
            continue
        if isinstance(score, (int, float)) and math.isfinite(score):
            meta["current_score"] = float(score)
            touched.add(ticker)
    for ticker, pa in actions.items():
        meta = book.get(ticker)
        if meta is None or position_source(meta) != "agent":
            log.info(
                "agent_action_ignored",
                ticker=ticker,
                action=pa.action,
                note="position not held or not agent-owned",
            )
            continue
        request = agent_action_from(pa)
        if request is None:
            continue
        existing = meta.get("agent_action")
        if isinstance(existing, dict) and existing.get("action") == "exit":
            continue  # never downgrade an exit request
        meta["agent_action"] = request
        touched.add(ticker)
    for ticker in touched:
        dropped = validate_agent_meta(book[ticker])
        if dropped:
            log.warning("position_meta_dropped", ticker=ticker, dropped=dropped)


@dataclass
class BacktestConfig:
    tickers: list[str]
    start: datetime
    end: datetime
    initial_cash: float = 100_000.0
    # R8.Q-I11: this default MUST equal `config.ScoreCfg.threshold` (8.0).
    # CLI passes settings.score.threshold explicitly; tests / ad-hoc callers
    # that omit it rely on this match. Keep in sync if changed.
    score_threshold: float = 8.0
    # Spec 2026-12-12 §6.1: where candidates come from. None = the factor
    # model (FactorModelSource around run_scan, using score_threshold above).
    source: DecisionSource | None = None


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    trade_log: pd.DataFrame
    daily_metrics: pd.DataFrame
    # P8: one row per candidate per day with the gate outcome.
    decisions: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=DECISION_COLUMNS))
    # Open positions at the end of the run (ticker -> position meta).
    final_book: dict[str, dict[str, Any]] = field(default_factory=dict)


def _agent_fill_skip(
    entry: EntryDecision, bars: list[Bar], cur: datetime, fill_px: float, settings: Settings
) -> str | None:
    """Spec 2026-12-12 §5.11 at the simulated open: the same fill-time check
    as live against the decision session's close, and a limit below the open
    counts as unfilled (there is no intraday model)."""
    session = previous_session(cur.date())
    close = next((b.close for b in reversed(bars) if b.ts.date() == session), None)
    if close is None:
        return "no_decision_close"
    reason = fill_time_check(asdict(entry), fill_px, close, settings.agents.recheck.max_gap_up)
    if reason is not None:
        return reason
    if entry.limit_price is not None and entry.limit_price < fill_px:
        return "limit_not_marketable"
    return None


async def run_backtest(
    cfg: BacktestConfig,
    cache: ParquetCache,
    settings: Settings,
) -> BacktestResult:
    clock = Clock(now=cfg.start)
    provider = BacktestProvider(
        cache=cache,
        clock=clock,
        finra_publication_lag_bdays=settings.data.finra_publication_lag_bdays,
    )
    broker = SimulatorBroker(initial_cash=cfg.initial_cash, cost_model=StockCostModel())
    # ticker → position meta (same shape as the live lifecycle daemon's).
    book: dict[str, dict] = {}
    trade_log: list[dict] = []
    equity_series: list[tuple[datetime, float]] = []
    daily_rows: list[dict] = []
    # CDX-P1-1: entries decided by day T's scan are NOT filled on day T (that
    # would be same-day-close lookahead — the scan saw T's close+volume). They
    # are queued here and executed at day T+1's OPEN, mirroring production:
    # nightly scan after T close → premarket-verify T+1 morning → entry ≈ open.
    pending_entries: list[EntryDecision] = []
    # Resolved per call so tests that patch this module's run_scan still apply.
    source: DecisionSource = cfg.source or FactorModelSource(
        score_threshold=cfg.score_threshold, scan=run_scan
    )
    book_view = LifecycleState(positions=book)
    # Agent decisions made on session T apply at T+1 (spec 2026-12-12 §6.3).
    queued_scores: dict[str, float] = {}
    queued_actions: dict[str, PositionAction] = {}
    # Consecutive sessions without a bar, per held ticker (agent no-data exit).
    no_bar_streak: dict[str, int] = {}
    no_data_exit_sessions = settings.agents.no_data_exit_sessions

    async def _no_data_exit(
        ticker: str, meta: dict[str, Any], now: datetime, day_label: datetime
    ) -> bool:
        """Index review focus 5: an agent position without a bar for
        no_data_exit_sessions sessions is sold at its last mark. True when
        the position was closed."""
        streak = no_bar_streak.get(ticker, 0) + 1
        no_bar_streak[ticker] = streak
        if position_source(meta) != "agent" or streak < no_data_exit_sessions:
            return False
        qty = broker.position_qty(ticker)
        if qty > 0:
            ref = float(meta.get("last_mark") or meta["entry_price"])
            order = await broker.submit_sell(ticker, qty, ref, now)
            fill_price = order.avg_fill_price or ref
            realized, pct_return = realized_pnl(
                meta, qty=qty, fill_price=fill_price, sell_commission=order.commission_usd
            )
            trade_log.append(
                {
                    "ts": day_label,
                    "ticker": ticker,
                    "side": "sell",
                    "qty": qty,
                    "price": fill_price,
                    "reason": "no_data",
                    "realized": realized,
                    "pct_return": pct_return,
                    "setup_type": meta["setup_type"],
                    "partial": False,
                    "source": position_source(meta),
                    "run_id": meta.get("run_id"),
                }
            )
        book.pop(ticker, None)
        no_bar_streak.pop(ticker, None)
        return True

    # R7.C2: the killswitch runs in the backtest too, fed by the SAME
    # PortfolioTelemetry the runtime uses, so a strategy that would have
    # tripped live is locked out here as well and Gate 1 sees it.
    telemetry = PortfolioTelemetry()
    decision_log = DecisionLog()
    kill = KillswitchState()
    kill_cooldown_days = settings.risk.killswitch.cooldown_days
    ks_cfg = settings.risk.killswitch
    monthly_dd_kill = -abs(settings.risk.monthly_drawdown_kill)  # YAML is positive
    stop_params = StopParams.from_settings(settings)

    # C7 + R11 + P5: iterate NYSE sessions only, from the shared calendar.
    trading_days: list[pd.Timestamp] = trading_sessions(cfg.start, cfg.end)
    if not trading_days:
        # R8.M16: warn loudly when the date range contains zero trading days —
        # otherwise the run silently produces an empty equity_curve and Gate 1
        # downstream treats it as "successful no-trade run."
        log.warning(
            "backtest_empty_trading_days",
            start=cfg.start.isoformat(),
            end=cfg.end.isoformat(),
            note="no NYSE sessions in range; both endpoints may be on a weekend/holiday",
        )

    for cur_ts in trading_days:
        # `day_label` (00:00 UTC) stamps the trade log / equity curve.
        day_label: datetime = cur_ts.to_pydatetime().replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        # Round-12: the provider clock sits at the END of the UTC day. Ingested
        # bars are stamped at exchange midnight in UTC (04:00/05:00, yahoo.py);
        # with a 00:00 clock every `[cur-2d, cur]` window ended BEFORE today's
        # bar. The live nightly scan runs after the close (22:00 ET ≈ 02:00 UTC
        # next day), so anything stamped ≤ 23:59:59 UTC is information live had.
        cur: datetime = day_label.replace(hour=23, minute=59, second=59, microsecond=999999)
        clock.advance_to(cur)

        # 0) CDX-P1-1: fill yesterday's accepted proposals at TODAY's open. If
        #    the killswitch tripped overnight, drop them — premarket would have.
        if pending_entries and not kill.active:
            for entry in pending_entries:
                t = entry.ticker
                is_agent = entry.source == "agent"
                # Agent entries need the decision session's bar too, which a
                # 2-day window misses after a weekend or holiday.
                lookback = timedelta(days=10 if is_agent else 2)
                try:
                    ebars = await provider.fetch_bars(t, cur - lookback, cur)
                except LookupError:
                    continue
                if not ebars or ebars[-1].ts.date() != cur.date():
                    # No bar TODAY (halt / delist): the entry cannot fill. Round-12:
                    # a stale prior bar in the window must not be used either.
                    continue
                fill_px = ebars[-1].open
                if fill_px <= 0:
                    continue
                if is_agent:
                    skip = _agent_fill_skip(entry, ebars, cur, fill_px, settings)
                    if skip is not None:
                        log.info(
                            "backtest_entry_skipped_fill_time_check",
                            ticker=t,
                            reason=skip,
                            day=cur.date().isoformat(),
                        )
                        continue
                eqty = max(1, int(entry.size_usd // fill_px))
                # Round-12: entries fill at the 09:30 print → open-window slippage.
                eorder = await broker.submit_buy(t, eqty, fill_px, cur, is_open_5min=True)
                trade_log.append(
                    {
                        "ts": day_label,
                        "ticker": t,
                        "side": "buy",
                        "qty": eqty,
                        "price": eorder.avg_fill_price,
                        "reason": "entry",
                        "score": entry.score,
                        "setup_type": entry.setup_type,
                        "source": entry.source,
                        "run_id": entry.run_id,
                    }
                )
                book[t] = position_meta_from_decision(
                    entry,
                    qty=eqty,
                    entry_price=eorder.avg_fill_price or fill_px,
                    entry_commission_per_share=eorder.commission_usd / eqty,
                )
        # Queued entries are good for exactly one next-day fill attempt.
        pending_entries = []

        # 0b) Yesterday's agent score refreshes and actions apply today, before
        #     exits (also while the killswitch is active: exits still run).
        if queued_scores or queued_actions:
            _apply_agent_queue(book, queued_scores, queued_actions)
            queued_scores = {}
            queued_actions = {}

        # 1) Ask the decision source for today's candidates (BEFORE stop
        #    evaluation so current_score is fresh — I9).
        out = await source.decide(
            cur.date(),
            cur,
            SourceContext(
                provider=provider,
                cache=cache,
                settings=settings,
                static_tickers=cfg.tickers,
                book=book_view,
                equity_usd=broker.equity,
                kill_active=kill.active,
            ),
        )
        if out.source == "factor":
            for ticker, meta in book.items():
                # A ticker that dropped out of the universe keeps its prior score.
                if ticker in out.held_scores and position_source(meta) == "factor":
                    meta["current_score"] = float(out.held_scores[ticker])
        else:
            # An agent decision made after today's close cannot trade today.
            queued_scores = dict(out.held_scores)
            queued_actions = dict(out.position_actions)

        # 2) Manage open positions through the shared decision core.
        marks: dict[str, float] = {}
        for ticker in list(book):
            meta = book[ticker]
            try:
                bars = await provider.fetch_bars(ticker, cur - timedelta(days=2), cur)
            except LookupError:
                await _no_data_exit(ticker, meta, cur, day_label)
                continue
            if not bars or bars[-1].ts.date() != cur.date():
                # Round-12/13: no bar TODAY — do not re-run stops or advance
                # bars_held on a stale bar; carry the last mark forward.
                if await _no_data_exit(ticker, meta, cur, day_label):
                    continue
                if meta.get("last_mark"):
                    marks[ticker] = meta["last_mark"]
                continue
            no_bar_streak.pop(ticker, None)
            last = bars[-1]
            marks[ticker] = last.close
            meta["last_mark"] = last.close
            meta["bars_held"] += 1
            # CDX-P1-2 / R8.Q-I7: the killswitch gap arm sees today's intraday
            # low vs entry for EVERY position processed today, exits included.
            telemetry.record_position(ticker, meta["entry_price"], last.low)
            mark = (
                MarkSnapshot.at_open(last.open, last)
                if position_source(meta) == "agent"
                else MarkSnapshot.from_bar(last)
            )
            decision = decide_exit(meta, mark, stop_params)
            apply_exit_decision(meta, decision)
            if decision.action == "hold":
                continue
            qty = min(decision.qty, broker.position_qty(ticker))
            if qty <= 0:
                continue
            order = await broker.submit_sell(
                ticker,
                qty,
                decision.fill_reference,
                cur,
                is_open_5min=decision.reason in AGENT_ACTION_REASONS,
            )
            fill_price = order.avg_fill_price or decision.fill_reference
            realized, pct_return = realized_pnl(
                meta, qty=qty, fill_price=fill_price, sell_commission=order.commission_usd
            )
            trade_log.append(
                {
                    "ts": day_label,
                    "ticker": ticker,
                    "side": "sell",
                    "qty": qty,
                    "price": fill_price,
                    "reason": (
                        decision.reason
                        if decision.action in {"exit", "trim"}
                        else "signal_decay_half"
                    ),
                    "realized": realized,
                    "pct_return": pct_return,
                    "setup_type": meta["setup_type"],
                    # R7.C3: only full exits are Kelly "trades"; halves are partial.
                    "partial": decision.action in {"halve", "trim"},
                    "source": position_source(meta),
                    "run_id": meta.get("run_id"),
                }
            )
            if apply_exit_fill(meta, decision, qty):
                book.pop(ticker, None)

        # 3) Propose tomorrow's entries from today's candidates (R7.C2: none
        #    while the killswitch is active). The gate universe comes from the
        #    source; for the factor source it is exactly cfg.tickers.
        if not out.candidates.empty and not kill.active:
            gate_tickers = [t for t in cfg.tickers if t in out.gate_universe] + sorted(
                out.gate_universe - set(cfg.tickers)
            )
            ctx = await build_gate_context(
                provider, cache, gate_tickers, cur, settings, kill_switch_active=kill.active
            )
            broker.mark_to_market(marks, ts=cur)
            state = PortfolioState(
                equity_usd=broker.equity,
                cash_usd=broker.cash,
                gross_exposure_pct=broker.gross_exposure_pct(marks),
                positions={t: broker.position_qty(t) for t in broker.positions},
                opened_today=0,
            )
            decisions = propose_entries(
                out.candidates,
                state,
                ctx,
                settings,
                score_threshold=out.score_threshold,
                stats_for_setup=lambda s: setup_stats_from_trades(trade_log, s),
                agent_max_weight=settings.agents.max_position_weight,
            )
            decision_log.record(day_label, decisions, source="backtest")
            pending_entries.extend(d for d in decisions if d.accepted)

        # 4) Mark-to-market end of day, then the killswitch on the same
        #    telemetry the runtime feeds (equity curve + today's worst gap).
        broker.mark_to_market(marks, ts=cur)
        equity_series.append((day_label, broker.equity))
        daily_rows.append({"date": cur.date(), "equity": broker.equity, "cash": broker.cash})
        telemetry.record_equity(day_label, broker.equity)
        verdict = evaluate_killswitch(
            telemetry.to_killswitch_inputs(as_of=cur),
            monthly_drawdown_max=monthly_dd_kill,
            three_day_loss_max=ks_cfg.three_day_loss_max,
            gap_through_stop_max=ks_cfg.gap_through_stop_max,
            broker_outage_max_seconds=ks_cfg.broker_outage_max_seconds,
            data_stale_max_seconds=ks_cfg.data_stale_max_seconds,
        )
        kill, transition = advance_killswitch(kill, verdict, cur, kill_cooldown_days)
        if transition == "tripped":
            log.info("backtest_killswitch_tripped", date=cur.date().isoformat(), reason=kill.reason)
        # Gap marks are per-day in the backtest: clear them for tomorrow.
        telemetry.position_marks.clear()

    eq = pd.Series(
        data=[e for _, e in equity_series],
        index=pd.DatetimeIndex([t for t, _ in equity_series]),
        name="equity",
    )
    return BacktestResult(
        equity_curve=eq,
        trade_log=pd.DataFrame(trade_log),
        daily_metrics=pd.DataFrame(daily_rows),
        decisions=decision_log.to_frame(),
        final_book={t: dict(m) for t, m in book.items()},
    )
