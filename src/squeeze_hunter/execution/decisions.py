"""The unified position core: pure decisions shared by backtest and live.

P1 of the architecture-hardening plan. Before this module the backtest
runner re-implemented peak tracking, halve legs, exit fills and Kelly /
gate sizing separately from the lifecycle daemon, and every backtest-vs-live
divergence found in review rounds 12-13 lived in that duplication. Now:

- `decide_exit(meta, mark, params)` is the ONLY caller of `evaluate_stops`.
- `propose_entries(...)` is the ONLY caller of `kelly_priors_for_setup` and
  `evaluate_gates`.

Both are pure: they never touch a broker, never mutate their inputs, and
return what the caller should do. The callers (runner, lifecycle daemon,
runtime premarket path) only translate marks in and fills out.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any, Literal

import pandas as pd

from squeeze_hunter.config import Settings
from squeeze_hunter.data.schema import Bar
from squeeze_hunter.execution.agent_meta import position_source
from squeeze_hunter.risk.gates import GateContext, PortfolioState, TradeProposal, evaluate_gates
from squeeze_hunter.risk.kelly import kelly_position_pct, kelly_priors_for_setup
from squeeze_hunter.risk.stops import StopState, evaluate_stops

# --------------------------------------------------------------------------- exits


@dataclass(frozen=True, slots=True)
class StopParams:
    hard_stop: float
    time_stop_bars: int
    signal_decay_halve: float
    signal_decay_exit: float
    trailing_car: float
    trailing_gme: float
    trailing_mixed: float
    # Agent positions: one trailing width for every label (spec §6.3 item 5).
    agent_trailing: float

    @classmethod
    def from_settings(cls, settings: Settings) -> StopParams:
        s = settings.stops
        # R9.1: YAML stores trailing magnitudes as negative thresholds.
        return cls(
            hard_stop=s.hard_stop,
            time_stop_bars=s.time_stop_days,
            signal_decay_halve=s.signal_decay_halve,
            signal_decay_exit=s.signal_decay_exit,
            trailing_car=abs(s.trailing_car),
            trailing_gme=abs(s.trailing_gme),
            trailing_mixed=abs(s.trailing_mixed),
            agent_trailing=abs(settings.agents.trailing_stop),
        )


@dataclass(frozen=True, slots=True)
class MarkSnapshot:
    """What the core knows about one ticker's price for one decision step.

    `peak_before` is folded into the trailing peak BEFORE the stop arms are
    evaluated at `eval_price`; it must be a price that provably preceded
    `eval_price`. `peak_after` is folded in afterwards. Price-triggered stops
    (hard / trailing) fill at `fill_on_price_stop`; time / decay stops at
    `fill_on_other_stop`.
    """

    eval_price: float
    peak_before: float
    peak_after: float
    fill_on_price_stop: float
    fill_on_other_stop: float
    # Agent exit/trim requests fill here when set (the next session's open in
    # the backtest, spec 2026-12-12 §6.3 item 2); else at fill_on_other_stop.
    fill_on_open: float | None = None

    @classmethod
    def from_quote(cls, price: float) -> MarkSnapshot:
        """Live intraday tick: one price is all we know."""
        return cls(price, price, price, price, price)

    @classmethod
    def from_bar(cls, bar: Bar) -> MarkSnapshot:
        """Daily bar (backtest). CDX-P1-2: the price arms are tested at the
        day's LOW and fill there; the open provably precedes the low
        (Round-13) so it may raise the peak first; the close only counts for
        the NEXT day's peak (Round-12) and is where non-price exits fill."""
        return cls(
            eval_price=bar.low,
            peak_before=bar.open,
            peak_after=bar.close,
            fill_on_price_stop=bar.low,
            fill_on_other_stop=bar.close,
        )

    @classmethod
    def at_open(cls, open_price: float, bar: Bar) -> MarkSnapshot:
        """`from_bar` plus an open-price reference for agent actions."""
        b = cls.from_bar(bar)
        return cls(
            eval_price=b.eval_price,
            peak_before=b.peak_before,
            peak_after=b.peak_after,
            fill_on_price_stop=b.fill_on_price_stop,
            fill_on_other_stop=b.fill_on_other_stop,
            fill_on_open=open_price,
        )


@dataclass(frozen=True, slots=True)
class ExitDecision:
    action: Literal["hold", "halve", "exit", "trim"]
    reason: str | None
    qty: int
    fill_reference: float
    price_triggered: bool
    new_peak: float
    halved: bool
    # True only when an agent trim is consumed without an order (1 share).
    agent_trimmed: bool = False


AGENT_ACTION_REASONS = frozenset({"agent_exit", "agent_trim", "agent_review_stale"})


_PRICE_TRIGGERED = frozenset({"hard_stop", "trailing_stop", "agent_invalidation"})


def decide_exit(meta: Mapping[str, Any], mark: MarkSnapshot, params: StopParams) -> ExitDecision:
    """Pure: what to do with one open position given one mark."""
    peak_eval = max(float(meta["peak_price"]), mark.peak_before)
    halved = bool(meta.get("halved", False))
    trailing = (params.trailing_car, params.trailing_gme, params.trailing_mixed)
    time_stop_bars = params.time_stop_bars
    agent_stop: float | None = None
    if position_source(meta) == "agent":
        # Spec 2026-12-12 §6.3: agent positions only; values are re-checked
        # here as defence in depth after validate_agent_meta.
        stop = meta.get("agent_stop_price")
        if (
            isinstance(stop, Real)
            and not isinstance(stop, bool)
            and math.isfinite(float(stop))
            and float(stop) > 0
        ):
            agent_stop = float(stop)
        trailing = (params.agent_trailing,) * 3
        h = meta.get("horizon_sessions")
        if isinstance(h, int) and not isinstance(h, bool) and h >= 1:
            time_stop_bars = min(time_stop_bars, h)
    sig = evaluate_stops(
        StopState(
            entry_price=float(meta["entry_price"]),
            peak_price=peak_eval,
            current_score=float(meta.get("current_score", meta["entry_score"])),
            entry_score=float(meta["entry_score"]),
            bars_held=int(meta["bars_held"]),
            setup_type=str(meta["setup_type"]),
            halved=halved,
            agent_stop_price=agent_stop,
        ),
        current_price=mark.eval_price,
        hard_stop=params.hard_stop,
        time_stop_bars=time_stop_bars,
        signal_decay_halve=params.signal_decay_halve,
        signal_decay_exit=params.signal_decay_exit,
        trailing_car=trailing[0],
        trailing_gme=trailing[1],
        trailing_mixed=trailing[2],
    )
    new_peak = max(peak_eval, mark.peak_after)
    qty_held = int(meta["qty"])
    if sig.action == "exit":
        price_triggered = sig.reason in _PRICE_TRIGGERED
        fill = mark.fill_on_price_stop if price_triggered else mark.fill_on_other_stop
        return ExitDecision("exit", sig.reason, qty_held, fill, price_triggered, new_peak, halved)
    # Spec 2026-12-12 §6.3 item 2: agent requests run only after the stop
    # stack returned no exit. An exit outranks a same-step decay halve.
    act = meta.get("agent_action") if position_source(meta) == "agent" else None
    act = act if isinstance(act, Mapping) else None
    act_fill = mark.fill_on_open if mark.fill_on_open is not None else mark.fill_on_other_stop
    if act is not None and act.get("action") == "exit":
        reason = act.get("reason") or "agent_exit"
        return ExitDecision("exit", reason, qty_held, act_fill, False, new_peak, halved)
    fill = mark.fill_on_other_stop
    if sig.action == "halve":
        qty = qty_held // 2
        # Round-12/13: the halve is a ONE-SHOT. A 1-share position cannot be
        # halved; mark it done instead of re-deciding every step forever.
        if qty <= 0:
            return ExitDecision("hold", None, 0, mark.eval_price, False, new_peak, True)
        return ExitDecision("halve", sig.reason, qty, fill, False, new_peak, True)
    if act is not None and act.get("action") == "trim" and not meta.get("agent_trimmed", False):
        qty = qty_held // 2
        if qty <= 0:
            return ExitDecision(
                "hold", None, 0, mark.eval_price, False, new_peak, halved, agent_trimmed=True
            )
        reason = act.get("reason") or "agent_trim"
        return ExitDecision("trim", reason, qty, act_fill, False, new_peak, halved)
    return ExitDecision("hold", None, 0, mark.eval_price, False, new_peak, halved)


def apply_exit_decision(meta: dict[str, Any], decision: ExitDecision) -> None:
    """Fold the decision's bookkeeping (peak, halved flag) into the position.
    Quantity changes are applied by the caller once a fill is confirmed."""
    meta["peak_price"] = decision.new_peak
    meta["halved"] = decision.halved
    if decision.agent_trimmed:
        meta["agent_trimmed"] = True
        meta.pop("agent_action", None)


def apply_exit_fill(meta: dict[str, Any], decision: ExitDecision, filled_qty: int) -> bool:
    """Fold a confirmed sell fill into the position; True when it is closed.
    A trim is consumed only here, so an unfilled trim is retried."""
    if decision.action == "exit":
        return True
    meta["qty"] = int(meta["qty"]) - int(filled_qty)
    if decision.action == "halve":
        meta["halved"] = True
    elif decision.action == "trim":
        meta["agent_trimmed"] = True
        meta.pop("agent_action", None)
    return int(meta["qty"]) <= 0


# --------------------------------------------------------------------------- entries


@dataclass(frozen=True, slots=True)
class SetupStats:
    """Observed full-exit outcomes for one setup type (R7.C3: halve legs excluded)."""

    wins: int
    trades: int
    avg_payoff: float | None  # None when only wins or only losses were observed


def setup_stats_from_trades(trades: Iterable[Mapping[str, Any]], setup_type: str) -> SetupStats:
    sells = [
        r
        for r in trades
        if r.get("side") == "sell"
        and r.get("setup_type") == setup_type
        and not r.get("partial", False)
    ]
    wins = sum(1 for r in sells if float(r.get("realized", 0.0)) > 0)
    wins_pct = [float(r["pct_return"]) for r in sells if float(r.get("pct_return", 0.0)) > 0]
    losses_pct = [-float(r["pct_return"]) for r in sells if float(r.get("pct_return", 0.0)) < 0]
    payoff: float | None = None
    if wins_pct and losses_pct:
        payoff = (sum(wins_pct) / len(wins_pct)) / max(sum(losses_pct) / len(losses_pct), 1e-6)
    return SetupStats(wins=wins, trades=len(sells), avg_payoff=payoff)


@dataclass(frozen=True, slots=True)
class EntryDecision:
    ticker: str
    score: float
    setup_type: str
    accepted: bool
    reason: str | None
    size_usd: float
    # Agent decision layer (spec 2026-12-12 §6.2); factor rows keep the defaults.
    source: str = "factor"
    run_id: str | None = None
    report_id: str | None = None
    invalidation_price: float | None = None
    horizon_sessions: int | None = None
    target_weight: float | None = None
    # The agent's own limit (spec 2026-12-12 §5.9); never above the bps cap.
    limit_price: float | None = None


SETUP_LABELS = frozenset({"CAR", "GME", "Mixed"})


def _opt_float(row: pd.Series, col: str) -> float | None:
    v = row.get(col)
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _opt_str(row: pd.Series, col: str) -> str | None:
    v = row.get(col)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return str(v)


def _agent_fields(row: pd.Series) -> dict[str, Any]:
    horizon = _opt_float(row, "horizon_sessions")
    return {
        "source": "agent",
        "run_id": _opt_str(row, "run_id"),
        "report_id": _opt_str(row, "report_id"),
        "invalidation_price": _opt_float(row, "invalidation_price"),
        "horizon_sessions": (
            int(horizon)
            if horizon is not None and math.isfinite(horizon) and horizon.is_integer()
            else None
        ),
        "target_weight": _opt_float(row, "target_weight"),
        "limit_price": _positive_or_none(_opt_float(row, "limit_price")),
    }


def _positive_or_none(v: float | None) -> float | None:
    return v if v is not None and math.isfinite(v) and v > 0 else None


def propose_entries(
    ranked: pd.DataFrame,
    state: PortfolioState,
    ctx: GateContext,
    settings: Settings,
    *,
    score_threshold: float,
    stats_for_setup: Callable[[str], SetupStats],
    agent_max_weight: float | None = None,
) -> list[EntryDecision]:
    """Pure: size each ranked candidate with per-setup Kelly and run the
    pre-trade gates, reserving slots as candidates are accepted so several
    names from one scan see the cumulative exposure (R6). The caller's
    `state` is not mutated. Every candidate yields a decision (accepted or
    the gate reason) — the decision log P8 builds on this.

    A frame with a `target_weight` column is an agent plan (spec 2026-12-12
    §6.2): each row is sized min(target_weight, agent_max_weight) * equity
    instead of Kelly, then runs every gate. Factor frames take the old code."""
    is_agent = "target_weight" in ranked.columns
    if is_agent and agent_max_weight is None:
        raise ValueError("agent rows (target_weight column) require agent_max_weight")
    risk = settings.risk
    priors = {k: (v.win_rate, v.payoff) for k, v in risk.kelly_priors.items()}
    work = PortfolioState(
        equity_usd=state.equity_usd,
        cash_usd=state.cash_usd,
        gross_exposure_pct=state.gross_exposure_pct,
        positions=dict(state.positions),
        opened_today=state.opened_today,
    )
    out: list[EntryDecision] = []
    if ranked.empty:
        return out
    for _, row in ranked.iterrows():
        ticker = str(row["ticker"])
        score = float(row["score"])
        setup = str(row["setup_type"])
        extra = _agent_fields(row) if is_agent else {}
        if not math.isfinite(score):
            # NaN passes every `<` threshold; reject before any other check.
            out.append(EntryDecision(ticker, score, setup, False, "invalid_score", 0.0, **extra))
            continue
        if is_agent:
            weight = extra["target_weight"]
            if setup not in SETUP_LABELS:
                out.append(
                    EntryDecision(ticker, score, setup, False, "invalid_setup", 0.0, **extra)
                )
                continue
            if weight is None or not math.isfinite(weight) or weight <= 0:
                out.append(
                    EntryDecision(ticker, score, setup, False, "invalid_size_cap", 0.0, **extra)
                )
                continue
        if work.opened_today >= risk.max_new_per_day:
            out.append(
                EntryDecision(ticker, score, setup, False, "daily_new_position_cap", 0.0, **extra)
            )
            continue
        if is_agent:
            assert agent_max_weight is not None  # checked above
            target = min(extra["target_weight"], agent_max_weight) * work.equity_usd
        else:
            params = kelly_priors_for_setup(
                setup,
                fraction=risk.kelly_fraction,
                cap=risk.position_cap,
                prior_n=risk.bayes_prior_n,
                priors=priors,
            )
            stats = stats_for_setup(setup)
            # Only wins or only losses observed → fall back to the prior payoff;
            # the shrinkage inside kelly_position_pct still blends the win rate.
            avg_payoff = stats.avg_payoff if stats.avg_payoff is not None else params.prior_payoff
            kelly_pct = kelly_position_pct(
                observed_wins=stats.wins,
                observed_trades=stats.trades,
                observed_avg_payoff=avg_payoff,
                params=params,
            )
            target = work.equity_usd * kelly_pct
            # R7.M2: Weak sizes to zero by construction; name the real reason.
            if setup == "Weak":
                out.append(EntryDecision(ticker, score, setup, False, "weak_setup", 0.0))
                continue
            # R7.C5: no size floor — prefer zero sizing to a forced trade.
            if target <= 0:
                out.append(EntryDecision(ticker, score, setup, False, "kelly_zero", 0.0))
                continue
        gate = evaluate_gates(
            TradeProposal(
                ticker=ticker,
                score=score,
                setup_type=setup,
                target_position_usd=target,
                instrument="stock",
            ),
            ctx,
            work,
            score_threshold=score_threshold,
            max_new_per_day=risk.max_new_per_day,
            max_positions=risk.max_positions,
            position_cap=risk.position_cap,
            max_gross_exposure=risk.max_gross_exposure,
            min_days_listed=settings.universe.min_days_listed,
            min_adv20_multiple=risk.gates.min_adv20_multiple,
            max_correlation=risk.gates.max_correlation,
        )
        if not gate.accepted:
            out.append(EntryDecision(ticker, score, setup, False, gate.reason, 0.0, **extra))
            continue
        size = gate.adjusted_size_usd or target
        out.append(EntryDecision(ticker, score, setup, True, None, size, **extra))
        # Reserve the slot: qty is unknown until the fill, 0 is enough for the
        # already_held gate; exposure accumulates for the gross cap.
        work.positions[ticker] = 0
        work.opened_today += 1
        work.gross_exposure_pct += size / work.equity_usd
    return out
