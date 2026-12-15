"""`agents compare` (spec 2026-12-12 §10.4): the recorded agent plans, the
factor model and a buy-and-hold benchmark over the same sessions, through
the same runner. No LLM call."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time

import pandas as pd

from squeeze_hunter.backtest.metrics import hit_rate_and_payoff, max_drawdown, sharpe, sortino
from squeeze_hunter.backtest.runner import BacktestConfig, BacktestResult, run_backtest
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.decision.factor_source import FactorModelSource
from squeeze_hunter.decision.replay_source import ReplaySource
from squeeze_hunter.decision.source import DecisionSource
from squeeze_hunter.records import RecordStore
from squeeze_hunter.trading_calendar import trading_sessions


@dataclass(frozen=True)
class CompareRow:
    label: str
    final_equity: float
    total_return: float
    sharpe: float
    sortino: float
    max_drawdown: float
    n_buys: int
    hit_rate: float | None


@dataclass(frozen=True)
class CompareReport:
    start: date
    end: date
    sessions: int
    namespace: str
    rows: list[CompareRow]
    replay_status_counts: dict[str, int]
    notes: list[str]


def buy_and_hold_equity(
    cache: ParquetCache, ticker: str, sessions: Sequence[pd.Timestamp], initial_cash: float
) -> pd.Series | None:
    """initial_cash x close_t / close_first on the runner's day labels; closes
    matched by bar date, gaps forward-filled. None without a first-day bar."""
    if not sessions:
        return None
    df = cache.read_partition("bars", ticker)
    if df.empty or "ts" not in df.columns or "close" not in df.columns:
        return None
    days = pd.to_datetime(df["ts"], utc=True).dt.date
    closes = dict(zip(days, df["close"].astype(float), strict=True))
    first = closes.get(sessions[0].date())
    if first is None or not first > 0:
        return None
    values = pd.Series([closes.get(s.date()) for s in sessions], dtype=float).ffill()
    return pd.Series(
        (initial_cash * values / first).to_numpy(), index=pd.DatetimeIndex(sessions), name="equity"
    )


def _row(label: str, eq: pd.Series, trade_log: pd.DataFrame | None, initial: float) -> CompareRow:
    tl = trade_log if trade_log is not None else pd.DataFrame()
    n_buys = 0 if tl.empty else int((tl["side"] == "buy").sum())
    has_sells = not tl.empty and bool((tl["side"] == "sell").any())
    final = float(eq.iloc[-1]) if len(eq) else initial
    return CompareRow(
        label=label,
        final_equity=final,
        total_return=final / initial - 1.0,
        sharpe=sharpe(eq),
        sortino=sortino(eq),
        max_drawdown=max_drawdown(eq),
        n_buys=n_buys,
        hit_rate=hit_rate_and_payoff(tl)[0] if has_sells else None,
    )


async def compare_sources(
    *,
    cache: ParquetCache,
    settings: Settings,
    tickers: list[str],
    start: date,
    end: date,
    namespace: str = "live",
    benchmark: str = "SPY",
    initial_cash: float = 100_000.0,
) -> CompareReport:
    start_dt = datetime.combine(start, time(0), tzinfo=UTC)
    end_dt = datetime.combine(end, time(0), tzinfo=UTC)
    replay = ReplaySource(RecordStore(cache, namespace))

    async def run(source: DecisionSource) -> BacktestResult:
        return await run_backtest(
            BacktestConfig(tickers, start_dt, end_dt, initial_cash=initial_cash, source=source),
            cache=cache,
            settings=settings,
        )

    replayed = await run(replay)
    factor = await run(FactorModelSource())
    rows = [
        _row(
            f"agent replay ({namespace})", replayed.equity_curve, replayed.trade_log, initial_cash
        ),
        _row("factor model", factor.equity_curve, factor.trade_log, initial_cash),
    ]
    notes: list[str] = []
    bench = buy_and_hold_equity(cache, benchmark, list(replayed.equity_curve.index), initial_cash)
    if bench is None:
        notes.append(
            f"{benchmark}: no bars in the cache; ingest them with squeeze-hunter ingest bars"
        )
    else:
        rows.append(_row(f"{benchmark} buy-and-hold", bench, None, initial_cash))
    return CompareReport(
        start=start,
        end=end,
        sessions=len(trading_sessions(start_dt, end_dt)),
        namespace=namespace,
        rows=rows,
        replay_status_counts=dict(replay.status_counts),
        notes=notes,
    )


def format_compare(rep: CompareReport) -> str:
    lines = [
        f"=== Compare {rep.start.isoformat()}..{rep.end.isoformat()} ({rep.sessions} sessions) ===",
        "Replay statuses: "
        + " ".join(f"{k}={v}" for k, v in sorted(rep.replay_status_counts.items())),
    ]
    for r in rep.rows:
        label = f"{r.label} (gross of costs)" if r.label.endswith("buy-and-hold") else r.label
        hit = "-" if r.hit_rate is None else f"{r.hit_rate:.2f}"
        lines.append(
            f"{label}: Final=${r.final_equity:,.2f}  Return={r.total_return:.2%}  "
            f"Sharpe={r.sharpe:.2f}  Sortino={r.sortino:.2f}  MaxDD={r.max_drawdown:.2%}  "
            f"Buys={r.n_buys}  Hit={hit}"
        )
    lines += rep.notes
    return "\n".join(lines) + "\n"
