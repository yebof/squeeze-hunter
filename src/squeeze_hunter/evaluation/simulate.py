"""`agents simulate` (spec 2026-12-12 §10.3): the agent pipeline over past
sessions, on a private point-in-time copy of the data, with every live
client replaced by a raising stub, spend capped per run and charged to the
evaluation grant, and a report header that says what the run could not see
and which sessions a model may remember."""

from __future__ import annotations

import secrets
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Protocol

from squeeze_hunter.agents.anonymize import AliasMap, AnonymizingLLMClient
from squeeze_hunter.agents.eligibility import check_eligibility
from squeeze_hunter.agents.sim import archive_start, technicals_only
from squeeze_hunter.agents.source import AgentSource
from squeeze_hunter.backtest.runner import BacktestConfig, BacktestResult, run_backtest
from squeeze_hunter.budget.evaluation import RunCappedLedger
from squeeze_hunter.config import Settings
from squeeze_hunter.decision.source import DecisionSource, SourceContext, SourceOutput
from squeeze_hunter.evaluation.backfill_reference import reference_note
from squeeze_hunter.evaluation.sim_env import (
    PointInTimeCache,
    RaisingSocialSource,
    RaisingXSource,
    create_sim_environment,
    partition_date,
)
from squeeze_hunter.llm.client import LLMClient
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.records import RecordStore
from squeeze_hunter.social.symbols import SymbolDirectory
from squeeze_hunter.trading_calendar import trading_sessions

log = get_logger("evaluation.simulate")


class SimPreflightError(RuntimeError):
    """The simulation cannot run (no session, nothing eligible); raised
    before any LLM call."""


class SessionAnonymizer(Protocol):
    def begin_session(
        self, session: date, universe: frozenset[str], names: Mapping[str, str]
    ) -> None: ...


@dataclass
class SimSessionSource:
    """Moves the point-in-time cache and the anonymizer to each session
    before the agent decides."""

    inner: DecisionSource
    cache: PointInTimeCache
    anonymizer: SessionAnonymizer | None = None

    async def decide(self, session: date, as_of: datetime, ctx: SourceContext) -> SourceOutput:
        self.cache.as_of_session = session
        if self.anonymizer is not None:
            symbols = SymbolDirectory(self.cache)
            universe = (
                frozenset(ctx.static_tickers)
                | symbols.as_of(session)
                | frozenset(ctx.book.positions)
            )
            self.anonymizer.begin_session(session, universe, symbols.names(session))
        return await self.inner.decide(session, as_of, ctx)


@dataclass(frozen=True)
class SimulationReport:
    run_id: str
    namespace: str
    sessions: list[date]
    status_counts: dict[str, int]
    technicals_only_sessions: list[date]
    model_cutoffs: dict[str, date | None]
    contaminated_sessions: list[date]
    anonymized: bool
    spent_usd: float
    max_usd: float
    grant_remaining_usd: float
    result: BacktestResult
    social_history_sessions: int = 0
    reference_note: str | None = None  # set when a backfilled snapshot was used


def contaminated_sessions(
    sessions: Sequence[date], model_cutoffs: Mapping[str, date | None]
) -> list[date]:
    """Sessions a used model may remember: all of them when any cutoff is
    unknown, else those on or before the latest cutoff."""
    if not model_cutoffs or any(c is None for c in model_cutoffs.values()):
        return list(sessions)
    latest = max(c for c in model_cutoffs.values() if c is not None)
    return [s for s in sessions if s <= latest]


def metrics_line(result: BacktestResult) -> str:
    from squeeze_hunter.backtest.metrics import hit_rate_and_payoff, max_drawdown, sharpe, sortino

    eq = result.equity_curve
    hit, payoff = hit_rate_and_payoff(result.trade_log)
    n_trades = 0 if result.trade_log.empty else int((result.trade_log["side"] == "buy").sum())
    return (
        f"Sharpe={sharpe(eq):.2f}  Sortino={sortino(eq):.2f}  MaxDD={max_drawdown(eq):.2%}  "
        f"Hit={hit:.2f}  Payoff={payoff:.2f}  Trades={n_trades}"
    )


def format_simulation_report(rep: SimulationReport) -> str:
    n = len(rep.sessions)
    social = n - len(rep.technicals_only_sessions)
    lines = [
        f"=== Agent simulation {rep.namespace} ===",
        f"Sessions: {rep.sessions[0].isoformat()}..{rep.sessions[-1].isoformat()} ({n})"
        if rep.sessions
        else "Sessions: none (0)",
        *[
            f"Model {m}: training cutoff {'unknown' if c is None else c.isoformat()}"
            for m, c in rep.model_cutoffs.items()
        ],
        f"Contaminated (on or before a model's training cutoff): "
        f"{len(rep.contaminated_sessions)}/{n} sessions",
        f"Technicals and fundamentals only (no social archive): "
        f"{len(rep.technicals_only_sessions)}/{n} sessions",
    ]
    if rep.reference_note is not None:
        lines.append(rep.reference_note)
    if social and rep.social_history_sessions:
        lines.append(
            f"Social warm-up: first {rep.social_history_sessions} archive sessions "
            "have no feature history"
        )
    lines += [
        "Recheck: not run in sim; fill-time gap and invalidation rules applied at the next open",
        "X candidate checks: not run in sim",
        "Portfolio sees no closed-trade history in sim",
        "Earnings: the undated next-report snapshot may show dates published after a session",
        "Anonymized: yes (tickers, company names, ISO dates)"
        if rep.anonymized
        else "Anonymized: no",
        f"Spend: ${rep.spent_usd:.2f} of run cap ${rep.max_usd:.2f}; "
        f"evaluation grant remaining ${rep.grant_remaining_usd:.2f}",
        "Statuses: " + " ".join(f"{k}={v}" for k, v in sorted(rep.status_counts.items())),
        metrics_line(rep.result),
    ]
    return "\n".join(lines) + "\n"


def _reserved_symbols(cache: PointInTimeCache, end: date, tickers: list[str]) -> frozenset[str]:
    """Every symbol of every snapshot up to `end`: an alias never equals one."""
    out = set(tickers) | {"SETUP"}
    for key in cache.list_partitions("reference"):
        d = partition_date(key)
        if key.startswith("symbols__") and d is not None and d <= end:
            df = cache.read_partition("reference", key)
            if "ticker" in df.columns:
                out |= {str(t) for t in df["ticker"]}
    return frozenset(out)


def _models_used(records: RecordStore, sessions: list[date], fallback: str) -> list[str]:
    used: set[str] = set()
    for s in sessions:
        df = records.read("agent_calls", s)
        for col in ("model", "response_model"):
            if col in df.columns:
                used |= {str(v) for v in df[col].dropna() if str(v)}
    return sorted(used) or [fallback]


async def run_simulation(
    *,
    shared_root: Path,
    settings: Settings,
    tickers: list[str],
    start: date,
    end: date,
    client: LLMClient,
    max_usd: float,
    anonymize: bool,
    run_id: str,
    clock: Callable[[], datetime],
) -> SimulationReport:
    start_dt = datetime.combine(start, time(0), tzinfo=UTC)
    end_dt = datetime.combine(end, time(0), tzinfo=UTC)
    sessions = [d.date() for d in trading_sessions(start_dt, end_dt)]
    if not sessions:
        raise SimPreflightError(f"no NYSE session in {start}..{end}")
    env = create_sim_environment(shared_root, Path(settings.agents.simulation.root), run_id)

    listed = SymbolDirectory(env.cache).as_of(sessions[0])
    reasons = Counter(
        check_eligibility(
            t, sessions[0], cache=env.cache, listed=listed, cfg=settings.universe
        ).reason
        for t in tickers
    )
    if not reasons.get(None):
        counts = ", ".join(
            f"{r}={k}" for r, k in sorted(reasons.items(), key=lambda kv: str(kv[0]))
        )
        raise SimPreflightError(
            f"no static ticker is eligible at {sessions[0]}: {counts or 'no tickers'}"
        )

    ledger = RunCappedLedger(shared_root, settings.budget, clock=clock, max_usd=max_usd)
    records = RecordStore(env.cache, env.namespace)
    anonymizer: AnonymizingLLMClient | None = None
    llm: LLMClient = client
    if anonymize:
        anonymizer = AnonymizingLLMClient(
            client,
            AliasMap(run_id, _reserved_symbols(env.cache, end, tickers)),
            frozenset(settings.social.reddit.ticker_blocklist),
            keep_words=frozenset(settings.agents.simulation.anonymize_keep_words),
        )
        llm = anonymizer
    agent = AgentSource(
        llm,
        ledger,
        records,
        mode="sim",
        reddit_x=(
            RaisingSocialSource("reddit"),
            RaisingXSource("", ledger, env.namespace, price_per_read=0.0, author_salt="sim"),
        ),
        run_id_factory=lambda: f"{run_id}-{secrets.token_hex(3)}",
    )
    source = SimSessionSource(agent, env.cache, anonymizer)
    result = await run_backtest(
        BacktestConfig(
            tickers=list(tickers),
            start=start_dt,
            end=end_dt,
            score_threshold=settings.agents.min_conviction,
            source=source,
        ),
        cache=env.cache,
        settings=settings,
    )
    env.cache.as_of_session = None

    status_counts: Counter[str] = Counter()
    for s in sessions:
        slot = records.read_terminal_plan(s)
        status_counts["missing" if slot is None else slot.status] += 1
    first_archive = archive_start(env.cache)
    models = _models_used(records, sessions, settings.agents.models.research)
    cutoffs = {m: settings.agents.simulation.training_cutoff.get(m) for m in models}
    rep = SimulationReport(
        run_id=run_id,
        namespace=env.namespace,
        sessions=sessions,
        status_counts=dict(status_counts),
        technicals_only_sessions=[s for s in sessions if technicals_only(s, first_archive)],
        model_cutoffs=cutoffs,
        contaminated_sessions=contaminated_sessions(sessions, cutoffs),
        anonymized=anonymize,
        spent_usd=ledger.run_usd,
        max_usd=max_usd,
        grant_remaining_usd=ledger.grant_remaining(),
        result=result,
        social_history_sessions=settings.agents.aggregate.history_sessions,
        reference_note=reference_note(env.cache, sessions),
    )
    out = env.root.parent
    (out / "report.txt").write_text(format_simulation_report(rep))
    result.trade_log.to_csv(out / "trades.csv", index=False)
    result.equity_curve.to_csv(out / "equity.csv")
    result.decisions.to_parquet(out / "decisions.parquet", index=False)
    log.info(
        "agent_simulation_finished",
        run_id=run_id,
        sessions=len(sessions),
        statuses=dict(status_counts),
        spent_usd=round(ledger.run_usd, 4),
    )
    return rep
