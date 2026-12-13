"""`agents consistency` (spec 2026-12-12 §10.5): rerun research several times
for each ticker live researched on a session, on a private copy of the data
in a sim namespace, and measure how stable the label and conviction are."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from squeeze_hunter.agents.reference import session_close
from squeeze_hunter.agents.research import research_candidate
from squeeze_hunter.agents.schemas import ResearchReport
from squeeze_hunter.agents.sim import sim_social_cutoff
from squeeze_hunter.agents.tools import ResearchTools
from squeeze_hunter.budget.evaluation import RunCappedLedger
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.backtest import BacktestProvider, Clock
from squeeze_hunter.evaluation.sim_env import create_sim_environment
from squeeze_hunter.llm.client import LLMClient
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.records import RecordStore
from squeeze_hunter.social.archive import LABELS_DOMAIN, SocialArchive
from squeeze_hunter.trading_calendar import previous_session

log = get_logger("evaluation.consistency")

_PASSED = frozenset({"accepted", "no_trade"})  # "rejected" = the evidence check failed


class NoRecordedResearchError(ValueError):
    """The session has no live research rows to rerun."""


@dataclass(frozen=True)
class ConsistencyRow:
    ticker: str
    live_conviction: float | None
    live_setup: str | None
    convictions: tuple[float | None, ...]
    labels: tuple[str, ...]  # per run: setup_type, "no_trade", or "none" (no report)
    evidence_passed: int
    conviction_spread: float | None  # max - min over runs with a trade report
    label_agreement: float  # share of runs equal to the modal label (ties: first seen)


def _label(report: ResearchReport | None) -> str:
    if report is None:
        return "none"
    if report.no_trade:
        return "no_trade"
    return str(report.setup_type)


def _clean_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def summarize_runs(
    ticker: str,
    live: Mapping[str, Any] | None,
    runs: Sequence[tuple[ResearchReport | None, bool]],
) -> ConsistencyRow:
    labels = tuple(_label(r) for r, _ in runs)
    convictions = tuple(None if r is None else float(r.conviction) for r, _ in runs)
    trade = [float(r.conviction) for r, _ in runs if r is not None and not r.no_trade]
    counts = Counter(labels)
    modal = max(counts.values()) if counts else 0
    live_setup = None if live is None else live.get("setup_type")
    return ConsistencyRow(
        ticker=ticker,
        live_conviction=None if live is None else _clean_float(live.get("conviction")),
        live_setup=str(live_setup) if live_setup else None,
        convictions=convictions,
        labels=labels,
        evidence_passed=sum(1 for _, ok in runs if ok),
        conviction_spread=max(trade) - min(trade) if len(trade) >= 2 else None,
        label_agreement=modal / len(labels) if labels else 0.0,
    )


def _live_rows(shared: ParquetCache, session: date) -> list[dict[str, Any]]:
    df = RecordStore(shared, "live").read("agent_reports", session)
    if df.empty or "ticker" not in df.columns:
        return []
    seen: dict[str, dict[str, Any]] = {}
    for rec in df.to_dict("records"):
        t = str(rec["ticker"])
        if t in seen or rec.get("status") == "skipped_budget":
            continue  # never researched live: nothing to rerun
        seen[t] = {
            "conviction": rec.get("conviction"),
            "setup_type": rec.get("setup_type") or None,
            "no_trade": rec.get("status") == "no_trade",
        }
    return [{"ticker": t, **v} for t, v in seen.items()]


def _copy_live_labels(
    shared: ParquetCache, env_cache: ParquetCache, ns: str, session: date, n: int
) -> None:
    """Live's labels for the lookback window, under the sim namespace, so the
    rerun's get_social_evidence sees what live saw."""
    d = session
    for _ in range(max(n, 1)):
        df = shared.read_partition(LABELS_DOMAIN, f"live__{d.isoformat()}")
        if not df.empty:
            env_cache.write_partition(LABELS_DOMAIN, f"{ns}__{d.isoformat()}", df)
        d = previous_session(d)


async def run_consistency(
    *,
    shared_root: Path,
    settings: Settings,
    session: date,
    runs: int,
    static_tickers: Sequence[str],
    client: LLMClient,
    max_usd: float,
    run_id: str,
    clock: Callable[[], datetime],
) -> list[ConsistencyRow]:
    shared = ParquetCache(shared_root)
    live_rows = _live_rows(shared, session)
    if not live_rows:
        raise NoRecordedResearchError(f"no recorded research for {session}")
    env = create_sim_environment(
        shared_root, Path(settings.agents.simulation.root), f"consistency-{run_id}"
    )
    env.cache.as_of_session = session
    _copy_live_labels(
        shared, env.cache, env.namespace, session, settings.agents.research.social_lookback_sessions
    )
    ledger = RunCappedLedger(shared_root, settings.budget, clock=clock, max_usd=max_usd)
    records = RecordStore(env.cache, env.namespace)
    cutoff = sim_social_cutoff(session)
    tools = ResearchTools(
        provider=BacktestProvider(
            cache=env.cache,
            clock=Clock(now=cutoff),
            finra_publication_lag_bdays=settings.data.finra_publication_lag_bdays,
        ),
        cache=env.cache,
        session=session,
        cutoff=cutoff,
        settings=settings,
        static_tickers=frozenset(static_tickers),
        archive=SocialArchive(env.cache),
        features=RecordStore(shared, "live").read("social_features", session),
        namespace=env.namespace,
    )
    out: list[ConsistencyRow] = []
    for live in live_rows:
        t = live["ticker"]
        last_close = session_close(env.cache, t, session)
        results: list[tuple[ResearchReport | None, bool]] = []
        if last_close is None:
            log.warning("consistency_no_session_bar", ticker=t, session=session.isoformat())
            results = [(None, False)] * runs
        else:
            for k in range(runs):
                outcome = await research_candidate(
                    client,
                    ledger,
                    records,
                    tools,
                    ticker=t,
                    last_close=last_close,
                    session=session,
                    run_id=f"{run_id}-{t}-{k}",
                    namespace=env.namespace,
                    settings=settings,
                )
                results.append((outcome.report, outcome.status in _PASSED))
        out.append(summarize_runs(t, live, results))
    return out


def _fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.2f}"


def format_consistency(session: date, rows: Sequence[ConsistencyRow]) -> str:
    runs = len(rows[0].labels) if rows else 0
    lines = [
        f"=== Research consistency {session.isoformat()} ({runs} runs) ===",
        "On-demand X posts are not reproduced; live social labels and features are reused",
        "ticker  live  runs (label:conviction)  spread  agreement  evidence",
    ]
    for r in rows:
        live = f"{r.live_setup or '-'}:{_fmt(r.live_conviction)}"
        per_run = " ".join(
            f"{lab}:{_fmt(c)}" for lab, c in zip(r.labels, r.convictions, strict=True)
        )
        lines.append(
            f"{r.ticker}  {live}  {per_run}  {_fmt(r.conviction_spread)}  "
            f"{r.label_agreement:.2f}  {r.evidence_passed}/{len(r.labels)}"
        )
    return "\n".join(lines) + "\n"
