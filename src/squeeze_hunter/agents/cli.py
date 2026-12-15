"""`squeeze-hunter agents ...` (spec 2026-12-12 §5, §12). `agents run` is a
manual one-off of today's ET session: it reads the daemon's snapshot
read-only, shares the run lock with the daemon, and writes only agent
records; the daemon trades the plan from the terminal record. `agents
shadow` is the same session for shadow mode without a daemon: it runs the
evening ingests first (spec §6.1 amendment 2026-12-15)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Annotated

import typer

from squeeze_hunter.agents.run import agent_deadline
from squeeze_hunter.config import Settings, load_settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.runtime import RuntimeContext
from squeeze_hunter.trading_calendar import NY, is_trading_day

agents_app = typer.Typer(help="Agent decision layer", no_args_is_help=True)


def _utcnow() -> datetime:
    return datetime.now(UTC)


def scheduled_run_time(session: date) -> datetime:
    """When the daemon's `agent_run` job fires on `session` (after the 17:00
    EOD and 17:30 social ingests); a manual run never starts earlier, or it
    would decide the session on the previous day's data."""
    from squeeze_hunter.scheduler import list_job_specs

    spec = next(j for j in list_job_specs() if j["id"] == "agent_run")
    return datetime.combine(session, time(spec["hour"], spec["minute"]), tzinfo=NY).astimezone(UTC)


class SnapshotUnreadableError(RuntimeError):
    """The daemon's snapshot exists but cannot be read; it is left in place."""


def readonly_runtime(cache: ParquetCache, settings: Settings, tickers: list[str]) -> RuntimeContext:
    """A runtime over the daemon's state that never writes it: no state store,
    no setup(). The snapshot is read directly (JsonStateStore.load would move
    a corrupt file aside, under the daemon)."""
    rc = RuntimeContext(
        cache=cache, settings=settings, tickers=tickers, mode="paper", state_store=None
    )
    raw = settings.data.state_path
    if raw:
        path = Path(raw)
        if path.is_file():
            try:
                snap = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                raise SnapshotUnreadableError(f"cannot read {path}: {type(e).__name__}") from e
            if not isinstance(snap, dict):
                raise SnapshotUnreadableError(f"cannot read {path}: not an object")
            rc._restore(snap)
    return rc


async def run_manual(rc: RuntimeContext, now: datetime) -> int:
    """0 ok, 1 another terminal status, 2 refused or skipped."""
    if rc.agent_stack is not None and rc.budget_ledger is None:
        rc.budget_ledger = rc.agent_stack.ledger
    if await rc._agent_equity() is None:
        typer.echo("equity unknown (no broker and no snapshot equity); not running", err=True)
        return 2
    res = await rc.agent_run(now)
    if res is None:
        typer.echo("agent run skipped (disabled, non-trading day or already running)", err=True)
        return 2
    typer.echo(f"agent session {res.session.isoformat()}: {res.status}")
    if rc.last_digest:
        typer.echo(rc.last_digest)
    if res.status.startswith("skipped:"):
        return 2
    return 0 if res.status == "ok" else 1


async def shadow_day(
    rc: RuntimeContext, now: datetime, *, clock: Callable[[], datetime] = _utcnow
) -> int:
    """The daemon's evening jobs in order, once: EOD ingest, social ingest,
    then the agent session. A failed ingest is reported and the session
    still runs, as the daemon's separate jobs would. The session runs on the
    clock read after the ingests, and not past the agent deadline."""
    session = now.astimezone(NY).date()
    stack = rc.agent_stack
    if stack is not None and stack.records.read_terminal_plan(session) is not None:
        # Before the ingests: a second run would buy X reads again.
        typer.echo(f"session {session} is already recorded; nothing to do", err=True)
        return 2
    if not await rc.ingest_eod_safe(now):
        typer.echo("EOD ingest failed; see the log. Running the session anyway.", err=True)
    if not await rc.social_ingest_safe(now):
        typer.echo("social ingest failed; see the log. Running the session anyway.", err=True)
    later = clock()
    deadline_et = rc.settings.agents.deadline_et
    if later >= agent_deadline(session, deadline_et):
        typer.echo(f"past the agent deadline {deadline_et} ET after the ingests", err=True)
        return 2
    return await run_manual(rc, later)


async def _run_and_close(rc: RuntimeContext, now: datetime, *, shadow: bool) -> int:
    try:
        return await (shadow_day(rc, now) if shadow else run_manual(rc, now))
    finally:
        if rc.agent_stack is not None and rc.agent_stack.aclose is not None:
            await rc.agent_stack.aclose()


@agents_app.command("run")
def run_cmd(
    session_str: Annotated[str, typer.Option("--session", help="YYYY-MM-DD (today, ET)")],
    config_path: Annotated[Path, typer.Option("--config")] = Path("config/settings.example.yml"),
    parquet_root: Annotated[Path, typer.Option("--data")] = Path("data/parquet"),
    tickers_file: Annotated[Path, typer.Option("--tickers")] = Path("config/universe.txt"),
) -> None:
    """Run today's agent session once, outside the daemon schedule."""
    try:
        session = date.fromisoformat(session_str)
    except ValueError:
        typer.echo(f"invalid --session {session_str!r}; expected YYYY-MM-DD", err=True)
        raise typer.Exit(2) from None
    now = _utcnow()
    rc = _live_runtime(session, now, config_path, parquet_root, tickers_file, shadow_only=False)
    raise typer.Exit(asyncio.run(_run_and_close(rc, now, shadow=False)))


@agents_app.command("shadow")
def shadow_cmd(
    config_path: Annotated[Path, typer.Option("--config")] = Path("config/settings.example.yml"),
    parquet_root: Annotated[Path, typer.Option("--data")] = Path("data/parquet"),
    tickers_file: Annotated[Path, typer.Option("--tickers")] = Path("config/universe.txt"),
) -> None:
    """Shadow mode, no daemon: today's EOD ingest, social ingest and agent
    session in one go (18:00 ET to the agent deadline). Records only."""
    now = _utcnow()
    rc = _live_runtime(
        now.astimezone(NY).date(), now, config_path, parquet_root, tickers_file, shadow_only=True
    )
    raise typer.Exit(asyncio.run(_run_and_close(rc, now, shadow=True)))


def _live_runtime(
    session: date,
    now: datetime,
    config_path: Path,
    parquet_root: Path,
    tickers_file: Path,
    *,
    shadow_only: bool,
) -> RuntimeContext:
    """The checks `agents run` and `agents shadow` share, then a read-only
    runtime with the live agent stack. Exits 2 on any refusal."""
    from squeeze_hunter.agents.stack import AgentStackConfigError, build_live_agent_stack
    from squeeze_hunter.budget.watch import WatchedBudgetLedger
    from squeeze_hunter.logging_setup import configure_logging
    from squeeze_hunter.runtime import _alert_sender_from_env
    from squeeze_hunter.social.ingest import sources_from_env

    if session != now.astimezone(NY).date():
        typer.echo(
            "only today's ET session can run live; use agents simulate for past sessions",
            err=True,
        )
        raise typer.Exit(2)
    if not is_trading_day(session):
        typer.echo(f"{session} is not a trading session", err=True)
        raise typer.Exit(2)
    earliest = scheduled_run_time(session)
    if now < earliest:
        hhmm = earliest.astimezone(NY).strftime("%H:%M")
        typer.echo(
            f"not before {hhmm} ET: the session's data is ingested at 17:00 and 17:30 ET",
            err=True,
        )
        raise typer.Exit(2)
    settings = load_settings(config_path)
    if now >= agent_deadline(session, settings.agents.deadline_et):
        typer.echo(f"past the agent deadline {settings.agents.deadline_et} ET", err=True)
        raise typer.Exit(2)
    if not settings.agents.enabled:
        typer.echo("agents.enabled is false", err=True)
        raise typer.Exit(2)
    if shadow_only and settings.decision.source != "factor":
        typer.echo("agents shadow is for shadow mode only (decision.source: factor)", err=True)
        raise typer.Exit(2)
    state_path = settings.data.state_path
    if shadow_only and state_path and Path(state_path).exists():
        # Its equity, book and killswitch would silently replace the
        # daemon-less shadow state, and nothing here advances them.
        typer.echo(
            f"daemon state {state_path} exists: agents shadow is for running without a "
            "daemon; use agents run alongside a daemon",
            err=True,
        )
        raise typer.Exit(2)
    configure_logging()
    cache = ParquetCache(root=parquet_root)
    tickers = [line.strip() for line in tickers_file.read_text().splitlines() if line.strip()]
    try:
        rc = readonly_runtime(cache, settings, tickers)
    except SnapshotUnreadableError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    ledger = WatchedBudgetLedger(cache.root, settings.budget, clock=lambda: datetime.now(UTC))
    rc.budget_ledger = ledger
    social = sources_from_env(settings, ledger)
    rc.social_sources = social
    try:
        rc.agent_stack = build_live_agent_stack(
            cache,
            settings,
            ledger=ledger,
            social=social,
            metrics=None,
        )
    except AgentStackConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    rc.alerts = _alert_sender_from_env()
    return rc


@agents_app.command("simulate")
def simulate_cmd(
    start_str: Annotated[str, typer.Option("--start", help="first session, YYYY-MM-DD")],
    end_str: Annotated[str, typer.Option("--end", help="last session, YYYY-MM-DD")],
    anonymize: Annotated[
        bool, typer.Option("--anonymize", help="alias tickers, company names and dates")
    ] = False,
    max_usd: Annotated[
        float | None,
        typer.Option("--max-usd", help="run cap; default: what is left of the evaluation grant"),
    ] = None,
    config_path: Annotated[Path, typer.Option("--config")] = Path("config/settings.example.yml"),
    parquet_root: Annotated[Path, typer.Option("--data")] = Path("data/parquet"),
    tickers_file: Annotated[Path, typer.Option("--tickers")] = Path("config/universe.txt"),
) -> None:
    """Simulate past sessions with the agent pipeline on a private copy of the
    data (agents.simulation.root/<run_id>). Never fetches, never trades, and
    does not need agents.enabled: simulations come before live enablement."""
    from squeeze_hunter.agents import stack as agent_stack
    from squeeze_hunter.budget.evaluation import default_run_cap
    from squeeze_hunter.budget.ledger import BudgetLedger
    from squeeze_hunter.evaluation.sim_env import new_run_id
    from squeeze_hunter.evaluation.simulate import (
        SimPreflightError,
        SimulationReport,
        format_simulation_report,
        run_simulation,
    )
    from squeeze_hunter.llm.metered import MeteredLLMClient
    from squeeze_hunter.logging_setup import configure_logging

    try:
        start, end = date.fromisoformat(start_str), date.fromisoformat(end_str)
    except ValueError:
        typer.echo("invalid --start/--end; expected YYYY-MM-DD", err=True)
        raise typer.Exit(2) from None
    if end < start:
        typer.echo("--end is before --start", err=True)
        raise typer.Exit(2)
    settings = load_settings(config_path)
    cap = default_run_cap(BudgetLedger(parquet_root, settings.budget, clock=_utcnow), max_usd)
    if cap is None:
        typer.echo(
            "the evaluation grant is spent; pass --max-usd to charge the monthly cap", err=True
        )
        raise typer.Exit(2)
    try:
        llm = agent_stack.build_live_llm_client(settings)
    except agent_stack.AgentStackConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    configure_logging()
    tickers = [line.strip() for line in tickers_file.read_text().splitlines() if line.strip()]

    async def go() -> SimulationReport:
        try:
            return await run_simulation(
                shared_root=parquet_root,
                settings=settings,
                tickers=tickers,
                start=start,
                end=end,
                client=MeteredLLMClient(llm, None),
                max_usd=cap,
                anonymize=anonymize,
                run_id=new_run_id(_utcnow()),
                clock=_utcnow,
            )
        finally:
            await llm.aclose()

    try:
        rep = asyncio.run(go())
    except SimPreflightError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    typer.echo(format_simulation_report(rep), nl=False)


@agents_app.command("consistency")
def consistency_cmd(
    session_str: Annotated[str, typer.Option("--session", help="a recorded session, YYYY-MM-DD")],
    runs: Annotated[int, typer.Option("--runs", min=1)] = 3,
    max_usd: Annotated[
        float | None,
        typer.Option("--max-usd", help="run cap; default: what is left of the evaluation grant"),
    ] = None,
    config_path: Annotated[Path, typer.Option("--config")] = Path("config/settings.example.yml"),
    parquet_root: Annotated[Path, typer.Option("--data")] = Path("data/parquet"),
    tickers_file: Annotated[Path, typer.Option("--tickers")] = Path("config/universe.txt"),
) -> None:
    """Rerun research for every ticker live researched on a session and
    report label agreement and conviction spread. Runs in a sim namespace on
    a private copy of the data; does not need agents.enabled."""
    from squeeze_hunter.agents import stack as agent_stack
    from squeeze_hunter.budget.evaluation import default_run_cap
    from squeeze_hunter.budget.ledger import BudgetLedger
    from squeeze_hunter.evaluation.consistency import (
        ConsistencyRow,
        NoRecordedResearchError,
        format_consistency,
        run_consistency,
    )
    from squeeze_hunter.evaluation.sim_env import new_run_id
    from squeeze_hunter.llm.metered import MeteredLLMClient
    from squeeze_hunter.logging_setup import configure_logging

    try:
        session = date.fromisoformat(session_str)
    except ValueError:
        typer.echo(f"invalid --session {session_str!r}; expected YYYY-MM-DD", err=True)
        raise typer.Exit(2) from None
    if not is_trading_day(session):
        typer.echo(f"{session} is not a trading session", err=True)
        raise typer.Exit(2)
    settings = load_settings(config_path)
    cap = default_run_cap(BudgetLedger(parquet_root, settings.budget, clock=_utcnow), max_usd)
    if cap is None:
        typer.echo(
            "the evaluation grant is spent; pass --max-usd to charge the monthly cap", err=True
        )
        raise typer.Exit(2)
    try:
        llm = agent_stack.build_live_llm_client(settings)
    except agent_stack.AgentStackConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    configure_logging()
    tickers = [line.strip() for line in tickers_file.read_text().splitlines() if line.strip()]
    run_id = new_run_id(_utcnow())

    async def go() -> list[ConsistencyRow]:
        try:
            return await run_consistency(
                shared_root=parquet_root,
                settings=settings,
                session=session,
                runs=runs,
                static_tickers=tickers,
                client=MeteredLLMClient(llm, None),
                max_usd=cap,
                run_id=run_id,
                clock=_utcnow,
            )
        finally:
            await llm.aclose()

    try:
        rows = asyncio.run(go())
    except NoRecordedResearchError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    text = format_consistency(session, rows)
    out = Path(settings.agents.simulation.root) / f"consistency-{run_id}" / "report.txt"
    out.write_text(text)
    typer.echo(text, nl=False)


@agents_app.command("compare")
def compare_cmd(
    start_str: Annotated[str, typer.Option("--start", help="YYYY-MM-DD")],
    end_str: Annotated[str, typer.Option("--end", help="YYYY-MM-DD")],
    namespace: Annotated[str, typer.Option("--namespace")] = "live",
    benchmark: Annotated[str, typer.Option("--benchmark")] = "SPY",
    parquet_root: Annotated[
        Path | None,
        typer.Option("--data", help="default: data/parquet, or the sim root for sim-* namespaces"),
    ] = None,
    config_path: Annotated[Path, typer.Option("--config")] = Path("config/settings.example.yml"),
    tickers_file: Annotated[Path, typer.Option("--tickers")] = Path("config/universe.txt"),
    out: Annotated[Path, typer.Option("--out")] = Path("data/backtests"),
) -> None:
    """Replay of the recorded agent plans vs the factor model vs buy-and-hold,
    over the same sessions. No LLM call."""
    from squeeze_hunter.budget.ledger import NAMESPACE_RE
    from squeeze_hunter.decision.replay_source import MissingTerminalRecordError
    from squeeze_hunter.evaluation.compare import compare_sources, format_compare
    from squeeze_hunter.logging_setup import configure_logging

    if not NAMESPACE_RE.match(namespace):
        typer.echo(f"invalid --namespace {namespace!r}", err=True)
        raise typer.Exit(2)
    try:
        start, end = date.fromisoformat(start_str), date.fromisoformat(end_str)
    except ValueError:
        typer.echo("invalid --start/--end; expected YYYY-MM-DD", err=True)
        raise typer.Exit(2) from None
    if end < start:
        typer.echo("--end is before --start", err=True)
        raise typer.Exit(2)
    configure_logging()
    settings = load_settings(config_path)
    if parquet_root is None:
        parquet_root = (
            Path(settings.agents.simulation.root) / namespace.removeprefix("sim-") / "parquet"
            if namespace.startswith("sim-")
            else Path("data/parquet")
        )
    tickers = [line.strip() for line in tickers_file.read_text().splitlines() if line.strip()]
    try:
        rep = asyncio.run(
            compare_sources(
                cache=ParquetCache(root=parquet_root),
                settings=settings,
                tickers=tickers,
                start=start,
                end=end,
                namespace=namespace,
                benchmark=benchmark,
            )
        )
    except MissingTerminalRecordError as e:
        typer.echo(
            f"no terminal plan record for {e.namespace} on {e.session.isoformat()}; "
            "replay needs one per session",
            err=True,
        )
        raise typer.Exit(2) from None
    text = format_compare(rep)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"compare_{namespace}_{start.isoformat()}_{end.isoformat()}.txt").write_text(text)
    typer.echo(text, nl=False)


@agents_app.command("triage-check")
def triage_check_cmd(
    session_str: Annotated[str, typer.Option("--session", help="YYYY-MM-DD")],
    sample: Annotated[int, typer.Option("--sample", min=1)] = 200,
    max_usd: Annotated[
        float | None,
        typer.Option("--max-usd", help="run cap; default: what is left of the evaluation grant"),
    ] = None,
    config_path: Annotated[Path, typer.Option("--config")] = Path("config/settings.example.yml"),
    parquet_root: Annotated[Path, typer.Option("--data")] = Path("data/parquet"),
) -> None:
    """Label one sample of a session's posts with the triage model and the
    research model and report their agreement. Sim namespaces, private copy
    of the data; does not need agents.enabled."""
    from squeeze_hunter.agents import stack as agent_stack
    from squeeze_hunter.budget.evaluation import default_run_cap
    from squeeze_hunter.budget.ledger import BudgetLedger
    from squeeze_hunter.evaluation.sim_env import new_run_id
    from squeeze_hunter.evaluation.triage_check import (
        NoSymbolSnapshotError,
        TriageAgreement,
        format_triage_agreement,
        run_triage_check,
    )
    from squeeze_hunter.llm.metered import MeteredLLMClient
    from squeeze_hunter.logging_setup import configure_logging

    try:
        session = date.fromisoformat(session_str)
    except ValueError:
        typer.echo(f"invalid --session {session_str!r}; expected YYYY-MM-DD", err=True)
        raise typer.Exit(2) from None
    if not is_trading_day(session):
        typer.echo(f"{session} is not a trading session", err=True)
        raise typer.Exit(2)
    settings = load_settings(config_path)
    cap = default_run_cap(BudgetLedger(parquet_root, settings.budget, clock=_utcnow), max_usd)
    if cap is None:
        typer.echo(
            "the evaluation grant is spent; pass --max-usd to charge the monthly cap", err=True
        )
        raise typer.Exit(2)
    try:
        llm = agent_stack.build_live_llm_client(settings)
    except agent_stack.AgentStackConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    configure_logging()

    async def go() -> TriageAgreement:
        try:
            return await run_triage_check(
                shared_root=parquet_root,
                settings=settings,
                session=session,
                sample=sample,
                client=MeteredLLMClient(llm, None),
                max_usd=cap,
                run_id=new_run_id(_utcnow()),
                clock=_utcnow,
            )
        finally:
            await llm.aclose()

    try:
        rep = asyncio.run(go())
    except NoSymbolSnapshotError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    models = (settings.agents.models.triage, settings.agents.models.research)
    typer.echo(format_triage_agreement(session, models, rep), nl=False)


@agents_app.command("backfill-reference")
def backfill_reference_cmd(
    start_str: Annotated[str, typer.Option("--start", help="YYYY-MM-DD")],
    end_str: Annotated[str, typer.Option("--end", help="YYYY-MM-DD, before today")],
    parquet_root: Annotated[Path, typer.Option("--data")] = Path("data/parquet"),
    config_path: Annotated[Path, typer.Option("--config")] = Path("config/settings.example.yml"),
    tickers_file: Annotated[Path, typer.Option("--tickers")] = Path("config/universe.txt"),
) -> None:
    """Backfill market-cap and symbol snapshots for past sessions of the
    static universe (shares outstanding x close; the earliest real symbol
    list), flagged as backfilled, so simulations of sessions before the agent
    layer deployed can pass eligibility. Never touches real snapshot dates."""
    from squeeze_hunter.data.providers.yahoo import YahooProvider
    from squeeze_hunter.evaluation.backfill_reference import (
        RealSnapshotOverlapError,
        backfill_reference,
    )
    from squeeze_hunter.logging_setup import configure_logging

    try:
        start, end = date.fromisoformat(start_str), date.fromisoformat(end_str)
    except ValueError:
        typer.echo("invalid --start/--end; expected YYYY-MM-DD", err=True)
        raise typer.Exit(2) from None
    if end < start:
        typer.echo("--end is before --start", err=True)
        raise typer.Exit(2)
    if end >= _utcnow().astimezone(NY).date():
        typer.echo("--end must be before today (ET): live writes today's snapshots", err=True)
        raise typer.Exit(2)
    settings = load_settings(config_path)
    configure_logging()
    cache = ParquetCache(root=parquet_root)
    tickers = [line.strip() for line in tickers_file.read_text().splitlines() if line.strip()]
    try:
        rep = asyncio.run(
            backfill_reference(
                cache,
                tickers,
                start,
                end,
                YahooProvider(),
                tolerance=settings.data.bars_readjust_tolerance,
            )
        )
    except RealSnapshotOverlapError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    typer.echo(
        f"backfilled {rep.written_sessions} market-cap snapshots; "
        f"symbol list from {rep.symbols_source or 'none'}; missing {len(rep.missing)} tickers"
    )
    for t, why in sorted(rep.missing.items()):
        typer.echo(f"  {t}: {why}")
    stale = sorted(t for t, why in rep.missing.items() if why == "bars_stale_units")
    if stale:
        typer.echo(
            "cached bars predate a split for: "
            + ", ".join(stale)
            + ". Re-fetch their whole history (`squeeze-hunter ingest bars --start <first "
            "cached day> --end <today>` with those tickers), then run this again."
        )
