"""`squeeze-hunter team ...`: the agent team's commands (spec 2026-12-22)."""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
from datetime import UTC, date, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Annotated

import typer
import yaml

from squeeze_hunter.config import Settings, load_settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.logging_setup import configure_logging
from squeeze_hunter.team import timer
from squeeze_hunter.team.backfill import backfill, study_inputs
from squeeze_hunter.team.clock import last_completed_session
from squeeze_hunter.team.collect import Sources, build_radar, collect
from squeeze_hunter.team.owner import (
    Command,
    Event,
    append_event,
    open_buys,
    owner_state,
    read_events,
    vetoed_now,
)
from squeeze_hunter.team.sources.bars import YahooBars
from squeeze_hunter.team.sources.borrow import BorrowFile
from squeeze_hunter.team.sources.finra import FinraMarket
from squeeze_hunter.team.sources.heat import ApeWisdom
from squeeze_hunter.team.sources.sec import SecClient
from squeeze_hunter.team.store import TeamStore
from squeeze_hunter.team.study import PRODUCTION, StudyResult, run_study
from squeeze_hunter.trading_calendar import is_trading_day

team_app = typer.Typer(help="Agent team on a paper book", no_args_is_help=True)

ConfigOption = Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)]
SessionOption = Annotated[str | None, typer.Option("--session", help="YYYY-MM-DD")]
REPO = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO / "config" / "settings.example.yml"  # whatever folder one is in


def _now() -> datetime:
    return datetime.now(UTC)


def _logging() -> None:
    configure_logging()
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request otherwise


def live_sources() -> Sources:
    return Sources(
        finra=FinraMarket(),
        sec=SecClient(),
        bars=YahooBars(),
        heat=ApeWisdom(),
        borrow=BorrowFile(),
    )


def open_team(config: Path) -> tuple[Settings, ParquetCache]:
    """The settings and the records. A relative folder is one of the repository,
    where the timer's service runs, whatever directory the shell is in."""
    settings = load_settings(config)
    root = REPO / settings.team.data_root
    settings.team.data_root = str(root)
    typer.echo(f"records: {root}", err=True)
    return settings, ParquetCache(root=root)


def _session(text: str | None) -> date:
    if text is None:
        return last_completed_session(_now())
    try:
        day = date.fromisoformat(text)
    except ValueError:
        typer.echo(f"invalid --session {text!r}; expected YYYY-MM-DD", err=True)
        raise typer.Exit(2) from None
    if not is_trading_day(day):
        typer.echo(f"{day} is not a trading session", err=True)
        raise typer.Exit(2)
    return day


@team_app.command("collect")
def collect_cmd(session: SessionOption = None, config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Fetch the evening's data and print the radar. No model call."""
    _logging()
    settings, cache = open_team(config)
    day = _session(session)
    live = day == last_completed_session(_now())
    report = asyncio.run(collect(cache, live_sources(), settings.team, day, also=set(), live=live))
    radar = build_radar(cache, settings.team, day, held=set(), store=False)
    typer.echo(
        f"{day}: settlement {report.settlement}, {report.pool_size} names in the pool, "
        f"{len(report.missing_bars)} without bars, failures {report.failures or 'none'}"
    )
    if not radar.empty:
        columns = ["ticker", "reason", "si_pct", "volume_ratio", "near_high", "breakout_session"]
        hits = radar["reason"] == "breakout"
        typer.echo(radar.loc[hits, columns].to_string(index=False) if hits.any() else "no breakout")


@team_app.command("backfill")
def backfill_cmd(
    first: Annotated[str, typer.Option("--first")] = "2018-01-01",
    config: ConfigOption = DEFAULT_CONFIG,
) -> None:
    """Fetch history for the study. Slow; run it again to continue."""
    _logging()
    settings, cache = open_team(config)
    through = last_completed_session(_now())
    asyncio.run(
        backfill(
            cache,
            live_sources(),
            settings.team,
            through,
            first=date.fromisoformat(first),
            say=typer.echo,
        )
    )


def _study_text(r: StudyResult) -> str:
    return (
        f"cases {r.n}, before the stop: 2x {r.x2:.1%}, 3x {r.x3:.1%}, 5x {r.x5:.1%}\n"
        f"scripted exits: mean {r.mean:+.1%}, median {r.median:+.1%}\n"
        f"{r.by_year.round(3).to_string()}"
    )


@team_app.command("study")
def study_cmd(
    config: ConfigOption = DEFAULT_CONFIG,
) -> None:
    """How often past breakouts doubled, under today's rules."""
    settings, cache = open_team(config)
    bars, si = study_inputs(cache)
    if not bars:
        typer.echo("no history on disk; run `squeeze-hunter team backfill` first", err=True)
        raise typer.Exit(2)
    newest = max(b["session"].iloc[-1] for b in bars.values())
    result = run_study(
        bars, si, settings.team, PRODUCTION, still_trading=newest - timedelta(days=20)
    )
    typer.echo(_study_text(result))


@team_app.command("fit")
def fit_cmd(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Rebuild the library of past breakouts and the start score. Slow."""
    from squeeze_hunter.team.library import build_library
    from squeeze_hunter.team.start import fit, save_model

    settings, cache = open_team(config)
    library = build_library(cache, settings.team)
    if library.empty:
        typer.echo("no history on disk; run `squeeze-hunter team backfill` first", err=True)
        raise typer.Exit(2)
    model = fit(library)
    save_model(model, Path(settings.team.data_root) / "start_model.json")
    typer.echo(f"{model.cases} cases up to {model.through}, {model.base:.1%} succeeded")


@team_app.command("bakeoff")
def bakeoff_cmd(
    models: Annotated[str, typer.Option("--models", help="model:effort, comma separated")],
    max_usd: Annotated[float, typer.Option("--max-usd")] = 20.0,
    holdout: Annotated[
        bool, typer.Option("--holdout", help="score the odd years; use once, for one model")
    ] = False,
    config: ConfigOption = DEFAULT_CONFIG,
) -> None:
    """Compare models on past breakouts without names or dates. Costs money."""
    from squeeze_hunter.team.bakeoff_run import run_bakeoff

    _logging()
    settings, cache = open_team(config)
    chosen = [(m.split(":")[0], m.split(":")[1]) for m in models.split(",")]
    if holdout and len(chosen) != 1:
        typer.echo("--holdout is for the one chosen model", err=True)
        raise typer.Exit(2)
    typer.echo(asyncio.run(run_bakeoff(cache, settings, chosen, max_usd, holdout, _now)))


# ------------------------------------------------------------- the daily run
@team_app.command("run")
def run_cmd(
    agents: Annotated[bool, typer.Option("--agents/--no-agents")] = True,
    config: ConfigOption = DEFAULT_CONFIG,
) -> None:
    """The whole evening: data, book, radar, agents, report. The timer runs this."""
    from squeeze_hunter.agents.stack import AgentStackConfigError
    from squeeze_hunter.team.live import live_deps, tell
    from squeeze_hunter.team.pipeline import RunResult, run_team

    _logging()
    try:
        settings, _ = open_team(config)
    except (ValueError, yaml.YAMLError) as e:  # pydantic's error is a ValueError
        # Without the config there is no folder for a record. The next run that
        # works enters the evening as `not_run`.
        asyncio.run(tell("逼空猎手因为配置文件有错没有运行"))
        typer.echo(f"{config}: {e}", err=True)
        raise typer.Exit(2) from None
    if agents and not settings.team.enabled:
        typer.echo("team.enabled is false in this config", err=True)
        raise typer.Exit(2)
    connected = True
    try:
        deps, close = live_deps(settings, live_sources(), agents=agents)
    except AgentStackConfigError as e:
        # The evening goes on without the agents, so that it is recorded and told.
        typer.echo(str(e), err=True)
        connected = False
        deps, close = live_deps(settings, live_sources(), agents=False)
        deps.without_agents = "no_client"

    async def go() -> RunResult:
        try:
            return await run_team(_now(), deps)
        finally:
            if close is not None:
                await close()

    result = asyncio.run(go())
    typer.echo(f"{result.session}: {result.status}, ${result.usd:.2f}")
    if result.report_path is not None:
        typer.echo(str(result.report_path))
    if not connected:
        raise typer.Exit(2)


@team_app.command("report")
def report_cmd(session: SessionOption = None, config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Print a stored daily page (the newest by default)."""
    settings, _ = open_team(config)
    folder = Path(settings.team.data_root) / "reports"
    pages = sorted(folder.glob("*.md")) if session is None else [folder / f"{session}.md"]
    if not pages or not pages[-1].exists():
        typer.echo("no report yet", err=True)
        raise typer.Exit(2)
    typer.echo(pages[-1].read_text(encoding="utf-8"))


# ------------------------------------------------------------ owner commands
def _record(store: TeamStore, command: Command, ticker: str = "") -> None:
    append_event(store.owner_path, Event(_now(), command, ticker))
    typer.echo(f"recorded: {command} {ticker}".rstrip())


def _named(config: Path, ticker: str, *, held: bool = False) -> tuple[TeamStore, str]:
    """The records and the ticker in capitals; ends the command when it is unknown."""
    settings, _ = open_team(config)
    store = TeamStore(Path(settings.team.data_root))
    ticker = ticker.strip().upper()
    if ticker:
        holdings = {h["ticker"] for h in store.last_state().get("holdings", [])}
        seen = store.radar()
        known = holdings | (set() if seen.empty else set(seen["ticker"]))
        if ticker not in (holdings if held else known):
            why = "not held" if held else "not known to the radar"
            typer.echo(f"{ticker} is {why}", err=True)
            raise typer.Exit(2)
    return store, ticker


def _event(config: Path, command: Command, ticker: str = "", *, held: bool = False) -> None:
    store, ticker = _named(config, ticker, held=held)
    _record(store, command, ticker)


@team_app.command("pause")
def pause_cmd(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """No new buys until `resume`; sales go on."""
    _event(config, "pause")


@team_app.command("resume")
def resume_cmd(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Allow buys again."""
    _event(config, "resume")


@team_app.command("veto")
def veto_cmd(ticker: str, config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Cancel tomorrow's buy of TICKER and keep it out for 126 sessions."""
    _event(config, "veto", ticker)


@team_app.command("close")
def close_cmd(ticker: str, config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Sell TICKER at the next open."""
    _event(config, "close", ticker, held=True)


@team_app.command("approve")
def approve_cmd(
    ticker: Annotated[str, typer.Argument()] = "", config: ConfigOption = DEFAULT_CONFIG
) -> None:
    """In approve mode: allow the buys decided for the next open (all, or one TICKER)."""
    store, ticker = _named(config, ticker)
    now, events = _now(), read_events(store.owner_path)
    buys = [o for o in open_buys(store.orders(), now) if ticker in ("", o.ticker)]
    if not buys:
        typer.echo("nothing recorded: no such buy is decided for the next open")
    for o in buys:
        if o.ticker in vetoed_now(events, o.session, now):
            typer.echo(f"nothing recorded: {o.ticker} is vetoed")
        else:
            _record(store, "approve", o.ticker)
    if buys and owner_state(events, now).paused:
        typer.echo("buying is paused: nothing is bought without `team resume`")


@team_app.command("mode")
def mode_cmd(mode: str, config: ConfigOption = DEFAULT_CONFIG) -> None:
    """`auto` needs nobody (the default); `approve` waits for you before a buy."""
    if mode == "auto":
        _event(config, "mode_auto")
    elif mode == "approve":
        _event(config, "mode_approve")
    else:
        typer.echo("mode is auto or approve", err=True)
        raise typer.Exit(2)


# --------------------------------------------------------------------- timer
def _units() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "systemd" / "user"


@team_app.command("install-timer")
def install_timer_cmd(config: ConfigOption) -> None:
    """Run every weekday at 19:00 New York time."""
    timer.install(_units(), REPO, config.resolve(), run=partial(subprocess.run, check=True))
    typer.echo("timer installed; see: systemctl --user list-timers squeeze-team.timer")


@team_app.command("uninstall-timer")
def uninstall_timer_cmd() -> None:
    """Stop the evening runs."""
    timer.uninstall(_units(), run=partial(subprocess.run, check=True))
    typer.echo("timer removed")
