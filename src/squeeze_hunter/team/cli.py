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

from squeeze_hunter.config import Settings, load_settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.logging_setup import configure_logging
from squeeze_hunter.team import timer
from squeeze_hunter.team.backfill import backfill, study_inputs
from squeeze_hunter.team.clock import last_completed_session
from squeeze_hunter.team.collect import Sources, build_radar, collect
from squeeze_hunter.team.owner import Command, Event, append_event
from squeeze_hunter.team.radar import RadarCfg
from squeeze_hunter.team.sources.bars import YahooBars
from squeeze_hunter.team.sources.finra import FinraMarket
from squeeze_hunter.team.sources.heat import ApeWisdom
from squeeze_hunter.team.sources.sec import SecClient
from squeeze_hunter.team.store import TeamStore
from squeeze_hunter.team.study import PRODUCTION, StudyResult, run_study
from squeeze_hunter.team.versions import Versions, VersionStateError
from squeeze_hunter.trading_calendar import is_trading_day

team_app = typer.Typer(help="Agent team on a paper book", no_args_is_help=True)

ConfigOption = Annotated[Path, typer.Option("--config")]
SessionOption = Annotated[str | None, typer.Option("--session", help="YYYY-MM-DD")]
DEFAULT_CONFIG = Path("config/settings.example.yml")
RADAR_CONFIG = Path(__file__).resolve().parents[3] / "config" / "radar.yml"


def _now() -> datetime:
    return datetime.now(UTC)


def _logging() -> None:
    configure_logging()
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request otherwise


def live_sources() -> Sources:
    return Sources(finra=FinraMarket(), sec=SecClient(), bars=YahooBars(), heat=ApeWisdom())


def open_team(config: Path) -> tuple[Settings, ParquetCache, RadarCfg]:
    settings = load_settings(config)
    root = Path(settings.team.data_root)
    return settings, ParquetCache(root=root), Versions(root, RADAR_CONFIG).active()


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
    settings, cache, radar_cfg = open_team(config)
    day = _session(session)
    report = asyncio.run(collect(cache, live_sources(), settings.team, day, also=set()))
    radar = build_radar(cache, settings.team, radar_cfg, day, held=set())
    typer.echo(
        f"{day}: settlement {report.settlement}, {report.pool_size} names in the pool, "
        f"{len(report.missing_bars)} without bars, failures {report.failures or 'none'}"
    )
    if not radar.empty:
        shown = radar[radar["shown"]]
        columns = ["ticker", "reason", "si_pct", "volume_ratio", "near_high", "breakout_session"]
        typer.echo(shown[columns].to_string(index=False))


@team_app.command("backfill")
def backfill_cmd(
    first: Annotated[str, typer.Option("--first")] = "2018-01-01",
    config: ConfigOption = DEFAULT_CONFIG,
) -> None:
    """Fetch history for the study. Slow; run it again to continue."""
    _logging()
    settings, cache, _ = open_team(config)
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
        f"cases {r.n}: 2x {r.x2:.1%}, 3x {r.x3:.1%}, 5x {r.x5:.1%}\n"
        f"scripted exits: mean {r.wide_mean:+.1%}, median {r.wide_median:+.1%}; "
        f"old exits: mean {r.old_mean:+.1%}\n{r.by_year.round(3).to_string()}"
    )


@team_app.command("study")
def study_cmd(
    config: ConfigOption = DEFAULT_CONFIG,
) -> None:
    """How often past breakouts doubled, under today's rules."""
    settings, cache, _ = open_team(config)
    bars, si = study_inputs(cache)
    if not bars:
        typer.echo("no history on disk; run `squeeze-hunter team backfill` first", err=True)
        raise typer.Exit(2)
    newest = max(b["session"].iloc[-1] for b in bars.values())
    result = run_study(
        bars, si, settings.team, PRODUCTION, still_trading=newest - timedelta(days=20)
    )
    typer.echo(_study_text(result))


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
    settings, cache, _ = open_team(config)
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
    from squeeze_hunter.team.live import live_deps
    from squeeze_hunter.team.pipeline import RunResult, run_team

    _logging()
    settings, _, _ = open_team(config)
    if agents and not settings.team.enabled:
        typer.echo("team.enabled is false in this config", err=True)
        raise typer.Exit(2)
    try:
        deps, close = live_deps(settings, RADAR_CONFIG, live_sources(), agents=agents)
    except AgentStackConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None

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


@team_app.command("report")
def report_cmd(session: SessionOption = None, config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Print a stored daily page (the newest by default)."""
    settings, _, _ = open_team(config)
    folder = Path(settings.team.data_root) / "reports"
    pages = sorted(folder.glob("*.md")) if session is None else [folder / f"{session}.md"]
    if not pages or not pages[-1].exists():
        typer.echo("no report yet", err=True)
        raise typer.Exit(2)
    typer.echo(pages[-1].read_text(encoding="utf-8"))


# ------------------------------------------------------------ owner commands
def _event(config: Path, command: Command, ticker: str = "", *, held: bool = False) -> None:
    settings, _, _ = open_team(config)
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
    append_event(store.owner_path, Event(_now(), command, ticker))
    typer.echo(f"recorded: {command} {ticker}".rstrip())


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
    """In approve mode: allow tomorrow's buys (all, or one TICKER)."""
    _event(config, "approve", ticker)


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


@team_app.command("adopt")
def adopt_cmd(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """In approve mode: allow the radar change that waits for you."""
    _event(config, "adopt")


@team_app.command("revert")
def revert_cmd(config: ConfigOption = DEFAULT_CONFIG) -> None:
    """Go back to the radar version before this one."""
    settings, _, active = open_team(config)
    versions = Versions(Path(settings.team.data_root), RADAR_CONFIG)
    try:
        versions.record("owner_reverted", active.version, _now())
    except VersionStateError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    typer.echo(f"radar version {versions.active().version} is in force again")


# --------------------------------------------------------------------- timer
def _units() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "systemd" / "user"


@team_app.command("install-timer")
def install_timer_cmd(config: Annotated[Path, typer.Option("--config")]) -> None:
    """Run every weekday at 19:00 New York time."""
    repo = Path(__file__).resolve().parents[3]
    timer.install(_units(), repo, config.resolve(), run=partial(subprocess.run, check=True))
    typer.echo("timer installed; see: systemctl --user list-timers squeeze-team.timer")


@team_app.command("uninstall-timer")
def uninstall_timer_cmd() -> None:
    """Stop the evening runs."""
    timer.uninstall(_units(), run=partial(subprocess.run, check=True))
    typer.echo("timer removed")
