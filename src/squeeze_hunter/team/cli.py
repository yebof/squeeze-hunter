"""`squeeze-hunter team ...`: the agent team's commands (spec 2026-12-22)."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated

import typer

from squeeze_hunter.config import Settings, load_settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.logging_setup import configure_logging
from squeeze_hunter.team.backfill import backfill, study_inputs
from squeeze_hunter.team.clock import last_completed_session
from squeeze_hunter.team.collect import Sources, build_radar, collect
from squeeze_hunter.team.radar import RadarCfg, load_radar
from squeeze_hunter.team.sources.bars import YahooBars
from squeeze_hunter.team.sources.finra import FinraMarket
from squeeze_hunter.team.sources.heat import ApeWisdom
from squeeze_hunter.team.sources.sec import SecClient
from squeeze_hunter.team.study import PRODUCTION, StudyResult, run_study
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
    return settings, ParquetCache(root=Path(settings.team.data_root)), load_radar(RADAR_CONFIG)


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
