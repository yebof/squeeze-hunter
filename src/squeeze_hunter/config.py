"""Pydantic Settings + YAML loader.

Layered config: yaml file → env overrides via SH_*__* (double underscore = nesting).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from squeeze_hunter.logging_setup import get_logger

_log = get_logger("config")


class _StrictSection(BaseModel):
    # Round-12: Settings itself forbids unknown top-level keys, but the nested
    # sections silently ignored typos (`monthly_drawdown_kil`, `hard_stop_pct`)
    # — the operator believed a risk knob was tuned when it wasn't.
    model_config = ConfigDict(extra="forbid")


class ScoreCfg(_StrictSection):
    threshold: float = 8.0
    weights: dict[str, float] = Field(default_factory=dict)
    # Classifier cutoffs (score/classifier.py): CAR needs A >= strong and
    # B < mixed_floor (GME mirrors); Mixed needs both >= mixed_floor. Round-12:
    # previously dead config — the classifier hardcoded 4.0 / 3.0.
    setup_thresholds: dict[str, float] = Field(
        default_factory=lambda: {"strong": 4.0, "mixed_floor": 3.0}
    )


class KellyPriorCfg(_StrictSection):
    """Per-setup Kelly prior. Must give a positive raw Kelly: p*b - (1-p) > 0."""

    win_rate: float
    payoff: float


class KillswitchCfg(_StrictSection):
    # P9: the four arms that were code constants, plus the sticky cooldown.
    # `risk.monthly_drawdown_kill` (positive magnitude) stays where it was.
    three_day_loss_max: float = -0.05
    gap_through_stop_max: float = -0.25
    broker_outage_max_seconds: int = 300
    data_stale_max_seconds: int = 7200
    cooldown_days: int = 7


class GatesCfg(_StrictSection):
    # P9: pre-trade gate thresholds that were function defaults only.
    min_adv20_multiple: float = 100.0
    max_correlation: float = 0.70


def _default_kelly_priors() -> dict[str, KellyPriorCfg]:
    return {
        "CAR": KellyPriorCfg(win_rate=0.25, payoff=3.5),
        "GME": KellyPriorCfg(win_rate=0.15, payoff=8.0),
        "Mixed": KellyPriorCfg(win_rate=0.20, payoff=5.5),
    }


class RiskCfg(_StrictSection):
    kelly_fraction: float = 0.20
    position_cap: float = 0.08
    max_positions: int = 6
    max_new_per_day: int = 3
    max_gross_exposure: float = 0.90
    monthly_drawdown_kill: float = 0.10
    bayes_prior_n: int = 30
    kelly_priors: dict[str, KellyPriorCfg] = Field(default_factory=_default_kelly_priors)
    killswitch: KillswitchCfg = Field(default_factory=KillswitchCfg)
    gates: GatesCfg = Field(default_factory=GatesCfg)


class StopsCfg(_StrictSection):
    hard_stop: float = -0.12
    # R9.1: trailing stops are stored as the negative threshold (e.g., -0.20 =
    # exit when 20% below the peak). evaluate_stops takes a positive magnitude;
    # callers must pass `abs(settings.stops.trailing_car)` etc.
    trailing_car: float = -0.20
    trailing_gme: float = -0.25
    trailing_mixed: float = -0.22
    time_stop_days: int = 21
    signal_decay_halve: float = 0.50
    signal_decay_exit: float = 0.75


class UniverseCfg(_StrictSection):
    min_market_cap: float = 200_000_000
    max_market_cap: float = 10_000_000_000
    min_price: float = 5.0
    min_days_listed: int = 30


class DataCfg(_StrictSection):
    # R11: FINRA disseminates a settlement-date short-interest report ~8 US
    # business days LATER (settlement dates are the 15th & last business day;
    # the bulk file is published ~T+8). The backtest reveals each SI record on
    # settlement_date + this many business days so it cannot act on short
    # interest before it was public (lookahead → inflated Gate 1). Set 0 to
    # reveal on the settlement date (legacy behavior).
    finra_publication_lag_bdays: int = 8
    # P2: where the runtime snapshot (book, pending orders, killswitch state,
    # telemetry) is written after every job and read back at startup. Empty
    # disables persistence (tests / ad-hoc contexts); the example YAML sets it.
    state_path: str = ""
    # P6: daily EOD ingest and the freshness gate. `bars_max_lag_sessions`
    # bounds how many NYSE sessions the newest bar may trail the previous
    # session (0 = the previous session's bar must be on disk by premarket,
    # which is what build_gate_context needs); `*_max_age_days` bound the slow
    # datasets in wall-clock days. Past either, premarket refuses automatic
    # entries. `*_refresh_days` say how often the slow datasets are re-pulled
    # by the EOD job.
    bars_backfill_days: int = 400  # first pull for a ticker with no bars on disk
    finra_refresh_days: int = 7
    earnings_refresh_days: int = 7
    bars_max_lag_sessions: int = Field(default=0, ge=0)
    short_interest_max_age_days: float = 21.0
    earnings_max_age_days: float = 14.0
    require_fresh_for_entries: bool = True
    # Datasets whose staleness blocks automatic entries; the others only warn.
    # Short interest and earnings are absent until their ingests run, and the
    # factors they feed degrade to zero rather than to wrong values.
    critical_datasets: list[str] = Field(default_factory=lambda: ["bars"])


class ValidationEvent(_StrictSection):
    """One Gate 1 'captured-the-event' case: a buy within [date-5d, date+1d] counts."""

    ticker: str
    date: date


class BacktestCfg(_StrictSection):
    # Round-12: the spec's 8-event case set lives here so the CLI can feed it
    # to walk_forward (it was never populated before; the >= 5/8 check was
    # silently skipped). Counted across ALL out-of-sample windows.
    validation_events: list[ValidationEvent] = Field(default_factory=list)


class ExecutionCfg(_StrictSection):
    # P1 step 4: when true, premarket_verify turns last_candidates into sized
    # proposals (same propose_entries the backtest uses) and the intraday loop
    # submits them once the 09:30-09:35 opening window has passed. Default
    # OFF: Phase 3 publishes candidates for manual review.
    auto_enter: bool = False
    # Do not trade the opening print (spec: 09:30-09:35 no orders).
    entry_after_minutes: int = 5
    # Marketable-limit aggression for entries, in bps above the ask.
    entry_limit_bps: float = 50.0
    # P3: an entry still working this many minutes after it was allowed to
    # start is cancelled; whatever filled becomes the position.
    entry_window_minutes: int = 20


class MonitorCfg(_StrictSection):
    # Round-12: /metrics + /health endpoint. Code default is OFF (0) so tests
    # and ad-hoc RuntimeContexts never bind a port; the example YAML turns it
    # on at 8080 to match docker/prometheus.yml.
    http_port: int = 0
    http_host: str = "127.0.0.1"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SH_",
        env_nested_delimiter="__",
        case_sensitive=False,
    )
    score: ScoreCfg = Field(default_factory=ScoreCfg)
    risk: RiskCfg = Field(default_factory=RiskCfg)
    stops: StopsCfg = Field(default_factory=StopsCfg)
    universe: UniverseCfg = Field(default_factory=UniverseCfg)
    data: DataCfg = Field(default_factory=DataCfg)
    backtest: BacktestCfg = Field(default_factory=BacktestCfg)
    monitor: MonitorCfg = Field(default_factory=MonitorCfg)
    execution: ExecutionCfg = Field(default_factory=ExecutionCfg)

    @classmethod
    def settings_customise_sources(
        cls: type[Settings],
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Priority (highest first): env > init (yaml) > defaults
        return env_settings, init_settings


def load_settings(yaml_path: Path | None = None) -> Settings:
    """Load settings: yaml file (if given) merged with env overrides.

    R5.M1: log when the YAML file is requested but missing — previously this
    fell silently through to defaults, which include an empty score.weights
    dict. That produced all-zero scores in scan/backtest with no warning.
    """
    base: dict[str, Any] = {}
    if yaml_path is not None:
        if yaml_path.exists():
            base = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
            _log.info("config_loaded", path=str(yaml_path))
        else:
            _log.warning("config_file_missing", path=str(yaml_path))
    settings = Settings(**base)
    if not settings.score.weights:
        _log.warning(
            "config_score_weights_empty",
            note="scan/backtest will produce all-zero scores. Set score.weights in YAML.",
        )
    return settings
