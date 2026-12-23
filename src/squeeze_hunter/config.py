"""Pydantic Settings + YAML loader.

Layered config: yaml file → env overrides via SH_*__* (double underscore = nesting).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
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
    # Relative gap between the cached and a fresh close for the same day above
    # which the cached history counts as re-adjusted by Yahoo (a split):
    # EOD ingest re-fetches the whole span, backfill-reference fails closed.
    # Closes are not dividend-adjusted, so same-day closes otherwise match.
    bars_readjust_tolerance: float = Field(default=0.01, gt=0.0, lt=1.0)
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


# ---------------------------------------------------------------------------
# Agent decision layer (spec 2026-12-12 §11; provider amendment 2026-12-13).
# Code defaults spend nothing and touch no network: agents off, the factor
# source, every budget cap 0 and no prices. The example YAML sets the values.

_HH_MM = r"^([01]\d|2[0-3]):[0-5]\d$"
Effort = Literal["low", "medium", "high", "xhigh", "max"]


class DecisionCfg(_StrictSection):
    source: Literal["factor", "agent"] = "factor"


class AgentModelsCfg(_StrictSection):
    triage: str = "gpt-6-luna"
    discovery: str = "gpt-6.1-sol"
    research: str = "gpt-6.1-sol"
    review: str = "gpt-6.1-sol"
    portfolio: str = "gpt-6.1-sol"
    recheck: str = "gpt-6.1-sol"


class AgentEffortCfg(_StrictSection):
    # No "none"/"minimal": gpt-6.1-sol answers 400 for them.
    triage: Effort = "low"
    discovery: Effort = "medium"
    research: Effort = "medium"
    review: Effort = "medium"
    portfolio: Effort = "high"
    recheck: Effort = "medium"


class AgentClientCfg(_StrictSection):
    timeout_s: float = Field(default=180.0, gt=0)
    verbosity: Literal["low", "medium", "high"] = "low"


# Per-ticker social features (spec 2026-12-12 §5.3). Defined here, not in
# agents.aggregate, so the sort-weight validator needs no import of the agent
# layer; agents.aggregate re-exports it.
NUMERIC_FEATURES = (
    "mentions_t1",
    "mentions_t2",
    "mentions_x",
    "mentions_total",
    "unique_authors",
    "score_weighted",
    "squeeze_share",
    "bullish_share",
    "dup_text_ratio",
    "promo_share",
    "velocity_7",
    "velocity_30",
)


def _default_sort_weights() -> dict[str, float]:
    return {
        "mentions_total": 1.0,
        "unique_authors": 1.0,
        "score_weighted": 0.5,
        "squeeze_share": 1.5,
        "velocity_7": 1.0,
        "dup_text_ratio": -1.0,
        "promo_share": -1.0,
    }


class AggregateCfg(_StrictSection):
    sort_weights: dict[str, float] = Field(default_factory=_default_sort_weights)
    history_sessions: int = Field(default=30, ge=1)

    @field_validator("sort_weights")
    @classmethod
    def _known_features(cls, v: dict[str, float]) -> dict[str, float]:
        unknown = sorted(set(v) - set(NUMERIC_FEATURES))
        if unknown:
            raise ValueError(f"unknown social features in sort_weights: {unknown}")
        return v


class TriageCfg(_StrictSection):
    batch_size: int = Field(default=20, ge=1)
    output_token_ceiling: int = Field(default=8000, ge=1)


class DiscoveryCfg(_StrictSection):
    input_rows: int = Field(default=40, ge=1)
    max_candidates: int = Field(default=10, ge=1)
    excerpt_chars: int = Field(default=280, ge=1)
    excerpts_per_ticker: int = Field(default=5, ge=0)
    output_token_ceiling: int = Field(default=16000, ge=1)


class ResearchCfg(_StrictSection):
    max_tool_calls: int = Field(default=12, ge=1)
    output_token_ceiling: int = Field(default=16000, ge=1)
    price_history_max_rows: int = Field(default=120, ge=1)
    social_evidence_max_limit: int = Field(default=20, ge=1)
    social_lookback_sessions: int = Field(default=7, ge=1)
    si_settlements: int = Field(default=6, ge=1)
    options_change_sessions: int = Field(default=5, ge=1)


class EvidenceCfg(_StrictSection):
    rel_tolerance: float = Field(default=0.01, ge=0)
    abs_tolerance: float = Field(default=1e-6, ge=0)
    # A trade report or a review must cite at least this many tool metrics
    # for its own ticker; citing nothing would pass every per-entry check.
    min_metric_evidence: int = Field(default=1, ge=0)


class ReviewCfg(_StrictSection):
    max_stale_sessions: int = Field(default=2, ge=1)
    output_token_ceiling: int = Field(default=16000, ge=1)


class PortfolioCfg(_StrictSection):
    output_token_ceiling: int = Field(default=32000, ge=1)
    closed_trades: int = Field(default=20, ge=0)


class RecheckCfg(_StrictSection):
    max_gap_up: float = Field(default=0.15, ge=0)
    deadline_et: str = Field(default="07:58", pattern=_HH_MM)
    output_token_ceiling: int = Field(default=8000, ge=1)
    max_overnight_posts: int = Field(default=30, ge=0)


class AgentUniverseCfg(_StrictSection):
    dynamic_ttl_days: int = Field(default=10, ge=1)
    si_lookback_months: int = Field(default=8, ge=1)


class AgentSimulationCfg(_StrictSection):
    """Offline evaluation (spec 2026-12-12 §10). Every file a simulation
    writes, other than spend, lives under `{root}/{run_id}/`."""

    root: str = "data/sim"
    # Shortlist size for sessions before the social archive began.
    factor_top_n: int = Field(default=10, ge=1)
    # Model knowledge cutoffs; sessions on/before a used model's cutoff are
    # flagged contaminated, and a model missing here counts as unknown.
    training_cutoff: dict[str, date] = Field(default_factory=dict)
    # Upper-case words --anonymize never aliases in prose (tool and prompt
    # vocabulary that is also a listed symbol); cashtags and exact JSON
    # values are still aliased.
    anonymize_keep_words: list[str] = Field(default_factory=list)


class AgentsCfg(_StrictSection):
    enabled: bool = False
    provider: Literal["openai"] = "openai"
    client: AgentClientCfg = Field(default_factory=AgentClientCfg)
    models: AgentModelsCfg = Field(default_factory=AgentModelsCfg)
    effort: AgentEffortCfg = Field(default_factory=AgentEffortCfg)
    min_conviction: float = Field(default=0.6, ge=0, le=1)
    max_position_weight: float = Field(default=0.04, gt=0)
    # Positive magnitude (unlike stops.trailing_stop, stored negative).
    trailing_stop: float = Field(default=0.20, gt=0, lt=1)
    no_data_exit_sessions: int = Field(default=5, ge=1)
    # Sessions walked back to backfill `not_run` terminal plans (spec §4).
    not_run_lookback_sessions: int = Field(default=10, ge=1)
    # HIGH alert at every EOD ingest while a held agent ticker's newest bar
    # is this many sessions old (or it has none); stops run on broker quotes.
    no_bar_alert_sessions: int = Field(default=2, ge=1)
    triage: TriageCfg = Field(default_factory=TriageCfg)
    aggregate: AggregateCfg = Field(default_factory=AggregateCfg)
    discovery: DiscoveryCfg = Field(default_factory=DiscoveryCfg)
    research: ResearchCfg = Field(default_factory=ResearchCfg)
    evidence: EvidenceCfg = Field(default_factory=EvidenceCfg)
    review: ReviewCfg = Field(default_factory=ReviewCfg)
    portfolio: PortfolioCfg = Field(default_factory=PortfolioCfg)
    recheck: RecheckCfg = Field(default_factory=RecheckCfg)
    universe: AgentUniverseCfg = Field(default_factory=AgentUniverseCfg)
    deadline_et: str = Field(default="21:30", pattern=_HH_MM)
    # Shadow mode only: the equity a run with no broker and no snapshot
    # equity sizes its plans against (`agents shadow`; spec §6.1 amendment
    # 2026-12-15). 0 = off. Never used when agents decide or a broker is up.
    shadow_equity_usd: float = Field(default=0.0, ge=0)
    simulation: AgentSimulationCfg = Field(default_factory=AgentSimulationCfg)


class RedditCfg(_StrictSection):
    tier1: list[str] = Field(
        default_factory=lambda: ["wallstreetbets", "Shortsqueeze", "smallstreetbets", "Superstonk"]
    )
    tier2: list[str] = Field(default_factory=lambda: ["stocks", "options", "StockMarket"])
    tier1_comment_posts: int = Field(default=30, ge=0)
    tier2_hot_limit: int = Field(default=100, ge=1)
    # Bare upper-case words that are common words or acronyms, not tickers
    # (spec 2026-12-12 §5.2). Cashtags bypass it. Final list; the P6
    # anonymizer consumes it too.
    ticker_blocklist: list[str] = Field(
        default_factory=lambda: [
            "A",
            "AI",
            "ALL",
            "AM",
            "AN",
            "AND",
            "ANY",
            "APE",
            "ARE",
            "AT",
            "ATH",
            "BE",
            "BIG",
            "BUY",
            "BY",
            "CALL",
            "CAN",
            "CEO",
            "CFO",
            "CPI",
            "DD",
            "DO",
            "DTC",
            "EOD",
            "EPS",
            "ETF",
            "EV",
            "FD",
            "FDA",
            "FED",
            "FOMO",
            "FOR",
            "FTD",
            "GDP",
            "GO",
            "HODL",
            "HOLD",
            "I",
            "IMO",
            "IN",
            "IPO",
            "IS",
            "IT",
            "ITM",
            "IV",
            "LFG",
            "LOL",
            "ME",
            "MOON",
            "MY",
            "NEW",
            "NO",
            "NOW",
            "NYSE",
            "OF",
            "OK",
            "ON",
            "ONE",
            "OR",
            "OTC",
            "OTM",
            "PE",
            "PM",
            "PSA",
            "PUT",
            "SEC",
            "SELL",
            "SI",
            "SO",
            "TA",
            "THE",
            "TLDR",
            "TO",
            "UP",
            "US",
            "USA",
            "USD",
            "WE",
            "WSB",
            "YOLO",
        ]
    )


class XCfg(_StrictSection):
    enabled: bool = False
    discovery_queries: list[str] = Field(default_factory=list)
    discovery_reads_per_day: int = Field(default=600, ge=1)
    reads_per_candidate: int = Field(default=40, ge=1)
    # Spec §5.1: the cashtag operator's availability on pay-per-use is
    # unverified; set false if X answers 400 to "$" queries.
    use_cashtag_operator: bool = True


class SocialCfg(_StrictSection):
    reddit: RedditCfg = Field(default_factory=RedditCfg)
    x: XCfg = Field(default_factory=XCfg)
    lookback_hours: int = Field(default=24, ge=1)
    symbols_refresh_days: int = Field(default=7, ge=1)
    premarket_lookback_hours: int = Field(default=14, ge=1)


class EvaluationBudgetCfg(_StrictSection):
    initial_grant_usd: float = Field(default=0.0, ge=0)


class ModelPriceCfg(_StrictSection):
    """USD per million tokens."""

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cache_read: float = Field(ge=0)
    cache_write: float = Field(ge=0)


class PricesCfg(_StrictSection):
    models: dict[str, ModelPriceCfg] = Field(default_factory=dict)
    x_post_read_usd: float = Field(default=0.0, ge=0)


class BudgetCfg(_StrictSection):
    llm_usd_per_trading_session: float = Field(default=0.0, ge=0)
    x_usd_per_trading_session: float = Field(default=0.0, ge=0)
    monthly_usd: float = Field(default=0.0, ge=0)
    # LOW alert once per calendar month at this fraction of monthly_usd.
    monthly_alert_fraction: float = Field(default=0.8, gt=0, le=1)
    evaluation: EvaluationBudgetCfg = Field(default_factory=EvaluationBudgetCfg)
    prices: PricesCfg = Field(default_factory=PricesCfg)


class TeamPoolCfg(_StrictSection):
    """Who is looked at (spec 2026-12-22 §5.2)."""

    min_si_pct: float = Field(default=0.10, gt=0, lt=1)  # short interest / shares outstanding
    min_price: float = Field(default=2.0, ge=0)  # as traded, before later splits
    min_dollar_volume: float = Field(default=2e6, ge=0)  # 20-session median


class TeamBreakoutCfg(_StrictSection):
    min_si_pct: float = Field(default=0.15, gt=0, lt=1)
    high_sessions: int = Field(default=60, ge=2)
    volume_multiple: float = Field(default=3.0, gt=0)
    valid_sessions: int = Field(default=5, ge=1)


class TeamRadarCfg(_StrictSection):
    candidates: int = Field(default=10, ge=1)  # buyable breakouts the agents judge a day
    watch: int = Field(default=5, ge=0)  # names close to a breakout, for the owner's page


class TeamShortInterestCfg(_StrictSection):
    publish_lag_bdays: int = Field(default=8, ge=0)
    max_age_days: int = Field(default=50, ge=1)


class TeamBookCfg(_StrictSection):
    """Hard limits; no agent can change them (spec 2026-12-22 §5.4)."""

    position_weight: float = Field(default=0.02, gt=0, le=0.1)
    max_positions: int = Field(default=15, ge=1)
    max_new_per_day: int = Field(default=3, ge=1)
    max_per_industry: int = Field(default=4, ge=1)  # first two digits of the SEC code
    cost_round_trip: float = Field(default=0.01, ge=0, lt=1)
    max_gap_up: float = Field(default=0.15, ge=0)
    drawdown_pause: float = Field(default=0.20, gt=0, lt=1)
    pause_sessions: int = Field(default=20, ge=1)


class TeamExitCfg(_StrictSection):
    stop: float = Field(default=0.30, gt=0, lt=1)
    trail: float = Field(default=0.40, gt=0, lt=1)
    trail_arm: float = Field(default=0.50, ge=0)  # the trail works once the peak is above this gain
    max_sessions: int = Field(default=126, ge=1)


class TeamSaleCfg(_StrictSection):
    """The facts about a holding that are put to the manager (spec 2026-12-22 §5.4)."""

    covered_share: float = Field(default=0.30, gt=0, lt=1)  # of the shares short at the purchase
    blow_off_multiple: float = Field(default=1.5, gt=0)  # of the entry price, and at the same time
    blow_off_rise: float = Field(default=0.50, gt=0)  # within the sessions below
    blow_off_sessions: int = Field(default=5, ge=1)


class TeamScoreCfg(_StrictSection):
    horizon: int = Field(default=126, ge=1)
    min_episodes: int = Field(default=30, ge=1)
    controls: int = Field(default=3, ge=1)


class TeamMethodCfg(_StrictSection):
    """The limits of the agents' chains (spec 2026-12-22 reasoning §4). Learned
    changes are kept beside the data and laid over these."""

    points: float = Field(default=0.03, ge=0, le=0.2)  # per step for or against
    min_probability: float = Field(default=0.10, gt=0, lt=1)
    max_against: int = Field(default=1, ge=0)
    need_route: bool = True
    fuel_si: float = Field(default=0.19, gt=0)  # short interest / shares outstanding
    fuel_loss: float = Field(default=0.30, gt=0)  # what the shorts have lost
    scarce_fee_pct: float = Field(default=10.0, gt=0)  # yearly borrow fee
    mention_jump: float = Field(default=3.0, gt=0)
    cash_low_months: float = Field(default=12.0, ge=0)
    volatility_calm: float = Field(default=0.03, ge=0)
    volatility_lively: float = Field(default=0.065, gt=0)
    volatility_wild: float = Field(default=0.08, gt=0)
    day_quiet: float = Field(default=0.09, ge=0)
    day_wild: float = Field(default=0.27, gt=0)
    follow_strong: float = Field(default=1.5, gt=0)
    follow_weak: float = Field(default=1.0, ge=0)
    follow_floor: float = Field(default=0.97, gt=0)
    extended: float = Field(default=0.40, gt=0)


class TeamLearningCfg(_StrictSection):
    """How missed chances come back in (spec 2026-12-22 reasoning §7)."""

    lessons: int = Field(default=8, ge=0)  # active at a time
    lesson_sessions: int = Field(default=126, ge=1)
    min_cases: int = Field(default=30, ge=1)  # finished, before own cases decide
    review_every_sessions: int = Field(default=5, ge=1)
    change_every_sessions: int = Field(default=21, ge=1)


class TeamAgentCfg(_StrictSection):
    model: str
    effort: Literal["low", "medium", "high", "xhigh", "max"]
    output_token_ceiling: int = Field(ge=1)


def _agent(model: str, effort: Literal["low", "medium", "high"], ceiling: int) -> Any:
    return Field(
        default_factory=lambda: TeamAgentCfg(
            model=model, effort=effort, output_token_ceiling=ceiling
        )
    )


class TeamAgentsCfg(_StrictSection):
    """One model per agent (owner 2026-12-22: newer models, chosen by test)."""

    catalyst: TeamAgentCfg = _agent("gpt-6.2-sol", "medium", 4000)
    social: TeamAgentCfg = _agent("gpt-6.2-sol", "low", 4000)
    technical: TeamAgentCfg = _agent("gpt-6.2-sol", "medium", 12000)
    chart_by_script: bool = True  # no model read a chart better than the script does
    portfolio: TeamAgentCfg = _agent("gpt-6.3-astra", "high", 16000)
    reviewer: TeamAgentCfg = _agent("gpt-6.3-astra", "high", 12000)
    tool_calls: int = Field(default=10, ge=0)  # an agent's own, beside the compulsory ones
    in_flight: int = Field(default=3, ge=1)
    headlines_per_name: int = Field(default=20, ge=1)
    social_calls_per_day: int = Field(default=12, ge=0)
    posts_per_name: int = Field(default=40, ge=1)
    post_chars: int = Field(default=400, ge=50)
    subreddits: list[str] = Field(
        default_factory=lambda: ["wallstreetbets", "Shortsqueeze", "smallstreetbets", "Superstonk"]
    )

    def models(self) -> set[str]:
        return {
            a.model
            for a in (self.catalyst, self.social, self.technical, self.portfolio, self.reviewer)
        }


class TeamCfg(_StrictSection):
    """The agent team (spec 2026-12-22). Code defaults run nothing and spend nothing."""

    enabled: bool = False
    data_root: str = "data/team"
    start_equity: float = Field(default=100_000, gt=0)
    pool: TeamPoolCfg = Field(default_factory=TeamPoolCfg)
    breakout: TeamBreakoutCfg = Field(default_factory=TeamBreakoutCfg)
    radar: TeamRadarCfg = Field(default_factory=TeamRadarCfg)
    short_interest: TeamShortInterestCfg = Field(default_factory=TeamShortInterestCfg)
    book: TeamBookCfg = Field(default_factory=TeamBookCfg)
    exits: TeamExitCfg = Field(default_factory=TeamExitCfg)
    sales: TeamSaleCfg = Field(default_factory=TeamSaleCfg)
    offering_block_sessions: int = Field(default=10, ge=0)
    method: TeamMethodCfg = Field(default_factory=TeamMethodCfg)
    learning: TeamLearningCfg = Field(default_factory=TeamLearningCfg)
    score: TeamScoreCfg = Field(default_factory=TeamScoreCfg)
    agents: TeamAgentsCfg = Field(default_factory=TeamAgentsCfg)
    usd_per_session: float = Field(default=0.0, ge=0)
    usd_per_month: float = Field(default=0.0, ge=0)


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
    decision: DecisionCfg = Field(default_factory=DecisionCfg)
    agents: AgentsCfg = Field(default_factory=AgentsCfg)
    social: SocialCfg = Field(default_factory=SocialCfg)
    budget: BudgetCfg = Field(default_factory=BudgetCfg)
    team: TeamCfg = Field(default_factory=TeamCfg)

    def team_budget(self) -> BudgetCfg:
        """The shared prices and grant under the team's own spend caps."""
        return self.budget.model_copy(
            update={
                "llm_usd_per_trading_session": self.team.usd_per_session,
                "monthly_usd": self.team.usd_per_month,
            }
        )

    @model_validator(mode="after")
    def _agent_settings_consistent(self) -> Settings:
        if self.decision.source == "agent" and not self.agents.enabled:
            raise ValueError("decision.source 'agent' requires agents.enabled: true")
        # Only an enabled agent layer sizes by max_position_weight; a factor-only
        # deployment may tighten risk.position_cap below the agent default.
        if self.agents.enabled and self.agents.max_position_weight > self.risk.position_cap:
            raise ValueError(
                f"agents.max_position_weight {self.agents.max_position_weight} exceeds "
                f"risk.position_cap {self.risk.position_cap}"
            )
        if self.agents.enabled:
            ids = set(self.agents.models.model_dump().values())
            missing = sorted(ids - set(self.budget.prices.models))
            if missing:
                raise ValueError(f"agents.enabled needs budget.prices.models for {missing}")
        if self.team.enabled:
            missing = sorted(self.team.agents.models() - set(self.budget.prices.models))
            if missing:
                raise ValueError(f"team.enabled needs budget.prices.models for {missing}")
        return self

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
    if not isinstance(base, dict):
        raise ValueError(f"{yaml_path} holds no settings")
    settings = Settings(**base)
    if not settings.score.weights:
        _log.warning(
            "config_score_weights_empty",
            note="scan/backtest will produce all-zero scores. Set score.weights in YAML.",
        )
    return settings
