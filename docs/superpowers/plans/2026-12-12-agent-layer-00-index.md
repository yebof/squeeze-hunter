# Agent Decision Layer — Implementation Plan Index

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement the phase plans task-by-task, in phase order. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make LLM agents the daily decision layer of squeeze-hunter (Reddit and X discovery, `gpt-6.1-sol` research and portfolio decisions) while the existing deterministic risk layer stays the last word.

**Architecture:** Self-hosted, stateless OpenAI Responses API tool loops (`store: false`, through the OpenAI-compatible relay named by `OPENAI_BASE_URL`) inside the existing asyncio runtime, behind one provider-neutral `LLMClient` protocol. A `DecisionSource` seam lets the runtime and the backtest runner take decisions from the factor model, the live agent pipeline, or recorded agent output. Everything after the bound plan is the existing tested core (`propose_entries`, `evaluate_gates`, `decide_exit`, lifecycle, killswitch).

**Tech Stack:** Python 3 (uv), pydantic v2, pandas/pyarrow parquet cache, APScheduler, ib_async, `openai` async SDK 3.x (`AsyncOpenAI`, new optional extra `agents`), PRAW, httpx, structlog, pytest (asyncio_mode=auto).

**Spec:** `docs/superpowers/specs/2026-12-12-agent-decision-layer-design.md` (approved 2026-12-12). Every phase plan argues from it; read both.

## Phase plans (implement in this order)

| # | Plan | Delivers |
| --- | --- | --- |
| 1 | `2026-12-12-agent-layer-p1-preexisting-fixes.md` | Spec §12 bug fixes, each its own commit with a named regression test |
| 2 | `2026-12-12-agent-layer-p2-foundations.md` | Config, LLM client, budget ledger, decision seam, ownership and plan slots, core sizing/exit changes, meta validation, exit log |
| 3 | `2026-12-12-agent-layer-p3-social-data.md` | Symbol snapshots, Reddit and X post sources, archive, social ingest jobs, per-job scheduler days |
| 4 | `2026-12-12-agent-layer-p4-agents.md` | Triage, aggregation, discovery, eligibility and on-demand data, tools, research, evidence check, reviews, portfolio, binder, recheck, `AgentSource` |
| 5 | `2026-12-12-agent-layer-p5-runtime-wiring.md` | Jobs, terminal records, snapshot, metrics, alerts and digest, `explain` chain, shadow mode |
| 6 | `2026-12-12-agent-layer-p6-evaluation.md` | `ReplaySource`, backtest `--source`, `agents simulate` (sim mode), `consistency`, `compare`, triage check |

## Global Constraints

- Branch `feat/agent-decision-layer`. Every commit passes the pre-commit hooks (ruff, ruff-format, ty) without `--no-verify`; never put backticks inside a double-quoted `git commit -m`; keep a Protocol change and its implementations in one commit (ty checks the staged subset).
- Every commit message ends with the two lines `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and `Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7`.
- Fast suite: `uv run pytest -m "not slow and not integration" -q`. It must stay green after every task. Full suite including the golden test: `uv run pytest -q`.
- TDD: failing test first, then code. Each bug fix gets a regression test named after the bug.
- Tests never touch the network and never need `OPENAI_API_KEY`, `OPENAI_BASE_URL`, Reddit or X credentials. Fakes are hand-written dataclasses (pattern: `tests/broker/fake_ib.py`), injected through constructor fields, not global patches.
- Catch only specific exceptions. Agent/social stages may catch the LLM errors that `llm.openai_client.is_transient_error` accepts (`openai.APITimeoutError`, `openai.APIConnectionError`, `openai.RateLimitError`, `openai.InternalServerError`, any `openai.APIStatusError` with status ≥ 500; never when `error.code`/`error.type` is `insufficient_quota`, `model_not_found`, `invalid_json_schema`, `unsupported_value` or an auth error), `httpx.HTTPError`, `prawcore.exceptions.RequestException`, `prawcore.exceptions.ResponseException`, `TimeoutError`, `OSError`, `ConnectionError`, `pydantic.ValidationError` (as `invalid_output`). Programming errors propagate to the `*_safe` wrappers.
- No blocking I/O on the event loop: `AsyncOpenAI` (`max_retries=0`, per-call timeout `agents.client.timeout_s`); PRAW and yfinance under `asyncio.to_thread`.
- Internal timestamps UTC. **Every date-keyed record added by this work is keyed by the ET trading session it belongs to** (`date`), never the UTC write date. Partition keys use `{namespace}__{YYYY-MM-DD}` with namespace `live` or `sim-<run_id>`.
- All tunables in `config/settings.example.yml` with matching `_StrictSection` models in `src/squeeze_hunter/config.py`; code defaults are OFF (no network, no spend). `tests/test_config_strict.py` must keep passing.
- Model IDs (provider amendment 2026-12-13): triage `gpt-6-luna`; discovery, research, review, portfolio, recheck `gpt-6.1-sol`. Every call: OpenAI Responses API, `store: false`, `include: ["reasoning.encrypted_content"]`, system prompt in the `instructions` field (never a `system`/`developer` input message), `reasoning.effort` from YAML (only `low|medium|high|xhigh|max`; `gpt-6.1-sol` rejects `none`/`minimal`), `text.verbosity` from YAML, function tools and `text.format` json_schema with `strict: true`, `tool_choice: "auto"`. Never send `previous_response_id`, `conversation`, `background`, `prompt_cache_key`, `temperature` or `top_p`. Pass every earlier output item back verbatim. Parse only the `phase: final_answer` message; check `stop_reason` (`refusal`, `max_tokens`, `failed`) before reading content.
- Prices (YAML, per million tokens; OpenAI list prices used as a proxy because the relay publishes none): `gpt-6.1-sol` input 2.00, cache read 0.10, cache write 2.50, output 10.00; `gpt-6-luna` input 0.10, cache read 0.01, cache write 0.125, output 0.50; X post read 0.005 USD. Knowledge cutoffs: `gpt-6.1-sol` 2026-04-30, `gpt-6-luna` 2026-05-18.
- Caps (YAML `budget`): `llm_usd_per_trading_session: 9`, `x_usd_per_trading_session: 5`, `monthly_usd: 350`, `evaluation.initial_grant_usd: 300`. Non-trading sessions: no LLM calls, no X reads.
- Agent hard values (YAML `agents`): `min_conviction: 0.6`, `max_position_weight: 0.04`, `trailing_stop: 0.20`, `discovery.input_rows: 40`, `discovery.max_candidates: 10`, `research.max_tool_calls: 12`, `evidence.rel_tolerance: 0.01`, `review.max_stale_sessions: 2`, `recheck.max_gap_up: 0.15`, `recheck.deadline_et: "07:58"`, `universe.dynamic_ttl_days: 10`, `deadline_et: "21:30"`.
- Existing risk values are NOT changed: position cap 0.08, max positions 6, new per day 3, gross 0.90, ADV multiple 100, hard stop −0.12, time stop 21, factor trailing CAR 0.20 / GME 0.25 / Mixed 0.22, killswitch arms and cooldown.
- The factor path must stay unchanged except through the Phase 1 commits: `tests/backtest/test_golden.py` passes unmodified after Phase 1, and Phase 2 adds a golden decision-log test that every later phase keeps green.
- Read-only subagents must not run `uv`, `pytest` or anything that touches `.venv`.
- The social archive (`data/parquet/social_posts/`) is never committed or published.

## Review Focus

Inputs and conditions the spec implies but no spec-listed test exercises, most likely first. Each has a test in the owning phase plan.

1. **Process killed in the middle of `agent_run`** (restart at 20:00 ET). Expected: on restart no half-written plan is visible; the next run records the session as `failed:interrupted` or `not_run`; worst-case reservations of in-flight calls stay booked as spend. Owner: Phase 5 (`test_restart_mid_agent_run_leaves_no_plan_and_keeps_spend`).
2. **Reddit or X rate-limits or fails part-way through ingest** (HTTP 429 or a PRAW `ResponseException` after some subreddits succeeded). Expected: the posts already fetched are archived, the failure is recorded in the ingest report and the freshness note, and `agent_run` proceeds on partial data rather than aborting. Owner: Phase 3 (`test_social_ingest_keeps_partial_results_on_rate_limit`).
3. **The model stops with `max_tokens` (official API only; the relay never truncates) or `refusal` in the middle of a research tool loop, or returns JSON that fails the schema.** Expected: no report for that candidate, reason `truncated`, `refused` or `invalid_output` logged, the reservation settled, the next candidate still researched. Owner: Phase 4 (`test_research_loop_truncated_or_refused_yields_no_report`).
4. **Odd ticker strings from social text**: lowercase cashtags (`$gme`), dotted classes (`BRK.B`), common words (`YOLO`, `CEO`), tickers with a trailing punctuation (`$AMC!`), and strings that would be unsafe as a cache key. Expected: normalised to upper case, dotted classes kept, blocklisted words dropped unless cashtagged, anything failing `^[A-Z]{1,5}(\.[A-Z])?$` dropped before it reaches a cache path. Owner: Phase 3 (`test_ticker_normalisation_edge_cases`).
5. **A held agent ticker stops returning bars** (halt, delisting, symbol change). Expected: live keeps evaluating stops on broker quotes; `ingest_eod` logs the ticker as failed and a HIGH alert fires after 2 sessions without a bar; the runner force-exits an agent position at its last mark with reason `no_data` after 5 sessions without a bar (factor positions keep today's behaviour). Owner: Phase 2 runner part (`test_runner_force_exits_agent_position_after_five_sessions_without_bars`) and Phase 5 alert (`test_alert_when_held_agent_ticker_has_no_bar_for_two_sessions`).

---

## File map

New packages and files (responsibility in one line each). Phase that creates it in brackets.

```
src/squeeze_hunter/
  trading_calendar.py            + previous_session()                                   [P1]
  decision/__init__.py
  decision/source.py             DecisionSource protocol, SourceContext, SourceOutput,
                                 PositionAction, PlanSlot                               [P2]
  decision/factor_source.py      FactorModelSource (wraps run_scan)                    [P2]
  decision/replay_source.py      ReplaySource                                           [P6]
  budget/__init__.py
  budget/ledger.py               BudgetLedger, Reservation, cost functions             [P2]
  llm/__init__.py
  llm/client.py                  LLMClient protocol, LLMRequest, LLMResponse, Usage    [P2]
  llm/openai_client.py           OpenAIResponsesClient, is_transient_error()          [P2]
  llm/tool_loop.py               run_tool_loop()                                        [P4]
  execution/agent_meta.py        validate/coerce agent-derived position meta           [P2]
  execution/exit_log.py          ExitLog (persisted exit_decisions)                    [P2]
  records.py                     RecordStore: namespaced session-keyed records         [P2]
  social/__init__.py
  social/schema.py               SocialPost                                             [P3]
  social/protocol.py             SocialSource protocol                                  [P3]
  social/tickers.py              normalise_ticker(), extract_candidates(), blocklist   [P3]
  social/symbols.py              SymbolDirectory (dated snapshots)                     [P3]
  social/reddit_posts.py         RedditPostsSource                                      [P3]
  social/x_posts.py              XPostsSource                                           [P3]
  social/archive.py              SocialArchive (write, read with cutoff)               [P3]
  social/ingest.py               ingest_social(), SocialIngestReport                   [P3]
  agents/__init__.py
  agents/schemas.py              PostLabel, ShortlistItem, ResearchReport, Evidence,
                                 PositionReview, TradePlan, PlanEntry, RecheckResult   [P4]
  agents/prompts/*.md            versioned prompts; prompt_hash()                      [P4]
  agents/triage.py               triage_posts()                                         [P4]
  agents/aggregate.py            aggregate_features()                                   [P4]
  agents/discovery.py            discover()                                             [P4]
  agents/reference.py            market-cap / float snapshots                          [P4]
  agents/universe.py             DynamicUniverse (append-only event log)               [P4]
  agents/eligibility.py          check_eligibility(), EligibilityResult                [P4]
  agents/ondemand.py             admit_and_fetch() (bars, dynamic SI, options, splits) [P4]
  agents/tools.py                ResearchTools, ToolLedger, tool specs                 [P4]
  agents/research.py             research_candidate()                                   [P4]
  agents/evidence.py             check_report(), check_review()                         [P4]
  agents/review.py               review_position()                                      [P4]
  agents/portfolio.py            decide_portfolio()                                     [P4]
  agents/binder.py               bind_plan()                                            [P4]
  agents/recheck.py              recheck_entry(), apply_recheck_rules()                [P4]
  agents/source.py               AgentSource (live and sim modes)                      [P4, sim in P6]
  agents/digest.py               daily digest text                                      [P5]
  agents/cli.py                  `squeeze-hunter agents ...` Typer sub-app              [P5, P6]
  evaluation/compare.py          agents compare                                         [P6]
  evaluation/consistency.py      agents consistency                                     [P6]
  evaluation/triage_check.py     triage agreement check                                 [P6]
```

Existing files touched: `config.py`, `config/settings.example.yml`, `.env.example`, `pyproject.toml`, `uv.lock`, `scheduler.py`, `cli.py`, `runtime.py`, `scan.py` (unchanged behaviour), `execution/decisions.py`, `execution/entries.py`, `execution/lifecycle.py`, `execution/book.py`, `execution/reconcile.py`, `execution/decision_log.py`, `execution/context.py` (factor path unchanged), `risk/gates.py`, `risk/stops.py`, `backtest/runner.py`, `backtest/walk_forward.py`, `ingest/eod.py`, `ingest/freshness.py`, `monitor/metrics.py`, `CLAUDE.md`, `docs/superpowers/specs/2026-05-10-squeeze-hunter-design.md`, `README.md`.

## Cross-phase interface contract

Names, signatures and record keys that more than one phase uses. A phase plan may add private helpers but must not rename these. Types are Python 3 with `from __future__ import annotations`.

### P1

- `trading_calendar.previous_session(d: date) -> date` — the last NYSE session strictly before `d`.

### P2 — config

- `DecisionCfg(source: Literal["factor", "agent"] = "factor")`
- `AgentsCfg(enabled: bool = False, models: AgentModelsCfg, effort: AgentEffortCfg, min_conviction: float = 0.6, max_position_weight: float = 0.04, trailing_stop: float = 0.20, discovery: DiscoveryCfg, research: ResearchCfg, evidence: EvidenceCfg, review: ReviewCfg, recheck: RecheckCfg, universe: AgentUniverseCfg, deadline_et: str = "21:30")`
- `SocialCfg(reddit: RedditCfg, x: XCfg)`; `BudgetCfg(llm_usd_per_trading_session: float = 0.0, x_usd_per_trading_session: float = 0.0, monthly_usd: float = 0.0, evaluation: EvaluationBudgetCfg, prices: PricesCfg)` (code defaults zero = nothing may spend; YAML sets 9 / 5 / 350 / 300).
- `Settings.decision`, `Settings.agents`, `Settings.social`, `Settings.budget`; a model validator rejects `decision.source == "agent"` unless `agents.enabled`.

### P2 — LLM client

```python
@dataclass(frozen=True)
class Usage:
    input_tokens: int; output_tokens: int          # inclusive totals: input includes cache read/write,
    cache_creation_input_tokens: int = 0           #   output includes reasoning
    cache_read_input_tokens: int = 0
    reasoning_tokens: int = 0                      # informational subset of output_tokens
    reported: bool = True                          # False when the provider omitted usage

@dataclass(frozen=True)
class LLMRequest:
    stage: str; model: str; system: str; messages: list[dict[str, Any]]
    max_tokens: int; effort: str                   # max_tokens = the stage's output_token_ceiling
    tools: list[dict[str, Any]] = field(default_factory=list)
    output_schema: dict[str, Any] | None = None
    tool_choice: Literal["auto", "none"] = "auto"   # "none" forces a final answer (tool-limit turn); sent only when tools are

@dataclass(frozen=True)
class LLMResponse:
    content: list[dict[str, Any]]      # canonical blocks, see below
    stop_reason: str; usage: Usage; model: str; request_id: str | None
    input_transformations: list[Any] = field(default_factory=list)   # provider-reported input rewrites (dropped reasoning); [] normally

class LLMClient(Protocol):
    async def create(self, request: LLMRequest) -> LLMResponse: ...
```

Canonical content blocks (provider-neutral; agent code reads only the first four):

- `{"type": "text", "text"}`: the answer (OpenAI: the `phase: final_answer` message, or the last message when no message has a phase).
- `{"type": "tool_use", "id", "name", "input": dict}` (OpenAI: a `function_call`; `id` is its `call_id`).
- `{"type": "tool_result", "tool_use_id", "content": str, "is_error": bool}` (user turns only; OpenAI: `function_call_output`, `is_error` is not sent).
- `{"type": "commentary", "text"}`: interim assistant text (OpenAI: `phase: commentary`), recorded, never parsed.
- `{"type": "reasoning"}`, `{"type": "refusal", "text"}`, `{"type": "error", "code", "message"}`: opaque or diagnostic.
- Any block an adapter builds from a provider item carries that item verbatim under `"raw"`. The adapter replays an assistant turn from the `raw` items, byte-identical and in order; a block without `raw` (fakes, other adapters) is synthesised.

`tests/fakes/fake_llm.py`: `FakeLLMClient(script: list[LLMResponse | Exception])` records `requests: list[LLMRequest]`.

`llm/openai_client.py`: `OpenAIResponsesClient` (the only adapter; P2 Task 4) and `is_transient_error(e: BaseException) -> bool`. Stop reasons it returns: `end_turn`, `tool_use`, `refusal`, `max_tokens`, `failed`; anything else is treated as an error by callers.

### P2 — budget

```python
@dataclass(frozen=True)
class Reservation:
    id: str; kind: Literal["llm", "x"]; namespace: str; session: date; stage: str; usd: float

class BudgetLedger:
    def __init__(self, root: Path, cfg: BudgetCfg, *, clock: Callable[[], datetime]) -> None
    async def reserve(self, *, kind: Literal["llm", "x"], namespace: str, session: date,
                      stage: str, usd: float, evaluation: bool = False) -> Reservation | None
    async def settle(self, res: Reservation, *, actual_usd: float, detail: dict[str, Any]) -> None
    async def keep_reserved(self, res: Reservation, *, reason: str) -> None
    def session_spent(self, session: date, kind: Literal["llm", "x"], namespace: str = "live") -> float
    def month_spent(self, year: int, month: int) -> float
    def grant_remaining(self) -> float

def llm_cost_usd(model: str, usage: Usage, prices: PricesCfg) -> float
def llm_worst_case_usd(model: str, est_input_tokens: int, max_tokens: int, prices: PricesCfg) -> float
```

`llm_worst_case_usd` keeps its name but is the reservation **estimate** (`est_input × max(input, cache_write) + max_tokens × output`, per million): the relay ignores `max_output_tokens`, so actual cost can exceed it. `settle` books the actual cost even when it is higher.

Records: partition `budget/{namespace}__{session}` (one row per reservation event). `reserve` returns `None` when the session, kind or month cap would be exceeded; it recomputes totals from the partitions under an `asyncio.Lock` plus an `fcntl` file lock at `{root}/budget/.lock`.

### P2 — records

```python
class RecordStore:
    def __init__(self, cache: ParquetCache, namespace: str) -> None
    def write(self, kind: str, session: date, rows: list[dict[str, Any]], *, dedup_keys: list[str]) -> None
    def read(self, kind: str, session: date) -> pd.DataFrame
    def write_terminal_plan(self, session: date, plan: PlanSlot) -> None   # atomic (tmp + os.replace)
    def read_terminal_plan(self, session: date) -> PlanSlot | None
```

Kinds used: `agent_calls`, `agent_tool_calls`, `agent_reports`, `agent_reviews`, `agent_plans`, `agent_rechecks`, `social_features`, `decision_inputs`. Partition key `{namespace}__{YYYY-MM-DD}` under domain `kind`.

### P2 — decision seam

```python
@dataclass(frozen=True)
class PositionAction:
    ticker: str; action: Literal["hold", "trim", "exit"]; reason: str; run_id: str; session: date

@dataclass(frozen=True)
class PlanSlot:
    source: Literal["factor", "agent"]; session: date; status: str
    score_threshold: float; rows: list[dict[str, Any]]
    position_actions: list[PositionAction] = field(default_factory=list)

@dataclass(frozen=True)
class SourceContext:
    provider: DataProvider; cache: ParquetCache; settings: Settings
    static_tickers: list[str]; book: LifecycleState; equity_usd: float; kill_active: bool

@dataclass(frozen=True)
class SourceOutput:
    source: Literal["factor", "agent"]; status: str
    candidates: pd.DataFrame          # ticker, score, setup_type [, target_weight, run_id, report_id,
                                      #   invalidation_price, horizon_sessions]
    position_actions: dict[str, PositionAction]; held_scores: dict[str, float]
    gate_universe: frozenset[str]; score_threshold: float

class DecisionSource(Protocol):
    async def decide(self, session: date, as_of: datetime, ctx: SourceContext) -> SourceOutput: ...
```

`FactorModelSource()` returns `run_scan`'s frame unchanged, `held_scores` for factor-owned held tickers only, `score_threshold = settings.score.threshold`, `gate_universe = frozenset(static_tickers)`.

### P2 — core changes

- `EntryDecision` gains trailing defaulted fields: `source: str = "factor"`, `run_id: str | None = None`, `report_id: str | None = None`, `invalidation_price: float | None = None`, `horizon_sessions: int | None = None`, `target_weight: float | None = None`.
- `propose_entries(..., agent_max_weight: float | None = None)`: rows carrying a `target_weight` column value are agent rows, sized `min(target_weight, agent_max_weight) * equity`, skip Kelly; non-finite or missing weight → `invalid_size_cap`; label not in `{"CAR","GME","Mixed"}` → `invalid_setup`; every row with non-finite score → `invalid_score`.
- `execution/book.py`: `position_meta_from_decision(decision: EntryDecision, *, qty: int, entry_price: float, entry_commission_per_share: float = 0.0) -> dict[str, Any]` — used by the runner fill and `EntryPath._finish_entry`; sets `meta["source"]`, and for agent decisions `agent_stop_price`, `horizon_sessions`, `run_id`, `report_id`, `agent_trimmed=False`.
- Position meta keys added: `source` (`factor` | `agent` | `adopted`), `agent_stop_price`, `agent_action` (`{"action", "session", "run_id"}`), `agent_trimmed`, `horizon_sessions`, `run_id`, `report_id`, `last_review_session`.
- `execution/agent_meta.py`: `validate_agent_meta(meta: dict[str, Any]) -> list[str]` drops invalid agent keys in place and returns the dropped key names.
- `StopParams` gains `agent_trailing: float`; `MarkSnapshot` gains `fill_on_open: float | None = None` and `MarkSnapshot.at_open(open_price: float, bar: Bar) -> MarkSnapshot`.
- New exit reasons: `agent_invalidation` (price-triggered), `agent_exit`, `agent_trim`, `agent_review_stale`, `no_data`, `manual_flatten`, `reconciled_flat`.
- `EntryPath.plan(now, slot: PlanSlot | None, *, kill_active, kill_reason)` replaces the `candidates` DataFrame argument; it uses `slot.score_threshold` and `settings.agents.max_position_weight`.
- `RuntimeContext.plan_slots: dict[str, PlanSlot]` persisted in the snapshot under `"plan_slots"`; `premarket_verify` (run on trading day `today` ET) reads `plan_slots[settings.decision.source]` and plans from it only if `slot.session == previous_session(today)` and `slot.status == "ok"`; otherwise it plans nothing and logs why.
- `ExitLog(cache: ParquetCache, namespace: str)` with `record(row: dict[str, Any]) -> None` writing `exit_decisions/{namespace}__{session}` using the backtest trade-log columns (`ts, ticker, side, qty, price, reason, score, setup_type, realized, pct_return, partial`) plus `source, run_id`; `read_closed(limit: int, source: str | None = None) -> pd.DataFrame`.
- `DecisionLog.COLUMNS` gains trailing `run_id, conviction, target_weight`.
- `BacktestConfig` gains `source: DecisionSource | None = None` (None → `FactorModelSource()`); the runner takes `score_threshold` and the gate universe from `SourceOutput`.

### P3

- `SocialPost` (pydantic): `post_id: str, platform: Literal["reddit","x"], source: str, parent_id: str | None, created_at: datetime, fetched_at: datetime, fetched_by: str, author_hash: str, title: str | None, text: str, url: str, score: int, num_comments: int`.
- `class SocialSource(Protocol): name: str; async def fetch_posts(self, since: datetime, until: datetime) -> list[SocialPost]`.
- `normalise_ticker(raw: str, *, cashtag: bool, blocklist: frozenset[str]) -> str | None`; `TICKER_RE = re.compile(r"^[A-Z]{1,5}(\.[A-Z])?$")`.
- `SymbolDirectory(cache)`: `refresh(session: date, nasdaq_text: str, other_text: str) -> int`; `as_of(session: date) -> frozenset[str]` (common stocks on NYSE/NASDAQ); `exchange(ticker, session) -> str | None`.
- `SocialArchive(cache)`: `append(session: date, posts: list[SocialPost]) -> int`; `read(since_session: date, until_session: date, *, cutoff: datetime, fetched_by: set[str] | None = {"ingest"}) -> list[SocialPost]`; `for_ticker(ticker: str, until_session: date, cutoff: datetime, limit: int) -> list[SocialPost]` (uses triage labels from `social_labels/{namespace}__{session}` written in P4).
- `XPostsSource(bearer_token, ledger, namespace)`: `search(query: str, session: date, max_reads: int, fetched_by: str) -> list[SocialPost]`.
- `ingest_social(cache, settings, now, *, reddit: SocialSource | None, x: XPostsSource | None, ledger: BudgetLedger) -> SocialIngestReport` with fields `reddit_posts: int, x_posts: int, failures: list[str]`.
- `scheduler.list_job_specs()` entries gain `day_of_week: str` (default `"mon-fri"`); new job ids `social_ingest` (17:30, `mon-sun`), `social_premarket` (07:30), `agent_run` (18:00), `agent_recheck` (07:45) — the last three are wired in P5.

### P4

- `agents/schemas.py` pydantic models (strict, `extra="forbid"`): `PostLabel`, `ShortlistItem(ticker, reason)`, `Evidence` (discriminated union: `MetricEvidence(kind="metric", call_id, field, value: float)`, `PostEvidence(kind="post", post_id)`), `Point(text, evidence: list[Evidence])`, `ResearchReport(report_id, ticker, session, no_trade: bool, setup_type: Literal["CAR","GME","Mixed"] | None, conviction, thesis, bull_points, bear_points, catalysts, invalidation_price, horizon_sessions, evidence)`, `PositionReview(ticker, session, action, conviction, reason, evidence)`, `PlanEntry`, `TradePlan(entries, position_actions)`, `RecheckResult(ticker, decision: Literal["keep","shrink","cancel"], new_weight: float | None, reason)`.
- `run_tool_loop(client: LLMClient, ledger: BudgetLedger, request: LLMRequest, tools: ResearchTools, *, max_tool_calls: int, namespace: str, session: date, records: RecordStore, run_id: str) -> ToolLoopResult` with `ToolLoopResult(output: dict | None, status: Literal["ok","truncated","refused","invalid_output","budget","tool_limit","error"], tool_ledger: ToolLedger)`.
- `ToolLedger`: `entries: dict[str, ToolCallRecord]`; `ToolCallRecord(call_id, name, args: dict, result: dict)`.
- `check_report(report: ResearchReport, ledger: ToolLedger, *, candidate: str, last_close: float, cfg: AgentsCfg, time_stop_days: int) -> EvidenceResult(ok: bool, reason: str | None)`; `check_review(...)` same shape.
- `bind_plan(plan: TradePlan, reports: dict[str, ResearchReport], reviews: dict[str, PositionReview], *, held_agent: set[str], eligible: Callable[[str], bool], last_close: Callable[[str], float], cfg: AgentsCfg, time_stop_days: int) -> BoundPlan(rows: list[dict], position_actions: list[PositionAction], dropped: list[tuple[str, str]])`.
- `apply_recheck_rules(entry_row: dict, result: RecheckResult | None, *, ref_price: float | None, decision_close: float, cfg: RecheckCfg) -> dict | None` (None = cancelled).
- `fill_time_check(row: dict, ref_price: float, decision_close: float, max_gap_up: float) -> str | None` (reason or None) in `agents/recheck.py`, used by `EntryPath.execute_planned` and the runner.
- `AgentSource(client: LLMClient, ledger: BudgetLedger, records: RecordStore, *, mode: Literal["live","sim"], reddit_x: tuple[SocialSource | None, XPostsSource | None], run_id_factory: Callable[[], str])` implements `DecisionSource`; terminal statuses `ok`, `failed:<reason>`, `budget_exhausted`, `killswitch`, `deadline`, `not_run`.

### P5

- `RuntimeContext.agent_run_safe(now)`, `agent_recheck_safe(now)`, `social_ingest_safe(now)`, `social_premarket_safe(now)`.
- Metrics: `sh_llm_spend_usd{period}`, `sh_llm_calls_total{stage,model,status}`, `sh_llm_tokens_total{model,kind}`, `sh_llm_over_reservation_total{stage}`, `sh_x_reads_total`, `sh_agent_run_last_success_timestamp`.
- CLI: `squeeze-hunter agents run --session D` (manual one-off), `squeeze-hunter explain --ticker T --date D` extended.

### P6

- `ReplaySource(records: RecordStore)` implements `DecisionSource`.
- CLI: `squeeze-hunter backtest --source factor|replay --namespace live`, `squeeze-hunter agents simulate --start --end [--anonymize] [--max-usd]`, `agents consistency --session D --runs 3`, `agents compare --start --end`, `agents triage-check --session D --sample 200`.

## Contract amendments (cross-plan check, 2026-12-13)

The phase plans' CONTRACT NOTEs and the cross-plan consistency check changed the contract above as follows. Where this section and the contract above disagree, this section wins.

- **Record kinds.** `RECORD_KINDS` (P2 Task 18) is the single registry: the eight kinds above plus `social_labels` (one row per `platform, post_id, ticker`), `agent_plan_drops`, `agent_runs`, `entry_fills`. `RecordStore.namespace` is public. `exit_decisions` is `ExitLog`'s layout, not a `RecordStore` kind; read it with `cache.read_partition`.
- **Rechecks** are keyed by the **trade** session `next_session(plan_session)` and carry a `plan_session` column; `ReplaySource` filters on it. `agent_reviews` rows carry `evidence_ok` (not `passed`). `decision_close` lives on the plan row.
- **Plan rows.** `PLAN_ROW_COLUMNS` adds the optional `conviction, decision_close, limit_price, rationale, recheck`. `EntryDecision` adds a trailing `limit_price: float | None = None`.
- **Budget.** `BudgetLedger.cfg` is public. `month_spent` counts by each row's `spend_month` (ET month of `clock()` at reserve time), not by session. `estimate_input_tokens` and `settle_cost_usd(request_model, resp, prices, *, reserved_usd)` live only in `budget/ledger.py`; every LLM path uses them. `keep_reserved` after a failed or cancelled call is wrapped in `asyncio.shield`.
- **Config.** `PricesCfg.models: dict[str, ModelPriceCfg]`; `agents.no_data_exit_sessions: 5`; `agents.research.social_lookback_sessions: 7`. `RedditCfg.ticker_blocklist` is owned by P3 (P2 defines the field, empty). No `social.retention` section.
- **Decision seam.** `FactorModelSource(score_threshold: float | None = None, scan=run_scan)`. `bind_plan(...)` adds keyword-only `run_id: str, session: date`. `meta["agent_action"]` may carry `"reason": "agent_review_stale"`.
- **Social.** `SocialArchive.for_ticker(ticker, until_session, cutoff, limit, *, since_session, namespace="live", fetched_by=frozenset({"ingest"}))`. `SocialArchive.read(..., fetched_by: frozenset[str] | None = frozenset({"ingest"}))`. `SocialFetchIncomplete(posts, failures)` carries partial X/Reddit results; callers archive `e.posts`. X queries are built with `cashtag_query(t, use_operator=...)`. `XPostsSource(bearer_token, ledger, namespace, *, price_per_read, author_salt, transport=None, clock=utc_now)`. `ResearchTools` gains `namespace: str = "live"`. `SymbolDirectory.names(session) -> dict[str, str]` (P6 Task 9).
- **Sim.** The sim social cutoff is the scheduled `agent_run` start (18:00 ET), passed to `ResearchTools.cutoff` too. Sim `AgentSource` never mutates `ctx.book`. Sim namespaces always start with `sim-` (including `sim-consistency-*` and `sim-triagecheck-*`).
- **Added tasks.** P4 Task 23 (rescale held agent positions on a split, HIGH alert). P6 Task 14 (backfill static-universe reference snapshots for the simulation window, flagged `backfilled`).

## Provider amendment (2026-12-13)

Owner decision: every agent LLM call uses OpenAI models through an OpenAI-compatible relay (base URL and key from `OPENAI_BASE_URL` / `OPENAI_API_KEY` in the git-ignored `.env`), the Responses API, `store: false`. Claude picked the models: triage `gpt-6-luna`; discovery, research, review, portfolio and recheck `gpt-6.1-sol`. The Anthropic Claude API design (`claude-haiku-5-5`, `claude-opus-5-5`) is superseded. Spec §3, §4, §8, §9, §10, §11, §16 and §17 carry the reasons and the relay probe facts. Where this section and anything above (including the 2026-12-13 contract amendments) disagree, this section wins.

Unchanged: the names `LLMClient`, `LLMRequest`, `LLMResponse`, `Usage`, `FakeLLMClient`, `charged_create`, `settle_cost_usd`, `estimate_input_tokens`, `llm_cost_usd`, `llm_worst_case_usd`, `run_tool_loop`, `structured_call`, `ToolLoopResult` and its statuses; the canonical blocks `text`, `tool_use {id, name, input}` and `tool_result {tool_use_id, content}`; the stage strings; every budget cap.

Changed contract items:

1. **Adapter.** `llm/anthropic_client.py` / `AnthropicLLMClient` is replaced by `llm/openai_client.py` / `OpenAIResponsesClient` (P2 Task 4): `AsyncOpenAI(base_url, api_key, timeout, max_retries=0)`, built only by `OpenAIResponsesClient.from_env(timeout_s=..., verbosity=...)`; the `sdk` field is required (no lazy build from `os.environ`), and `from_env` turns an `ImportError` from the lazy `import openai` into `LLMConfigError("agents.enabled needs the 'agents' extra: uv sync --extra agents")`. An empty `OPENAI_BASE_URL` means `https://api.openai.com/v1`; nothing else changes when the base URL changes. `openai` is imported only inside that module.
2. **Request mapping.** `system` → `instructions` (the carrier the probe found reliable: obeyed, echoed, and it replaces the relay's hidden ~4.1k-token Codex prompt); canonical messages → Responses input items, with assistant turns rebuilt from the `raw` provider items (reasoning `encrypted_content`, `phase` and `call_id` round-trip byte-identical); tools → `{"type": "function", "name", "description", "parameters", "strict": true}`; `output_schema` → `text.format` `{"type": "json_schema", "name": "<stage>_output", "schema", "strict": true}`; `effort` → `reasoning.effort`; `max_tokens` → `max_output_tokens`; always `store: false`, `include: ["reasoning.encrypted_content"]`, `text.verbosity` from YAML, `tool_choice` = `request.tool_choice` (default `"auto"`, `"none"` on the tool-limit turn) when tools are sent.
3. **Response mapping.** `function_call` → `tool_use`; the `phase: final_answer` message (or the last message when no phase is present) → `text`; other messages → `commentary`; reasoning items → `reasoning` (opaque); every block keeps its item under `raw`. Stop reason: `status: incomplete` with `max_output_tokens` → `max_tokens`; `incomplete` with `content_filter` or any `refusal` content part → `refusal`; `status: failed` → `failed` plus an `error` block; a `function_call` present → `tool_use`; `completed` → `end_turn`; any other status (including `incomplete` with a reason other than `max_output_tokens`/`content_filter`) → that status string, which callers treat as `error`. `response.input_transformations` is copied into `LLMResponse.input_transformations` (new defaulted field), recorded on each `agent_calls` row, and a non-empty value logs the warning `llm_reasoning_dropped`. `request_id` comes from `x-request-id`.
4. **`Usage`.** Gains defaulted `reasoning_tokens: int = 0` and `reported: bool = True`. Counts are inclusive totals (OpenAI convention): `input_tokens` includes `cache_read_input_tokens` (`input_tokens_details.cached_tokens`) and `cache_creation_input_tokens` (`input_tokens_details.cache_write_tokens`, 0 when absent); `output_tokens` includes reasoning. The relay's extra `usage.attribution` object is ignored. Missing usage → `Usage(0, 0, reported=False)`.
5. **Cost.** `llm_cost_usd = (max(input − cache_read − cache_write, 0) × input + cache_write × cache_write + cache_read × cache_read + output × output) / 1e6`. `llm_worst_case_usd` is the reservation estimate `(est_input × max(input, cache_write) + max_tokens × output) / 1e6`; the relay can exceed it, and `settle` books the actual cost, logs `budget_settle_above_reservation` and records `over_reservation_usd` in the settle row's detail. `settle_cost_usd` returns `reserved_usd` when `usage.reported` is False; otherwise the dearer of the requested and served model's cost, where a served model missing from the price table is priced at the table's maximum rates and never books less than `reserved_usd` (Phase 2 review I4, 2026-12-13: the relay ignores `max_output_tokens`, so the reservation is no upper bound).
6. **Config.** `AgentsCfg` gains `provider: Literal["openai"] = "openai"` and `client: AgentClientCfg(timeout_s: float = 180.0, verbosity: Literal["low","medium","high"] = "low")`. `AgentModelsCfg` defaults: triage `gpt-6-luna`, the other five `gpt-6.1-sol`. `AgentEffortCfg` (`Literal["low","medium","high","xhigh","max"]`): triage `low`, discovery/research/review/recheck `medium`, portfolio `high`. Every per-stage `max_output_tokens` key is renamed `output_token_ceiling` (triage 8000, discovery 16000, research 16000, review 16000, portfolio 32000, recheck 8000; the portfolio ceiling is 32000 so a failover to the official API, which enforces `max_output_tokens` and counts reasoning tokens, does not truncate the one portfolio call). `ModelPriceCfg(input, output, cache_read, cache_write)` loses `fallback_models`. YAML prices: see Global Constraints.
7. **Secrets and extra.** `.env`: `OPENAI_API_KEY`, `OPENAI_BASE_URL` (no `ANTHROPIC_API_KEY`). Extra `agents = ["openai>=3.68,<4"]` (the SDK's HTTP layer is `httpx2`; the project's `httpx` stays for X).
8. **Errors.** `is_transient_error(e)`: `openai.APITimeoutError`, `openai.APIConnectionError`, `openai.RateLimitError`, `openai.InternalServerError` and any `openai.APIStatusError` with status 408, 409 or ≥ 500 (and 429) are transient, except when `e.code` or `e.type` is `insufficient_quota`, `model_not_found`, `invalid_json_schema`, `unsupported_value`, `invalid_api_key`; every other exception is not. P4's `_is_transient` = that function or `httpx.HTTPError`, `TimeoutError`, `OSError`, `ConnectionError`.
9. **P4.** Thinking-block rules become reasoning/commentary rules: an assistant turn is appended with `resp.content` unchanged, so `raw` reasoning, commentary and function-call items replay verbatim. Only `text` is parsed. `truncated` stays for the official API; the relay never produces it. Reservations use `output_token_ceiling`. Every prompt states explicit word limits for its free-text fields. The "server-side fallback" failure mode becomes "served model missing from the price table" (`test_served_model_missing_from_price_table_is_charged_worst_case`). Test fixtures use `gpt-*` ids and `call_*` tool ids.
10. **P5.** Metric `sh_llm_over_reservation_total{stage}` added (counted by `WatchedBudgetLedger.settle` for `llm` settles above their reservation); `sh_llm_tokens_total` kinds `input, cache_read, cache_write, output, reasoning`. `build_live_agent_stack` builds `MeteredLLMClient(OpenAIResponsesClient.from_env(...))`; a missing `OPENAI_API_KEY` or a missing `agents` extra (`LLMConfigError` from `from_env`) is an `AgentStackConfigError` at startup; `shutdown()` closes the client.
11. **P6.** The anonymizer never touches `reasoning` blocks or any `raw` item; `commentary` text goes through the forward and reverse mapping like `text`. `agents.simulation.training_cutoff: {gpt-6.1-sol: 2026-04-30, gpt-6-luna: 2026-05-18}`; the July–November 2026 simulation is after both. The triage check compares `gpt-6-luna` with `gpt-6.1-sol` (namespaces `sim-triagecheck-{run_id}-triage` / `-research`).
12. **Tool-limit turn (P2/P4).** `LLMRequest.tool_choice: Literal["auto","none"] = "auto"` (see the dataclass above); `build_params` maps it when tools are sent; `run_tool_loop` sends `"none"` on the call after `max_tool_calls` is reached (P4 Task 9 test `test_tool_limit_turn_sends_tool_choice_none`).
13. **Portfolio hold (P4).** `structured_call(..., *, reservation: Reservation | None = None)` and `_call_once` take a keyword-only `reservation`: when given, they skip `reserve` and settle against that hold. Task 21 reserves the hold (estimate built with the committed reviews and closed-trade rows) before research and passes it to the portfolio call instead of releasing it and reserving again (`test_research_overshoot_does_not_starve_the_portfolio_call`).
14. **Strict-schema const (P4).** `api_schema` rewrites `const: v` to `enum: [v]` (the shape probed in strict mode); `const` is in `_FORBIDDEN` in `test_api_schema_uses_only_structured_output_keywords`.
15. **Test isolation (P2/P6).** `tests/conftest.py` gets an autouse fixture that deletes `OPENAI_API_KEY` and `OPENAI_BASE_URL` and makes `squeeze_hunter.cli._load_dotenv` a no-op; P6's `no_network` is autouse for `tests/llm`, `tests/agents` and `tests/evaluation`. Stage requests spell out `model`, `effort` and `max_tokens` from config in every P4 stage task (one request-shape assertion per stage).
