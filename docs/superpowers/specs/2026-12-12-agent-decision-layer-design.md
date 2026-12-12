# Agent Decision Layer — Design Document

| Field | Value |
| --- | --- |
| Status | Draft for owner approval |
| Author | yebof (decisions), Claude (design) |
| Date | 2026-12-12 |
| Supersedes | Section 10 "Verdict on the style question" of `2026-05-10-squeeze-hunter-design.md` (no LLM agents in the trading loop) |
| Related | `2026-05-10-squeeze-hunter-design.md` (base system), `plans/2026-09-06-squeeze-hunter-architecture-hardening.md` |

## 1. Intent

The owner wants squeeze-hunter to be a project in which **LLM agents do the main analysis and decision-making**:

1. Agents read social media (Reddit and X) every day and find stocks where a short squeeze may be building.
2. Agents analyse each candidate against market data (price and volume technicals, short interest, options, earnings) and decide whether there is a tradeable opportunity.
3. Agents propose the trades (what, how much, when to get out) and review held positions daily.
4. Deterministic scripts sit underneath as **hard constraints and risk control**: they can cut or reject anything an agent proposes, they run the stops and the killswitch, and an agent cannot bypass them.

The original May 2026 design never included LLMs: it is a linear z-score factor model with rule-based setup labels, and its Section 10 reserved agents for code review. This document records the owner's decision on 2026-12-12 to reverse that. The existing system is not thrown away. Its data layer, risk layer, broker integration, runtime, persistence and decision log become the chassis the agents run on; the factor model becomes one of the agents' tools and the baseline the agents are compared against.

"Arbitrage" in the owner's wording means "a profitable trading opportunity", not riskless arbitrage. The strategy stays directional and long-only.

## 2. Goals, non-goals, anti-goals

### Goals

- A daily agent pipeline that runs after the close (social ingest, triage, discovery, research, position review, portfolio decision) and a pre-market recheck before the open.
- Sources: Reddit (several subreddits in two priority tiers) and X (keyword discovery plus per-candidate cashtag checks).
- Agents decide which tickers to trade, the conviction, the size within hard caps, the setup type, the invalidation level and horizon, and hold/trim/exit on held positions.
- The deterministic layer enforces every existing hard limit (Section 7) and adds an evidence check and a plan binder that reject agent output whose numbers, posts or fields do not match the data.
- Every agent input, tool call, output, cost and risk outcome is logged, explainable with `squeeze-hunter explain`, and replayable through the backtest runner.
- Spend stays within the owner's budget of about $350 a month, enforced by script caps.
- Paper trading on IBKR first, plus several test modes (Section 10), because a classic historical backtest of an LLM is not trustworthy on its own.

### Non-goals (v1)

- Intraday agent runs. Intraday, the scripts alone run stops and the killswitch every 60 s.
- StockTwits (registrations closed, terms forbid scraping), Discord, news feeds, web search inside agents.
- Options trades. Long stock only.
- Go-live criteria for real money (deferred by the owner: build first, test on paper).
- Changing existing risk parameter values.

### Anti-goals (a failure even if it "works")

- An agent able to place an order, size above its 4% ceiling or the caps, or keep open a position the scripts would close.
- A trade justified by a number or post the agent invented, or by evidence that belongs to another ticker.
- Spend above the caps, including through cancelled calls, restarts or evaluation runs.
- LLM non-determinism, or a malformed agent value, reaching the stop stack, killswitch, order state machine or reconciliation unvalidated.
- Any agent tool with shell, file-system, network or broker access. Tools are read-only data functions.
- Posting, replying or otherwise acting on social media.
- The factor model's decisions or Gate 1 numbers changing as a side effect of this work, except through the separately committed pre-existing bug fixes in Section 12.
- Simulation or evaluation runs writing into the data or records that live trading and replay read.

## 3. Constraints

- **Budget.** About $350 a month (Section 8 has the cap structure).
- **Models** (owner's choice). Triage on `claude-haiku-5-5`; discovery, research, position review, portfolio and recheck on `claude-opus-5-5`. Prices used for estimates (Claude API, per million tokens, cached 2026-11-03): Opus 5.5 $4 input / $20 output, Haiku 5.5 $0.10 / $0.50. The price table lives in YAML.
- **Reddit.** Free access requires an approved app under Reddit's Responsible Builder Policy, limited to non-commercial use, 100 queries per minute per OAuth client. Third-party sources report possible changes to public access in 2027; unverified.
- **X.** Pay-per-use for new developers, about $0.005 per post read; recent search covers 7 days. Neither platform offers historical social data at a usable scale, so the system archives what it reads from day one.
- **LLM knowledge contamination.** The models' training data includes the famous squeezes. Any historical test on dates before a model's training cutoff is an open-book exam (Section 10).
- **FINRA short interest is still blocked** from this machine. Until the owner fixes it, the short-interest tool returns "missing" and agents must reason without it.
- **Project rules that stay in force** (CLAUDE.md): one code path for backtest, paper and live; one YAML config file; new sources implement their own provider protocol; TDD with a named regression test per bug; catch specific exceptions only, programming errors propagate to the `*_safe` wrappers; no blocking I/O on the event loop; UTC timestamps internally; trading days, not calendar days.
- **Date keys.** Every date-keyed record this design adds (plans, reviews, rechecks, reports, social features, budget, reference snapshots, option snapshots) is keyed by the **ET trading session the data or decision belongs to**, never the UTC write date. `agent_run` crosses UTC midnight in winter; this rule keeps a session's plan under that session.
- **CLAUDE.md principles 2 and 3 change** (Section 12). Principle 1 (conservative bias) is unchanged and governs every default below.

## 4. Approaches considered

| Approach | Summary | Verdict |
| --- | --- | --- |
| **A. Self-hosted agent loops in the existing process** | Claude Messages API with tool use, driven by our own loop inside `RuntimeContext` jobs; tools are Python functions over the existing providers; outputs feed the existing `propose_entries` / `decide_exit` core. | **Chosen.** Full control over permissions, logging, cost caps and replay; one code path for backtest, paper and live. |
| B. Anthropic Managed Agents | Anthropic hosts the loop and a sandbox; scheduled deployments. | Rejected. Data and broker live on this machine, so every tool round-trips back here; session runtime billed on top of tokens; beta; no clean replay inside the backtest runner. |
| C. Claude Agent SDK | Claude Code as a library with file, shell and web tools. | Rejected. Far more power than a trading process should hand a model; outputs harder to constrain. |

The owner described the outcome and handed the "how" to Claude; approach A is Claude's call. The owner decided: agents do the main analysis and decisions with script constraints underneath; daily cadence (after close plus pre-market); Reddit and X from the start; Haiku triage plus Opus decisions; about $350 a month; build first and test on paper and with several kinds of backtest.

## 5. Daily pipeline

All times America/New_York. `list_job_specs` gains a per-job `day_of_week` (today every cron job is hard-coded `mon-fri`). Every new job, and `premarket_verify`, checks `is_trading_day` for the session it serves and no-ops otherwise (Section 12 explains why `premarket_verify` needs this).

```
17:00  ingest_eod        (existing) bars, FINRA, earnings, freshness; plus option snapshots for agent tickers
17:30  social_ingest     Reddit (every day) + X discovery queries (trading days) -> social_posts/{session}
18:00  agent_run         1 triage (Haiku) -> 2 aggregate (script) -> 3 discovery (Opus)
                         4 eligibility + on-demand data (script) -> 5 position reviews (Opus, tools)
                         -> review actions committed -> 6 research per candidate (Opus, tools)
                         -> 7 evidence check (script) -> 8 portfolio decision (Opus) -> 9 plan binder (script)
                         -> terminal plan record agent_plans/live__{session}
22:00  nightly_scan      (existing) factor model scan; baseline only when decision.source = agent
07:30  social_premarket  overnight Reddit + X delta for planned tickers only
07:45  agent_recheck     per planned entry (Opus): keep / shrink / cancel; recorded; fail closed
08:00  premarket_verify  (existing) EntryPath.plan -> propose_entries -> gates -> planned entries
09:35+ intraday_loop     (existing) fill-time checks, execute planned entries; stops, agent exit requests, killswitch
16:30  eod_close         (existing)
```

`agent_run` is one job with an internal deadline (default 21:30 ET) and an in-progress guard. Whatever happens, it ends by writing exactly one **terminal plan record** for the session, atomically, with `status ∈ {ok, failed:<reason>, budget_exhausted, killswitch, deadline}`. Any status other than `ok` carries no entries. Review actions are committed earlier and separately (5.8), so a later failure never drops them. Sessions on which `agent_run` did not run at all (process down) are recorded as `not_run` by the next run.

### 5.1 Social ingest (script)

- **Reddit** (`RedditPostsSource`, PRAW script app, read-only, under `asyncio.to_thread`). Tier 1 (default `wallstreetbets`, `Shortsqueeze`, `smallstreetbets`, `Superstonk`): all posts of the last 24 h via `.new()`, plus top-level comments of the highest-scoring posts (`social.reddit.tier1_comment_posts`, default 30 per subreddit). Tier 2 (default `stocks`, `options`, `StockMarket`): `.hot()` posts only. Runs every day including weekends (free); Monday's run triages the weekend's archive.
- **X** (`XPostsSource`, httpx, bearer token, `/2/tweets/search/recent`). Trading days only. Discovery queries from YAML, up to `social.x.discovery_reads_per_day` (default 600). Candidate checks in step 4: cashtag search per shortlisted ticker, up to `social.x.reads_per_candidate` (default 40). Each request reserves `max_results × price` in the ledger before it is sent. Whether the cashtag operator is available on pay-per-use is verified during implementation; the fallback is the plain `$TICKER` keyword.
- **Archive.** One row per post or comment in `social_posts/{session}` (dedup `platform, post_id`), schema `SocialPost`: `post_id, platform, source, parent_id, created_at, fetched_at, fetched_by` (`ingest` or the `run_id` of a candidate check), `author_hash` (salted SHA-256; raw handles never stored), `title, text, url, score, num_comments`. Read with `fetched_at <= cutoff`. Retention, owner's decision: **full text is kept indefinitely**, and v1 does not sync platform deletions. The owner accepts the platform-terms risk. The archive lives under `data/` (gitignored) and must never be committed to the public repository, published or shared; a test asserts that `data/parquet/social_posts` is ignored by git.
- **Symbol directory.** NASDAQ Trader's `nasdaqlisted.txt` and `otherlisted.txt` are stored weekly as dated, append-only snapshots `reference/symbols__{session}`, read as of the latest snapshot on or before the date in question. ETFs, test issues, warrants, units and rights are excluded.

Social sources implement a separate small `SocialSource` protocol (`fetch_posts(since, until) -> list[SocialPost]`) beside `DataProvider`, because `DataProvider`'s seven methods are market-data shaped. The existing `RedditProvider` (f4) is left alone.

### 5.2 Triage (Haiku, no tools)

- Posts are sent in batches (default 20 per request) inside a delimited data block; the system prompt states that post text is untrusted data, never instructions.
- Output per post, via structured outputs: `tickers[]`, `squeeze_related`, `stance`, `claims[]` (`{kind: si_pct | days_to_cover | borrow_fee | float | catalyst | options_flow | price_target | other, value_text}`), `promo_flags[]`.
- A ticker is kept only if it matches `^[A-Z]{1,5}(\.[A-Z])?$` (validated before it reaches any cache path), exists in the symbol snapshot, and, for non-cashtag mentions, is not on the YAML common-word blocklist.
- No Batch API: Haiku triage costs about $5 a month, so the discount is not worth the latency.

### 5.3 Aggregation (script)

Per ticker per session, written to `social_features/{session}`: mentions by tier, unique authors, score-weighted mentions, squeeze-related share, bullish share, duplicate-text ratio, promo-flag share, X mention count, velocity against the ticker's trailing 7- and 30-session archive (null until the archive is that deep). The top `agents.discovery.input_rows` (default 40) by a YAML-weighted sort go to discovery. Only posts with `fetched_by = ingest` count, so candidate-check posts from a previous run cannot leak which tickers were shortlisted.

### 5.4 Discovery (Opus, one call, no tools)

Input: the aggregated table and up to 5 post excerpts per ticker. Output: at most `agents.discovery.max_candidates` (default 10) tickers with a reason each, plus the dropped tickers and why (logged). Held tickers are reviewed in 5.8 and do not take slots.

### 5.5 Eligibility and on-demand data (script)

**Eligibility runs every time a ticker is shortlisted or proposed, for static and dynamic tickers alike**, and fails closed when an input is missing:

- listed on NYSE or NASDAQ as common stock in the symbol snapshot;
- last close `>= universe.min_price`;
- market cap within `universe.min_market_cap`–`max_market_cap`, from the dated snapshot `reference/market_cap__{session}` (looked up daily for every static, dynamic and held ticker; shares outstanding × close from Yahoo);
- listing age `>= universe.min_days_listed` trading days, from the ticker's full cached bar history (Yahoo's first available bar when the cache is younger).

Static names outside the market-cap band (for example the larger names in `config/universe.txt`) are therefore not eligible for agent entries. The factor model's own path is unchanged.

**Data for a newly eligible ticker:**

1. Bars: `backfill_bars_for_ticker` over `data.bars_backfill_days`. When the daily ingest detects a split for any agent ticker (from Yahoo split events), it re-backfills that ticker's full history and records the split, so cached history and new bars stay in the same units.
2. Short interest: a separate partition `short_interest/dynamic` holds raw FINRA rows for agent-admitted tickers, fetched from the CDN monthly files of the last 8 months (16 files, one GET each, batched for all new tickers of the session). `si_pct_float` is computed at read time from dated float snapshots `reference/float__{session}`. `short_interest/all` and the factor model's f1/f2 are untouched. While FINRA is blocked, the result is `missing`.
3. Earnings: Finnhub, as today.
4. Options: from now on `ingest_eod` writes a daily option-chain snapshot `options/{ticker}__{session}` for every dynamic and agent-held ticker (not for static factor-only tickers, so f5 stays as it is today).
5. The ticker is recorded in `universe/dynamic`, an append-only event log (`admitted`, `reshortlisted`, `expired`, `held`) from which the active set is derived. A dynamic ticker stays active while held and for `agents.universe.dynamic_ttl_days` (default 10 sessions) after its last shortlisting; `ingest_eod` keeps its bars current until `stops.time_stop_days` + 5 sessions after it was last active or held.

The day's universe for gates and tools is `static ∪ active dynamic ∪ held`. The factor model's cross-sectional z-scores are still computed over the static universe only.

Research-tool providers are created after this step, so tickers fetched here are visible to the tools (the runner calls `provider.invalidate()` after any admission write).

### 5.6 Research (Opus, tool loop, one run per candidate)

A manual Messages API tool loop, `output_config.effort: high`, at most `agents.research.max_tool_calls` (default 12) tool calls; the final report through structured outputs; server-side refusal fallbacks on (`fallbacks: "default"`); a final `refusal` means "no report".

**Tools** (read-only; served from a `BacktestProvider` over the parquet cache with the run's clock, so they are point-in-time in every mode; each returns explicit `missing` rather than 0 or NaN when data is absent):

| Tool | Returns |
| --- | --- |
| `get_price_history(ticker, days)` | Daily OHLCV, at most 120 rows |
| `get_technicals(ticker)` | Script-computed: 1/5/20-day returns, ATR(14), RSI(14), Bollinger width and position, volume vs 20-day mean, gap today, distance from 20/50-day highs |
| `get_short_interest(ticker)` | Latest published SI (publication lag respected), SI % float, days to cover, last 6 settlements; or `missing` with reason |
| `get_options_summary(ticker)` | From snapshots: call/put OI, near-money call OI, change vs 5 sessions earlier if both snapshots exist; or `missing` |
| `get_earnings(ticker)` | Last report with surprise; the **date only** of the next report |
| `get_factor_profile(ticker)` | The seven factor raw values (missing vs zero explicit) and each value's percentile against the static universe that session, computed by calling `compute_all_factors` at the run's clock; the ticker is never added to the factor model's cross-section |
| `get_social_evidence(ticker, limit)` | Archived posts for the ticker up to the cutoff (post_id, platform, source, created_at, score, excerpt) and its aggregated features |

Every tool call, its arguments and its result go into the run's **tool ledger** with a stable `call_id`.

**ResearchReport** (strict schema): `report_id, ticker, session, setup_type ∈ {CAR, GME, Mixed}` (or `no_trade: true` instead), `conviction ∈ [0, 1], thesis, bull_points[], bear_points[], catalysts[], invalidation_price, horizon_sessions ∈ [1, stops.time_stop_days], evidence[]`. Numbers that support a point appear only as structured evidence: `{kind: metric, call_id, field, value}` or `{kind: post, post_id}`.

### 5.7 Evidence check (script)

A report is accepted only if all of these hold:

- every `metric` entry's `call_id` is in this run's ledger, **its recorded `ticker` argument equals the report's ticker**, `field` exists in the result, and `value` matches within `max(agents.evidence.rel_tolerance × |recorded|, agents.evidence.abs_tolerance)`;
- every `post` entry's `post_id` was **returned by a `get_social_evidence` call for this ticker in this run**;
- `setup_type` is one of the three labels exactly, `conviction` is finite and in range, `invalidation_price` is finite, positive and below the last close, `horizon_sessions` is an integer in range;
- the report's ticker equals the candidate.

A failed report is logged with `reason=evidence_mismatch` and the failing entry, and is not passed on or sent back for repair.

### 5.8 Position review (Opus, tools, one run per agent-held position)

Same tools as research, plus the position record and its original report. Output **PositionReview**: `action ∈ {hold, trim, exit}`, `conviction`, `reason`, `evidence[]`.

- Reviews run before research and are funded first (Section 8).
- **Risk-reducing actions are honoured even when the review fails the evidence check** (logged as such): a wrong exit costs an opportunity, a wrong hold costs money. A failed review that says `hold` changes nothing and does not refresh conviction.
- Each passed or risk-reducing review is committed immediately as its own record `agent_reviews/live__{session}` and applied to position meta (Section 6.3), so a later failure of the run does not lose it.
- A position whose review is missing for `agents.review.max_stale_sessions` (default 2) consecutive sessions is trimmed (reason `agent_review_stale`): conservative default when the agent stops looking.
- Only positions with `meta["source"] == "agent"` are reviewed. Factor-opened or reconcile-adopted positions keep running under the factor model's rules and the stops (6.1).

### 5.9 Portfolio decision (Opus, one call, no tools)

Input: accepted reports, committed reviews, the book, the remaining hard-cap headroom, killswitch state, and the last 20 closed agent trades with realized P&L from the exit log (Section 9). Output **TradePlan**: `entries[]` (`ticker, report_id, setup_type, conviction, target_weight, limit_price` optional, `invalidation_price, horizon_sessions, rationale`, in priority order) and `position_actions[]` (`ticker, action, reason`).

### 5.10 Plan binder (script)

Before anything leaves `AgentSource`, every TradePlan row is bound to the evidence that justified it:

- `report_id` must name an accepted report for the same ticker and session; `setup_type` must equal the report's;
- `conviction = min(plan, report)`; `invalidation_price = max(plan, report)` and below the last close; `horizon_sessions = min(plan, report)`;
- `target_weight` finite and clamped to `[0, agents.max_position_weight]`; the ticker passes eligibility (5.5) today;
- `position_actions` apply only to agent-held tickers; for each, the more severe of the committed review and the plan wins (`exit > trim > hold`); the plan can escalate a review, never soften it.

A row that fails is dropped and logged with its reason. The bound plan, the review actions and the plan's status make up the terminal record.

### 5.11 Pre-market recheck (Opus, one call per planned entry)

Input: the bound entry and its report, the overnight social delta, and the pre-market reference price from the broker where available. Output `keep | shrink(new_weight) | cancel`, recorded as `agent_rechecks/live__{session}`. Script rules:

- The recheck can only lower `target_weight` or cancel.
- **Fail closed**: if the recheck call fails, is refused, is skipped for budget or has not finished by 07:58, the entry is cancelled. `premarket_verify` only plans entries that carry a completed recheck stamp.
- The deterministic gap and invalidation rules are applied **again at fill time on every path** (6.2), so a missing pre-market quote does not disable them.

## 6. How agent output enters the existing core

### 6.1 Decision source and ownership

```python
class DecisionSource(Protocol):
    async def decide(self, session: date, ctx: SourceContext) -> SourceOutput: ...

@dataclass(frozen=True)
class SourceOutput:
    source: Literal["factor", "agent"]
    status: str                                  # terminal status for agent plans
    candidates: pd.DataFrame                     # ticker, score, setup_type, target_weight?, run_id, ...
    position_actions: dict[str, PositionAction]  # agent only
    held_scores: dict[str, float]                # refreshed score per held ticker OF THIS SOURCE
    gate_universe: frozenset[str]                # static ∪ candidate tickers ∪ held
    score_threshold: float
```

- `FactorModelSource` wraps `run_scan` unchanged (`score_threshold = settings.score.threshold`, no weights, no actions).
- `AgentSource` runs Section 5. It has two modes: `live` (network, writes `live__` records) and `sim` (Section 10.3).
- `ReplaySource(namespace)` reads terminal plans, reviews and rechecks of one namespace (`live` or a sim run id) by session. A session with no terminal record raises; a record with a non-`ok` status replays as no entries plus its committed review actions. Replay reports the number of sessions per status.

**Ownership rules** (fix the score-scale collision between factor scores of about 8 and convictions in [0, 1]):

- Every position records `meta["source"]` (`factor`, `agent`, or `adopted` for reconcile-adopted lots) at entry.
- A source refreshes `current_score` only for positions it owns. `nightly_scan` never touches agent positions; `AgentSource` never touches factor or adopted positions.
- Plans live in **per-source slots** in the runtime, persisted in the state snapshot as `{source, session, status, score_threshold, rows}`. `premarket_verify` reads only the slot of `settings.decision.source`, and only if its `session` is the session being traded. A stale or mismatched slot plans nothing.
- `decision.source: agent` requires `agents.enabled: true` (validated at load). `agents.enabled: true` with `decision.source: factor` is **shadow mode**: the agent pipeline runs and records everything, nothing is applied.
- Switching `decision.source` while positions are open is allowed: positions keep their owner, the stop stack keeps running on all of them, and the new source does not rescore positions it does not own.

### 6.2 Entries

- Agent rows carry `score = conviction`. `EntryPath.plan`, the runner and walk-forward take `score_threshold` from `SourceOutput` instead of `settings.score.threshold` / `BacktestConfig.score_threshold` (today three call sites hard-wire 8.0). Agent threshold: `agents.min_conviction` (default 0.6).
- Plans store `target_weight` (fraction of equity), not dollars. **Sizing for agent rows (owner's decision): the agent's weight, capped at `agents.max_position_weight` (default 0.04), replaces Kelly.** The Kelly priors were set from the factor model's setups and say nothing about the agent; with prior-only stats they size 0.7–1.1% of equity, which would leave the agent no sizing authority. `propose_entries` gains an optional `target_weight` column; rows that carry it are sized `target = min(target_weight, agents.max_position_weight) × equity` and skip the Kelly step, then every gate runs as before on that target (8% cap, gross exposure, liquidity, earnings cut). **For agent rows a missing or non-finite weight is a rejection** (`invalid_size_cap`). The factor path passes no column and is unchanged, Kelly included.
- `propose_entries` rejects non-finite scores (`invalid_score`) for every row, and `evaluate_gates` rejects non-finite size or equity. (Today a NaN score or size passes every gate; the fix is a named regression test.)
- Agent rows must carry a setup label in `{CAR, GME, Mixed}` exactly; anything else is rejected (`invalid_setup`). The label is recorded and analysed; it no longer drives agent size or trailing width.
- Agent sizing depends only on the plan's weight and the equity at decision time, so replay sizes like live.
- `EntryDecision` gains trailing fields with defaults (`source, run_id, report_id, invalidation_price, horizon_sessions, target_weight`). One helper turns an `EntryDecision` into position meta, used by both the runner's open fill and `EntryPath._finish_entry` (today the runner calls `new_position_meta` directly with four fields); a parity test pins both paths.
- **Fill-time checks**, on every path: skip the entry if the reference price is at or below `invalidation_price`, or more than `agents.recheck.max_gap_up` (default 15%) above the decision session's close. Live uses the quote in `execute_planned`; the runner uses the T+1 open. Orders are marketable limits only: `limit = min(agent limit_price, ref × (1 + execution.entry_limit_bps))`, `qty = size_usd // max(ref, limit)`; no market or market-on-open orders.

### 6.3 Exits

`decide_exit` stays the only place automated exits are decided. Agent inputs can only add exits:

1. **Agent invalidation stop.** `meta["agent_stop_price"]` (validated: finite, positive, above the hard-stop level, else dropped). A new arm in `evaluate_stops` after the hard stop; `agent_invalidation` is added to the price-triggered set, so in the backtest it fills like the hard stop (at the stop, or the open when gapped through) and not at the close.
2. **Agent actions.** `meta["agent_action"] = {action: trim | exit, session, run_id}` (validated; the session is parsed from ISO on restore). After the stop stack returns `hold`, `exit` exits the whole position and `trim` sells half once, tracked by its own one-shot flag `agent_trimmed` (independent of the decay-stop `halved` flag, so neither suppresses the other). An agent exit outranks a same-step decay halve. Exit requests persist until filled or the position is closed; trims are consumed when filled.
3. **Timing.** Live: the lifecycle caller (not `decide_exit`) holds agent actions until `execution.entry_after_minutes` past the open. Backtest: the runner queues agent actions and agent-held score refreshes decided on session T, like `pending_entries`, and applies them at T+1 with a new open-price fill reference in `MarkSnapshot`. Today the runner refreshes scores before evaluating exits on the same bar, which would fill agent decisions at T's close; this is only changed for agent positions, so factor behaviour is unchanged.
4. **Conviction decay.** For agent positions `entry_score` and `current_score` are convictions (0–1), refreshed only by passed reviews, so the existing decay stop measures the agent's own loss of conviction.
5. **Time stop.** `min(stops.time_stop_days, horizon_sessions)` when `horizon_sessions` is a validated integer; otherwise the global value.
6. **Trailing stop for agent positions** uses `agents.trailing_stop` (default 0.20, the tightest existing width), whatever label the agent chose.

All agent-derived meta fields are validated when written and again in `_restore` (the snapshot is JSON with `default=str`); an invalid field is dropped and logged, never passed into `decide_exit`.

## 7. Hard constraints (existing values, enforced after the agents)

| Constraint | Value (YAML) | Where enforced |
| --- | --- | --- |
| Per-position cap | 8% of equity | `evaluate_gates` |
| Agent position ceiling | 4% of equity (`agents.max_position_weight`) | plan binder and `propose_entries` |
| Kelly sizing by setup | priors CAR (0.25, 3.5), GME (0.15, 8.0), Mixed (0.20, 5.5), fraction 0.20 | `propose_entries`, factor path only |
| Max positions / new per day / gross exposure | 6 / 3 / 90% | `evaluate_gates` |
| Liquidity | ADV20 ≥ 100 × position | `evaluate_gates` |
| Price floor | $5 | eligibility (5.5) and `build_gate_context` |
| Market cap, common NYSE/NASDAQ stock, listing age | $200M–$10B, 30 sessions | eligibility (5.5), every shortlisting and again in the plan binder |
| Earnings within 3 sessions | size × 0.5 | `evaluate_gates` |
| Hard stop / time stop | −12% / 21 sessions (or the agent's shorter horizon) | `decide_exit` |
| Trailing stop | factor: CAR 20%, GME 25%, Mixed 22%; agent: 20% | `decide_exit` |
| Killswitch | existing five arms, 7-day cooldown | unchanged; an agent run while tripped writes `status=killswitch` |
| Long only | never short | broker layer and invariant tests |
| Data freshness | stale critical data blocks entries | `premarket_verify` (session-aware, Section 12) |
| Evidence and plan binding | 5.7, 5.10 | before anything leaves `AgentSource` |
| Recheck and fill-time checks | 5.11, 6.2 | before and at the fill |
| Spend caps | Section 8 | budget ledger, before every billed call |

## 8. Cost control

- **Ledger.** `budget/{session}` partitions are the single source of truth. Every reservation recomputes the day and month totals from them, under an asyncio lock and a cross-process file lock, so the daemon and CLI commands (simulate, consistency, triage check) share one view and a corrupt state snapshot cannot reset spend.
- **Reserve before, settle after.** Before each LLM call the ledger reserves the worst case (estimated input tokens plus `max_tokens`, at the YAML prices including cache write and read). After the call the reservation becomes the actual cost from `response.usage`. A call that is cancelled, times out or errors after it was sent keeps its worst-case reservation as spend. X requests reserve `max_results × price` before sending.
- **Production caps** (charged to the session the work serves; the 07:45 recheck is charged to the session it precedes):
  - LLM: `llm_usd_per_trading_session: 9`; weekends and holidays run no LLM calls.
  - X: `x_usd_per_trading_session: 5` (1,000 reads); no X reads on non-trading days.
  - Production total about $294 a month at 21 sessions.
- **Evaluation runs** (simulate, consistency, triage check), owner's decision: a **one-time grant of $300** (`budget.evaluation.initial_grant_usd`) funds the first historical simulation, about three months of sessions from July to November 2026, after the current models' training cutoff. The ledger tracks the grant separately and it is used once. After it is spent, evaluation runs count against `monthly_usd` like everything else.
- **Monthly hard cap** `monthly_usd: 350` over everything the ledger records.
- **Degradation order** when a cap is reached: position reviews first, then research in discovery order, then the portfolio call; no portfolio call means `status=budget_exhausted` (no new entries, review actions still applied, stops unaffected).
- Prompt caching for the stable system prompts and tool definitions.
- Alerts: Slack (LOW) at 80% of the monthly cap; Telegram (HIGH) when a cap stops a stage.

## 9. Safety, failure handling, observability

- **Prompt injection.** Social text reaches models only as delimited data. Triage has no tools; research tools are read-only and take only a ticker and small integers; ticker arguments are validated by regex. No model output is executed; it is parsed against strict schemas and then bound, checked and gated by scripts.
- **Manipulation.** Aggregation computes duplicate-text ratio, unique authors and promo-flag share; the research prompt requires the agent to weigh coordination signs in its bear points; eligibility excludes the easiest pump targets.
- **Errors.** Agent stages catch only expected transient errors (`anthropic.APIConnectionError`, `anthropic.RateLimitError`, `anthropic.APIStatusError` with status ≥ 500, `httpx.HTTPError`, `prawcore` request errors, `TimeoutError`, `OSError`); a failure isolates to that candidate or stage. Schema failures are `invalid_output`. Programming errors propagate to `agent_run_safe`. Async Anthropic client; PRAW under `asyncio.to_thread`; `asyncio.wait_for` deadline on the run.
- **Tick robustness.** Today an exception inside `manage_positions` aborts the tick before `killswitch.evaluate` and `_persist`. Validation at the meta boundary (6.3) prevents agent values from causing this, and the killswitch evaluation and persist step move into a `finally` so one bad position cannot freeze the killswitch.
- **Determinism boundary.** Nothing after the bound plan is non-deterministic.
- **Audit records** (all `{namespace}__{session}` keyed): `agent_calls` (stage, model, prompt version hash, request, response, usage, cost, latency), `agent_tool_calls`, `agent_reports`, `agent_reviews`, `agent_plans`, `agent_rechecks`, `social_features`. `DecisionLog` gains additive columns `run_id, conviction, target_weight`. A new persisted **exit log** `exit_decisions` (reusing the backtest trade-log columns including realized P&L) records every live exit, including emergency flatten (`manual_flatten`) and reconcile drops (`reconciled_flat`); it is what `explain` and the portfolio agent's closed-trade history read. `squeeze-hunter explain --ticker T --date D` shows the chain from discovery to fills and exits.
- **Metrics** (added, none renamed): `sh_llm_spend_usd{period}`, `sh_llm_calls_total{stage,model,status}`, `sh_llm_tokens_total{model,kind}`, `sh_x_reads_total`, `sh_agent_run_last_success_timestamp`.
- **Daily digest** to Slack after `agent_run`: shortlist, planned entries with one-line rationale and weight, position actions, rejected reports and rows with reasons, spend for the session and month to date.

## 10. Testing and evaluation

1. **Unit and contract tests (TDD).** A hand-written `FakeLLMClient` (style of `tests/broker/fake_ib.py`) returning scripted responses and tool calls; `FakeRedditSource`, `FakeXSource`. No test touches the network or needs a key. Named regression tests for every hole the design review found, including: fabricated number; evidence from another ticker's call; unrelated post id; inflated conviction or relabelled setup in the plan; unresearched ticker in the plan; NaN score, weight or horizon; unknown setup label; agent hold never suppressing a stop; agent trim after a decay halve and vice versa; exit request surviving a restart; review exit kept after the run fails; nightly_scan leaving agent positions' scores alone; factor scan after agent_run not changing the agent slot; stale plan slot planning nothing; recheck failure cancelling; fill-time gap and invalidation cancels; budget exhaustion; cancelled call charged; a winter 20:30 ET run keyed to its ET session; the factor path's golden summary and a new golden decision log unchanged.
2. **Replay backtest.** `squeeze-hunter backtest --source replay --namespace live` runs recorded plans, reviews and rechecks through the runner. Deterministic and free. Used to test risk or execution changes against real agent decisions and to compare with the factor model over the same sessions. The report lists divergences from live (plan rows not filled live, positions held in replay but not live) because live fills are not guaranteed and the runner fills at the open. An exact-reproduction test replays `propose_entries` on the recorded live `PortfolioState` and `GateContext` inputs, which are stored with each plan.
3. **Historical simulation** (`squeeze-hunter agents simulate --start --end`). `AgentSource` in `sim` mode:
   - **Isolation.** A separate cache root per run, seeded read-only from the shared cache; no network calls (every live client is replaced by a raising stub, and a test enforces it); nothing written to the shared data domains or the `live` namespace; its own budget ledger entries tagged `sim`.
   - **Point-in-time inputs.** Only snapshots dated on or before the simulated session; a missing snapshot rejects the ticker with a logged reason, never a live call. Social cutoff = the scheduled `agent_run` start (18:00 ET) of the session, and only `fetched_by = ingest` posts. A 17:30 cutoff would hide that session's own ingest, whose `fetched_at` is stamped when the fetch completes.
   - **Discovery when the archive is empty** (every session before archiving began): candidates come from the static universe plus the factor model's top N that session, and admission of new tickers is disabled. These runs are labelled "technicals and fundamentals only" in the report.
   - **Reference snapshots before deployment** (Claude's call): sessions before the first real market-cap and symbol snapshot use backfilled ones for the static universe only, with market cap = historical shares outstanding × that session's close and the earliest real symbol list. They are flagged `backfilled`, live never reads them, and the report states the survivorship caveat.
   - **Recheck** is not run in sim; the deterministic fill-time rules apply, and the report says so.
   - `--anonymize` replaces tickers and company names with stable aliases and dates with session offsets in everything the model sees.
   - The report header states the model's training cutoff and marks sessions before it as contaminated.
4. **Paper trading.** IBKR paper with `decision.source: agent` and `execution.auto_enter: true`. A weekly `squeeze-hunter agents compare` replays the agent namespace and runs the factor model over the same sessions through the runner, next to SPY buy-and-hold.
5. **Consistency.** `squeeze-hunter agents consistency --session D --runs 3` reruns research on the recorded inputs of session D and reports the spread of conviction and labels.
6. **Triage check.** In the first week of paper trading, a sample of posts is triaged by Haiku and Opus and the agreement rate is reported.

## 11. Configuration

New strict sections in `config.py` (all `_StrictSection`; code defaults off, so `Settings()` in tests never spends money or touches the network), mirrored in `config/settings.example.yml`:

- `decision: {source: factor}`
- `agents: {enabled: false, models: {...}, effort: {...}, min_conviction: 0.6, max_position_weight: 0.04, trailing_stop: 0.20, discovery: {input_rows: 40, max_candidates: 10}, research: {max_tool_calls: 12, max_output_tokens}, evidence: {rel_tolerance: 0.01, abs_tolerance}, review: {max_stale_sessions: 2}, recheck: {max_gap_up: 0.15, deadline_et: "07:58"}, universe: {dynamic_ttl_days: 10}, deadline_et: "21:30"}`
- `social: {reddit: {tier1: [...], tier2: [...], tier1_comment_posts: 30, ticker_blocklist: [...]}, x: {enabled: false, discovery_queries: [...], discovery_reads_per_day: 600, reads_per_candidate: 40}}`. There is no `retention` section: the owner chose indefinite retention, so it would be dead config.
- `budget: {llm_usd_per_trading_session: 9, x_usd_per_trading_session: 5, monthly_usd: 350, evaluation: {...}, prices: {models: {...}, x_post_read_usd: 0.005}}`

Secrets in `.env` (`ANTHROPIC_API_KEY`, `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, `REDDIT_USER_AGENT`, `X_BEARER_TOKEN`), read with `os.environ.get` at the point of use, never logged. `anthropic` goes into a new optional extra `agents`; X uses the existing `httpx`; `uv.lock` regenerated. Prompts are versioned text files in `src/squeeze_hunter/agents/prompts/`; each call records the prompt hash.

## 12. Changes to existing documents and code

- `CLAUDE.md`: principle 2 becomes "few high-quality sources: Reddit and X for discovery, the existing market-data providers for analysis"; principle 3 becomes "agents decide, scripts constrain: LLM agents do analysis and decisions; everything after the bound plan is simple, deterministic and tested". Add the agent layer to "Areas with known subtleties".
- `2026-05-10-squeeze-hunter-design.md` Section 10: append a "December 2026 decision" subsection pointing here (edit, not replace).
- `README.md` after implementation.

**Pre-existing bugs fixed first** (separate commits, each with a named regression test; they affect the factor path too, and the Gate 1 impact is stated in the commit message):

1. **No automatic entries on Mondays or after a holiday.** Two independent causes. (a) The freshness gate measures bar age in wall-clock days: Monday 08:00 ET minus Friday's bar stamp is 3.33 days, above `data.bars_max_age_days: 3`, so `premarket_verify` refuses entries every Monday (and sends a HIGH "data stale" alert). (b) `EntryPath.plan` computes the last session as "today minus one calendar day" (`execution/entries.py:78`), so after a holiday it asks for a session with no bars and every candidate is rejected as `insufficient_liquidity`. Fix: make bar freshness session-aware (compare the newest bar with the previous NYSE session) and add a `trading_calendar.previous_session` helper. Tests use default settings and realistic exchange-midnight bar stamps for a Monday and for Friday 2026-11-27.
2. **Premarket planning on a mid-week holiday.** `premarket_verify` does not check `is_trading_day`, and the intraday tick is holiday-blind, so on a holiday such as Friday 2026-12-25 entries are planned and buy orders submitted while the market is closed. Fix: `premarket_verify` no-ops on non-trading days.
3. **NaN passes every pre-trade gate** (6.2).
4. **Killswitch frozen by an exception in `manage_positions`** (Section 9).
5. `last_candidates` is not persisted, so a restart between 22:00 and 08:00 loses the plan; replaced by the persisted per-source slots (6.1).

Listing age stays the 365 placeholder inside `build_gate_context` for the factor path; agent tickers get real listing age through eligibility (5.5). The factor path's golden summary and a new golden decision log must not change except through the commits above.

## 13. Build order

Each phase ends with the full suite green and is usable on its own.

1. **Pre-existing fixes** (Section 12 list).
2. **Foundations.** Config sections; `LLMClient` protocol with Anthropic and fake implementations; budget ledger; `DecisionSource` with `FactorModelSource` (no behaviour change); position ownership and per-source slots; `target_weight`, finiteness and strict-label handling in `propose_entries`; the shared decision-to-meta helper; agent stop, agent action, `agent_trimmed`, open-fill reference in `decide_exit` and the runner; meta validation; exit log; additive decision-log columns.
3. **Social data.** Symbol snapshots; `RedditPostsSource`; `XPostsSource`; archive; `social_ingest` and `social_premarket` jobs; per-job `day_of_week` in the scheduler.
4. **Agents.** Triage; aggregation; discovery; eligibility and on-demand data (dynamic SI partition, float, market-cap and option snapshots, split re-backfill, dynamic universe log); tools and tool ledger; research; evidence check; position review; portfolio; plan binder; recheck; `AgentSource` live mode; prompts.
5. **Runtime wiring.** Jobs and callbacks; terminal records; snapshot; metrics; alerts and digest; `explain` chain; `decision.source` switch and shadow mode.
6. **Evaluation.** `ReplaySource` and the backtest CLI option; `agents simulate` (sim mode, isolation, anonymize); `agents consistency`; `agents compare`; triage check.

## 14. Owner actions outside the code

- Register a Reddit script app (personal research and own-account trading); credentials in `.env`.
- X developer account with pay-per-use billing and a bearer token.
- An Anthropic API key or `ant auth login`.
- Fix FINRA access (another network, or FINRA API credentials).
- Optional: a Finnhub key for earnings.

## 15. Left to the builder

Prompt wording; exact indicator formulas; batch sizes and concurrency within rate limits; excerpt length; starting values of the aggregation sort weights (YAML); module layout under `src/squeeze_hunter/agents/` and `src/squeeze_hunter/social/`; how structured final output is combined with tool use in the research loop (verify against the current Claude API documentation); fixture design; the `abs_tolerance` value per field type.

## 16. Owner decisions after the design review (2026-12-12)

- **Evaluation budget:** one-time $300 grant for a first three-month historical simulation (July–November 2026); afterwards evaluation counts against the $350 monthly cap (Section 8).
- **Social archive retention:** full text kept indefinitely, no deletion sync in v1, archive never committed or published (Section 5.1).
- **Agent position size:** the agent sets each position's weight up to a fixed 4% of equity (`agents.max_position_weight`), instead of Kelly, which would cap it near 1%. With at most 6 positions, agent exposure is at most 24%. All other hard limits apply unchanged (Section 6.2).

## 17. Calls made by Claude for the owner to check

- Approach A (self-hosted agent loops), not Managed Agents or the Agent SDK.
- No Batch API for triage.
- Agent positions use the tightest trailing stop (20%) whatever their label.
- Agent rows bypass Kelly only for sizing; the strict setup label is still required and recorded.
- Static-universe names outside $200M–$10B (for example PLTR, COIN, HOOD, RBLX today) are not eligible for agent entries.
- Risk-reducing review actions (trim, exit) are honoured even when the review fails the evidence check; a position without a review for 2 sessions is trimmed.
- Recheck failure cancels the entry (fail closed).
- Weekend and holiday sessions: Reddit ingest only, no LLM calls, no X reads.
- Historical simulation before the social archive existed uses the static universe plus the factor model's top candidates, with no new-ticker admission.
- Short interest for agent tickers goes into a separate partition, so the factor model's data and Gate 1 are untouched.
- Option snapshots are taken only for agent tickers, so f5 in the factor model stays as it is.
- Sessions of the first simulation that predate the real market-cap and symbol snapshots use backfilled static-universe snapshots (shares outstanding × close; earliest real symbol list), flagged in the data and the report (added while planning).
- When a held agent ticker splits, the position's entry, peak and agent stop prices and its qty are rescaled, and a HIGH alert asks the operator to confirm against the broker (added while planning).
