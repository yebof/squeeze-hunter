# Agent Layer Phase 2: Foundations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the config, LLM client, budget ledger, decision seam, position ownership, plan slots, agent sizing and exit arms, meta validation and exit log that later phases build on, without changing one factor-path decision.

**Architecture:** New leaf modules (`llm/`, `budget/`, `decision/`, `records.py`, `execution/agent_meta.py`, `execution/exit_log.py`) do nothing until a later phase calls them. The core changes branch on `meta["source"] == "agent"` or on a `target_weight` column, so factor positions and factor rows run the old code. A golden decision-log test, written first (Task 1), proves that. The backtest runner and the runtime take decisions through `DecisionSource`, and `FactorModelSource` is the default.

**Tech Stack:** Python 3.12 (uv), pydantic v2 `_StrictSection`, pandas/pyarrow `ParquetCache`, `openai` async SDK 3.x (`AsyncOpenAI`, new optional extra `agents`), `fcntl` file lock, structlog, pytest (asyncio_mode=auto).

**Spec:** `docs/superpowers/specs/2026-12-12-agent-decision-layer-design.md` (§6, §7, §8, §9, §11, §12 item 5). **Index:** `docs/superpowers/plans/2026-12-12-agent-layer-00-index.md` (sections "P2 — config", "P2 — LLM client", "P2 — budget", "P2 — records", "P2 — decision seam", "P2 — core changes").

CONTRACT NOTE: The index says `FactorModelSource()` takes `settings.score.threshold`. Today the runner takes `BacktestConfig.score_threshold`, and eight runner tests pass `3.0` and patch `squeeze_hunter.backtest.runner.run_scan`. Additive fix: `FactorModelSource(score_threshold: float | None = None, scan: ScanFn = run_scan)`. `None` means `settings.score.threshold`. The runner default is `FactorModelSource(score_threshold=cfg.score_threshold, scan=run_scan)`, using the runner's module-global `run_scan` looked up when each run starts.

CONTRACT NOTE: The index gives prices but no shape and no cache-write rate, and the reservation estimate needs one. Added fields:
- `PricesCfg(models: dict[str, ModelPriceCfg] = {}, x_post_read_usd: float = 0.0)`.
- `ModelPriceCfg(input, output, cache_read, cache_write: float)`, per million tokens (no `fallback_models`: the provider amendment of 2026-12-13 removed server-side fallbacks).

CONTRACT NOTE (provider amendment 2026-12-13, index section "Provider amendment"): the LLM adapter is `OpenAIResponsesClient` in `llm/openai_client.py`, not `AnthropicLLMClient`. `Usage` gains `reasoning_tokens` and `reported`, and its counts are inclusive totals. Per-stage `max_output_tokens` config keys are named `output_token_ceiling`. `AgentsCfg` gains `provider` and `client`.
- `AgentsCfg.no_data_exit_sessions: int = 5`, the session count index Review Focus 5 needs.

CONTRACT NOTE: The `agent_action` meta dict (`{"action", "session", "run_id"}`) may carry one more optional key, `"reason"`. Its only allowed value is `"agent_review_stale"`. When present, `decide_exit` uses it as the exit reason, for the spec §17 staleness trims that P4/P5 write. Otherwise the reason is `agent_exit` or `agent_trim`.

CONTRACT NOTE: Spec §6.3.1 requires the agent stop to sit "above the hard-stop level". The contract signature `validate_agent_meta(meta)` has no hard-stop input, so this is enforced by structure instead: the hard-stop arm is evaluated first, so a lower agent stop can never fire first. Task 11 pins this.

CONTRACT NOTE: `month_spent(year, month)` counts cap-funded spend only. Grant-funded evaluation spend is tracked by `grant_remaining()`. Spec §8 says the monthly cap covers "everything the ledger records", but counting a $300 grant against the $350 cap in the month it is used would stop production. The owner's §16 decision counts evaluation against the monthly cap only after the grant is spent.

CONTRACT NOTE: A non-`live` namespace is always evaluation-funded, so `evaluation=True` is implied there. `evaluation=True` with namespace `live` raises `ValueError`. P4's `run_tool_loop` has no `evaluation` parameter, so the ledger derives it from the namespace.

CONTRACT NOTE: These helpers are additive, and other phases may use them:
- `charged_create`, `estimate_input_tokens`, `x_reads_usd` (budget);
- `position_source` (agent_meta);
- `slot_from_output`, `plan_slot_problem`, `agent_action_from`, `PlanSlot.to_dict` / `from_dict` (decision.source);
- `ParquetCache.path_for` / `list_partitions`, `trading_calendar.session_on_or_before`;
- `BacktestResult.final_book`, `LifecycleState.exit_sink` / `agent_trailing` / `agent_action_delay_minutes`;
- `ExitDecision.agent_trimmed`, `apply_exit_fill`, `exit_row`, `flatten_exit_rows`.

## Global Constraints

All constraints in the index's Global Constraints section apply. In addition:

- **Line numbers** below are at commit `4f53ee7`, before Phase 1. P1 moves code in `runtime.py`, `entries.py`, `decisions.py`, `config.py` and `trading_calendar.py`, so locate code by the quoted names. Phase 1 must be merged first. This plan uses `trading_calendar.previous_session` and P1's `invalid_score` check in `propose_entries`. Grep for `invalid_score` and do not add a second one.
- **Factor path unchanged:** after Task 1, `uv run pytest tests/backtest/test_golden.py tests/backtest/test_golden_decisions.py -q` must pass unmodified at the end of every task that touches `decisions.py`, `book.py`, `decision_log.py`, `risk/stops.py` or `backtest/`. Never regenerate either golden file in this phase.
- **Code defaults spend nothing:** `Settings()` has `agents.enabled False`, `decision.source "factor"`, all budget caps `0.0`, `budget.prices.models {}` and `social.x.enabled False`. The YAML values are exactly the index's (9 / 5 / 350 / 300; `gpt-6.1-sol` input 2.00 / output 10.00 / cache read 0.10 / cache write 2.50; `gpt-6-luna` 0.10 / 0.50 / 0.01 / 0.125; X 0.005).
- **Exit reason strings, exact:**
  - agent arms: `agent_invalidation`, `agent_exit`, `agent_trim`, `agent_review_stale`;
  - runner and log: `no_data`, `manual_flatten`, `reconciled_flat`, `reconciled_filled_trim`;
  - existing strings stay byte-identical: `hard_stop`, `trailing_stop`, `time_stop`, `signal_decay_75`, `signal_decay_50`, `signal_decay_half` (runner halve), `reconciled_filled_exit`, `reconciled_filled_halve`.
- **Agent hard values used in this phase:**
  - `agents.max_position_weight 0.04`, `agents.trailing_stop 0.20` (positive magnitude), `agents.min_conviction 0.6`;
  - `agents.no_data_exit_sessions 5`;
  - the hold window for live agent actions is `execution.entry_after_minutes` (5) after `session_open_utc`.
- **Ledger:**
  - partitions `{root}/budget/{namespace}__{YYYY-MM-DD}.parquet`, lock file `{root}/budget/.lock`, namespace regex `^(live|sim-[A-Za-z0-9._-]+)$`;
  - input-token estimate `ceil(utf8_bytes(json payload) / 2)`;
  - a corrupt partition raises `LedgerCorruptError` (fail closed);
  - `AsyncOpenAI(max_retries=0, timeout=agents.client.timeout_s)`, so one `create` is at most one billed request.
- **Session keys:** every date-keyed row added here uses `session_on_or_before(ts.astimezone(NY).date())` for timestamps, or the session passed by the caller.
- **Blocking I/O:** ledger reads and writes run in `asyncio.to_thread`. `ExitLog.record` and `RecordStore.write` are small synchronous parquet writes, following the existing `DecisionLog` partition append in `EntryPath.plan`.
- **ty and the extra:** run `uv sync --all-extras` after Task 3, so ty resolves `openai` in `llm/openai_client.py`. `openai` is imported only inside that module, lazily.

## Review Focus

1. **Index item 5, runner part: a held agent ticker stops returning bars.** The runner force-exits an agent position at its last mark with reason `no_data` after 5 sessions without a bar; factor positions keep today's behaviour. Tests: `test_runner_force_exits_agent_position_after_five_sessions_without_bars` and `test_runner_keeps_factor_position_without_bars` (Task 21).
2. **Two processes reserve against one ledger at once.** For example, the daemon's `agent_run` and a CLI `agents simulate` both share the live month cap. With only the asyncio lock, both read the same total and both reserve. Expected: the file lock serialises them, and exactly the cap is granted. Test: `test_two_ledgers_on_one_root_cannot_overspend_the_session_cap` (Task 6).
3. **A snapshot with corrupt agent meta** (hand-edited, or written by a buggy later phase), such as `agent_stop_price: "abc"` or `agent_action: {"action": 5}`. Expected: the bad keys are dropped and logged on restore, and `decide_exit` on the restored position still fires the hard stop. Test: `test_restore_drops_corrupt_agent_meta_and_stops_still_run` (Task 25).
4. **A pending buy persisted before this phase** has `OrderRecord.meta` = `{"score", "setup_type", "size_usd"}` only, and fills after the upgrade. Expected: it still becomes a factor position with the same meta as before. Test: `test_pending_entry_from_old_snapshot_meta_still_builds_position` (Task 24).

## File Structure

| Path | Action | Responsibility |
| --- | --- | --- |
| `src/squeeze_hunter/config.py` | Modify | `DecisionCfg`, `AgentsCfg` (+ sub-sections), `SocialCfg`, `BudgetCfg`, `PricesCfg`, `ModelPriceCfg`; cross-section validator |
| `config/settings.example.yml`, `.env.example`, `pyproject.toml`, `uv.lock` | Modify | YAML values, secrets, extra `agents` |
| `src/squeeze_hunter/llm/client.py` | Create | `Usage`, `LLMRequest`, `LLMResponse`, `LLMClient` |
| `src/squeeze_hunter/llm/openai_client.py` | Create | `OpenAIResponsesClient` (async Responses API, `instructions`, item round-trip, strict tools and schema, effort, usage, errors), `is_transient_error` |
| `src/squeeze_hunter/budget/ledger.py` | Create | cost functions, `Reservation`, `BudgetLedger`, `charged_create`, `LedgerCorruptError` |
| `src/squeeze_hunter/records.py` | Create | `RecordStore` |
| `src/squeeze_hunter/decision/source.py` | Create | `PositionAction`, `PlanSlot`, `SourceContext`, `SourceOutput`, `DecisionSource`, slot helpers |
| `src/squeeze_hunter/decision/factor_source.py` | Create | `FactorModelSource` |
| `src/squeeze_hunter/execution/agent_meta.py` | Create | `position_source`, `validate_agent_meta` |
| `src/squeeze_hunter/execution/exit_log.py` | Create | `exit_row`, `ExitLog`, `flatten_exit_rows` |
| `src/squeeze_hunter/execution/{decisions,book,decision_log,lifecycle,reconcile,entries}.py`, `risk/stops.py` | Modify | agent sizing, meta helper, exit arms, trims, exit rows, ownership |
| `src/squeeze_hunter/backtest/{runner,walk_forward}.py` | Modify | source seam, T+1 agent queue, `no_data` |
| `src/squeeze_hunter/runtime.py`, `cli.py`, `data/cache.py`, `trading_calendar.py` | Modify | plan slots, exit-log wiring, restore validation, flatten rows, cache/calendar helpers |
| `tests/fakes/{__init__,fake_llm,scripted_source,slots}.py` | Create | hand-written fakes |
| `tests/{llm,budget,decision}/` (+ `__init__.py`), new test files named per task | Create | tests |
| `tests/backtest/golden/decisions.json` | Create | golden decision-log digest |

---

### Task 1: Golden decision log for the factor path

**Files:**
- Create `tests/backtest/test_golden_decisions.py`, `tests/backtest/golden/decisions.json` (generated).

**Interfaces:**
- Consumes `tests.backtest.test_golden._run(tmp_path) -> tuple[BacktestResult, Settings]` (memoised, shared with `test_golden.py`) and `BacktestResult.decisions`.
- Produces the golden digest that every later task keeps green.

- [ ] **Step 1: Write the failing test.**

```python
"""Phase 2 golden: the factor path's decision log, pinned before any agent change.
Regenerate only for an intentional factor-path change:
    UPDATE_GOLDEN=1 uv run pytest tests/backtest/test_golden_decisions.py"""
GOLDEN = Path(__file__).parent / "golden" / "decisions.json"
LEGACY = ["date", "ticker", "score", "setup_type", "accepted", "reason", "size_usd", "source"]

def _digest(frame: pd.DataFrame) -> dict:
    f = frame[LEGACY].copy()
    f["score"] = f["score"].astype(float).round(8)
    f["size_usd"] = f["size_usd"].astype(float).round(4)
    recs = f.sort_values(["date", "ticker", "reason"], kind="mergesort").to_dict("records")
    blob = json.dumps(recs, sort_keys=True, default=str).encode()
    return {
        "n_rows": len(recs),
        "reasons": dict(sorted(Counter(r["reason"] for r in recs).items())),
        "accepted": json.loads(json.dumps([r for r in recs if r["accepted"]], default=str)),
        "sha256": hashlib.sha256(blob).hexdigest(),
    }

@pytest.mark.slow
async def test_golden_decision_log_unchanged(tmp_path: Path) -> None:
    result, _ = await _run(tmp_path)
    got = _digest(result.decisions)
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.write_text(json.dumps(got, indent=2, sort_keys=True) + "\n")
        pytest.skip(f"golden file regenerated at {GOLDEN}")
    assert GOLDEN.is_file(), "no golden file; run with UPDATE_GOLDEN=1 once and commit it"
    want = json.loads(GOLDEN.read_text())
    assert got["n_rows"] == want["n_rows"]
    assert got["reasons"] == want["reasons"]
    assert got["accepted"] == want["accepted"]
    assert got["sha256"] == want["sha256"]
```

- [ ] **Step 2: Run it, expect FAIL.** Run `uv run pytest tests/backtest/test_golden_decisions.py::test_golden_decision_log_unchanged -q`. Expect FAIL with `AssertionError: no golden file`.
- [ ] **Step 3: Generate the golden file on the unchanged code.** First confirm with `git log --oneline -8` that all Phase 1 commits are present and nothing from this phase is. Then run `UPDATE_GOLDEN=1 uv run pytest tests/backtest/test_golden_decisions.py -q`, which reports SKIP and writes `golden/decisions.json`.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/backtest/test_golden_decisions.py tests/backtest/test_golden.py -q`.
- [ ] **Step 5: Commit.**

```bash
git add tests/backtest/test_golden_decisions.py tests/backtest/golden/decisions.json
git commit -m 'test(backtest): Pin the factor decision log with a golden digest' -m 'Every Phase 2 change to sizing, exits and the runner must leave factor decisions untouched. The digest covers row count, gate reasons, every accepted row and a hash of all rows of the synthetic-universe run, generated on the Phase 1 tree. Spec 2026-12-12 section 12.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 2: Config sections, YAML, .env and the validator

**Files:**
- Modify `src/squeeze_hunter/config.py`: new models after `MonitorCfg` (L165-171); four fields plus a `model_validator` on `Settings` (L173-198).
- Modify `config/settings.example.yml`: append after the `monitor:` section (L121-129).
- Modify `.env.example`: reword the Reddit block (L37-41) and add an agent block.
- Create `tests/test_config_agents.py`.

**Interfaces:**
- Produces the index's `DecisionCfg`, `AgentsCfg`, `SocialCfg`, `BudgetCfg` and `Settings.decision/agents/social/budget`, verbatim, plus:
  - `AgentsCfg.provider: Literal["openai"] = "openai"` (the only adapter built);
  - `AgentModelsCfg(triage="gpt-6-luna", discovery|research|review|portfolio|recheck="gpt-6.1-sol")`;
  - `AgentEffortCfg`: each stage is `Literal["low","medium","high","xhigh","max"]` (no `none`/`minimal`: `gpt-6.1-sol` returns 400 for them), `triage="low"`, `portfolio="high"`, the rest `"medium"`;
  - `AgentClientCfg(timeout_s: float = 180.0, verbosity: Literal["low","medium","high"] = "low")` as `AgentsCfg.client`;
  - `DiscoveryCfg(input_rows=40, max_candidates=10)`, `ResearchCfg(max_tool_calls=12, output_token_ceiling=16000)`;
  - `EvidenceCfg(rel_tolerance=0.01, abs_tolerance=1e-6)`, `ReviewCfg(max_stale_sessions=2)`;
  - `RecheckCfg(max_gap_up=0.15, deadline_et="07:58")`, `AgentUniverseCfg(dynamic_ttl_days=10)`;
  - `RedditCfg(tier1, tier2, tier1_comment_posts=30, ticker_blocklist)`;
  - `XCfg(enabled=False, discovery_queries=[], discovery_reads_per_day=600, reads_per_candidate=40)`;
  - `EvaluationBudgetCfg(initial_grant_usd=0.0)`, `ModelPriceCfg`, `PricesCfg` (Contract Note 2);
  - `AgentsCfg.no_data_exit_sessions=5`.

- [ ] **Step 1: Write the failing tests.**

```python
REPO = Path(__file__).resolve().parents[1]

def test_agent_defaults_spend_nothing() -> None:
    s = Settings()
    assert (s.decision.source, s.agents.enabled, s.social.x.enabled) == ("factor", False, False)
    b = s.budget
    assert (b.llm_usd_per_trading_session, b.x_usd_per_trading_session, b.monthly_usd,
            b.evaluation.initial_grant_usd, b.prices.models) == (0.0, 0.0, 0.0, 0.0, {})

def test_agent_source_requires_agents_enabled() -> None:
    with pytest.raises(ValidationError, match="agents.enabled"):
        Settings(decision={"source": "agent"})

def test_enabled_agents_need_a_price_for_every_model() -> None:
    with pytest.raises(ValidationError, match="budget.prices.models"):
        Settings(agents={"enabled": True})

def test_effort_rejects_values_the_strong_model_refuses() -> None:
    for bad in ("none", "minimal"):
        with pytest.raises(ValidationError):
            Settings(agents={"effort": {"research": bad}})
    with pytest.raises(ValidationError):
        Settings(agents={"provider": "anthropic"})

def test_agent_weight_cannot_exceed_position_cap() -> None:
    with pytest.raises(ValidationError, match="max_position_weight"):
        Settings(agents={"max_position_weight": 0.09})

def test_deadlines_must_be_hh_mm() -> None:
    with pytest.raises(ValidationError):
        Settings(agents={"deadline_et": "9:30pm"})

def test_example_yaml_pins_agent_and_budget_values() -> None:
    s = load_settings(REPO / "config" / "settings.example.yml")
    a, b = s.agents, s.budget
    assert (a.enabled, s.decision.source) == (False, "factor")
    assert (a.min_conviction, a.max_position_weight, a.trailing_stop, a.no_data_exit_sessions) == (0.6, 0.04, 0.20, 5)
    assert (a.discovery.input_rows, a.discovery.max_candidates, a.research.max_tool_calls) == (40, 10, 12)
    assert (a.evidence.rel_tolerance, a.review.max_stale_sessions, a.recheck.max_gap_up) == (0.01, 2, 0.15)
    assert (a.recheck.deadline_et, a.universe.dynamic_ttl_days, a.deadline_et) == ("07:58", 10, "21:30")
    assert (a.provider, a.client.timeout_s, a.client.verbosity, a.research.output_token_ceiling) == ("openai", 180.0, "low", 16000)
    assert a.models.triage == "gpt-6-luna"
    assert {a.models.discovery, a.models.research, a.models.review, a.models.portfolio, a.models.recheck} == {"gpt-6.1-sol"}
    assert (a.effort.triage, a.effort.research, a.effort.portfolio) == ("low", "medium", "high")
    assert (b.llm_usd_per_trading_session, b.x_usd_per_trading_session, b.monthly_usd, b.evaluation.initial_grant_usd) == (9, 5, 350, 300)
    sol, luna = b.prices.models["gpt-6.1-sol"], b.prices.models["gpt-6-luna"]
    assert (sol.input, sol.output, sol.cache_read, sol.cache_write) == (2.0, 10.0, 0.10, 2.50)
    assert (luna.input, luna.output, luna.cache_read, luna.cache_write) == (0.10, 0.50, 0.01, 0.125)
    assert set(b.prices.models) == {"gpt-6.1-sol", "gpt-6-luna"}
    assert b.prices.x_post_read_usd == 0.005
    # The risk values the agent layer must not move.
    assert (s.risk.position_cap, s.risk.max_positions, s.risk.max_new_per_day) == (0.08, 6, 3)
    assert (s.stops.hard_stop, s.stops.time_stop_days) == (-0.12, 21)
```

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/test_config_agents.py -q`. Expect FAIL: `Settings` has no `decision` attribute, and the kwargs fail with "Extra inputs are not permitted".
- [ ] **Step 3: Implement.**
  - All new models subclass `_StrictSection`.
  - Field constraints:
    - `min_conviction` `Field(ge=0, le=1)`, `max_position_weight` `Field(gt=0)`, `trailing_stop` `Field(gt=0, lt=1)`;
    - counts `ge=1`;
    - `deadline_et` and `recheck.deadline_et` use `Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")`;
    - every price and cap `ge=0`; `client.timeout_s` `Field(gt=0)`.
  - `RedditCfg` defaults:
    - `tier1=["wallstreetbets","Shortsqueeze","smallstreetbets","Superstonk"]`, `tier2=["stocks","options","StockMarket"]`;
    - `ticker_blocklist: list[str] = []` (the field only; P3 Task 2 owns the list and sets the final values in code and YAML). No P2 test pins its contents.
  - Validator: `Settings._agent_settings_consistent` is a `model_validator(mode="after")`. It raises `ValueError` when:
    - `decision.source == "agent"` and not `agents.enabled`; the message names `agents.enabled`;
    - `agents.max_position_weight > risk.position_cap`; the message names `max_position_weight`;
    - `agents.enabled` and any `agents.models` id is missing from `budget.prices.models`; the message names `budget.prices.models` and the missing ids.
  - YAML: add sections `decision`, `agents`, `social`, `budget` with the values the test pins. Put a one-line comment over each block citing spec 2026-12-12 §11 (and the 2026-12-13 provider amendment over `agents.models`, `agents.client` and `budget.prices`). The prices table (input/output/cache_read/cache_write, OpenAI list prices as a proxy, comment says the relay publishes none):
    - `gpt-6.1-sol` 2.00/10.00/0.10/2.50;
    - `gpt-6-luna` 0.10/0.50/0.01/0.125.
  - `.env.example`:
    - Reword the Reddit header to "Reddit post ingest (agent layer, Phase 3)".
    - Add `# --- Agent layer (spec 2026-12-12, provider amendment 2026-12-13) ---`, then `OPENAI_API_KEY=` and `OPENAI_BASE_URL=` with the comment "an OpenAI-compatible /v1 URL (the relay); empty = https://api.openai.com/v1. Never commit the key.", and `X_BEARER_TOKEN=`.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/test_config_agents.py tests/test_config_strict.py tests/test_config.py -q`.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/config.py config/settings.example.yml .env.example tests/test_config_agents.py
git commit -m 'feat(config): Add decision, agents, social and budget sections' -m 'Strict sections for the agent decision layer with code defaults that spend nothing and touch no network. The example YAML sets the production caps (9 / 5 / 350 USD, 300 USD one-time evaluation grant), the OpenAI models and their list-price table including cache rates, the client timeout and the agent hard values. decision.source agent requires agents.enabled, agents.max_position_weight may not exceed risk.position_cap, efforts exclude none and minimal, and enabled agents need a price for every model. Spec 2026-12-12 section 11.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 3: Optional extra `agents`, the LLM client protocol and the fake

**Files:**
- Modify `pyproject.toml` `[project.optional-dependencies]` (L38-44) and `uv.lock` (regenerated).
- Create `src/squeeze_hunter/llm/__init__.py` (empty) and `src/squeeze_hunter/llm/client.py`.
- Create `tests/fakes/__init__.py`, `tests/fakes/fake_llm.py`, `tests/llm/__init__.py`, `tests/llm/test_fake_llm.py`.

**Interfaces:**
- Produces `Usage`, `LLMRequest`, `LLMResponse` and `LLMClient`, verbatim from the index including the provider amendment (frozen dataclasses, `from __future__ import annotations`; `Usage` has the defaulted `reasoning_tokens` and `reported`; `LLMRequest` has the defaulted `tool_choice: Literal["auto", "none"] = "auto"`; `LLMResponse` has the defaulted `input_transformations: list[Any]`, `[]` when the provider reports none). The module docstring states the canonical block format of the index.
- Produces `tests/fakes/fake_llm.py`:
  - `FakeLLMClient(script: list[LLMResponse | Exception])` with `requests: list[LLMRequest]`;
  - `text_response(text: str, *, model: str = "gpt-6.1-sol", usage: Usage = Usage(100, 50), stop_reason: str = "end_turn") -> LLMResponse`;
  - `tool_use_response(name: str, tool_input: dict, *, tool_id: str = "call_1", model: str = "gpt-6.1-sol", usage: Usage = Usage(100, 50)) -> LLMResponse`.
  - Both build canonical blocks without `raw` (adapters synthesise provider items for such blocks).

- [ ] **Step 1: Write the failing tests.**

```python
REQ = LLMRequest(stage="triage", model="gpt-6-luna", system="s",
                 messages=[{"role": "user", "content": "x"}], max_tokens=100, effort="low")

async def test_fake_llm_replays_script_and_records_requests() -> None:
    fake = FakeLLMClient([text_response("hi"), tool_use_response("get_bars", {"ticker": "GME"})])
    client: LLMClient = fake
    r1, r2 = await client.create(REQ), await client.create(REQ)
    assert r1.content == [{"type": "text", "text": "hi"}] and r1.stop_reason == "end_turn"
    assert r2.stop_reason == "tool_use"
    assert r2.content[0] == {"type": "tool_use", "id": "call_1", "name": "get_bars", "input": {"ticker": "GME"}}
    assert fake.requests == [REQ, REQ]
    assert REQ.tool_choice == "auto" and r1.input_transformations == []

async def test_fake_llm_raises_scripted_exception_and_fails_when_exhausted() -> None:
    fake = FakeLLMClient([TimeoutError("slow")])
    with pytest.raises(TimeoutError):
        await fake.create(REQ)
    with pytest.raises(AssertionError, match="exhausted"):
        await fake.create(REQ)
```

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/llm/test_fake_llm.py -q`. Expect FAIL with `ModuleNotFoundError: squeeze_hunter.llm`.
- [ ] **Step 3: Implement.**
  - `pyproject.toml`: add `agents = ["openai>=3.68,<4"]`. (openai 3.x depends on `httpx2`, not `httpx`; the project's own `httpx` dependency is unaffected.)
  - Run `uv lock`, then `uv sync --all-extras`. If resolution fails because no `openai` 3.68 or later 3.x is published, **stop and report**; do not loosen the pin.
  - `client.py`: the four index types only.
  - `FakeLLMClient`:
    - a `@dataclass` that copies `script` in `__post_init__`;
    - `create` appends the request and pops the first item;
    - an `Exception` item is raised;
    - an empty script raises `AssertionError("FakeLLMClient script exhausted")`.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/llm/test_fake_llm.py -q`.
- [ ] **Step 5: Commit.**

```bash
git add pyproject.toml uv.lock src/squeeze_hunter/llm tests/fakes tests/llm
git commit -m 'feat(llm): Add the LLM client protocol, the agents extra and a scripted fake' -m 'LLMClient is the only seam agent stages call; tests inject FakeLLMClient and never need a key or the network. openai 3.x goes into the new optional extra agents and uv.lock is regenerated. Spec 2026-12-12 sections 10.1 and 11.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 4: `OpenAIResponsesClient` (provider amendment 2026-12-13)

**Files:**
- Create `src/squeeze_hunter/llm/openai_client.py` and `tests/llm/test_openai_client.py`.
- Modify `tests/conftest.py`: an autouse fixture `no_agent_secrets` that deletes `OPENAI_API_KEY` and `OPENAI_BASE_URL` from `os.environ` and monkeypatches `squeeze_hunter.cli._load_dotenv` to a no-op, so the real git-ignored `.env` never reaches a test (a `CliRunner` invoke runs `_root`, which loads it).

**Interfaces:**
- Consumes `LLMRequest`, `LLMResponse`, `Usage` and the canonical block format (index, "P2 — LLM client" and "Provider amendment").
- Produces:
  - `DEFAULT_BASE_URL = "https://api.openai.com/v1"`;
  - `class LLMConfigError(RuntimeError)`;
  - `@dataclass class OpenAIResponsesClient` with the **required** field `sdk: Any = field(repr=False)` (no lazy build from `os.environ`; `from_env` is the only way to build a real SDK client) and `verbosity: Literal["low","medium","high"] = "low"`;
  - `@classmethod from_env(cls, *, timeout_s: float, verbosity: str, environ: Mapping[str, str] = os.environ) -> OpenAIResponsesClient`;
  - `build_params(self, request: LLMRequest) -> dict[str, Any]` (pure);
  - `async create(self, request: LLMRequest) -> LLMResponse`;
  - `async aclose(self) -> None`;
  - module functions `to_input_items(messages: list[dict[str, Any]]) -> list[dict[str, Any]]` and `is_transient_error(e: BaseException) -> bool`.

- [ ] **Step 1: Write the failing tests.** The fake SDK is hand-written: `_Item(data)` with `.type` and `.to_dict()` (a deep copy of `data`); `_Resp(output, *, status="completed", incomplete_details=None, error=None, usage=USAGE, model="gpt-6.1-sol", request_id="req-1")` exposing `output` (`_Item`s), `status`, `incomplete_details` / `error` (`SimpleNamespace` or `None`), `usage`, `model`, `_request_id` and `input_transformations` (default `[]`); `_FakeSDK(resp=None, error=None)` whose `responses.create(**params)` is async, appends `params` to `calls` and returns `resp` or raises `error`. `client(resp)` = `OpenAIResponsesClient(sdk=_FakeSDK(resp=resp))`. The tests import `sys` and `dataclasses.replace`. The item fixtures copy the recorded relay probes (`relay_probe.log`, `relay_probe2.log`):

```python
COMMENTARY = {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "phase": "commentary",
              "content": [{"type": "output_text", "text": "I'll pull the latest quote for GME.", "annotations": [], "logprobs": []}]}
REASONING = {"type": "reasoning", "id": "rs_1", "summary": [], "content": [], "encrypted_content": "gAAAAABr-opaque-blob=="}
CALL = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "get_price",
        "arguments": "{\"ticker\":\"GME\"}", "status": "completed"}
FINAL = {"type": "message", "id": "msg_2", "role": "assistant", "status": "completed", "phase": "final_answer",
         "content": [{"type": "output_text", "text": "{\"ok\": true}", "annotations": [], "logprobs": []}]}
REFUSAL = {**FINAL, "id": "msg_3", "content": [{"type": "refusal", "refusal": "I can't help with that."}]}
USAGE = SimpleNamespace(input_tokens=4236, output_tokens=108, total_tokens=4344,
                        input_tokens_details=SimpleNamespace(cached_tokens=3968, cache_write_tokens=0),
                        output_tokens_details=SimpleNamespace(reasoning_tokens=57),
                        attribution={"request_fields": {"instructions": {"input_tokens": 24}}})
SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}
TOOL = {"name": "get_price", "description": "d",
        "input_schema": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"],
                         "additionalProperties": False}}
def _req(*, tools=(), schema=None, messages=None):
    return LLMRequest(stage="research", model="gpt-6.1-sol", system="SYS",
                      messages=messages or [{"role": "user", "content": "q"}],
                      max_tokens=16000, effort="medium", tools=list(tools), output_schema=schema)

def test_build_params_sends_instructions_store_false_and_encrypted_reasoning() -> None:
    p = client(None).build_params(_req())
    assert (p["model"], p["instructions"], p["store"], p["include"]) == ("gpt-6.1-sol", "SYS", False, ["reasoning.encrypted_content"])
    assert (p["reasoning"], p["max_output_tokens"], p["text"]) == ({"effort": "medium"}, 16000, {"verbosity": "low"})
    assert p["input"] == [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "q"}]}]
    assert not {"tools", "tool_choice", "previous_response_id", "conversation", "background",
                "prompt_cache_key", "temperature", "top_p"} & p.keys()

def test_build_params_maps_tools_and_schema_to_strict_shapes() -> None:
    p = client(None).build_params(_req(tools=[TOOL], schema=SCHEMA))
    assert p["tools"] == [{"type": "function", "name": "get_price", "description": "d",
                           "parameters": TOOL["input_schema"], "strict": True}]
    assert p["tool_choice"] == "auto"
    assert p["text"] == {"format": {"type": "json_schema", "name": "research_output", "schema": SCHEMA, "strict": True},
                         "verbosity": "low"}

async def test_reasoning_item_round_trips_byte_identical() -> None:
    c = client(_Resp([COMMENTARY, REASONING, CALL]))
    first = await c.create(_req(tools=[TOOL]))
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": first.content},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1",
                                          "content": "{\"close\": 25.1}", "is_error": False}]}]
    items = c.build_params(_req(tools=[TOOL], messages=msgs))["input"]
    assert [json.dumps(i) for i in items[1:4]] == [json.dumps(COMMENTARY), json.dumps(REASONING), json.dumps(CALL)]
    assert items[4] == {"type": "function_call_output", "call_id": "call_1", "output": "{\"close\": 25.1}"}

def test_blocks_without_raw_are_synthesised_and_bare_reasoning_is_dropped() -> None:
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": [
        {"type": "reasoning"}, {"type": "commentary", "text": "c"}, {"type": "text", "text": "hi"},
        {"type": "tool_use", "id": "call_9", "name": "get_price", "input": {"ticker": "GME"}}]}]
    items = to_input_items(msgs)
    assert items[1:] == [
        {"type": "message", "role": "assistant", "phase": "commentary", "content": [{"type": "output_text", "text": "c"}]},
        {"type": "message", "role": "assistant", "phase": "final_answer", "content": [{"type": "output_text", "text": "hi"}]},
        {"type": "function_call", "call_id": "call_9", "name": "get_price", "arguments": "{\"ticker\": \"GME\"}"}]

async def test_items_map_to_canonical_blocks_with_raw_kept() -> None:
    r = await client(_Resp([COMMENTARY, REASONING, CALL])).create(_req(tools=[TOOL]))
    assert [b["type"] for b in r.content] == ["commentary", "reasoning", "tool_use"] and r.stop_reason == "tool_use"
    assert r.content[0]["text"] == "I'll pull the latest quote for GME." and r.content[1]["raw"] == REASONING
    assert {k: r.content[2][k] for k in ("id", "name", "input")} == {"id": "call_1", "name": "get_price", "input": {"ticker": "GME"}}

async def test_only_the_final_answer_phase_is_the_text_block() -> None:
    r = await client(_Resp([COMMENTARY, REASONING, FINAL])).create(_req())
    assert [b["type"] for b in r.content] == ["commentary", "reasoning", "text"]
    assert (r.content[2]["text"], r.stop_reason) == ('{"ok": true}', "end_turn")
    no_phase = [{k: v for k, v in m.items() if k != "phase"} for m in (COMMENTARY, FINAL)]
    r = await client(_Resp(no_phase)).create(_req())                  # official API, older models
    assert [b["type"] for b in r.content] == ["commentary", "text"]
    r = await client(_Resp([COMMENTARY])).create(_req())              # commentary only: no answer
    assert [b["type"] for b in r.content] == ["commentary"] and r.stop_reason == "end_turn"

@pytest.mark.parametrize(("resp", "stop"), [
    (_Resp([FINAL], status="incomplete", incomplete_details=SimpleNamespace(reason="max_output_tokens")), "max_tokens"),
    (_Resp([FINAL], status="incomplete", incomplete_details=SimpleNamespace(reason="content_filter")), "refusal"),
    (_Resp([REFUSAL]), "refusal"),
    (_Resp([], status="failed", error=SimpleNamespace(code="server_error", message="m")), "failed"),
    (_Resp([COMMENTARY, CALL]), "tool_use"),
    (_Resp([FINAL]), "end_turn"),
    (_Resp([FINAL], status="incomplete", incomplete_details=SimpleNamespace(reason="reasoning_deadline_exceeded")), "incomplete"),
])
async def test_stop_reason_mapping(resp, stop) -> None:
    r = await client(resp).create(_req())
    assert r.stop_reason == stop
    if resp.status == "incomplete" and resp.incomplete_details.reason == "reasoning_deadline_exceeded":
        assert r.stop_reason != "end_turn"             # callers treat any unknown status as an error
    if stop == "refusal" and resp.status == "completed":
        assert r.content == [{"type": "refusal", "text": "I can't help with that.", "raw": REFUSAL}]
    if resp.status == "failed":
        assert r.content == [{"type": "error", "code": "server_error", "message": "m"}]

async def test_usage_request_id_and_model_are_mapped() -> None:
    r = await client(_Resp([FINAL], request_id="req-abc")).create(_req())
    assert r.usage == Usage(input_tokens=4236, output_tokens=108, cache_creation_input_tokens=0,
                            cache_read_input_tokens=3968, reasoning_tokens=57)
    assert (r.model, r.request_id) == ("gpt-6.1-sol", "req-abc")
    assert (await client(_Resp([FINAL], usage=None)).create(_req())).usage == Usage(0, 0, reported=False)

async def test_input_transformations_are_copied_and_logged(caplog) -> None:
    dropped = [{"type": "reasoning_dropped", "reason": "organization_mismatch"}]
    r = await client(_Resp([FINAL], input_transformations=dropped)).create(_req())
    assert r.input_transformations == dropped and "llm_reasoning_dropped" in caplog.text
    caplog.clear()
    assert (await client(_Resp([FINAL])).create(_req())).input_transformations == [] and "llm_reasoning_dropped" not in caplog.text

def test_tool_choice_none_is_sent_only_with_tools() -> None:
    p = client(None).build_params(replace(_req(tools=[TOOL]), tool_choice="none"))
    assert p["tool_choice"] == "none"
    assert "tool_choice" not in client(None).build_params(replace(_req(), tool_choice="none"))

async def test_sdk_errors_propagate_unchanged() -> None:
    with pytest.raises(TimeoutError):
        await OpenAIResponsesClient(sdk=_FakeSDK(error=TimeoutError("t"))).create(_req())

def test_transient_error_classification_reads_type_and_code() -> None:
    openai, httpx2 = pytest.importorskip("openai"), pytest.importorskip("httpx2")
    rq = httpx2.Request("POST", "https://relay.invalid/v1/responses")
    def st(cls, status, err):
        return cls("m", response=httpx2.Response(status, request=rq, json={"error": err}), body=err)
    assert is_transient_error(openai.APITimeoutError(request=rq)) and is_transient_error(openai.APIConnectionError(request=rq))
    assert is_transient_error(st(openai.RateLimitError, 429, {"code": "rate_limit_exceeded", "type": "requests"}))
    assert is_transient_error(st(openai.InternalServerError, 502, {"message": "bad gateway"}))
    assert is_transient_error(st(openai.APIStatusError, 408, {"message": "request timeout"}))
    assert is_transient_error(st(openai.ConflictError, 409, {"message": "lock timeout"}))
    for e in (st(openai.RateLimitError, 429, {"code": "insufficient_quota", "type": "insufficient_quota"}),
              st(openai.BadRequestError, 400, {"code": "invalid_json_schema", "type": "invalid_request_error"}),
              st(openai.BadRequestError, 400, {"code": "unsupported_value", "param": "reasoning.effort"}),
              st(openai.BadRequestError, 400, {"code": "model_not_found", "type": "invalid_request_error"}),
              st(openai.NotFoundError, 404, {"type": "model_not_found", "message": "m"}),
              st(openai.AuthenticationError, 401, {"code": "invalid_api_key"}),
              ValueError("x"), TypeError("x")):
        assert not is_transient_error(e), e

def test_from_env_reads_base_url_and_key_and_disables_retries() -> None:
    pytest.importorskip("openai")
    env = {"OPENAI_API_KEY": "sk-test-not-real", "OPENAI_BASE_URL": "https://relay.invalid/v1"}
    c = OpenAIResponsesClient.from_env(timeout_s=180.0, verbosity="low", environ=env)
    assert str(c.sdk.base_url).rstrip("/") == "https://relay.invalid/v1"
    assert (c.sdk.max_retries, c.sdk.timeout) == (0, 180.0) and "sk-test-not-real" not in repr(c)
    official = OpenAIResponsesClient.from_env(timeout_s=180.0, verbosity="low", environ={**env, "OPENAI_BASE_URL": ""})
    assert str(official.sdk.base_url).rstrip("/") == DEFAULT_BASE_URL
    with pytest.raises(LLMConfigError, match="OPENAI_API_KEY") as exc:
        OpenAIResponsesClient.from_env(timeout_s=180.0, verbosity="low", environ={"OPENAI_BASE_URL": env["OPENAI_BASE_URL"]})
    assert "sk-" not in str(exc.value)

def test_from_env_without_the_openai_extra_raises_llm_config_error(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "openai", None)            # `import openai` now raises ImportError
    with pytest.raises(LLMConfigError, match="uv sync --extra agents"):
        OpenAIResponsesClient.from_env(timeout_s=180.0, verbosity="low", environ={"OPENAI_API_KEY": "sk-test-not-real"})

def test_sdk_is_a_required_field() -> None:
    with pytest.raises(TypeError):
        OpenAIResponsesClient()                                  # type: ignore[call-arg]

async def test_wire_shape_through_the_real_sdk() -> None:
    openai, httpx2 = pytest.importorskip("openai"), pytest.importorskip("httpx2")
    seen: dict[str, Any] = {}
    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, json=RELAY_BODY, headers={"x-request-id": "req-wire"})
    sdk = openai.AsyncOpenAI(api_key="sk-test-not-real", base_url="https://relay.invalid/v1", max_retries=0,
                             http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    r = await OpenAIResponsesClient(sdk=sdk).create(_req(tools=[TOOL], schema=SCHEMA))
    b = seen["body"]
    assert (b["instructions"], b["store"], b["include"], b["tools"][0]["strict"]) == ("SYS", False, ["reasoning.encrypted_content"], True)
    assert not any(i.get("role") in ("system", "developer") for i in b["input"])
    assert (r.request_id, r.stop_reason, r.usage.cache_read_input_tokens) == ("req-wire", "tool_use", 3968)
    assert r.content[0]["raw"]["phase"] == "commentary"
    assert r.content[1]["raw"]["encrypted_content"] == REASONING["encrypted_content"]
```

`RELAY_BODY` is a complete Responses body as the relay returns it: `{"id": "resp_1", "object": "response", "created_at": 1765584000, "model": "gpt-6.1-sol", "status": "completed", "instructions": "SYS", "store": false, "max_output_tokens": null, "output": [COMMENTARY, REASONING, CALL], "usage": {"input_tokens": 4236, "input_tokens_details": {"cached_tokens": 3968, "cache_write_tokens": 0}, "output_tokens": 108, "output_tokens_details": {"reasoning_tokens": 57}, "total_tokens": 4344, "attribution": {"request_fields": {"instructions": {"input_tokens": 24, "cached_tokens": 0, "cache_write_tokens": 0, "output_tokens": 0}}}}, "reasoning": {"effort": "medium", "context": "all_turns", "summary": null, "mode": "standard"}, "text": {"format": {"type": "text"}, "verbosity": "low"}, "tools": [], "tool_choice": "auto", "parallel_tool_calls": true}`. If the installed `httpx2` has no `MockTransport`, **stop and report**.

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/llm/test_openai_client.py -q`. Expect FAIL with `ModuleNotFoundError: squeeze_hunter.llm.openai_client`.
- [ ] **Step 3: Implement.**
  - `build_params` is pure and returns exactly: `model`, `instructions=request.system` (the system prompt is **never** sent as a `system` or `developer` input item: the relay merges a `system` item into its hidden Codex prompt and keeps that prompt for a `developer` item; only `instructions` replaces it), `input=to_input_items(request.messages)`, `store=False`, `include=["reasoning.encrypted_content"]`, `reasoning={"effort": request.effort}`, `max_output_tokens=request.max_tokens` (the stage's ceiling: the official API enforces it, the relay ignores it), `text={"verbosity": self.verbosity}` plus `"format"` when `output_schema` is set, and, only when tools are present, `tools` and `tool_choice=request.tool_choice` (`"auto"` by default; `"none"` on the tool-limit turn). Nothing else: no `previous_response_id`, `conversation` or `background` (they need stored responses), no `prompt_cache_key` (not probed on the relay), no sampling parameters.
  - `to_input_items` (pure, deep-copies everything it emits):
    - user string content → one `message` with one `input_text` part; user `text` blocks → `input_text` parts of one user message; user `tool_result` blocks → `{"type": "function_call_output", "call_id": tool_use_id, "output": content}` (a list of text blocks is joined; `is_error` is not sent, the error is in the JSON content), in the given order;
    - assistant blocks, in order: a block with `raw` emits `raw` unchanged (this is how reasoning `encrypted_content`, `phase`, item `id`s and `call_id`s round-trip byte-identical, and why the loop must never rebuild assistant content); a block without `raw` is synthesised: `text` → assistant message with `phase: "final_answer"`, `commentary` → `phase: "commentary"`, `tool_use` → `function_call` with `arguments=json.dumps(input)`; `reasoning`, `refusal` and `error` blocks without `raw` are dropped (a reasoning item without its encrypted content is rejected by the API);
    - any other role raises `ValueError` (programming error).
  - `create`:
    - `resp = await self.sdk.responses.create(**self.build_params(request))`; `items = [it.to_dict() for it in resp.output]` (the SDK's `to_dict()` keeps non-standard fields such as `phase` and omits unset ones; never `model_dump()`, which adds `None` fields a strict relay may reject);
    - blocks in item order: `function_call` → `{"type": "tool_use", "id": call_id, "name", "input": json.loads(arguments), "raw"}` (unparseable arguments give `input = {"_invalid_json": arguments}`, which P4's tool validation rejects as `invalid_arguments`); `reasoning` → `{"type": "reasoning", "raw"}`; a `message` with a `refusal` part → `{"type": "refusal", "text", "raw"}`; the answer message (the last `phase == "final_answer"` message; when no message has a `phase`, the last message) → `{"type": "text", "text": joined output_text parts, "raw"}`; every other message → `{"type": "commentary", "text", "raw"}`; unknown item types → `{"type": item_type, "raw"}`;
    - stop reason, first match: `incomplete` + `max_output_tokens` → `max_tokens`; `incomplete` + `content_filter` → `refusal`; `failed` → `failed` with content `[{"type": "error", "code", "message"}]`; any refusal part → `refusal`; any `function_call` → `tool_use`; `completed` → `end_turn`; otherwise the raw status string (so `incomplete` with any other reason, `in_progress` or `queued` is not `end_turn`, and callers treat it as an error);
    - usage: `Usage(input_tokens, output_tokens, cache_creation_input_tokens=input_tokens_details.cache_write_tokens or 0, cache_read_input_tokens=input_tokens_details.cached_tokens or 0, reasoning_tokens=output_tokens_details.reasoning_tokens or 0)`, each through `int(x or 0)` with `getattr` defaults; `resp.usage is None` → `Usage(0, 0, reported=False)`; the relay's `attribution` is ignored;
    - `model = resp.model or request.model`; `request_id = getattr(resp, "_request_id", None)` (the SDK fills it from `x-request-id`); `input_transformations = list(getattr(resp, "input_transformations", None) or [])` goes into `LLMResponse.input_transformations`, and a non-empty list logs the warning `llm_reasoning_dropped` with the request id and the list (the relay pools upstream accounts, so a turn on another account silently drops replayed encrypted reasoning).
  - `from_env`: `OPENAI_API_KEY` missing or empty raises `LLMConfigError("OPENAI_API_KEY is not set (put it in .env)")`, never echoing any value; the lazy `import openai` converts `ImportError` into `LLMConfigError("agents.enabled needs the 'agents' extra: uv sync --extra agents")`; `base_url = environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL`; `sdk = openai.AsyncOpenAI(api_key=key, base_url=base_url, timeout=timeout_s, max_retries=0)` (no SDK retries: one `create` is one billed request, which the ledger reserved); log `llm_client_ready` with the base URL's host only. There is no `_sdk()` and no lazy build: `create` uses `self.sdk`, which is required. `aclose()` awaits `self.sdk.close()`.
  - `is_transient_error(e)`: lazy `import openai` (`ImportError` → `False`). `True` for `openai.APITimeoutError`, `openai.APIConnectionError`, and for `openai.APIStatusError` with status 408, 409, 429 or ≥ 500 (the SDK's own retry policy treats 408 and 409 as transient), unless `e.code` or `e.type` is in `PERMANENT_ERROR_CODES = {"insufficient_quota", "model_not_found", "invalid_json_schema", "unsupported_value", "invalid_api_key"}`; `False` for everything else. The relay returns `model_not_found` as 400 or 404, so the code and type are read, not only the status.
  - SDK exceptions propagate unchanged; P4's callers classify them.
  - Tool definitions arrive in the canonical shape `{"name", "description", "input_schema"}` (an extra `"strict"` key is ignored); every tool is sent with `strict: true`. P4 owns tool schemas and input validation.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/llm/test_openai_client.py -q`.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/llm/openai_client.py tests/llm/test_openai_client.py
git commit -m 'feat(llm): Add the OpenAI Responses adapter for the agent layer' -m 'Sends the system prompt as the instructions field, which replaces the relay hidden prompt, with store false, encrypted reasoning included, strict function tools and strict json_schema output, the stage effort and the verbosity from YAML. Assistant turns are replayed from the raw provider items so reasoning, phase and call ids round-trip byte-identical. Maps phases, refusals, failed and incomplete statuses, usage and x-request-id; classifies transient errors by class, status, type and code. max_retries is 0 so one create is at most one billed request. Spec 2026-12-12 sections 4, 8 and 9 (provider amendment 2026-12-13).' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 5: Cost functions

**Files:**
- Create `src/squeeze_hunter/budget/__init__.py` (empty) and `src/squeeze_hunter/budget/ledger.py` (cost part).
- Create `tests/budget/__init__.py` and `tests/budget/test_costs.py`.

**Interfaces:**
- Produces, verbatim from the index:
  - `llm_cost_usd(model: str, usage: Usage, prices: PricesCfg) -> float`;
  - `llm_worst_case_usd(model: str, est_input_tokens: int, max_tokens: int, prices: PricesCfg) -> float`.
- Produces, additive:
  - `estimate_input_tokens(request: LLMRequest) -> int`;
  - `x_reads_usd(n_reads: int, prices: PricesCfg) -> float`.

- [ ] **Step 1: Write the failing tests.**

```python
PRICES = PricesCfg(models={
    "gpt-6.1-sol": ModelPriceCfg(input=2, output=10, cache_read=0.1, cache_write=2.5),
    "gpt-6-luna": ModelPriceCfg(input=0.1, output=0.5, cache_read=0.01, cache_write=0.125)},
    x_post_read_usd=0.005)

def test_llm_cost_splits_inclusive_input_into_uncached_cached_and_written() -> None:
    # OpenAI usage: input_tokens includes cached and cache-write tokens; output includes reasoning
    u = Usage(input_tokens=100_000, output_tokens=2_000, cache_creation_input_tokens=10_000,
              cache_read_input_tokens=80_000, reasoning_tokens=500)
    assert llm_cost_usd("gpt-6.1-sol", u, PRICES) == pytest.approx((10_000*2 + 10_000*2.5 + 80_000*0.1 + 2_000*10) / 1e6)
    assert llm_cost_usd("gpt-6-luna", Usage(644, 585), PRICES) == pytest.approx((644*0.1 + 585*0.5) / 1e6)

def test_reservation_estimate_uses_the_output_ceiling() -> None:
    assert llm_worst_case_usd("gpt-6.1-sol", 10_000, 16_000, PRICES) == pytest.approx((10_000*2.5 + 16_000*10) / 1e6)
    assert llm_worst_case_usd("gpt-6-luna", 10_000, 8_000, PRICES) == pytest.approx((10_000*0.125 + 8_000*0.5) / 1e6)

def test_unknown_model_priced_at_table_maximum() -> None:
    assert llm_cost_usd("gpt-unknown", Usage(1_000_000, 0), PRICES) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="price table"):
        llm_cost_usd("gpt-6.1-sol", Usage(1, 1), PricesCfg())

def test_estimate_input_tokens_is_conservative() -> None:
    req = LLMRequest(stage="research", model="m", system="s" * 400,
                     messages=[{"role": "user", "content": "x" * 800}], max_tokens=10, effort="medium")
    assert estimate_input_tokens(req) >= (400 + 800) // 2

def test_x_reads_usd() -> None:
    assert x_reads_usd(1_000, PRICES) == pytest.approx(5.0)
```

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/budget/test_costs.py -q`. Expect FAIL with `ModuleNotFoundError: squeeze_hunter.budget`.
- [ ] **Step 3: Implement.**
  - Private `_rates(model, prices) -> ModelPriceCfg`:
    - an empty table raises `ValueError("empty price table")`;
    - an unknown model gets a synthetic `ModelPriceCfg` whose four rates are each the maximum over the table, and logs `budget_unknown_model_priced_at_max`.
    - (No fallback-model rates: OpenAI has no server-side model fallbacks.)
  - `llm_cost_usd` = `(max(input − cache_creation − cache_read, 0)×in + cache_creation×cache_write + cache_read×cache_read + output×out) / 1e6` (`Usage` counts are inclusive totals; reasoning tokens are already in `output`).
  - `llm_worst_case_usd` (name kept; it is the reservation **estimate**, not a bound, because the relay ignores `max_output_tokens`): `(est_input × max(in, cache_write) + max_tokens × out) / 1e6`, where `max_tokens` is the stage's `output_token_ceiling`.
  - `estimate_input_tokens` = `ceil(len(json.dumps({"system", "messages", "tools", "schema"}, default=str).encode()) / 2)`.
  - `x_reads_usd` = `n_reads × x_post_read_usd`.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/budget/test_costs.py -q`.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/budget tests/budget
git commit -m 'feat(budget): Price LLM calls and their reservation estimate from the YAML table' -m 'Actual cost splits the inclusive input count into uncached, cached and cache-write tokens, plus output including reasoning, at OpenAI list prices used as a proxy. The reservation estimate books every input token at the higher of input and cache-write rates plus the stage output ceiling; the relay ignores max_output_tokens, so it is an estimate, not a bound. Unknown models are priced at the table maximum. Spec 2026-12-12 section 8.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 6: `BudgetLedger`

**Files:**
- Modify `src/squeeze_hunter/budget/ledger.py`.
- Modify `src/squeeze_hunter/data/cache.py`: add `path_for` and `list_partitions` after `_path` (L36-39).
- Modify `src/squeeze_hunter/trading_calendar.py`: add `session_on_or_before` after P1's `previous_session`.
- Create `tests/budget/test_ledger.py`.

**Interfaces:**
- Produces, verbatim from the index: `Reservation`, `BudgetLedger.__init__/reserve/settle/keep_reserved/session_spent/month_spent/grant_remaining`.
- Produces `class LedgerCorruptError(RuntimeError)`.
- Produces the public read-only attribute `BudgetLedger.cfg: BudgetCfg` (P4's tool loop reads `ledger.cfg.prices`).
- Produces `ParquetCache.path_for(domain: str, partition_key: str) -> Path` (validated) and `ParquetCache.list_partitions(domain: str) -> list[str]` (sorted stems of `*.parquet`; `[]` when the domain directory is missing).
- Produces `trading_calendar.session_on_or_before(d: date) -> date` (`d` if it is a trading day, else `previous_session(d)`).

- [ ] **Step 1: Write the failing tests.**

```python
SESSION = date(2026, 12, 14)                     # Monday
CLOCK = lambda: datetime(2026, 12, 14, 23, 0, tzinfo=UTC)  # noqa: E731
def _cfg(**over) -> BudgetCfg:
    base = dict(llm_usd_per_trading_session=9, x_usd_per_trading_session=5, monthly_usd=350,
                evaluation=EvaluationBudgetCfg(initial_grant_usd=300))
    return BudgetCfg(**{**base, **over})
def _led(root, **over): return BudgetLedger(root, _cfg(**over), clock=CLOCK)
async def _llm(led, usd, session=SESSION, ns="live"):
    return await led.reserve(kind="llm", namespace=ns, session=session, stage="research", usd=usd)

async def test_budget_exhaustion_refuses_reservation(tmp_path) -> None:
    led = _led(tmp_path)
    assert led.cfg.monthly_usd == 350
    got = [await _llm(led, 2.0) for _ in range(5)]
    assert [r is not None for r in got] == [True, True, True, True, False]
    assert led.session_spent(SESSION, "llm") == pytest.approx(8.0)
    assert await led.reserve(kind="x", namespace="live", session=SESSION, stage="x", usd=4.0) is not None

async def test_settle_replaces_reservation_with_actual_cost(tmp_path) -> None:
    led = _led(tmp_path)
    r = await _llm(led, 6.0)
    await led.settle(r, actual_usd=0.5, detail={"model": "gpt-6.1-sol"})
    assert led.session_spent(SESSION, "llm") == pytest.approx(0.5)
    with pytest.raises(ValueError, match="already"):
        await led.settle(r, actual_usd=0.5, detail={})
    assert await _llm(led, 8.0) is not None

async def test_ledger_charges_winter_evening_call_to_its_et_session_month(tmp_path) -> None:
    now = datetime(2026, 12, 1, 1, 30, tzinfo=UTC)       # Mon 2026-11-30 20:30 EST
    session = session_on_or_before(now.astimezone(NY).date())
    assert session == date(2026, 11, 30)
    led = BudgetLedger(tmp_path, _cfg(), clock=lambda: now)
    assert await _llm(led, 1.0, session=session) is not None
    assert (tmp_path / "budget" / "live__2026-11-30.parquet").is_file()
    assert (led.month_spent(2026, 11), led.month_spent(2026, 12)) == (pytest.approx(1.0), 0.0)

async def test_non_trading_session_refuses_every_reservation(tmp_path) -> None:
    led = _led(tmp_path)
    for d in (date(2026, 12, 12), date(2026, 12, 25)):   # Saturday, Christmas
        assert await _llm(led, 0.01, session=d) is None
        assert await _llm(led, 0.01, session=d, ns="sim-run1") is None

async def test_monthly_cap_refuses_across_sessions(tmp_path) -> None:
    led = _led(tmp_path, monthly_usd=10)
    assert await _llm(led, 5.0, session=date(2026, 12, 14)) is not None
    assert await _llm(led, 5.0, session=date(2026, 12, 15)) is not None
    assert await _llm(led, 0.5, session=date(2026, 12, 16)) is None

async def test_evaluation_spends_grant_once_then_monthly_cap(tmp_path) -> None:
    led = _led(tmp_path, monthly_usd=10, evaluation=EvaluationBudgetCfg(initial_grant_usd=3))
    d = date(2026, 7, 6)
    assert await _llm(led, 3.0, session=d, ns="sim-run1") is not None
    assert (led.grant_remaining(), led.month_spent(2026, 12)) == (0.0, 0.0)
    assert await _llm(led, 2.0, session=d, ns="sim-run1") is not None
    # a July sim session spent in December counts against December's cap, not July's
    assert (led.month_spent(2026, 7), led.month_spent(2026, 12)) == (0.0, pytest.approx(2.0))
    assert await _llm(led, 9.0, session=d, ns="sim-run1") is None
    with pytest.raises(ValueError, match="evaluation"):
        await led.reserve(kind="llm", namespace="live", session=SESSION, stage="s", usd=1.0, evaluation=True)

async def test_two_ledgers_on_one_root_cannot_overspend_the_session_cap(tmp_path) -> None:
    a, b = _led(tmp_path), _led(tmp_path)
    got = await asyncio.gather(*[_llm(a if i % 2 else b, 1.0) for i in range(20)])
    assert sum(r is not None for r in got) == 9
    assert b.session_spent(SESSION, "llm") == pytest.approx(9.0)

async def test_corrupt_ledger_partition_fails_closed(tmp_path) -> None:
    p = tmp_path / "budget" / "live__2026-12-14.parquet"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"not parquet")
    with pytest.raises(LedgerCorruptError):
        await _llm(_led(tmp_path), 1.0)

async def test_reserve_rejects_non_finite_or_non_positive_usd(tmp_path) -> None:
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            await _llm(_led(tmp_path), bad)
```

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/budget/test_ledger.py -q`. Expect FAIL with `ImportError: cannot import name 'BudgetLedger'`.
- [ ] **Step 3: Implement.**
  - **Rows** (one parquet row per event, columns in this order): `event` (`reserve` | `settle` | `keep`), `reservation_id`, `kind`, `namespace`, `session` (ISO), `stage`, `usd`, `funding` (`cap` | `grant`), `evaluation`, `reason`, `detail` (JSON string), `ts` (ISO UTC from `clock`), `spend_month` (`YYYY-MM`, the ET month of `clock()` when the reservation was made; settle/keep rows copy it from their reserve row).
  - **Amounts:** each `reservation_id` counts its `settle` usd if one exists; otherwise its `reserve` usd, covering both kept and unsettled-after-crash reservations.
    - `session_spent` sums the partition `{namespace}__{session}` for `kind`.
    - `month_spent` sums `funding == "cap"` over all partitions by `spend_month`, i.e. by when the money was spent, not by the session it was spent on. For live the two agree (calls run on the session's own ET date); for a sim of past sessions only the spend month is right, otherwise post-grant sim spend would land in past months and escape `monthly_usd`.
    - `grant_remaining = max(0, initial_grant_usd − Σ grant-funded)`.
  - **`reserve`:**
    1. `usd` must be finite and > 0, and `kind ∈ {"llm","x"}`; otherwise `ValueError`.
    2. If `not is_trading_day(session)`, return `None`.
    3. Validate the namespace regex; `evaluation and namespace == "live"` raises `ValueError`; `evaluation = namespace != "live"`.
    4. Then, inside `async with self._lock` → `asyncio.to_thread(self._reserve_locked, …)` holding `fcntl.flock(LOCK_EX)` on `{root}/budget/.lock`:
       - **Evaluation:** funding is `grant` if `grant_remaining() >= usd`, else `cap`.
       - **Live:** refuse when `session_spent + usd` exceeds the per-kind session cap; funding is `cap`.
       - A `cap` funding is refused when `month_spent + usd > monthly_usd`.
       - On success, append the reserve row and return `Reservation(id=uuid4().hex, …)`.
    5. Every refusal logs `budget_reservation_refused` with the reason (`non_trading_session` | `session_cap` | `monthly_cap`), kind, stage, usd and session.
  - **`settle` / `keep_reserved`:** under the same locks, append a `settle` row (usd = `actual_usd`, which must be finite and ≥ 0) or a `keep` row (usd = reserved, `reason`). A second settle or keep for one id raises `ValueError("reservation … already settled")`. A settle above the reservation is booked in full (the relay ignores `max_output_tokens`, so this is expected now and then): it logs `budget_settle_above_reservation` with stage, model and both amounts, and writes `over_reservation_usd` (actual − reserved) into the settle row's `detail`.
  - **Append is atomic:** read the partition, concat, write `<name>.parquet.tmp`, then `os.replace`.
  - **Reads:** a read failing with `pyarrow.ArrowInvalid` or `OSError` raises `LedgerCorruptError(path)`.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/budget/test_ledger.py -q`, then the fast suite.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/budget/ledger.py src/squeeze_hunter/data/cache.py src/squeeze_hunter/trading_calendar.py tests/budget/test_ledger.py
git commit -m 'feat(budget): Add the cross-process budget ledger' -m 'Session-keyed budget partitions are the only source of truth. Every reservation recomputes session, month and grant totals under an asyncio lock plus an fcntl lock, so the daemon and CLI runs cannot overspend together, and a corrupt partition fails closed. Unsettled reservations count at their worst case. Non-trading sessions refuse everything; sim namespaces spend the one-time evaluation grant first and then the monthly cap. Spec 2026-12-12 section 8.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 7: `charged_create` and the cancelled-call rule

**Files:**
- Modify `src/squeeze_hunter/budget/ledger.py`.
- Create `tests/budget/test_charged_create.py`.

**Interfaces:**
- Produces `async def charged_create(client: LLMClient, ledger: BudgetLedger, request: LLMRequest, *, namespace: str, session: date, prices: PricesCfg) -> LLMResponse | None`. `None` means the reservation was refused and nothing was sent.
- Produces `def settle_cost_usd(request_model: str, resp: LLMResponse, prices: PricesCfg, *, reserved_usd: float) -> float`, the one settle rule every LLM path uses (P4's tool loop imports it): the dearer of the requested and the served model's `llm_cost_usd`; if the served model is not in `prices.models`, or `resp.usage.reported` is False (the provider omitted usage), `reserved_usd` (the estimate).

- [ ] **Step 1: Write the failing tests.**

```python
REQ = LLMRequest(stage="research", model="gpt-6.1-sol", system="s", messages=[{"role": "user", "content": "q"}],
                 max_tokens=1_000, effort="medium")
WORST = llm_worst_case_usd(REQ.model, estimate_input_tokens(REQ), REQ.max_tokens, PRICES)

async def test_cancelled_call_keeps_worst_case_reservation(tmp_path) -> None:
    led = _led(tmp_path)
    started = asyncio.Event()
    class _Hang:
        async def create(self, request):
            started.set()
            await asyncio.Event().wait()
    task = asyncio.create_task(charged_create(_Hang(), led, REQ, namespace="live", session=SESSION, prices=PRICES))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert led.session_spent(SESSION, "llm") == pytest.approx(WORST)
    with pytest.raises(TimeoutError):
        await charged_create(FakeLLMClient([TimeoutError("t")]), led, REQ, namespace="live", session=SESSION, prices=PRICES)
    assert led.session_spent(SESSION, "llm") == pytest.approx(2 * WORST)

async def test_charged_create_settles_at_the_dearer_of_requested_and_served_price(tmp_path) -> None:
    led = _led(tmp_path)
    resp = text_response("ok", model="gpt-6-luna", usage=Usage(1_000, 500))   # served cheaper than requested
    out = await charged_create(FakeLLMClient([resp]), led, REQ, namespace="live", session=SESSION, prices=PRICES)
    assert out is resp
    assert led.session_spent(SESSION, "llm") == pytest.approx((1_000 * 2 + 500 * 10) / 1e6)

async def test_charged_create_books_actual_cost_above_the_estimate(tmp_path) -> None:
    led = _led(tmp_path)
    resp = text_response("ok", usage=Usage(1_000, 50_000))     # relay ignored the 1_000-token ceiling
    await charged_create(FakeLLMClient([resp]), led, REQ, namespace="live", session=SESSION, prices=PRICES)
    actual = (1_000 * 2 + 50_000 * 10) / 1e6
    assert actual > WORST and led.session_spent(SESSION, "llm") == pytest.approx(actual)
    settle = read_ledger_rows(tmp_path, SESSION).query("event == 'settle'").iloc[0]
    assert json.loads(settle["detail"])["over_reservation_usd"] == pytest.approx(actual - WORST)

async def test_charged_create_returns_none_without_calling_when_refused(tmp_path) -> None:
    fake = FakeLLMClient([])
    out = await charged_create(fake, _led(tmp_path, llm_usd_per_trading_session=0.0001), REQ,
                               namespace="live", session=SESSION, prices=PRICES)
    assert out is None and fake.requests == []

def test_settle_cost_charges_worst_case_for_unpriced_served_model() -> None:
    resp = text_response("ok", model="gpt-unknown-9", usage=Usage(10, 10))
    assert settle_cost_usd(REQ.model, resp, PRICES, reserved_usd=WORST) == WORST

def test_settle_cost_charges_the_reservation_when_usage_is_missing() -> None:
    resp = text_response("ok", usage=Usage(0, 0, reported=False))
    assert settle_cost_usd(REQ.model, resp, PRICES, reserved_usd=WORST) == WORST
```

Import `_led`, `SESSION` from `tests.budget.test_ledger` and `PRICES` from `tests.budget.test_costs`. `read_ledger_rows(root, session)` is a small test helper that reads `{root}/budget/live__{session}.parquet`.

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/budget/test_charged_create.py -q`. Expect FAIL with `ImportError: cannot import name 'charged_create'`.
- [ ] **Step 3: Implement.**
  1. Reserve `llm_worst_case_usd(request.model, estimate_input_tokens(request), request.max_tokens, prices)` (the estimate with the stage's output ceiling); if refused, return `None`. The reservation is the per-call cap check: it runs before every call.
  2. Run `resp = await client.create(request)` inside `try/finally`. If `resp` was not obtained (any exception, `CancelledError` included), the `finally` calls `await asyncio.shield(ledger.keep_reserved(res, reason="call_not_completed"))`, and the exception propagates.
  3. On success, settle at `settle_cost_usd(request.model, resp, prices, reserved_usd=res.usd)`. Pass `detail={"model", "request_id", "stop_reason", "usage": asdict(resp.usage)}`.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/budget/test_charged_create.py -q`.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/budget/ledger.py tests/budget/test_charged_create.py
git commit -m 'feat(budget): Charge every LLM call through a reservation estimate' -m 'charged_create reserves before sending, settles at the dearer of the requested and the serving model, books actual cost above the estimate in full and records the overshoot, charges the reservation when usage is missing, and keeps the reservation as spend when the call is cancelled, times out or errors after it was sent. A refused reservation sends nothing. Spec 2026-12-12 section 8.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 8: Agent rows in `propose_entries` and the new `EntryDecision` fields

**Files:**
- Modify `src/squeeze_hunter/execution/decisions.py`: `EntryDecision` (L185-192) and `propose_entries` (L195-283).
- Create `tests/execution/test_agent_entries.py`.

**Interfaces:**
- Produces, from the index:
  - `EntryDecision` with trailing `source="factor", run_id=None, report_id=None, invalidation_price=None, horizon_sessions=None, target_weight=None`;
  - `propose_entries(..., agent_max_weight: float | None = None)`.
- Produces `SETUP_LABELS = frozenset({"CAR", "GME", "Mixed"})`.

- [ ] **Step 1: Write the failing tests.** Reuse `_ctx` and `_ranked` from `tests.execution.test_decisions`.

```python
def _agent(*rows) -> pd.DataFrame:
    return pd.DataFrame([{"ticker": t, "score": c, "setup_type": s, "target_weight": w, "run_id": "run-1",
                          "report_id": f"rep-{t}", "invalidation_price": 80.0, "horizon_sessions": 10}
                         for t, c, s, w in rows])
def _propose(frame, ctx=None, **kw):
    return propose_entries(frame, PortfolioState(100_000, 100_000, 0.0), ctx or _ctx(), Settings(),
                           score_threshold=0.6, stats_for_setup=lambda s: SetupStats(0, 0, None),
                           **({"agent_max_weight": 0.04} | kw))

def test_agent_row_sized_by_weight_capped_at_max_position_weight() -> None:
    out = _propose(_agent(("GME", 0.8, "CAR", 0.10), ("AMC", 0.7, "Mixed", 0.02)))
    assert [(d.ticker, d.accepted, d.size_usd) for d in out] == [("GME", True, pytest.approx(4_000.0)), ("AMC", True, pytest.approx(2_000.0))]
    g = out[0]
    assert (g.source, g.run_id, g.report_id, g.invalidation_price, g.horizon_sessions, g.target_weight) == ("agent", "run-1", "rep-GME", 80.0, 10, 0.10)

def test_agent_row_still_runs_every_gate() -> None:
    out = _propose(_agent(("GME", 0.8, "CAR", 0.04), ("AMC", 0.5, "CAR", 0.04)), _ctx(earnings_within_3_days={"GME": True}))
    assert out[0].size_usd == pytest.approx(2_000.0)
    assert (out[1].accepted, out[1].reason) == (False, "score_below_threshold")

def test_agent_row_nan_weight_rejected_invalid_size_cap() -> None:
    for w in (float("nan"), None, float("inf"), 0.0, -0.01):
        d = _propose(_agent(("GME", 0.8, "CAR", w)))[0]
        assert (d.accepted, d.reason, d.size_usd, d.source) == (False, "invalid_size_cap", 0.0, "agent")

def test_unknown_setup_label_rejected_invalid_setup() -> None:
    for label in ("Weak", "car", "Squeeze", ""):
        assert _propose(_agent(("GME", 0.8, label, 0.04)))[0].reason == "invalid_setup"

def test_nan_score_rejected_invalid_score() -> None:
    assert _propose(_agent(("GME", float("nan"), "Squeeze", float("nan"))))[0].reason == "invalid_score"

def test_factor_rows_keep_kelly_and_default_agent_fields() -> None:
    plain = propose_entries(_ranked(("GME", 9.0, "CAR")), PortfolioState(100_000, 100_000, 0.0), _ctx(), Settings(),
                            score_threshold=8.0, stats_for_setup=lambda s: SetupStats(0, 0, None))
    with_cap = propose_entries(_ranked(("GME", 9.0, "CAR")), PortfolioState(100_000, 100_000, 0.0), _ctx(), Settings(),
                               score_threshold=8.0, stats_for_setup=lambda s: SetupStats(0, 0, None), agent_max_weight=0.04)
    assert with_cap == plain
    assert (plain[0].source, plain[0].run_id, plain[0].target_weight) == ("factor", None, None)

def test_agent_rows_require_agent_max_weight() -> None:
    with pytest.raises(ValueError, match="agent_max_weight"):
        _propose(_agent(("GME", 0.8, "CAR", 0.04)), agent_max_weight=None)
```

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/execution/test_agent_entries.py -q`. Expect FAIL with `TypeError: propose_entries() got an unexpected keyword argument 'agent_max_weight'`.
- [ ] **Step 3: Implement.**
  - A frame is agent-sourced iff `"target_weight" in ranked.columns`. If agent-sourced and `agent_max_weight is None`, raise `ValueError`.
  - A private `_agent_fields(row) -> dict` maps `run_id`, `report_id`, `invalidation_price`, `horizon_sessions` and `target_weight`:
    - NaN or a missing column becomes `None`;
    - an integral float horizon becomes `int`, any other horizon `None`;
    - every decision for an agent row carries these fields and `source="agent"`.
  - Row order of checks:
    1. P1's `invalid_score` (every row);
    2. for agent rows, `invalid_setup` (label not in `SETUP_LABELS`);
    3. for agent rows, `invalid_size_cap` (weight `None`, non-finite, or ≤ 0);
    4. the existing daily cap;
    5. the target: for agent rows `min(w, agent_max_weight) × work.equity_usd`, skipping Kelly, `weak_setup` and `kelly_zero`; for factor rows unchanged;
    6. `evaluate_gates` unchanged.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/execution/test_agent_entries.py tests/execution/test_decisions.py -q`, then the two golden files.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/execution/decisions.py tests/execution/test_agent_entries.py
git commit -m 'feat(entries): Size agent rows by capped target weight with strict labels' -m 'A ranked frame carrying a target_weight column is an agent plan: each row is sized min(target_weight, agents.max_position_weight) times equity instead of Kelly and then runs every pre-trade gate. A missing or non-finite weight is invalid_size_cap and a label outside CAR, GME, Mixed is invalid_setup. EntryDecision gains defaulted source, run_id, report_id, invalidation_price, horizon_sessions and target_weight. Spec 2026-12-12 section 6.2.' -m 'Factor path: frames without target_weight take the old code; both golden tests pass unmodified.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 9: Additive `DecisionLog` columns

**Files:**
- Modify `src/squeeze_hunter/execution/decision_log.py`: `COLUMNS` (L19-28) and `record` (L35-49).
- Create `tests/execution/test_decision_log_columns.py`.

**Interfaces:**
- Produces `COLUMNS` = the eight legacy columns plus trailing `run_id`, `conviction`, `target_weight` (index).

- [ ] **Step 1: Write the failing tests.**

```python
LEGACY = ["date", "ticker", "score", "setup_type", "accepted", "reason", "size_usd", "source"]

def test_decision_log_records_run_id_conviction_and_target_weight() -> None:
    log = DecisionLog()
    log.record(datetime(2026, 6, 9, tzinfo=UTC), [
        EntryDecision("GME", 0.8, "CAR", True, None, 4000.0, source="agent", run_id="run-1", target_weight=0.04),
        EntryDecision("AMC", 9.0, "CAR", False, "kelly_zero", 0.0)], source="backtest")
    f = log.to_frame()
    assert list(f.columns) == [*LEGACY, "run_id", "conviction", "target_weight"]
    agent, factor = f.iloc[0], f.iloc[1]
    assert (agent["run_id"], agent["conviction"], agent["target_weight"]) == ("run-1", 0.8, 0.04)
    assert factor["run_id"] is None and math.isnan(factor["conviction"]) and math.isnan(factor["target_weight"])
```

- [ ] **Step 2: Run it, expect FAIL.** Run `uv run pytest tests/execution/test_decision_log_columns.py -q`. Expect FAIL on the column-list assertion.
- [ ] **Step 3: Implement.**
  - `run_id = d.run_id`;
  - `conviction = float(d.score)` if `d.source == "agent"`, else `math.nan`;
  - `target_weight = float(d.target_weight)` if not `None`, else `math.nan`;
  - `explain` is unchanged.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/execution/test_decision_log_columns.py tests/test_cli_explain.py -q`, then the two golden files. The decision golden compares only the legacy columns.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/execution/decision_log.py tests/execution/test_decision_log_columns.py
git commit -m 'feat(decision-log): Add run_id, conviction and target_weight columns' -m 'Additive trailing columns so explain can follow an agent decision back to its run. Factor rows carry no run and NaN conviction and weight. Spec 2026-12-12 section 9.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 10: Agent meta validation and `position_meta_from_decision`

**Files:**
- Create `src/squeeze_hunter/execution/agent_meta.py`.
- Modify `src/squeeze_hunter/execution/book.py`: add a helper after `new_position_meta` (L29-50); import `EntryDecision` under `TYPE_CHECKING` only, to avoid a cycle.
- Create `tests/execution/test_agent_meta.py`.

**Interfaces:**
- Produces, from the index:
  - `validate_agent_meta(meta: dict[str, Any]) -> list[str]`;
  - `position_meta_from_decision(decision: EntryDecision, *, qty: int, entry_price: float, entry_commission_per_share: float = 0.0) -> dict[str, Any]`.
- Produces `POSITION_SOURCES = frozenset({"factor","agent","adopted"})`, `AGENT_META_KEYS` (the seven agent keys from the index) and `position_source(meta: Mapping[str, Any]) -> str` (missing → `"factor"`).

- [ ] **Step 1: Write the failing tests.**

```python
D9 = date(2026, 6, 9)
def _agent_meta(**over):
    m = new_position_meta(ticker="GME", qty=100, entry_price=100.0, score=0.8, setup_type="CAR")
    m.update(source="agent", agent_stop_price=85.0, horizon_sessions=10, run_id="run-1", report_id="rep-1", agent_trimmed=False)
    m.update(over)
    return m

def test_validate_agent_meta_drops_invalid_fields() -> None:
    m = _agent_meta(agent_stop_price=float("nan"), horizon_sessions=2.5, agent_trimmed="yes", run_id=7,
                    agent_action={"action": "sell", "session": "2026-06-09", "run_id": "r"}, last_review_session="no")
    dropped = validate_agent_meta(m)
    assert sorted(dropped) == ["agent_action", "agent_stop_price", "agent_trimmed", "horizon_sessions", "last_review_session", "run_id"]
    assert not set(dropped) & m.keys()
    for bad in (0.0, -5.0, float("inf"), True, "85"):
        assert validate_agent_meta(_agent_meta(agent_stop_price=bad)) == ["agent_stop_price"]

def test_validate_agent_meta_parses_iso_action_session() -> None:
    m = _agent_meta(agent_action={"action": "exit", "session": "2026-06-09", "run_id": "run-2"},
                    horizon_sessions=10.0, last_review_session="2026-06-08")
    assert validate_agent_meta(m) == []
    assert m["agent_action"] == {"action": "exit", "session": D9, "run_id": "run-2"}
    assert m["horizon_sessions"] == 10 and type(m["horizon_sessions"]) is int
    assert m["last_review_session"] == date(2026, 6, 8)
    stale = {"action": "trim", "session": D9, "run_id": "r", "reason": "agent_review_stale"}
    assert validate_agent_meta(_agent_meta(agent_action=stale)) == []
    assert validate_agent_meta(_agent_meta(agent_action={**stale, "reason": "because"})) == ["agent_action"]

def test_non_agent_positions_lose_agent_keys() -> None:
    f = new_position_meta(ticker="GME", qty=10, entry_price=100.0, score=9.0, setup_type="CAR")
    assert validate_agent_meta(f) == [] and position_source(f) == "factor"
    f.update(source="factor", agent_stop_price=85.0, agent_action={"action": "exit", "session": D9, "run_id": "r"})
    assert sorted(validate_agent_meta(f)) == ["agent_action", "agent_stop_price"]
    weird = _agent_meta(source="robot")
    assert "source" in validate_agent_meta(weird)
    assert weird["source"] == "adopted" and "agent_stop_price" not in weird

def test_non_finite_scores_are_neutralised() -> None:
    m = _agent_meta(current_score=float("nan"), entry_score=float("inf"))
    assert sorted(validate_agent_meta(m)) == ["current_score", "entry_score"]
    assert "current_score" not in m and m["entry_score"] == 0.0

def test_position_meta_from_decision_factor_matches_new_position_meta() -> None:
    d = EntryDecision("GME", 9.0, "CAR", True, None, 5000.0)
    got = position_meta_from_decision(d, qty=50, entry_price=100.0, entry_commission_per_share=0.01)
    assert got == {**new_position_meta(ticker="GME", qty=50, entry_price=100.0, score=9.0, setup_type="CAR",
                                       entry_commission_per_share=0.01), "source": "factor"}

def test_position_meta_from_decision_agent_sets_stop_horizon_and_ids() -> None:
    d = EntryDecision("GME", 0.8, "CAR", True, None, 4000.0, source="agent", run_id="run-1", report_id="rep-1",
                      invalidation_price=85.0, horizon_sessions=10, target_weight=0.04)
    got = position_meta_from_decision(d, qty=40, entry_price=100.0)
    keys = ("source", "agent_stop_price", "horizon_sessions", "run_id", "report_id", "agent_trimmed", "entry_score")
    assert {k: got[k] for k in keys} == {"source": "agent", "agent_stop_price": 85.0, "horizon_sessions": 10,
                                         "run_id": "run-1", "report_id": "rep-1", "agent_trimmed": False, "entry_score": 0.8}

def test_nan_horizon_dropped_by_meta_helper() -> None:
    d = EntryDecision("GME", 0.8, "CAR", True, None, 4000.0, source="agent", run_id="run-1",
                      invalidation_price=float("nan"), horizon_sessions=None, target_weight=0.04)
    got = position_meta_from_decision(d, qty=40, entry_price=100.0)
    assert "agent_stop_price" not in got and "horizon_sessions" not in got
```

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/execution/test_agent_meta.py -q`. Expect FAIL with `ModuleNotFoundError: squeeze_hunter.execution.agent_meta`.
- [ ] **Step 3: Implement `validate_agent_meta`.** It mutates in place and returns the dropped names in key order. Rules:
  - **`source`:** an invalid value is replaced by `"adopted"` (conservative: no source rescores it, every stop still runs) and reported as `"source"`.
  - **`entry_score` / `current_score`:** a non-finite or non-numeric `entry_score` (a `bool` or `str` counts as non-numeric) becomes `0.0` (reported). A non-finite or non-numeric `current_score` is removed (reported), so `decide_exit` falls back to `entry_score`.
  - **Non-agent positions:** every `AGENT_META_KEYS` entry present is removed and reported.
  - **Agent positions:**
    - `agent_stop_price` must be a real (not `bool`), finite number > 0;
    - `horizon_sessions` must be `Integral` (not `bool`) or an integral float ≥ 1, coerced to `int`;
    - `agent_action` must be a dict with `action ∈ {"trim","exit"}`, a `session` that is a `date` or ISO string (coerced to `date`), a `run_id` that is a `str` or `None`, and an optional `reason ∈ {"agent_review_stale"}`; otherwise the whole dict is dropped;
    - `agent_trimmed` must be a `bool`;
    - `run_id` and `report_id` must be a `str` or `None`;
    - `last_review_session` must be a date or ISO string, coerced to `date`;
    - a `None` value for `agent_stop_price` or `horizon_sessions` is removed silently.
- [ ] **Step 4: Implement `position_meta_from_decision`.**
  - Start from `new_position_meta(...)` with `score=decision.score` and `setup_type=decision.setup_type`, then set `source = decision.source`.
  - For agent decisions, also set `agent_stop_price`, `horizon_sessions`, `run_id`, `report_id` and `agent_trimmed=False`.
  - Then run `validate_agent_meta` and log `position_meta_dropped` if anything was dropped.
- [ ] **Step 5: Run and expect PASS.** Run `uv run pytest tests/execution/test_agent_meta.py -q`.
- [ ] **Step 6: Commit.**

```bash
git add src/squeeze_hunter/execution/agent_meta.py src/squeeze_hunter/execution/book.py tests/execution/test_agent_meta.py
git commit -m 'feat(book): Validate agent position meta and build meta from an entry decision' -m 'position_meta_from_decision is the one helper both the runner fill and the live entry fill will use; it records the owning source and, for agent entries, the invalidation stop, horizon and run ids. validate_agent_meta drops invalid agent fields in place, parses ISO action sessions back to dates, removes agent keys from non-agent positions and neutralises non-finite scores. Spec 2026-12-12 sections 6.1, 6.2 and 6.3.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 11: Agent stop arms in `decide_exit`: invalidation, trailing, horizon

**Files:**
- Modify `src/squeeze_hunter/risk/stops.py`: `StopState` (L9-21) and `evaluate_stops` (L54-56).
- Modify `src/squeeze_hunter/execution/decisions.py`: `StopParams` (L34-56), `_PRICE_TRIGGERED` (L107), `decide_exit` (L110-146).
- Modify `src/squeeze_hunter/execution/lifecycle.py`: the `LifecycleState` fields (L29-50) and the `StopParams(...)` call (L235-247).
- Modify `src/squeeze_hunter/runtime.py`: `setup` stop wiring (L168-176).
- Create `tests/execution/test_agent_exits.py`.

**Interfaces:**
- Produces `StopState.agent_stop_price: float | None = None` and `StopParams.agent_trailing: float`. The latter is a required last field; `from_settings` uses `abs(settings.agents.trailing_stop)`.
- Produces `LifecycleState.agent_trailing: float = 0.20`.
- Exit reason: `agent_invalidation` (price-triggered).

- [ ] **Step 1: Write the failing tests.**

```python
P = StopParams.from_settings(Settings())
def q(px): return MarkSnapshot.from_quote(px)
def _bar(o, h, lo, c): return Bar(ticker="GME", ts=datetime(2026, 6, 10, 4, tzinfo=UTC), open=o, high=h, low=lo, close=c, volume=1_000_000)
def _factor_meta(**over):
    m = new_position_meta(ticker="GME", qty=100, entry_price=100.0, score=9.0, setup_type="CAR") | {"source": "factor"}
    return m | over
def _agent_meta(**over):
    m = new_position_meta(ticker="GME", qty=100, entry_price=100.0, score=0.8, setup_type="CAR")
    return m | {"source": "agent", "agent_trimmed": False, "run_id": "run-1"} | over

def test_agent_invalidation_is_price_triggered_and_fills_at_low() -> None:
    m = _agent_meta(agent_stop_price=95.0)
    d = decide_exit(m, MarkSnapshot.from_bar(_bar(99, 100, 94, 98)), P)
    assert (d.action, d.reason, d.price_triggered, d.fill_reference) == ("exit", "agent_invalidation", True, 94.0)
    assert decide_exit(m, MarkSnapshot.from_bar(_bar(99, 100, 96, 98)), P).action == "hold"

def test_agent_stop_below_hard_stop_level_never_fires_before_hard_stop() -> None:
    m = _agent_meta(agent_stop_price=80.0)                  # hard-stop level is 88
    assert decide_exit(m, q(87.0), P).reason == "hard_stop"
    assert decide_exit(m, q(89.0), P).action == "hold"

def test_agent_trailing_uses_agents_trailing_for_every_label() -> None:
    for label in ("CAR", "GME", "Mixed"):
        assert decide_exit(_agent_meta(setup_type=label, peak_price=150.0), q(118.5), P).reason == "trailing_stop"
    assert decide_exit(_factor_meta(setup_type="GME", peak_price=150.0), q(118.5), P).action == "hold"

def test_agent_horizon_shortens_time_stop() -> None:
    assert decide_exit(_agent_meta(horizon_sessions=5, bars_held=5), q(100.0), P).reason == "time_stop"
    assert decide_exit(_agent_meta(horizon_sessions=5, bars_held=4), q(100.0), P).action == "hold"
    assert decide_exit(_agent_meta(horizon_sessions=30, bars_held=21), q(100.0), P).reason == "time_stop"

def test_nan_horizon_falls_back_to_global_time_stop() -> None:
    m = _agent_meta(horizon_sessions=float("nan"), bars_held=20)
    assert decide_exit(m, q(100.0), P).action == "hold"      # an unvalidated NaN is ignored by the core
    validate_agent_meta(m)
    assert "horizon_sessions" not in m
    m["bars_held"] = 21
    assert decide_exit(m, q(100.0), P).reason == "time_stop"

def test_factor_position_ignores_agent_keys() -> None:
    f = _factor_meta(agent_stop_price=99.0, horizon_sessions=1, bars_held=3)
    assert decide_exit(f, q(98.0), P).action == "hold"
```

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/execution/test_agent_exits.py -q`. Expect FAIL: the agent stop never fires (`hold`) and the trailing and horizon arms do not apply.
- [ ] **Step 3: Implement.**
  - `evaluate_stops`: directly after the hard-stop return, add `if state.agent_stop_price is not None and current_price <= state.agent_stop_price: return StopSignal("exit", "agent_invalidation")`.
  - `_PRICE_TRIGGERED` gains `"agent_invalidation"`.
  - `decide_exit` computes `agent = position_source(meta) == "agent"`. For agent positions only:
    - pass the stop price, if it is a real, finite, positive number (defence in depth after validation);
    - pass `params.agent_trailing` as all three trailing widths;
    - set the time stop to `min(params.time_stop_bars, h)` when `h` is an `int` (not `bool`) ≥ 1.
  - Factor and adopted positions pass exactly today's arguments.
  - The lifecycle passes `agent_trailing=state.agent_trailing`.
  - `setup` sets `self.lifecycle_state.agent_trailing = abs(self.settings.agents.trailing_stop)`.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/execution/test_agent_exits.py tests/execution/test_decisions.py tests/risk -q`, then the fast suite and the two golden files.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/risk/stops.py src/squeeze_hunter/execution/decisions.py src/squeeze_hunter/execution/lifecycle.py src/squeeze_hunter/runtime.py tests/execution/test_agent_exits.py
git commit -m 'feat(exits): Add the agent invalidation stop, agent trailing width and horizon time stop' -m 'For agent-owned positions only: a price-triggered agent_invalidation arm right after the hard stop (it fills like the hard stop in the backtest), the agents.trailing_stop width for every label, and min(time_stop_days, horizon_sessions) when the horizon is a validated integer. The hard stop is evaluated first, so an agent stop below its level can never fire first. Spec 2026-12-12 section 6.3 items 1, 5 and 6.' -m 'Factor path: factor and adopted positions pass the same arguments as before; both golden tests pass unmodified.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 12: Agent actions in `decide_exit`, `MarkSnapshot.at_open` and `apply_exit_fill`

**Files:**
- Modify `src/squeeze_hunter/execution/decisions.py`: `MarkSnapshot` (L59-93), `ExitDecision` (L96-104), `decide_exit`, `apply_exit_decision` (L149-153).
- Modify `tests/execution/test_agent_exits.py`.

**Interfaces:**
- Produces `MarkSnapshot.fill_on_open: float | None = None` and `MarkSnapshot.at_open(open_price: float, bar: Bar) -> MarkSnapshot` (index).
- Produces `ExitDecision.action: Literal["hold","halve","exit","trim"]` and a trailing `agent_trimmed: bool = False`. The flag is true only when a trim is consumed without an order (a 1-share position).
- Produces `AGENT_ACTION_REASONS = frozenset({"agent_exit","agent_trim","agent_review_stale"})`.
- Produces `apply_exit_fill(meta: dict[str, Any], decision: ExitDecision, filled_qty: int) -> bool`, which returns True when the position is closed.

- [ ] **Step 1: Write the failing tests** (append).

```python
TRIM = {"action": "trim", "session": date(2026, 6, 9), "run_id": "run-2"}
EXIT = {"action": "exit", "session": date(2026, 6, 9), "run_id": "run-2"}

def test_agent_hold_never_suppresses_a_stop() -> None:
    assert decide_exit(_agent_meta(), q(87.0), P).reason == "hard_stop"          # no action == hold
    assert decide_exit(_agent_meta(agent_action=TRIM), q(87.0), P).reason == "hard_stop"

def test_agent_exit_outranks_same_step_decay_halve() -> None:
    d = decide_exit(_agent_meta(current_score=0.4, agent_action=EXIT), q(100.0), P)   # 50% decay
    assert (d.action, d.reason, d.qty) == ("exit", "agent_exit", 100)

def test_agent_trim_after_decay_halve() -> None:
    d = decide_exit(_agent_meta(halved=True, qty=50, agent_action=TRIM), q(100.0), P)
    assert (d.action, d.reason, d.qty) == ("trim", "agent_trim", 25)

def test_decay_halve_after_agent_trim() -> None:
    d = decide_exit(_agent_meta(agent_trimmed=True, qty=50, current_score=0.4), q(100.0), P)
    assert (d.action, d.reason, d.qty) == ("halve", "signal_decay_50", 25)

def test_agent_action_fills_at_open_reference() -> None:
    bar = _bar(101, 103, 99, 102)
    d = decide_exit(_agent_meta(agent_action=EXIT), MarkSnapshot.at_open(101.0, bar), P)
    assert (d.action, d.fill_reference, d.price_triggered) == ("exit", 101.0, False)
    assert decide_exit(_agent_meta(agent_action=EXIT), MarkSnapshot.from_bar(bar), P).fill_reference == 102.0

def test_review_stale_reason_is_kept() -> None:
    d = decide_exit(_agent_meta(agent_action=TRIM | {"reason": "agent_review_stale"}), q(100.0), P)
    assert (d.action, d.reason) == ("trim", "agent_review_stale")

def test_one_share_trim_is_consumed_without_an_order() -> None:
    m = _agent_meta(qty=1, agent_action=TRIM)
    d = decide_exit(m, q(100.0), P)
    assert (d.action, d.agent_trimmed) == ("hold", True)
    apply_exit_decision(m, d)
    assert m["agent_trimmed"] is True and "agent_action" not in m

def test_apply_exit_fill_consumes_trim_only_on_fill() -> None:
    m = _agent_meta(qty=50, agent_action=TRIM)
    d = decide_exit(m, q(100.0), P)
    apply_exit_decision(m, d)
    assert m["agent_trimmed"] is False and "agent_action" in m
    assert apply_exit_fill(m, d, 25) is False
    assert (m["qty"], m["agent_trimmed"], "agent_action" in m) == (25, True, False)
    assert decide_exit(m, q(100.0), P).action == "hold"
```

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/execution/test_agent_exits.py -q`. Expect FAIL with `AttributeError: type object 'MarkSnapshot' has no attribute 'at_open'`, and with actions ignored (`hold`).
- [ ] **Step 3: Implement.**
  - `at_open` returns the `from_bar` values plus `fill_on_open=open_price`.
  - `decide_exit` order after `evaluate_stops`:
    1. a stop-stack `exit` is returned as today;
    2. for agent positions with `agent_action.action == "exit"`, return `exit` with reason `act.get("reason") or "agent_exit"`, the full quantity, and fill `mark.fill_on_open` if not `None`, else `fill_on_other_stop`; not price-triggered;
    3. the decay `halve` as today;
    4. for agent positions with a `trim` action and not `agent_trimmed`: `qty = qty_held // 2`; if `qty == 0`, return `hold` with `agent_trimmed=True`, else `trim` with reason `act.get("reason") or "agent_trim"` and the same fill reference;
    5. `hold`.
  - `apply_exit_decision` additionally does `if decision.agent_trimmed: meta["agent_trimmed"] = True; meta.pop("agent_action", None)`.
  - `apply_exit_fill`:
    - an `exit` returns True;
    - otherwise subtract `filled_qty`;
    - a `halve` sets `halved=True`;
    - a `trim` sets `agent_trimmed=True` and pops `agent_action`;
    - returns `meta["qty"] <= 0`.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/execution/test_agent_exits.py tests/execution -q`, then the two golden files.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/execution/decisions.py tests/execution/test_agent_exits.py
git commit -m 'feat(exits): Apply agent exit and trim requests after the stop stack' -m 'After the stops return hold, an agent exit request closes the position and outranks a same-step decay halve; a trim sells half once, tracked by its own agent_trimmed flag so neither the decay halve nor the trim suppresses the other. Agent actions fill at an open-price reference when the caller supplies one (MarkSnapshot.at_open). Trims are consumed when filled (apply_exit_fill), exit requests persist until the position closes. Spec 2026-12-12 section 6.3 item 2.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 13: Lifecycle trims, the live hold window and enriched exit rows

**Files:**
- Create `src/squeeze_hunter/execution/exit_log.py` (row helper only).
- Modify `src/squeeze_hunter/execution/lifecycle.py`:
  - `LifecycleState` (L29-56): new fields; `record_exit` forwards to the sink;
  - `_process_one_position`: the partial-reconcile branch at L173-211, the decide call at L235-251, and the filled, rejected and pending paths at L306-345.
- Modify `src/squeeze_hunter/runtime.py` `setup` (L168-176).
- Create `tests/execution/test_lifecycle_agent.py`.

**Interfaces:**
- Produces:
  - `exit_row(meta: Mapping[str, Any], *, ts: datetime, ticker: str, qty: int, price: float | None, reason: str, partial: bool, sell_commission: float = 0.0, side: str = "sell") -> dict[str, Any]`, with keys `EXIT_COLUMNS = ["ts","ticker","side","qty","price","reason","score","setup_type","realized","pct_return","partial","source","run_id"]`;
  - `LifecycleState.agent_action_delay_minutes: int = 5`;
  - `LifecycleState.exit_sink: Callable[[dict[str, Any]], None] | None = None`.

- [ ] **Step 1: Write the failing tests.** The broker is a `MagicMock` with `fetch_quote` an `AsyncMock(return_value=Quote(...))`, as in `tests/execution/test_lifecycle.py`. `submit_sell` is an `AsyncMock(side_effect=…)` that echoes the qty in a `BrokerOrder(status=…, filled_qty=…, avg_fill_price=price)`.

```python
EARLY = datetime(2026, 6, 10, 13, 32, tzinfo=UTC)   # 09:32 ET, inside the 5-minute hold
LATE = datetime(2026, 6, 10, 13, 36, tzinfo=UTC)
EXIT = {"action": "exit", "session": date(2026, 6, 9), "run_id": "run-2"}
TRIM = {"action": "trim", "session": date(2026, 6, 9), "run_id": "run-2"}

async def test_lifecycle_holds_agent_action_until_entry_window() -> None:
    state, broker = LifecycleState(positions={"GME": _agent_meta(agent_action=EXIT)}), _broker(100.0)
    await manage_positions(state, broker, EARLY)
    broker.submit_sell.assert_not_called()
    await manage_positions(state, broker, LATE)
    assert "GME" not in state.positions and state.exits[-1]["reason"] == "agent_exit"

async def test_lifecycle_window_never_holds_a_stop() -> None:
    state = LifecycleState(positions={"GME": _agent_meta(agent_action=EXIT)})
    await manage_positions(state, _broker(87.0), EARLY)
    assert state.exits[-1]["reason"] == "hard_stop"

async def test_lifecycle_submits_agent_trim_and_consumes_it_on_fill() -> None:
    state, broker = LifecycleState(positions={"GME": _agent_meta(agent_action=TRIM)}), _broker(100.0)
    await manage_positions(state, broker, LATE)
    meta = state.positions["GME"]
    assert (meta["qty"], meta["agent_trimmed"], "agent_action" in meta) == (50, True, False)
    row = state.exits[-1]
    assert (row["reason"], row["qty"], row["partial"], row["source"], row["run_id"]) == ("agent_trim", 50, True, "agent", "run-1")
    await manage_positions(state, broker, LATE + timedelta(minutes=1))
    assert broker.submit_sell.await_count == 1

async def test_lifecycle_pending_trim_reconciled_as_trim() -> None:
    state, broker = LifecycleState(positions={"GME": _agent_meta(agent_action=TRIM)}), _broker(100.0, status="pending")
    await manage_positions(state, broker, LATE)
    meta = state.positions["GME"]
    assert (meta["pending_action"], meta["agent_trimmed"], meta["pending_limit"] > 0) == ("trim", False, True)
    broker.get_position_qty = AsyncMock(return_value=50)
    broker.cancel_order = AsyncMock(return_value=True)
    await manage_positions(state, broker, LATE + timedelta(minutes=1))
    assert (meta["qty"], meta["agent_trimmed"], "agent_action" in meta) == (50, True, False)
    assert state.exits[-1]["reason"] == "reconciled_filled_trim"

async def test_lifecycle_exit_rows_carry_price_realized_and_source() -> None:
    sink: list[dict] = []
    state = LifecycleState(positions={"GME": _factor_meta()}, exit_sink=sink.append)
    await manage_positions(state, _broker(85.0), LATE)
    row = state.exits[-1]
    assert list(row) == EXIT_COLUMNS and sink == [row]
    assert (row["side"], row["price"], row["reason"], row["partial"], row["source"]) == ("sell", 85.0, "hard_stop", False, "factor")
    assert row["realized"] == pytest.approx((85.0 - 100.0) * 100)

async def test_lifecycle_uses_agent_trailing_for_agent_positions() -> None:
    state = LifecycleState(positions={"GME": _agent_meta(peak_price=150.0)}, agent_trailing=0.10)
    await manage_positions(state, _broker(134.0), LATE)
    assert state.exits[-1]["reason"] == "trailing_stop"
```

Import `_agent_meta` and `_factor_meta` from `tests.execution.test_agent_exits`.

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/execution/test_lifecycle_agent.py -q`. Expect FAIL: `LifecycleState` rejects `exit_sink`, actions are not held, and `trim` is never submitted.
- [ ] **Step 3: Implement the row helper and the hold window.**
  - `exit_row` reads `score` from `meta["current_score"]` (NaN if missing), and `setup_type`, `source` (`position_source`) and `run_id` from meta.
  - `realized` and `pct_return` come from `realized_pnl` when `side == "sell"`, `price` is finite and > 0, and `entry_price` is present; otherwise NaN. `price=None` becomes NaN.
  - `record_exit` appends, trims, then calls `exit_sink(entry)` if set.
  - Hold window: if `now < session_open_utc(now) + timedelta(minutes=state.agent_action_delay_minutes)`, `decide_exit` gets the meta without `agent_action`. `apply_exit_decision` still writes to the real meta.
- [ ] **Step 4: Implement the order paths.**
  - The branch condition becomes `decision.action in {"halve","exit","trim"}`.
  - **Filled:** record `exit_row(meta, ts=now, ticker=ticker, qty=qty, price=order.avg_fill_price or marketable_limit, reason=sig_reason or "exit", partial=decision.action != "exit", sell_commission=order.commission_usd)` before the bookkeeping. Then apply `apply_exit_fill`, pop on close, and pop `pending_action` / `pending_qty` / `pending_limit`.
  - **Pending:** additionally store `meta["pending_limit"] = marketable_limit`.
  - **Partial-reconcile branch:** handles `pending_action in {"halve","trim"}`. A trim sets `agent_trimmed=True`, pops `agent_action`, and records reason `reconciled_filled_trim`; the halve keeps `reconciled_filled_halve`.
  - **Reconcile rows:** all three, including `reconciled_filled_exit`, go through `exit_row` with `price=meta.get("pending_limit")`. A sell limit is a floor, so realized P&L is a conservative lower bound.
  - **`setup`:** set `agent_action_delay_minutes = settings.execution.entry_after_minutes`.
- [ ] **Step 5: Run and expect PASS.** Run `uv run pytest tests/execution/test_lifecycle_agent.py tests/execution -q`, then the fast suite.
- [ ] **Step 6: Commit.**

```bash
git add src/squeeze_hunter/execution/exit_log.py src/squeeze_hunter/execution/lifecycle.py src/squeeze_hunter/runtime.py tests/execution/test_lifecycle_agent.py
git commit -m 'feat(lifecycle): Execute agent trims, hold agent actions past the open and enrich exit rows' -m 'The live daemon now submits agent trims and exits, holds agent actions (never stops) until execution.entry_after_minutes past the open, consumes a trim only when it fills (including a pending trim reconciled between ticks) and remembers the pending limit. Every exit row carries side, price, realized P&L, partial, source and run id, and is forwarded to an optional exit sink. Spec 2026-12-12 sections 6.3 items 2 and 3, and 9.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 14: `ExitLog` and runtime wiring

**Files:**
- Modify `src/squeeze_hunter/execution/exit_log.py`.
- Modify `src/squeeze_hunter/runtime.py`: fields (L67-100) and `__post_init__` (L102-110).
- Create `tests/execution/test_exit_log.py`.

**Interfaces:**
- Produces `ExitLog(cache: ParquetCache, namespace: str)`, `record(row: dict[str, Any]) -> None` and `read_closed(limit: int, source: str | None = None) -> pd.DataFrame` (index).
- Produces `RuntimeContext.exit_log: ExitLog` (`init=False`).

- [ ] **Step 1: Write the failing tests.**

```python
def _row(ts, reason="hard_stop", source="factor", partial=False):
    meta = new_position_meta(ticker="GME", qty=100, entry_price=100.0, score=9.0, setup_type="CAR") | {"source": source}
    return exit_row(meta, ts=ts, ticker="GME", qty=100, price=90.0, reason=reason, partial=partial)

def test_exit_log_keys_rows_by_et_session(tmp_path) -> None:
    log = ExitLog(ParquetCache(tmp_path), "live")
    log.record(_row(datetime(2026, 12, 1, 1, 30, tzinfo=UTC)))          # Mon 20:30 EST
    log.record(_row(datetime(2026, 12, 12, 15, 0, tzinfo=UTC)))         # Saturday
    names = sorted(p.name for p in (tmp_path / "exit_decisions").glob("*.parquet"))
    assert names == ["live__2026-11-30.parquet", "live__2026-12-11.parquet"]
    assert list(ParquetCache(tmp_path).read_partition("exit_decisions", "live__2026-11-30").columns) == EXIT_COLUMNS

def test_exit_log_read_closed_filters_full_exits_by_source(tmp_path) -> None:
    log = ExitLog(ParquetCache(tmp_path), "live")
    log.record(_row(datetime(2026, 6, 8, 15, tzinfo=UTC), "agent_exit", "agent"))
    log.record(_row(datetime(2026, 6, 9, 15, tzinfo=UTC), "agent_trim", "agent", partial=True))
    log.record(_row(datetime(2026, 6, 10, 15, tzinfo=UTC), "hard_stop", "factor"))
    ExitLog(ParquetCache(tmp_path), "sim-run1").record(_row(datetime(2026, 6, 10, 16, tzinfo=UTC), "agent_exit", "agent"))
    assert list(log.read_closed(10, source="agent")["reason"]) == ["agent_exit"]
    assert list(log.read_closed(10)["source"]) == ["factor", "agent"]
    assert len(log.read_closed(1)) == 1

async def test_runtime_routes_lifecycle_exits_to_exit_log(tmp_path) -> None:
    rc = RuntimeContext(cache=ParquetCache(tmp_path), settings=Settings(), tickers=["GME"], mode="sim")
    rc.lifecycle_state.record_exit(_row(datetime(2026, 6, 10, 14, tzinfo=UTC)))
    assert len(rc.exit_log.read_closed(10)) == 1
```

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/execution/test_exit_log.py -q`. Expect FAIL with `ImportError: cannot import name 'ExitLog'`.
- [ ] **Step 3: Implement.**
  - `record`:
    - the session is `session_on_or_before(pd.Timestamp(row["ts"]).tz_convert(NY).date())`; a naive `ts` raises `ValueError`;
    - it writes `cache.append_partition("exit_decisions", f"{ns}__{session}", frame[EXIT_COLUMNS], dedup_keys=["ts","ticker","reason","qty"])`;
    - the namespace is validated with the ledger's regex (import `NAMESPACE_RE` from `budget.ledger`).
  - `read_closed`:
    - concat the partitions from `cache.list_partitions("exit_decisions")` that start with `f"{ns}__"`;
    - keep `side == "sell"` and `~partial`, filtered by `source` if given;
    - sort by `ts` descending and return `head(limit)` with the index reset; an empty frame has `EXIT_COLUMNS`.
  - Runtime: `__post_init__` builds `self.exit_log = ExitLog(self.cache, "live")` and sets `self.lifecycle_state.exit_sink = self.exit_log.record`.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/execution/test_exit_log.py -q`, then the fast suite.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/execution/exit_log.py src/squeeze_hunter/runtime.py tests/execution/test_exit_log.py
git commit -m 'feat(exit-log): Persist every live exit by ET trading session' -m 'ExitLog writes exit_decisions/{namespace}__{session} with the backtest trade-log columns plus source and run id, keyed by the ET session the exit belongs to. read_closed returns full exits newest first, optionally for one source; the portfolio agent and explain read it. The runtime routes every lifecycle exit into it. Spec 2026-12-12 section 9.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 15: Reconcile ownership and `reconciled_flat`

**Files:**
- Modify `src/squeeze_hunter/execution/reconcile.py` `reconcile_book` (L20-78).
- Modify `src/squeeze_hunter/runtime.py` `_reconcile_with_broker` (L565-572).
- Create `tests/execution/test_reconcile_ownership.py`.

**Interfaces:**
- `reconcile_book(broker, book, telemetry, *, full, now: datetime, skip_tickers=frozenset())`: `now` is a new required keyword, and the runtime is the only caller.

- [ ] **Step 1: Write the failing tests.** The broker is a `MagicMock` with `get_positions=AsyncMock(return_value=[...PositionSnapshot])`.

```python
NOW = datetime(2026, 6, 10, 14, tzinfo=UTC)

async def test_reconcile_marks_adopted_lots_source_adopted() -> None:
    book = LifecycleState()
    await reconcile_book(_broker([PositionSnapshot("AMC", 10, 5.0)]), book, PortfolioTelemetry(), full=True, now=NOW)
    meta = book.positions["AMC"]
    assert (meta["source"], meta["setup_type"], meta["entry_score"]) == ("adopted", "Mixed", 0.0)

async def test_reconcile_drop_records_reconciled_flat_exit() -> None:
    sink: list[dict] = []
    book = LifecycleState(positions={"GME": _agent_meta()}, exit_sink=sink.append)
    await reconcile_book(_broker([]), book, PortfolioTelemetry(), full=True, now=NOW)
    assert "GME" not in book.positions
    assert (sink[0]["reason"], sink[0]["qty"], sink[0]["source"], sink[0]["ts"]) == ("reconciled_flat", 100, "agent", NOW)
    assert math.isnan(sink[0]["price"]) and math.isnan(sink[0]["realized"])
```

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/execution/test_reconcile_ownership.py -q`. Expect FAIL with `TypeError: unexpected keyword argument 'now'`.
- [ ] **Step 3: Implement.**
  - The phantom branch calls `book.record_exit(exit_row(meta, ts=now, ticker=ticker, qty=int(meta["qty"]), price=None, reason="reconciled_flat", partial=False))` before popping.
  - The adoption sets `source="adopted"` on the `new_position_meta` result.
  - The runtime passes `now=now`.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/execution/test_reconcile_ownership.py tests/runtime/test_persistence_and_reconcile.py -q`.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/execution/reconcile.py src/squeeze_hunter/runtime.py tests/execution/test_reconcile_ownership.py
git commit -m 'feat(reconcile): Mark adopted lots and log phantom drops as reconciled_flat' -m 'Broker holdings adopted by reconciliation are owned by source adopted, which no decision source rescores; a local position the broker does not hold is recorded in the exit log as reconciled_flat before it is dropped. Spec 2026-12-12 sections 6.1 and 9.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 16: Emergency flatten writes `manual_flatten` exit rows

**Files:**
- Modify `src/squeeze_hunter/execution/exit_log.py`.
- Modify `src/squeeze_hunter/cli.py` `emergency_flatten` (L469-555).
- Modify `tests/test_cli_emergency_flatten.py`.

**Interfaces:**
- Produces `flatten_exit_rows(book: Mapping[str, Mapping[str, Any]], orders: Sequence[BrokerOrder], now: datetime) -> list[dict[str, Any]]`.
- `emergency-flatten` gains `--config` (default `config/settings.example.yml`) and `--data` (default `data/parquet`), the same as the other commands.

- [ ] **Step 1: Write the failing test.**

```python
def test_flatten_exit_rows_record_manual_flatten() -> None:
    now = datetime(2026, 6, 10, 15, tzinfo=UTC)
    book = {"GME": new_position_meta(ticker="GME", qty=100, entry_price=100.0, score=0.8, setup_type="CAR")
                   | {"source": "agent", "run_id": "run-1"}}
    orders = [BrokerOrder("o1", "GME", "sell", 100, None, "filled", 100, 90.0),
              BrokerOrder("o2", "XYZ", "sell", 5, None, "pending")]
    rows = flatten_exit_rows(book, orders, now)
    assert [(r["ticker"], r["reason"], r["source"]) for r in rows] == [("GME", "manual_flatten", "agent"), ("XYZ", "manual_flatten", "adopted")]
    assert rows[0]["realized"] == pytest.approx(-1000.0) and rows[0]["run_id"] == "run-1"
    assert math.isnan(rows[1]["price"]) and math.isnan(rows[1]["realized"])
```

- [ ] **Step 2: Run it, expect FAIL.** Run `uv run pytest tests/test_cli_emergency_flatten.py::test_flatten_exit_rows_record_manual_flatten -q`. Expect FAIL with `ImportError`.
- [ ] **Step 3: Implement.**
  - `flatten_exit_rows` calls `exit_row` for each order:
    - meta comes from the book;
    - an unknown ticker uses `{"source": "adopted"}` with NaN score and no `entry_price`;
    - price is `avg_fill_price` and side is `order.side`.
  - The CLI:
    - before connecting, it reads the snapshot's `positions` read-only via `JsonStateStore(Path(settings.data.state_path)).load()`, giving `{}` when `state_path` is empty or the file is missing;
    - it collects the `BrokerOrder` each submit returns;
    - after the loop, it records the rows with `ExitLog(ParquetCache(root=parquet_root), "live")`;
    - an `OSError` while recording is logged as `emergency_flatten_exit_log_failed` and does not fail the command (the flatten already happened).
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/test_cli_emergency_flatten.py -q`.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/execution/exit_log.py src/squeeze_hunter/cli.py tests/test_cli_emergency_flatten.py
git commit -m 'feat(cli): Record emergency flatten exits in the exit log' -m 'emergency-flatten now reads the persisted book read-only and writes one manual_flatten row per submitted order, with realized P&L where the fill and the entry are known and source adopted for holdings the book did not know. A failure to write the log never fails the flatten. Spec 2026-12-12 section 9.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 17: The decision seam and `FactorModelSource`

**Files:**
- Create `src/squeeze_hunter/decision/__init__.py` (empty), `decision/source.py` and `decision/factor_source.py`.
- Create `tests/decision/__init__.py`, `tests/decision/test_source.py` and `tests/decision/test_factor_source.py`.

**Interfaces:**
- Produces `PositionAction`, `PlanSlot`, `SourceContext`, `SourceOutput` and `DecisionSource`, verbatim from the index. `LifecycleState`, `DataProvider`, `ParquetCache` and `Settings` are imported under `TYPE_CHECKING`.
- Produces in `source.py`:
  - `PLAN_ROW_COLUMNS = ("ticker","score","setup_type","target_weight","run_id","report_id","invalidation_price","horizon_sessions","conviction","decision_close","limit_price","rationale","recheck")` (the last five are written by P4's binder and recheck; all optional, kept only when present);
  - `PlanSlot.to_dict() -> dict` and `PlanSlot.from_dict(d) -> PlanSlot` (ISO dates; raise `KeyError`/`TypeError`/`ValueError` on bad input);
  - `PlanSlot.__post_init__`: `status != "ok"` with rows raises `ValueError`;
  - `slot_from_output(out: SourceOutput, session: date, *, status: str | None = None) -> PlanSlot`;
  - `plan_slot_problem(slot: PlanSlot | None, expected_session: date) -> str | None`;
  - `agent_action_from(pa: PositionAction) -> dict[str, Any] | None`.
- Produces `ScanFn` and `@dataclass(frozen=True) class FactorModelSource(score_threshold: float | None = None, scan: ScanFn = run_scan)` (Contract Note 1).

- [ ] **Step 1: Write the failing tests.**

```python
D = date(2026, 6, 9)
ROW = {"ticker": "GME", "score": 0.8, "setup_type": "CAR", "target_weight": 0.04, "run_id": "run-1",
       "report_id": "rep-1", "invalidation_price": 85.0, "horizon_sessions": 10}
ACT = PositionAction("AMC", "exit", "thesis broken", "run-1", D)

def test_plan_slot_rejects_rows_on_non_ok_status() -> None:
    with pytest.raises(ValueError):
        PlanSlot(source="agent", session=D, status="budget_exhausted", score_threshold=0.6, rows=[ROW])
    PlanSlot(source="agent", session=D, status="budget_exhausted", score_threshold=0.6, rows=[], position_actions=[ACT])

def test_plan_slot_round_trips_through_json() -> None:
    slot = PlanSlot(source="agent", session=D, status="ok", score_threshold=0.6, rows=[ROW], position_actions=[ACT])
    assert PlanSlot.from_dict(json.loads(json.dumps(slot.to_dict()))) == slot
    with pytest.raises((KeyError, TypeError, ValueError)):
        PlanSlot.from_dict({"source": "agent"})

def test_plan_slot_problem_reports_stale_and_status() -> None:
    ok = PlanSlot(source="factor", session=D, status="ok", score_threshold=8.0, rows=[])
    assert plan_slot_problem(None, D) == "missing"
    assert plan_slot_problem(ok, D) is None
    assert plan_slot_problem(ok, date(2026, 6, 10)) == "stale:2026-06-09"
    killed = PlanSlot(source="factor", session=D, status="killswitch", score_threshold=8.0, rows=[])
    assert plan_slot_problem(killed, D) == "status:killswitch"

def test_slot_from_output_keeps_plan_columns_only() -> None:
    frame = pd.DataFrame([{"ticker": "GME", "score": np.float64(9.1), "setup_type": "CAR", "rank": 1,
                           "as_of": pd.Timestamp("2026-06-09", tz="UTC"), "f1_si_pct": 1.2}])
    out = SourceOutput(source="factor", status="ok", candidates=frame, position_actions={}, held_scores={},
                       gate_universe=frozenset({"GME"}), score_threshold=8.0)
    slot = slot_from_output(out, D)
    assert slot.rows == [{"ticker": "GME", "score": 9.1, "setup_type": "CAR"}] and type(slot.rows[0]["score"]) is float
    assert slot_from_output(out, D, status="killswitch").rows == []

def test_slot_from_output_keeps_agent_row_columns() -> None:
    row = {"ticker": "HTZ", "score": 0.7, "conviction": 0.7, "setup_type": "CAR", "target_weight": 0.04,
           "run_id": "r1", "report_id": "rep1", "invalidation_price": 9.0, "horizon_sessions": 10,
           "decision_close": 10.0, "limit_price": 10.3, "rationale": "x", "recheck": "keep"}
    out = SourceOutput(source="agent", status="ok", candidates=pd.DataFrame([row]), position_actions={},
                       held_scores={}, gate_universe=frozenset({"HTZ"}), score_threshold=0.6)
    slot = slot_from_output(out, D)
    assert slot.rows == [row] and PlanSlot.from_dict(json.loads(json.dumps(slot.to_dict()))) == slot

def test_agent_action_from_maps_trim_exit_and_ignores_hold() -> None:
    assert agent_action_from(ACT) == {"action": "exit", "session": D, "run_id": "run-1"}
    assert agent_action_from(PositionAction("GME", "hold", "fine", "run-1", D)) is None
    stale = agent_action_from(PositionAction("GME", "trim", "agent_review_stale", "run-1", D))
    assert stale == {"action": "trim", "session": D, "run_id": "run-1", "reason": "agent_review_stale"}
```

```python
async def test_factor_source_returns_run_scan_frame_unchanged() -> None:
    ranked = pd.DataFrame([{"ticker": "GME", "score": 9.0, "setup_type": "CAR"}, {"ticker": "AMC", "score": 7.0, "setup_type": "Mixed"}])
    calls = []
    async def scan(tickers, provider, clock, settings):
        calls.append((list(tickers), clock))
        return ranked
    book = LifecycleState(positions={"AMC": _factor_meta(), "GME": _agent_meta(), "BB": _factor_meta() | {"source": "adopted"}})
    ctx = SourceContext(provider=object(), cache=object(), settings=Settings(), static_tickers=["GME", "AMC"],
                        book=book, equity_usd=100_000.0, kill_active=False)
    as_of = datetime(2026, 6, 9, 22, tzinfo=UTC)
    out = await FactorModelSource(scan=scan).decide(D, as_of, ctx)
    assert out.candidates is ranked and (out.source, out.status) == ("factor", "ok")
    assert out.held_scores == {"AMC": 7.0}                    # GME is agent-owned, BB is adopted
    assert out.position_actions == {} and out.gate_universe == frozenset({"GME", "AMC"})
    assert out.score_threshold == Settings().score.threshold
    assert calls == [(["GME", "AMC"], as_of)]
    assert (await FactorModelSource(score_threshold=3.0, scan=scan).decide(D, as_of, ctx)).score_threshold == 3.0
```

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/decision -q`. Expect FAIL with `ModuleNotFoundError: squeeze_hunter.decision`.
- [ ] **Step 3: Implement.**
  - `slot_from_output`:
    - the status is `status or out.status`;
    - rows are `[]` unless the status is `"ok"`;
    - otherwise the records keep only the columns in `PLAN_ROW_COLUMNS` that are present, with NaN mapped to `None` and numpy scalars mapped to builtins via `.item()`;
    - `position_actions = list(out.position_actions.values())`.
  - `plan_slot_problem` returns `"missing"`, `f"stale:{slot.session}"` or `f"status:{slot.status}"`.
  - `agent_action_from` returns `None` for `hold`. It adds `"reason"` only when `pa.reason == "agent_review_stale"`.
  - `FactorModelSource.decide`:
    - `ranked = await self.scan(ctx.static_tickers, ctx.provider, as_of, ctx.settings)`;
    - `held_scores` keeps ranked tickers that are held and `position_source == "factor"`.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/decision -q`.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/decision tests/decision
git commit -m 'feat(decision): Add the DecisionSource seam, plan slots and FactorModelSource' -m 'One protocol for where entry candidates, held-position scores and position actions come from. FactorModelSource wraps run_scan unchanged and refreshes only factor-owned positions. PlanSlot is the JSON-safe per-source plan the runtime persists; a non-ok slot carries no rows and a stale or failed slot is reported by plan_slot_problem. Spec 2026-12-12 section 6.1.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 18: `RecordStore`

**Files:**
- Create `src/squeeze_hunter/records.py` and `tests/test_records.py`.

**Interfaces:**
- Produces `RecordStore` verbatim from the index.
- Produces `RECORD_KINDS`, the single registry of record kinds: the eight index kinds plus `social_labels` (P4 Task 10), `agent_plan_drops` (P4 Task 20), `agent_runs` (P5) and `entry_fills` (P6). A later phase that needs a new kind adds it here in its own task, with a test that writes it.
- Produces the public read-only attribute `RecordStore.namespace: str` (P4, P6 read it).
- Consumes `ParquetCache.path_for` (Task 6), `PlanSlot.to_dict/from_dict` (Task 17) and `NAMESPACE_RE` (Task 6).

- [ ] **Step 1: Write the failing tests.**

```python
D = date(2026, 6, 9)
SLOT = PlanSlot(source="agent", session=D, status="ok", score_threshold=0.6, rows=[ROW])

def test_record_store_rejects_bad_namespace_and_unknown_kind(tmp_path) -> None:
    cache = ParquetCache(tmp_path)
    for ns in ("LIVE", "sim-", "sim-../x", "prod", ""):
        with pytest.raises(ValueError):
            RecordStore(cache, ns)
    store = RecordStore(cache, "sim-run1")
    with pytest.raises(ValueError):
        store.write("trades", D, [{"a": 1}], dedup_keys=["a"])
    with pytest.raises(ValueError, match="write_terminal_plan"):
        store.write("agent_plans", D, [{"a": 1}], dedup_keys=["a"])

def test_record_store_writes_session_keyed_partition(tmp_path) -> None:
    cache = ParquetCache(tmp_path)
    store = RecordStore(cache, "live")
    for _ in range(2):
        store.write("agent_calls", D, [{"call_id": "c1", "stage": "triage"}], dedup_keys=["call_id"])
    store.write("agent_calls", D, [], dedup_keys=["call_id"])
    assert (tmp_path / "agent_calls" / "live__2026-06-09.parquet").is_file()
    assert len(store.read("agent_calls", D)) == 1
    assert RecordStore(cache, "sim-run1").read("agent_calls", D).empty
    assert store.namespace == "live"
    for kind in ("social_labels", "agent_plan_drops", "agent_runs", "entry_fills"):
        store.write(kind, D, [{"k": 1}], dedup_keys=["k"])  # every later-phase kind is registered

def test_terminal_plan_is_atomic_and_write_once(tmp_path) -> None:
    store = RecordStore(ParquetCache(tmp_path), "live")
    store.write_terminal_plan(D, SLOT)
    assert store.read_terminal_plan(D) == SLOT
    with pytest.raises(FileExistsError):
        store.write_terminal_plan(D, SLOT)
    assert store.read_terminal_plan(date(2026, 6, 10)) is None
    assert not list((tmp_path / "agent_plans").glob("*.tmp"))
    with pytest.raises(ValueError):
        store.write_terminal_plan(date(2026, 6, 10), SLOT)
```

Import `ROW` from `tests.decision.test_source`.

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/test_records.py -q`. Expect FAIL with `ModuleNotFoundError: squeeze_hunter.records`.
- [ ] **Step 3: Implement.**
  - The partition key is `f"{namespace}__{session.isoformat()}"`.
  - `write` appends via `cache.append_partition` and does nothing for empty `rows`.
  - The terminal plan:
    - is a one-row parquet with columns `source, session, status, plan_json` (`json.dumps(plan.to_dict())`);
    - is written to `<path>.tmp`, then `os.replace`;
    - raises `FileExistsError` if the target exists and `ValueError` if `plan.session != session`;
    - is read back with `PlanSlot.from_dict(json.loads(plan_json))`.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/test_records.py -q`.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/records.py tests/test_records.py
git commit -m 'feat(records): Add the namespaced, session-keyed record store' -m 'Agent audit records live under {kind}/{namespace}__{session} with namespace live or sim-<run_id>, so simulations never touch live records. The terminal plan of a session is written once and atomically (tmp file plus os.replace) and can only be written through write_terminal_plan. Spec 2026-12-12 section 9.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 19: The runner takes decisions from a `DecisionSource`

**Files:**
- Modify `src/squeeze_hunter/backtest/runner.py`:
  - `BacktestConfig` (L45-54) and `BacktestResult` (L57-63);
  - `pending_entries` (L87);
  - step 0 fill (L127-165), step 1 scan (L169-174), the step 2 sell row (L208-223), step 3 (L231-261), and the return (L288-293).
- Modify `src/squeeze_hunter/backtest/walk_forward.py`: `WalkForwardConfig` (L24-36) and `_bt` (L115-126).
- Create `tests/fakes/scripted_source.py` and `tests/backtest/test_runner_source.py`.

**Interfaces:**
- Produces `BacktestConfig.source: DecisionSource | None = None` (index) and `BacktestResult.final_book: dict[str, dict[str, Any]]`.
- Produces `WalkForwardConfig.source: DecisionSource | None = None`.
- Produces `tests/fakes/scripted_source.py`:
  - `ScriptedSource(outputs: dict[date, SourceOutput])` with `calls: list[tuple[date, datetime]]`; it returns an empty agent output for unscripted sessions;
  - `agent_output(rows: list[dict], *, actions: dict[str, PositionAction] | None = None, held_scores: dict[str, float] | None = None, universe: frozenset[str] | None = None, threshold: float = 0.6) -> SourceOutput`; the default universe is the row tickers;
  - `agent_row(ticker="GME", *, conviction=0.8, weight=0.04, stop=50.0, horizon=None, setup="CAR") -> dict`.

- [ ] **Step 1: Write the failing tests.** They use `_sessions`, `_bar`, `_write` and `_run_full` from `tests.backtest.test_runner_session_alignment`.

```python
async def _agent_run(tmp_path, source, n=6, start="2024-06-03", end="2024-06-10", bars=None):
    cache = ParquetCache(root=tmp_path)
    d = _sessions(start, n)
    _write(cache, bars or [_bar(t, 100, 101, 99, 100) for t in d])
    cfg = BacktestConfig(tickers=["AMC"], start=datetime.fromisoformat(start).replace(tzinfo=UTC),
                         end=datetime.fromisoformat(end).replace(tzinfo=UTC), score_threshold=99.0, source=source)
    return await run_backtest(cfg, cache=cache, settings=Settings())

async def test_runner_default_source_matches_patched_scan(tmp_path) -> None:
    cache = ParquetCache(root=tmp_path)
    _write(cache, [_bar(t, 100, 101, 99, 100) for t in _sessions("2024-06-03", 4)])
    res = await _run_full(cache, "2024-06-03", "2024-06-06")
    buys = res.trade_log[res.trade_log["side"] == "buy"]
    assert len(buys) == 1 and buys.iloc[0]["source"] == "factor"
    assert res.final_book["GME"]["source"] == "factor"

async def test_runner_takes_threshold_and_gate_universe_from_source_output(tmp_path) -> None:
    src = ScriptedSource({date(2024, 6, 3): agent_output([agent_row(conviction=0.7, horizon=10)])})
    res = await _agent_run(tmp_path, src)
    buys = res.trade_log[res.trade_log["side"] == "buy"]
    assert list(buys["ticker"]) == ["GME"] and buys.iloc[0]["source"] == "agent" and buys.iloc[0]["run_id"] == "run-1"
    assert res.decisions.iloc[0]["conviction"] == 0.7
    assert src.calls[0][0] == date(2024, 6, 3)

async def test_runner_entry_meta_comes_from_the_decision(tmp_path) -> None:
    res = await _agent_run(tmp_path, ScriptedSource({date(2024, 6, 3): agent_output([agent_row(horizon=10)])}))
    meta = res.final_book["GME"]
    assert (meta["source"], meta["agent_stop_price"], meta["horizon_sessions"], meta["run_id"], meta["entry_score"]) == ("agent", 50.0, 10, "run-1", 0.8)
    assert meta["qty"] == int(0.04 * 100_000 // 100.0)

async def test_walk_forward_passes_source_through(tmp_path) -> None:
    seen = []
    async def fake_bt(cfg, cache, settings):
        seen.append(cfg.source)
        return BacktestResult(pd.Series(dtype=float), pd.DataFrame(), pd.DataFrame())
    src = ScriptedSource({})
    with patch("squeeze_hunter.backtest.walk_forward.run_backtest", side_effect=fake_bt):
        with contextlib.suppress(Exception):   # metrics on empty results are not under test
            await run_walk_forward(_wf_cfg(source=src), ParquetCache(tmp_path), Settings())
    assert seen and all(s is src for s in seen)
```

`_wf_cfg` builds a valid `WalkForwardConfig`, the same as `tests/backtest/test_walk_forward.py`. If metrics on empty results raise a specific exception, suppress that exception type instead of `Exception`.

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/backtest/test_runner_source.py -q`. Expect FAIL with `TypeError: BacktestConfig.__init__() got an unexpected keyword argument 'source'`.
- [ ] **Step 3: Implement.**
  - **Setup:**
    - `source = cfg.source or FactorModelSource(score_threshold=cfg.score_threshold, scan=run_scan)`;
    - one `book_view = LifecycleState(positions=book)` built before the loop;
    - `pending_entries: list[EntryDecision]`.
  - **Step 0:** the size comes from `d.size_usd`, and the position from `position_meta_from_decision(d, qty=eqty, entry_price=…, entry_commission_per_share=…)`. Buy rows add `"source": d.source, "run_id": d.run_id`.
  - **Step 1:** `out = await source.decide(cur.date(), cur, SourceContext(provider, cache, settings, cfg.tickers, book_view, broker.equity, kill.active))`. If `out.source == "factor"`, apply `out.held_scores` to held positions whose `position_source == "factor"`. This is today's same-bar refresh. Task 20 handles agent outputs.
  - **Step 2:** sell rows add `"source": position_source(meta), "run_id": meta.get("run_id")`.
  - **Step 3:**
    - the condition is `not out.candidates.empty and not kill.active`;
    - the gate tickers are `[t for t in cfg.tickers if t in out.gate_universe] + sorted(out.gate_universe - set(cfg.tickers))`; for the factor source this is exactly `cfg.tickers`;
    - call `propose_entries(out.candidates, …, score_threshold=out.score_threshold, agent_max_weight=settings.agents.max_position_weight)` and queue the accepted `EntryDecision` objects.
  - **Return:** `final_book={t: dict(m) for t, m in book.items()}`.
  - **Walk-forward:** pass `source=cfg.source`.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/backtest -m "not slow" -q`, then `uv run pytest tests/backtest/test_golden.py tests/backtest/test_golden_decisions.py -q`.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/backtest/runner.py src/squeeze_hunter/backtest/walk_forward.py tests/fakes/scripted_source.py tests/backtest/test_runner_source.py
git commit -m 'feat(backtest): Take candidates, threshold and gate universe from a DecisionSource' -m 'The runner asks its DecisionSource for each session (FactorModelSource around run_scan by default) and takes the score threshold and gate universe from the output instead of BacktestConfig. Fills build position meta through position_meta_from_decision, trade-log rows carry source and run id, and the result exposes the final book. Walk-forward passes a source through. Spec 2026-12-12 sections 6.1 and 6.2.' -m 'Factor path: the default source uses BacktestConfig.score_threshold and the runner module run_scan, and the gate universe equals the ticker list; both golden tests pass unmodified.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 20: The runner applies agent decisions at the next open

**Files:**
- Modify `src/squeeze_hunter/backtest/runner.py`: after step 0, step 1's agent branch, and step 2's mark and sell.
- Create `tests/backtest/test_runner_agent.py`.

**Interfaces:**
- Consumes `agent_action_from`, `validate_agent_meta`, `MarkSnapshot.at_open`, `apply_exit_fill` and `AGENT_ACTION_REASONS`.

- [ ] **Step 1: Write the failing tests.** Days `d0..d5` are Mon 2024-06-03 to Mon 2024-06-10, with entry at the `d1` open.

```python
def _bars(d, day3=(104, 106, 103, 105)):
    return [_bar(t, *(day3 if i == 3 else (100, 101, 99, 100))) for i, t in enumerate(d)]
ENTRY = {date(2024, 6, 3): agent_output([agent_row()])}

async def test_runner_applies_agent_actions_at_next_open(tmp_path) -> None:
    act = PositionAction("GME", "exit", "thesis broken", "run-2", date(2024, 6, 5))
    src = ScriptedSource(ENTRY | {date(2024, 6, 5): agent_output([], actions={"GME": act}, held_scores={"GME": 0.8})})
    res = await _agent_run(tmp_path, src, bars=_bars(_sessions("2024-06-03", 6)))
    sells = res.trade_log[res.trade_log["side"] == "sell"]
    assert len(sells) == 1
    assert (sells.iloc[0]["reason"], sells.iloc[0]["ts"].date()) == ("agent_exit", date(2024, 6, 6))
    assert sells.iloc[0]["price"] == pytest.approx(104.0, rel=0.01)       # the d3 open, not the d2 close

async def test_runner_agent_scores_refreshed_at_t_plus_1_only(tmp_path) -> None:
    src = ScriptedSource(ENTRY | {date(2024, 6, 5): agent_output([], held_scores={"GME": 0.2})})   # 75% decay
    res = await _agent_run(tmp_path, src, bars=_bars(_sessions("2024-06-03", 6)))
    sells = res.trade_log[res.trade_log["side"] == "sell"]
    assert (sells.iloc[0]["reason"], sells.iloc[0]["ts"].date()) == ("signal_decay_75", date(2024, 6, 6))

async def test_runner_agent_trim_logged_as_partial(tmp_path) -> None:
    act = PositionAction("GME", "trim", "take profit", "run-2", date(2024, 6, 5))
    src = ScriptedSource(ENTRY | {date(2024, 6, 5): agent_output([], actions={"GME": act})})
    res = await _agent_run(tmp_path, src, bars=_bars(_sessions("2024-06-03", 6)))
    sell = res.trade_log[res.trade_log["side"] == "sell"].iloc[0]
    assert (sell["reason"], bool(sell["partial"]), sell["qty"]) == ("agent_trim", True, 20)
    assert (res.final_book["GME"]["qty"], res.final_book["GME"]["agent_trimmed"]) == (20, True)

async def test_runner_ignores_agent_actions_for_factor_positions(tmp_path) -> None:
    factor_entry = SourceOutput(source="factor", status="ok",
                                candidates=pd.DataFrame([{"ticker": "GME", "score": 99.0, "setup_type": "CAR"}]),
                                position_actions={}, held_scores={}, gate_universe=frozenset({"GME"}), score_threshold=3.0)
    act = PositionAction("GME", "exit", "not mine", "run-2", date(2024, 6, 5))
    src = ScriptedSource({date(2024, 6, 3): factor_entry, date(2024, 6, 5): agent_output([], actions={"GME": act})})
    res = await _agent_run(tmp_path, src, bars=_bars(_sessions("2024-06-03", 6)))
    assert res.trade_log[res.trade_log["side"] == "sell"].empty and "agent_action" not in res.final_book["GME"]

async def test_runner_factor_scores_still_refresh_same_bar(tmp_path) -> None:
    def factor(score):
        return SourceOutput(source="factor", status="ok", candidates=pd.DataFrame([{"ticker": "GME", "score": score, "setup_type": "CAR"}]),
                            position_actions={}, held_scores={"GME": score}, gate_universe=frozenset({"GME"}), score_threshold=3.0)
    src = ScriptedSource({date(2024, 6, 3): factor(99.0), date(2024, 6, 5): factor(10.0)})
    res = await _agent_run(tmp_path, src, bars=_bars(_sessions("2024-06-03", 6)))
    sells = res.trade_log[res.trade_log["side"] == "sell"]
    assert (sells.iloc[0]["reason"], sells.iloc[0]["ts"].date()) == ("signal_decay_75", date(2024, 6, 5))
```

The scripted factor output's `held_scores` simulates what `FactorModelSource` returns for factor-owned tickers.

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/backtest/test_runner_agent.py -q`. Expect FAIL: agent actions and scores are ignored, so there is no sell or the reason is wrong.
- [ ] **Step 3: Implement.**
  - **Queue:** `queued_scores: dict[str, float]` and `queued_actions: dict[str, PositionAction]`.
  - **Step 0b (new, after the step-0 fill, also while the killswitch is active):** `_apply_agent_queue(book, queued_scores, queued_actions)`, then clear both. It:
    - sets `current_score` for finite scores on agent-owned positions;
    - sets `meta["agent_action"] = agent_action_from(pa)` for `trim`/`exit` on agent-owned positions, without downgrading an existing `exit` request;
    - logs and skips actions for positions it does not own;
    - runs `validate_agent_meta` on every touched meta.
  - **Step 1:** when `out.source == "agent"`, queue `out.held_scores` and `out.position_actions` for the next session instead of applying them.
  - **Step 2:**
    - agent-owned positions use `MarkSnapshot.at_open(last.open, last)`, others `MarkSnapshot.from_bar(last)`;
    - `is_open_5min = decision.reason in AGENT_ACTION_REASONS` on the sell;
    - the row reason is `decision.reason if decision.action in {"exit","trim"} else "signal_decay_half"`;
    - `partial = decision.action in {"halve","trim"}`;
    - quantity bookkeeping goes through `apply_exit_fill` (pop when it returns True).
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/backtest -m "not slow" -q`, then both golden files.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/backtest/runner.py tests/backtest/test_runner_agent.py
git commit -m 'feat(backtest): Apply agent actions and score refreshes at the next open' -m 'Agent position actions and held-score refreshes decided on session T are queued like pending entries and applied at T+1, before exits are evaluated, with an open-price fill reference for agent exits and trims. Without this an agent decision made after the close would fill at that same close. Actions for positions the agent does not own are ignored, exit requests are never downgraded, trims are logged as partial. Spec 2026-12-12 section 6.3 item 3.' -m 'Factor path: factor outputs still refresh scores on the same bar and factor positions use the old mark; both golden tests pass unmodified.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 21: The runner force-exits agent positions without data

**Files:**
- Modify `src/squeeze_hunter/backtest/runner.py`: the step-2 no-bar branch (L180-189) and the `LookupError` branch.
- Modify `tests/backtest/test_runner_agent.py`.

**Interfaces:**
- Consumes `settings.agents.no_data_exit_sessions` (5).
- Exit reason: `no_data`.

- [ ] **Step 1: Write the failing tests.**

```python
async def test_runner_force_exits_agent_position_after_five_sessions_without_bars(tmp_path) -> None:
    d = _sessions("2024-06-03", 4)                                        # bars Mon 3 .. Thu 6 only
    bars = [_bar(t, 100, 101, 99, 100) for t in d[:3]] + [_bar(d[3], 100, 102, 99, 101)]
    res = await _agent_run(tmp_path, ScriptedSource(ENTRY), end="2024-06-14", bars=bars)
    sells = res.trade_log[res.trade_log["side"] == "sell"]
    assert len(sells) == 1
    assert (sells.iloc[0]["reason"], sells.iloc[0]["ts"].date()) == ("no_data", date(2024, 6, 13))   # 5th session without a bar
    assert sells.iloc[0]["price"] == pytest.approx(101.0, rel=0.01)                                # the last mark
    assert "GME" not in res.final_book

async def test_runner_keeps_factor_position_without_bars(tmp_path) -> None:
    d = _sessions("2024-06-03", 4)
    cache = ParquetCache(root=tmp_path)
    _write(cache, [_bar(t, 100, 101, 99, 100) for t in d])
    res = await _run_full(cache, "2024-06-03", "2024-06-14")
    assert res.trade_log[res.trade_log["side"] == "sell"].empty and "GME" in res.final_book
```

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/backtest/test_runner_agent.py -k without -q`. Expect FAIL: the agent test sees no sell.
- [ ] **Step 3: Implement.**
  - Keep `no_bar_streak: dict[str, int]`: a session with today's bar pops the ticker; a session without one (no bar today, or a `LookupError`) increments it.
  - When `position_source(meta) == "agent"` and the streak reaches `settings.agents.no_data_exit_sessions`:
    - `submit_sell(ticker, broker.position_qty(ticker), meta.get("last_mark") or meta["entry_price"], cur)`;
    - write a sell row with reason `no_data`, `partial` False, and `realized_pnl`;
    - pop the position and its streak, and skip carrying its mark.
  - Factor and adopted positions keep today's branches exactly: carry `last_mark` on no bar; on `LookupError`, `continue` without a mark.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/backtest/test_runner_agent.py -q`, then both golden files.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/backtest/runner.py tests/backtest/test_runner_agent.py
git commit -m 'feat(backtest): Force-exit agent positions after five sessions without bars' -m 'A halted, delisted or renamed agent ticker stopped being evaluated and stayed in the book forever. After agents.no_data_exit_sessions (5) consecutive sessions without a bar the runner sells it at its last mark with reason no_data. Factor and adopted positions keep the existing carry-forward behaviour. Index review focus 5.' -m 'Factor path: unchanged; both golden tests pass unmodified.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 22: Plan slots replace `last_candidates`; `EntryPath.plan` takes a slot

**Files:**
- Modify `src/squeeze_hunter/runtime.py`:
  - fields: remove `last_candidates` (L81) and add `plan_slots`;
  - add a read-only `last_candidates` property after `planned_entries` (L145-151);
  - `nightly_scan` (L614-688) and `premarket_verify` (L742-769).
- Modify `src/squeeze_hunter/execution/entries.py` `plan` (L54-128).
- Create `tests/fakes/slots.py` and `tests/runtime/test_plan_slots.py`.
- Modify `tests/runtime/test_auto_enter.py` (L30-32), `tests/runtime/test_pending_buys.py` (L117-119) and `tests/runtime/test_freshness_gate.py` (L32-34).

**Interfaces:**
- Produces `RuntimeContext.plan_slots: dict[str, PlanSlot]` (index) and `EntryPath.plan(now, slot: PlanSlot | None, *, kill_active, kill_reason)` (index).
- Produces `RuntimeContext.last_candidates -> pd.DataFrame | None`: a read-only view of the factor slot's rows, with columns `ticker, score, setup_type` when empty, and `None` without a factor slot.
- Produces `tests/fakes/slots.py`: `factor_slot(now: datetime, rows: list[dict] | None = None) -> PlanSlot`, with session `previous_session(now ET date)`, status `"ok"`, threshold `8.0` and default rows `[{"ticker": "GME", "score": 99.0, "setup_type": "CAR"}]`.

- [ ] **Step 1: Write the failing tests.**

```python
AGENT_SLOT = PlanSlot(source="agent", session=date(2024, 5, 10), status="ok", score_threshold=0.6, rows=[agent_row()])

async def test_nightly_scan_leaves_agent_position_scores_alone(tmp_path) -> None:
    cache = ParquetCache(root=tmp_path)
    _seed(cache)                                                   # tests.runtime.test_daily_jobs
    rc = RuntimeContext(cache=cache, settings=_settings_with_weights(), tickers=["GME"], mode="sim")
    rc.lifecycle_state.positions["GME"] = _agent_meta(current_score=0.8)
    await rc.setup()
    await rc.nightly_scan(now=datetime(2024, 5, 13, 22, 0, tzinfo=UTC))
    assert rc.lifecycle_state.positions["GME"]["current_score"] == 0.8
    assert rc.plan_slots["factor"].session == date(2024, 5, 13)

async def test_factor_scan_after_agent_run_does_not_change_agent_slot(tmp_path) -> None:
    cache = ParquetCache(root=tmp_path)
    _seed(cache)
    rc = RuntimeContext(cache=cache, settings=_settings_with_weights(), tickers=["GME"], mode="sim")
    await rc.setup()
    rc.plan_slots["agent"] = AGENT_SLOT
    await rc.nightly_scan(now=datetime(2024, 5, 13, 22, 0, tzinfo=UTC))
    assert rc.plan_slots["agent"] is AGENT_SLOT
    assert rc.last_candidates is not None and "GME" in set(rc.last_candidates["ticker"])

async def test_plan_uses_slot_threshold_and_agent_weight(tmp_path) -> None:
    rc = await _rc(tmp_path, auto_enter=True)                     # tests.runtime.test_auto_enter
    slot = PlanSlot(source="agent", session=date(2026, 6, 9), status="ok", score_threshold=0.6,
                    rows=[agent_row(conviction=0.7, weight=0.10)])
    decisions = await rc.entries.plan(_PREMARKET, slot, kill_active=False, kill_reason=None)
    equity = await rc.broker.get_equity_usd()
    assert [(d.ticker, d.accepted, d.source) for d in decisions] == [("GME", True, "agent")]
    assert decisions[0].size_usd == pytest.approx(equity * 0.04)
```

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/runtime/test_plan_slots.py -q`. Expect FAIL with `AttributeError: 'RuntimeContext' object has no attribute 'plan_slots'`.
- [ ] **Step 3: Implement `EntryPath.plan`.**
  - Return `[]` if `self.broker is None or slot is None or not slot.rows`.
  - `frame = pd.DataFrame(slot.rows)`.
  - Gate tickers are `[*self.tickers, *[t for t in frame["ticker"] if t not in set(self.tickers)]]`; for factor rows this is `self.tickers` unchanged.
  - Call `propose_entries(frame, …, score_threshold=slot.score_threshold, agent_max_weight=self.settings.agents.max_position_weight)`.
  - The rest is unchanged.
- [ ] **Step 4: Implement `nightly_scan`.**
  - `session = session_on_or_before(now.astimezone(NY).date())`.
  - `out = await FactorModelSource(scan=run_scan).decide(session, now, SourceContext(provider, self.cache, self.settings, self.tickers, self.lifecycle_state, equity, self.kill_switch_active))`, where `equity` is the last telemetry equity or `0.0`.
  - Apply `out.held_scores`; these are factor-owned only.
  - Set `self.plan_slots["factor"] = slot_from_output(out, session, status="killswitch" if self.kill_switch_active else None)`. Keep the existing killswitch log line. Never touch other slot keys.
- [ ] **Step 5: Implement `premarket_verify` and the test helper.**
  - `premarket_verify` logs `candidates_from_overnight` from the slot of `settings.decision.source`, and passes `self.plan_slots.get(self.settings.decision.source)` to `plan`.
  - In the three runtime tests, replace each `rc.last_candidates = pd.DataFrame(...)` with `rc.plan_slots["factor"] = factor_slot(_PREMARKET)`.
- [ ] **Step 6: Run and expect PASS.** Run `uv run pytest tests/runtime -q`, then the fast suite.
- [ ] **Step 7: Commit.**

```bash
git add src/squeeze_hunter/runtime.py src/squeeze_hunter/execution/entries.py tests/fakes/slots.py tests/runtime/test_plan_slots.py tests/runtime/test_auto_enter.py tests/runtime/test_pending_buys.py tests/runtime/test_freshness_gate.py
git commit -m 'feat(runtime): Replace last_candidates with per-source plan slots' -m 'nightly_scan now runs FactorModelSource, refreshes only factor-owned positions and writes only the factor slot, keyed by its ET session; an agent slot is never touched. EntryPath.plan takes a PlanSlot, sizes with its score threshold and agents.max_position_weight, and gates agent tickers outside the static list. last_candidates stays as a read-only view of the factor slot. Spec 2026-12-12 section 6.1.' -m 'Factor path: live premarket plans from the same ticker, score and setup rows with the same threshold and gate universe; the backtest is not involved.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 23: Premarket plans only from a current slot, and slots survive a restart

**Files:**
- Modify `src/squeeze_hunter/runtime.py`: `premarket_verify`, `_snapshot` (L484-500) and `_restore` (L513-541).
- Modify `tests/runtime/test_plan_slots.py`.

**Interfaces:**
- Snapshot key `"plan_slots"`: `{source: PlanSlot.to_dict()}` (index).
- Consumes `plan_slot_problem`, `previous_session`.

- [ ] **Step 1: Write the failing tests.**

```python
async def test_stale_plan_slot_plans_nothing(tmp_path) -> None:
    rc = await _rc(tmp_path, auto_enter=True)
    rc.plan_slots["factor"] = dataclasses.replace(factor_slot(_PREMARKET), session=date(2026, 6, 8))
    await rc.premarket_verify(now=_PREMARKET)
    assert rc.planned_entries == []

async def test_failed_status_slot_plans_nothing(tmp_path) -> None:
    rc = await _rc(tmp_path, auto_enter=True)
    rc.plan_slots["factor"] = dataclasses.replace(factor_slot(_PREMARKET, rows=[]), status="killswitch")
    await rc.premarket_verify(now=_PREMARKET)
    assert rc.planned_entries == []

async def test_premarket_reads_only_the_configured_source_slot(tmp_path) -> None:
    rc = await _rc(tmp_path, auto_enter=True)                     # fresh factor slot already set
    rc.settings.agents.enabled = True
    rc.settings.decision.source = "agent"
    await rc.premarket_verify(now=_PREMARKET)
    assert rc.planned_entries == []

async def test_restart_between_scan_and_premarket_keeps_the_plan(tmp_path) -> None:
    rc = await _rc(tmp_path, auto_enter=True)
    rc.plan_slots["agent"] = AGENT_SLOT
    snap = json.loads(json.dumps(rc._snapshot(), default=str))
    fresh = RuntimeContext(cache=rc.cache, settings=rc.settings, tickers=["GME"], mode="sim")
    fresh._restore(snap)
    assert fresh.plan_slots == rc.plan_slots
    await fresh.setup()
    await fresh.premarket_verify(now=_PREMARKET)
    assert [d.ticker for d in fresh.planned_entries] == ["GME"]

async def test_restore_skips_malformed_plan_slot(tmp_path) -> None:
    rc = RuntimeContext(cache=ParquetCache(tmp_path), settings=Settings(), tickers=["GME"], mode="sim")
    rc._restore({"plan_slots": {"agent": {"source": "agent"}, "factor": factor_slot(_PREMARKET).to_dict()}})
    assert list(rc.plan_slots) == ["factor"]
```

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/runtime/test_plan_slots.py -q`. Expect FAIL: the stale slot plans GME, and the restored context has no slots.
- [ ] **Step 3: Implement.**
  - **`premarket_verify`:** after P1's guards (non-trading day, `auto_enter`, freshness), compute `today = now.astimezone(NY).date()` and `problem = plan_slot_problem(slot, previous_session(today))`. If there is a problem:
    - log `premarket_plan_slot_unusable` with `source`, `problem` and `expected_session`;
    - `_persist()` and return without planning.
  - **`_snapshot`:** add `"plan_slots": {k: s.to_dict() for k, s in self.plan_slots.items()}`.
  - **`_restore`:** rebuild each slot with `PlanSlot.from_dict`, catching `(KeyError, TypeError, ValueError)` per slot and logging `state_restore_plan_slot_dropped`.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/runtime -q`.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/runtime.py tests/runtime/test_plan_slots.py
git commit -m 'fix(runtime): Persist plan slots and plan only from the current session slot' -m 'The ranked candidates were kept only in memory, so a restart between the nightly scan and premarket lost the plan. Plan slots are now part of the state snapshot, and premarket_verify plans only from the slot of decision.source whose session is the previous NYSE session and whose status is ok; a missing, stale or failed slot plans nothing and is logged. Spec 2026-12-12 section 6.1 and section 12 item 5.' -m 'Factor path: live premarket only; a factor slot written by the previous session nightly scan plans exactly as before.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 24: Live entry fills build meta from the decision

**Files:**
- Modify `src/squeeze_hunter/execution/entries.py`: the `OrderRecord` meta in `execute_planned` (L184-189), and `_finish_entry` (L231-240).
- Create `tests/execution/test_entry_meta_parity.py`.

**Interfaces:**
- `OrderRecord.meta` for entries becomes `dataclasses.asdict(decision)`.
- Private `_decision_from_order_meta(ticker: str, meta: Mapping[str, Any]) -> EntryDecision` (fallbacks for pre-P2 records).
- Consumes `position_meta_from_decision`.

- [ ] **Step 1: Write the failing tests.**

```python
NOW = datetime(2026, 6, 10, 13, 36, tzinfo=UTC)
AGENT_D = EntryDecision("GME", 0.8, "CAR", True, None, 4000.0, source="agent", run_id="run-1", report_id="rep-1",
                        invalidation_price=85.0, horizon_sessions=10, target_weight=0.04)

def _path() -> EntryPath:
    return EntryPath(cache=MagicMock(), settings=Settings(), tickers=["GME"], book=LifecycleState(), telemetry=PortfolioTelemetry())

def _filled(meta) -> OrderRecord:
    order = BrokerOrder("b1", "GME", "buy", 40, 100.5, "filled", 40, 100.0, commission_usd=0.4)
    rec = OrderRecord.from_broker_order(order, "entry", NOW, meta=meta)
    return OrderRecord.from_dict(json.loads(json.dumps(rec.to_dict(), default=str)))   # survives a snapshot

def test_entry_meta_parity_runner_and_entry_path() -> None:
    for d in (AGENT_D, EntryDecision("GME", 9.0, "CAR", True, None, 4000.0)):
        path = _path()
        path._finish_entry(_filled(dataclasses.asdict(d)))
        runner_meta = position_meta_from_decision(d, qty=40, entry_price=100.0, entry_commission_per_share=0.4 / 40)
        assert path.book.positions["GME"] == runner_meta

def test_pending_entry_from_old_snapshot_meta_still_builds_position() -> None:
    path = _path()
    path._finish_entry(_filled({"score": 9.0, "setup_type": "CAR", "size_usd": 4000.0}))
    want = new_position_meta(ticker="GME", qty=40, entry_price=100.0, score=9.0, setup_type="CAR",
                             entry_commission_per_share=0.01) | {"source": "factor"}
    assert path.book.positions["GME"] == want
```

Adjust the `BrokerOrder` construction to its field order in `broker/base.py`; `commission_usd` is a keyword.

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/execution/test_entry_meta_parity.py -q`. Expect FAIL: the agent fill lacks `source` and the agent keys.
- [ ] **Step 3: Implement.**
  - In `execute_planned`, set `meta=dataclasses.asdict(d)`.
  - `_decision_from_order_meta` reads every `EntryDecision` field from meta:
    - fallbacks: `score 0.0`, `setup_type "Mixed"`, `size_usd 0.0`, `source "factor"`, others `None`, `accepted=True`, `reason=None`;
    - a `horizon_sessions` that is an integral float becomes `int`.
  - `_finish_entry` builds the new-position branch with `position_meta_from_decision(decision, qty=filled, entry_price=entry_px, entry_commission_per_share=rec.commission_usd / filled)`. The merge branch is unchanged.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/execution/test_entry_meta_parity.py tests/runtime/test_pending_buys.py tests/runtime/test_auto_enter.py -q`.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/execution/entries.py tests/execution/test_entry_meta_parity.py
git commit -m 'feat(entries): Build live entry positions from the full entry decision' -m 'Entry orders now carry the whole EntryDecision in their persisted meta and _finish_entry builds the position with position_meta_from_decision, the helper the backtest runner uses, so an agent fill keeps its source, invalidation stop, horizon and run ids across a restart. A parity test pins live and runner meta; a pending buy persisted before this change still fills as a factor position. Spec 2026-12-12 section 6.2.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 25: Validate agent meta on restore

**Files:**
- Modify `src/squeeze_hunter/runtime.py` `_restore` (L513-541).
- Create `tests/runtime/test_agent_meta_restore.py`.

**Interfaces:**
- Consumes `validate_agent_meta`, `EntryDecision`.

- [ ] **Step 1: Write the failing tests.**

```python
def _rc(tmp_path) -> RuntimeContext:
    return RuntimeContext(cache=ParquetCache(tmp_path), settings=Settings(), tickers=["GME"], mode="sim")
def _roundtrip(rc) -> dict:
    return json.loads(json.dumps(rc._snapshot(), default=str))

def test_exit_request_survives_restart(tmp_path) -> None:
    old = _rc(tmp_path)
    old.lifecycle_state.positions["GME"] = _agent_meta(agent_action={"action": "exit", "session": date(2026, 6, 9), "run_id": "run-2"})
    new = _rc(tmp_path)
    new._restore(_roundtrip(old))
    meta = new.lifecycle_state.positions["GME"]
    assert meta["agent_action"]["session"] == date(2026, 6, 9)
    assert decide_exit(meta, MarkSnapshot.from_quote(100.0), StopParams.from_settings(new.settings)).reason == "agent_exit"

def test_restore_drops_corrupt_agent_meta_and_stops_still_run(tmp_path) -> None:
    snap = {"positions": {"GME": _agent_meta() | {"agent_stop_price": "abc", "horizon_sessions": "x",
                                                   "agent_action": {"action": 5}, "current_score": "nan"}}}
    rc = _rc(tmp_path)
    rc._restore(snap)
    meta = rc.lifecycle_state.positions["GME"]
    assert not {"agent_stop_price", "horizon_sessions", "agent_action"} & meta.keys()
    assert decide_exit(meta, MarkSnapshot.from_quote(87.0), StopParams.from_settings(rc.settings)).reason == "hard_stop"

def test_restored_planned_entry_keeps_agent_fields(tmp_path) -> None:
    old = _rc(tmp_path)
    old.planned_entries = [AGENT_D]
    new = _rc(tmp_path)
    new._restore(_roundtrip(old))
    assert new.planned_entries == [AGENT_D]
```

Import `_agent_meta` from `tests.execution.test_agent_exits` and `AGENT_D` from `tests.execution.test_entry_meta_parity`.

- [ ] **Step 2: Run them, expect FAIL.** Run `uv run pytest tests/runtime/test_agent_meta_restore.py -q`. Expect FAIL: the action session is still the string `"2026-06-09"`, and the corrupt keys survive.
- [ ] **Step 3: Implement.**
  - After positions are rebuilt and before telemetry is recorded, run `dropped = validate_agent_meta(meta)` on each position and log `state_restore_meta_dropped` with the ticker and `dropped` when it is non-empty.
  - Planned entries are rebuilt from the `EntryDecision` field names present in each dict. Unknown keys are ignored, and an integral-float `horizon_sessions` becomes `int`.
- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/runtime -q`, then the full suite: `uv run pytest -q`.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/runtime.py tests/runtime/test_agent_meta_restore.py
git commit -m 'fix(runtime): Validate agent position meta when restoring the snapshot' -m 'The snapshot is JSON written with default=str, so dates come back as strings and a hand-edited or corrupt agent field would reach decide_exit. _restore now runs validate_agent_meta on every position: action sessions are parsed back to dates and invalid agent fields are dropped and logged, while the stop stack keeps running. Planned entries keep their agent fields across a restart. Spec 2026-12-12 section 6.3.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

## Self-review

| Spec requirement | Task |
| --- | --- |
| §11 `decision`, `agents`, `social`, `budget` sections; code defaults off; validator source→enabled | 2 |
| §11 secrets in `.env` (`OPENAI_API_KEY`, `OPENAI_BASE_URL`); `openai` in extra `agents`; `uv.lock` regenerated | 2, 3 |
| §13.2 / §10.1 `LLMClient` protocol, OpenAI Responses adapter and fake | 3, 4 |
| Index provider amendment: `instructions` carrier, `store: false`, encrypted reasoning round-trip, strict tools and schema, effort, phases, usage, `x-request-id`, error classification, relay replaceable by base URL | 4 |
| §8 list prices as proxy including cache write/read; reservation estimate with the per-stage output ceiling; overshoot booked and recorded; missing usage charged at the reservation | 5, 6, 7 |
| §8 ledger: session partitions are the truth, asyncio + file lock, per-kind session caps, monthly cap, one-time grant, non-trading sessions refuse, corrupt snapshot cannot reset spend | 6 |
| §8 reserve before, settle after; cancelled/timed-out/errored call keeps worst case | 7 |
| §10.1 "budget exhaustion", "cancelled call charged", "winter 20:30 ET run keyed to its ET session" | 6, 7 |
| §6.2 `target_weight` sizing capped at 0.04, skip Kelly, all gates; `invalid_size_cap`, `invalid_setup`; `invalid_score` every row (P1 owns the check) | 8 |
| §6.2 `EntryDecision` trailing fields | 8 |
| §6.2 one decision→meta helper used by runner fill and `_finish_entry`; parity test | 10, 19, 24 |
| §6.1 `meta["source"]` for factor/agent/adopted; sources refresh only their own positions | 10, 15, 17, 19, 20, 22 |
| §6.1 `DecisionSource`, `FactorModelSource` (no behaviour change), `SourceOutput`, `PlanSlot` | 17, 19 |
| §6.1 per-source slots persisted; premarket reads only `decision.source`'s current slot | 22, 23 |
| §6.2 `score_threshold` from `SourceOutput` in EntryPath, runner, walk-forward | 19, 22 |
| §6.3.1 agent invalidation stop, price-triggered, after the hard stop | 11 |
| §6.3.2 agent exit/trim after the stop stack, `agent_trimmed` independent of `halved`, exit outranks same-step halve, trims consumed on fill, exits persist | 12, 13, 20 |
| §6.3.3 live hold window past the open; runner queues to T+1 with an open-price reference; factor unchanged | 13, 20 |
| §6.3.5 horizon time stop; §6.3.6 agent trailing 0.20 | 11 |
| §6.3 validation on write and in `_restore` | 10, 20, 25 |
| §9 records namespaced and session-keyed; atomic terminal plan | 18 |
| §9 exit log with trade-log columns, `manual_flatten`, `reconciled_flat` | 13, 14, 15, 16 |
| §9 DecisionLog additive columns | 9 |
| §10.1 "agent hold never suppressing a stop", "trim after decay halve and vice versa", "NaN score, weight or horizon", "unknown setup label" | 8, 11, 12 |
| §10.1 "exit request surviving a restart", "nightly_scan leaving agent scores alone", "factor scan after agent_run not changing the agent slot", "stale plan slot planning nothing" | 25, 22, 22, 23 |
| §10.1 / §12 golden summary and a new golden decision log unchanged | 1 (and re-run in 8-12, 19-21) |
| §12 item 5 `last_candidates` not persisted | 22, 23 |
| Index Review Focus 5 (runner part) | 21 |

Not placed in this plan:
- `social.retention` (spec §11). The index's `SocialCfg(reddit, x)` omits it, and the owner's §16 decision (keep everything, no deletion sync) leaves nothing to configure. P3 may add it if a knob becomes necessary.
- Spec §6.1 writes `decide(session, ctx)`; the binding index writes `decide(session, as_of, ctx)`. The index is followed.
- Owned by other phases:
  - fill-time gap and invalidation checks, and the `qty = size_usd // max(ref, limit)` order formula: P4, `fill_time_check`;
  - runtime application of agent slot actions, the 80% and cap alerts, and metrics: P5;
  - review "exit kept after the run fails", "recheck failure cancelling", the evidence tests and the degradation order: P4/P5;
  - `CLAUDE.md` principle edits (§12): P5 docs.
