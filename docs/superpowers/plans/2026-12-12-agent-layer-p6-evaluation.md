# Phase 6: Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make agent decisions measurable: replay recorded plans through the backtest runner, simulate the agent pipeline offline on history, and report consistency, source comparison and triage agreement, without the evaluation ever touching live data or spending outside its budget.

**Architecture:** `ReplaySource` turns one namespace's `agent_plans` / `agent_reviews` / `agent_rechecks` records into `SourceOutput`s, so the unchanged runner trades them. A divergence report and an exact-reproduction check compare the replay with live records. `agents simulate` runs `AgentSource(mode="sim")` inside the runner over an isolated, point-in-time copy of the cache. In that copy every live data client is a raising stub, the LLM client can be wrapped by an anonymizer, and spend goes through a run-capped evaluation ledger. `consistency`, `compare` and `triage-check` are thin drivers in `evaluation/` built from the same pieces.

**Tech Stack:** Python 3.12, pandas/pyarrow (`ParquetCache`), pydantic v2, Typer (`typer.testing.CliRunner` in tests), pytest-asyncio (`asyncio_mode=auto`), the P2 `LLMClient` protocol (never the `openai` SDK directly; only P2's `llm/openai_client.py` imports it).

**Spec:** `docs/superpowers/specs/2026-12-12-agent-decision-layer-design.md` (§6.1 `ReplaySource`, §8 evaluation grant, §10 items 2–6). **Index (binding contract):** `docs/superpowers/plans/2026-12-12-agent-layer-00-index.md`, section "P6".

> **CONTRACT NOTE 1 — `decision_inputs` has no writer.** The index lists the kind under P2's `RecordStore` but no phase writes it. Task 2 writes it from `EntryPath.plan`, one row per slot source, keyed by `slot.session`. If P2 or P5 already writes it, keep their writer and point `decode_decision_inputs` at their row shape.
>
> **CONTRACT NOTE 2 — live entry fills are not persisted.** The divergence report (§10.2) needs live fills, and no contract record holds them (`ExitLog` holds exits). Task 1 adds the `RecordStore` kind `entry_fills`, keyed by the ET session of the fill. If P5's `explain` chain already persists fills, read that record instead and drop Task 1's writer.
>
> **CONTRACT NOTE 3 — record row shapes `ReplaySource` reads (as P4 writes them).** `agent_rechecks` rows are keyed by the **trade** session `next_session(D)` and carry `ticker, plan_session, decision, new_weight, reason, ref_price` (P4 NOTE 6); replay filters `plan_session == D.isoformat()`. `decision_close` comes from the terminal-plan row (P4 binder rows carry it). `agent_reviews` rows carry `ticker, conviction, evidence_ok`. `RecordStore` exposes `.namespace` (P2 Task 18).
>
> **CONTRACT NOTE 4 — sim social cutoff.** Spec §10.3 and the phase brief say "cutoff = the scheduled `social_ingest` time". Taken literally (17:30 ET), that cutoff hides the session's own ingest from the sim, because that run's posts are stamped `fetched_at` a few minutes after 17:30. The sim therefore uses the scheduled `agent_run` start (18:00 ET), which is the moment live `agent_run` read the archive, with `fetched_by == "ingest"` only. Test: `test_sim_social_cutoff_includes_the_sessions_own_ingest_fetch`.
>
> **CONTRACT NOTE 5 — company names for `--anonymize`.** P3's symbol snapshots store `security_name` (`reference/symbols__{session}`, columns `ticker, exchange, security_name`). Task 9 adds the reader `SymbolDirectory.names(session) -> dict[str, str]`, and `SimSessionSource` passes it to `begin_session`.
>
> **CONTRACT NOTE 6 — evaluation spend must hit the real month.** Sim reservations carry the *simulated* session (needed by P2's trading-session checks). P2's `BudgetLedger` attributes `month_spent` by each row's `spend_month` (the ET month of `clock()` at reserve time), not by `session` (settled in P2 Task 6). Task 6's `test_run_capped_ledger_counts_sim_spend_in_the_current_month` re-checks it through `RunCappedLedger`.

Line numbers below are as of commit `4f53ee7`. P1–P5 move them, so locate each site by the quoted code.

## Global Constraints

All constraints in the index's Global Constraints section apply. Phase-specific:

- `backtest --source replay` and `agents compare` make **no** LLM calls and write nothing into the cache they read.
- `agents simulate`, `agents consistency` and `agents triage-check` spend only through `RunCappedLedger` (`evaluation=True` forced, namespace must start with `sim-`). The ledger root is the **shared** cache root, so all spend is visible in one place. Every other file they write lives under `{agents.simulation.root}/{run_id}/` (`run_id` matches `[A-Za-z0-9.-]+`; namespace `sim-{run_id}`).
- Run cap: `--max-usd` if given; otherwise `grant_remaining()` while it is > 0; otherwise the command exits 2 without spending.
- Sim never relaxes point-in-time rules. A missing snapshot rejects the ticker with a reason; nothing is fetched.
- Pinned values: `agents.simulation.root: data/sim`, `factor_top_n: 10`, `training_cutoff: {gpt-6.1-sol: 2026-04-30, gpt-6-luna: 2026-05-18}` (knowledge cutoffs from OpenAI's model pages, provider amendment 2026-12-13; the funded July–November 2026 simulation is after both; a model missing from the map counts as *unknown*, which marks every session contaminated). `SEED_DOMAINS = ("bars", "short_interest", "earnings", "options", "reference", "social_posts")`. Sim social cutoff 18:00 ET. Aliases `^[A-Z]{5}$`. Date tokens `[S±k]`. `consistency --runs 3`, `triage-check --sample 200`.
- Exit codes: 2 = invalid arguments, missing terminal record or failed sim preflight; 3 = an exact-reproduction mismatch (outputs are still written).
- `SimNetworkError` and `SimIsolationError` subclass `RuntimeError` only. Agent stages catch transient errors, and these must not be among them.

## Review Focus

None of the index's five review-focus items is owned by Phase 6. Phase-specific failure modes that no listed test covers:

1. **Evaluation spend escapes the monthly cap.** The grant is spent, and a sim of August sessions books its spend to August 2026 instead of the current month. Expected: post-grant evaluation spend counts in the month it was spent. Owner: Task 6 (`test_run_capped_ledger_counts_sim_spend_in_the_current_month`).
2. **The social archive gets committed through the sim root.** `create_sim_environment` copies `social_posts` into `data/sim/<run_id>/parquet/`, which `.gitignore` does not cover today (it lists only `data/parquet/`, `data/postgres/`, `data/state/`). Expected: git ignores it. Owner: Task 7 (`test_sim_root_social_archive_is_gitignored`).
3. **A raising stub's error is swallowed as transient.** If `SimNetworkError` subclassed `OSError` or `ConnectionError`, the agent stages would catch it, and a sim would silently run on missing data. Expected: it propagates. Owner: Task 7 (`test_sim_network_error_is_not_a_transient_error`).

## File structure

| File | Status | Responsibility |
| --- | --- | --- |
| `src/squeeze_hunter/execution/entries.py` | Modify | Record `entry_fills` and `decision_inputs` (Tasks 1–2) |
| `src/squeeze_hunter/runtime.py` | Modify | Hand the live `RecordStore` to `EntryPath` |
| `src/squeeze_hunter/execution/decision_inputs.py` | Create | Encode/decode recorded `PortfolioState` + `GateContext`; exact reproduction |
| `src/squeeze_hunter/decision/replay_source.py` | Create | `ReplaySource`, `MissingTerminalRecordError` |
| `src/squeeze_hunter/evaluation/__init__.py` | Create | Package marker |
| `src/squeeze_hunter/evaluation/divergence.py` | Create | Replay-vs-live divergence report |
| `src/squeeze_hunter/budget/evaluation.py` | Create | `RunCappedLedger`, `default_run_cap` |
| `src/squeeze_hunter/evaluation/sim_env.py` | Create | Sim root seeding, `PointInTimeCache`, raising stubs, sim errors |
| `src/squeeze_hunter/agents/sim.py` | Create | Sim helpers: social cutoff, archive start, factor shortlist, cache-only admission |
| `src/squeeze_hunter/agents/source.py` | Modify | `AgentSource` sim branch (P4 file) |
| `src/squeeze_hunter/agents/anonymize.py` | Create | `AliasMap`, `AnonymizingLLMClient` |
| `src/squeeze_hunter/evaluation/simulate.py` | Create | `SimSessionSource`, `run_simulation`, report |
| `src/squeeze_hunter/evaluation/consistency.py` | Create | Research reruns and spread |
| `src/squeeze_hunter/evaluation/compare.py` | Create | Replay vs factor vs benchmark through the runner |
| `src/squeeze_hunter/evaluation/triage_check.py` | Create | Triage model (`gpt-6-luna`) vs research model (`gpt-6.1-sol`) agreement |
| `src/squeeze_hunter/cli.py` | Modify | `backtest --source/--namespace/--start/--end` |
| `src/squeeze_hunter/agents/cli.py` | Modify | `agents simulate / consistency / compare / triage-check` (P5 sub-app) |
| `src/squeeze_hunter/config.py`, `config/settings.example.yml` | Modify | `agents.simulation` section |
| `.gitignore`, `README.md` | Modify | Ignore `data/sim/`; document the commands |
| `tests/conftest.py` | Modify | `no_network` fixture (autouse under `tests/llm`, `tests/agents`, `tests/evaluation`) |
| `tests/fakes/stage_llm.py` | Create | `StageScriptedLLM` fake answering by `request.stage` |
| `tests/evaluation/fixtures.py` | Create | `seed_agent_reference` |

---

### Task 1: Persist live entry fills

**Files:**
- Modify: `src/squeeze_hunter/execution/entries.py`: `EntryPath` fields (lines 39–51), the `OrderRecord.from_broker_order(..., meta={...})` call (184–189), and `_finish_entry` (205–249)
- Modify: `src/squeeze_hunter/runtime.py:102-110` (`__post_init__` building `EntryPath`)
- Test: create `tests/runtime/test_evaluation_records.py`

**Interfaces:**
- Consumes: `RecordStore(cache, namespace).write(kind, session, rows, *, dedup_keys)` / `.read(kind, session)`, `PlanSlot`, `EntryDecision.source` / `.run_id`, `EntryPath.plan(now, slot, *, kill_active, kill_reason)` (all P2).
- Produces: `EntryPath.records: RecordStore | None = None`; `EntryPath.plan_session: date | None = None` (set by `plan()` to `slot.session`). Kind `entry_fills`, partition `entry_fills/live__{fill_session}` with `fill_session = rec.submitted_at.astimezone(NY).date()`. Columns `ts, ticker, side, qty, price, reason, source, run_id, plan_session, order_id`, with `side="buy"`, `reason="entry"`, dedup `["order_id"]`.

- [ ] **Step 1: Write the failing test.** Build `_rc_with_slot(tmp_path)` from `tests/runtime/test_auto_enter.py::_rc` (auto_enter on, `mode="sim"`) and set `rc.plan_slots["factor"] = PlanSlot("factor", date(2026, 6, 9), "ok", 8.0, [{"ticker": "GME", "score": 99.0, "setup_type": "CAR"}])`.

```python
async def test_finish_entry_records_entry_fill_keyed_by_fill_session(tmp_path):
    rc = await _rc_with_slot(tmp_path)
    await rc.premarket_verify(now=_PREMARKET)          # 2026-06-10 08:00 ET
    await rc.tick(now=_OPEN_WINDOW)                    # 09:36 ET
    fills = RecordStore(rc.cache, "live").read("entry_fills", date(2026, 6, 10))
    assert list(fills["ticker"]) == ["GME"]
    row = fills.iloc[0]
    assert (row["side"], row["reason"], row["source"]) == ("buy", "entry", "factor")
    assert row["qty"] == rc.lifecycle_state.positions["GME"]["qty"]
    assert row["plan_session"] == "2026-06-09"
```

- [ ] **Step 2: Run it.** `uv run pytest tests/runtime/test_evaluation_records.py::test_finish_entry_records_entry_fill_keyed_by_fill_session -q`. Expected: FAIL with `KeyError: 'ticker'` (the partition is empty).
- [ ] **Step 3: Implement.** Add the two fields. In `plan()` set `self.plan_session = slot.session`. Add `"source"`, `"run_id"` and `"plan_session"` (ISO or `None`) to the order meta dict. In `_finish_entry`, after the position exists (both the new-position and the merge branch), call `self._record_fill(rec, filled, entry_px)` when `self.records is not None`. In `RuntimeContext.__post_init__`, pass the runtime's live `RecordStore` (reuse P5's attribute if it exists, else `RecordStore(self.cache, "live")`).
- [ ] **Step 4: Run.** `uv run pytest tests/runtime/test_evaluation_records.py::test_finish_entry_records_entry_fill_keyed_by_fill_session -q`. Expected: PASS. Also run `uv run pytest tests/runtime -q`.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/execution/entries.py src/squeeze_hunter/runtime.py tests/runtime/test_evaluation_records.py
git commit -m 'feat(execution): Persist live entry fills for replay divergence' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 2: Record decision inputs and reproduce them exactly

**Files:**
- Create: `src/squeeze_hunter/execution/decision_inputs.py`, `tests/execution/test_decision_inputs.py`
- Modify: `src/squeeze_hunter/execution/entries.py`, immediately after `decisions = propose_entries(...)` in `plan()` (lines 103–111 today)
- Test: append to `tests/runtime/test_evaluation_records.py`

**Interfaces:**
- Consumes: `propose_entries(ranked, state, ctx, settings, *, score_threshold, stats_for_setup, agent_max_weight)` (P2), `PortfolioState`, `GateContext` (`risk/gates.py:18-37`), `SetupStats`, `RiskCfg`, `UniverseCfg`.
- Produces:

```python
@dataclass(frozen=True)
class DecisionInputs:
    plan_session: date
    slot_source: str
    state: PortfolioState
    ctx: GateContext
    candidates: pd.DataFrame
    score_threshold: float
    agent_max_weight: float | None
    setup_stats: dict[str, SetupStats]      # one entry per setup_type present in candidates
    risk: RiskCfg
    min_days_listed: int
    decisions: list[EntryDecision]

def encode_decision_inputs(inputs: DecisionInputs) -> dict[str, Any]
def decode_decision_inputs(row: Mapping[str, Any]) -> DecisionInputs
def reproduce_entries(inputs: DecisionInputs) -> list[EntryDecision]
def reproduction_matches(records: RecordStore, session: date) -> bool | None   # None: no row
```

Each encoded row has the columns `plan_session` (ISO), `slot_source`, `inputs_json` and `decisions_json`. It is written as kind `decision_inputs` with dedup `["slot_source"]`. In the JSON, frozensets become sorted lists, datetimes become ISO strings, candidates use `to_dict(orient="records")` (column order kept), and decisions use `dataclasses.asdict`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_decision_inputs_round_trip_reproduces_propose_entries_exactly():
    state = PortfolioState(100_000.0, 60_000.0, 0.4, {"HTZ": 300}, 0)
    ctx = GateContext(datetime(2026, 6, 9, 23, 59, 59, 999999, tzinfo=UTC), False,
                      {"GME": 5e7, "CAR": 9e7}, {"GME": 365, "CAR": 365}, frozenset(),
                      frozenset({"GME", "CAR"}), {"GME": False, "CAR": True}, {"GME": 0.0, "CAR": 0.0})
    candidates = pd.DataFrame([
        {"ticker": "GME", "score": 0.72, "setup_type": "GME", "target_weight": 0.04, "run_id": "r1",
         "report_id": "p1", "invalidation_price": 20.0, "horizon_sessions": 10},
        {"ticker": "CAR", "score": 0.65, "setup_type": "CAR", "target_weight": 0.03, "run_id": "r1",
         "report_id": "p2", "invalidation_price": 90.0, "horizon_sessions": 15}])
    settings = Settings()
    stats = {s: SetupStats(0, 0, None) for s in ("GME", "CAR")}
    decisions = propose_entries(candidates, state, ctx, settings, score_threshold=0.6,
                                stats_for_setup=stats.__getitem__, agent_max_weight=0.04)
    assert [d.size_usd for d in decisions] == [4000.0, 1500.0]       # CAR halved: earnings
    inputs = DecisionInputs(date(2026, 6, 9), "agent", state, ctx, candidates, 0.6, 0.04, stats,
                            settings.risk, settings.universe.min_days_listed, decisions)
    back = decode_decision_inputs(encode_decision_inputs(inputs))
    assert back.ctx == ctx and back.state == state
    assert reproduce_entries(back) == decisions

def test_reproduction_ignores_sh_env_overrides(monkeypatch):
    monkeypatch.setenv("SH_RISK__MAX_NEW_PER_DAY", "1")
    # same inputs as above -> reproduce_entries(...) still equals the recorded two accepted decisions

async def test_premarket_plan_records_decision_inputs_for_the_plan_session(tmp_path):   # runtime file
    rc = await _rc_with_slot(tmp_path)
    await rc.premarket_verify(now=_PREMARKET)
    store = RecordStore(rc.cache, "live")
    assert store.read("decision_inputs", date(2026, 6, 9))["slot_source"].tolist() == ["factor"]
    assert reproduction_matches(store, date(2026, 6, 9)) is True
    assert reproduction_matches(store, date(2026, 6, 8)) is None
```

- [ ] **Step 2: Run them.** `uv run pytest tests/execution/test_decision_inputs.py tests/runtime/test_evaluation_records.py -q`. Expected: FAIL with `ModuleNotFoundError: squeeze_hunter.execution.decision_inputs`.
- [ ] **Step 3: Implement.** `reproduce_entries` calls `propose_entries` with `Settings.model_construct(risk=inputs.risk, universe=UniverseCfg(min_days_listed=inputs.min_days_listed))`. `model_construct` is deliberate: SH_* env overrides must not change a replayed decision. Pass `stats_for_setup=inputs.setup_stats.__getitem__`. In `EntryPath.plan`, record the stats of every `setup_type` in the candidates (live uses prior-only stats today: `SetupStats(0, 0, None)`) and write one row when `self.records is not None`.
- [ ] **Step 4: Run.** `uv run pytest tests/execution/test_decision_inputs.py tests/runtime/test_evaluation_records.py -q`. Expected: PASS.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/execution/decision_inputs.py src/squeeze_hunter/execution/entries.py tests/execution/test_decision_inputs.py tests/runtime/test_evaluation_records.py
git commit -m 'feat(execution): Record premarket decision inputs and reproduce them exactly' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 3: `ReplaySource`

**Files:**
- Create: `src/squeeze_hunter/decision/replay_source.py`, `tests/decision/test_replay_source.py` (and `tests/decision/__init__.py` if P2 did not create it)

**Interfaces:**
- Consumes: `DecisionSource`, `SourceContext`, `SourceOutput`, `PlanSlot`, `PositionAction` (P2); `RecordStore.read_terminal_plan` / `.read` (P2); `apply_recheck_rules(entry_row, result, *, ref_price, decision_close, cfg)` and `RecheckResult(ticker, decision, new_weight, reason)` (P4); `ctx.settings.agents.recheck` (`RecheckCfg`).
- Produces (contract name and constructor kept):

```python
RECHECK_COLUMNS = ("ticker", "plan_session", "decision", "new_weight", "reason", "ref_price")
REVIEW_COLUMNS = ("ticker", "conviction", "evidence_ok")
CANDIDATE_COLUMNS = ("ticker", "score", "setup_type", "target_weight", "run_id", "report_id",
                     "invalidation_price", "horizon_sessions")

class MissingTerminalRecordError(RuntimeError):
    def __init__(self, namespace: str, session: date) -> None      # keeps .namespace, .session

@dataclass
class ReplaySource:
    records: RecordStore
    status_counts: Counter[str] = field(default_factory=Counter)
    planned: dict[date, tuple[str, ...]] = field(default_factory=dict)        # rows kept after recheck
    recheck_drops: list[tuple[date, str, str]] = field(default_factory=list)   # (session, ticker, reason)
    async def decide(self, session: date, as_of: datetime, ctx: SourceContext) -> SourceOutput
```

Pinned behaviour of `decide`:

1. If `read_terminal_plan(session)` is `None`, raise `MissingTerminalRecordError`. Otherwise increment `status_counts[slot.status]` by the full status string (`failed:interrupted` stays separate).
2. `agent_held` = tickers in `ctx.book.positions` whose `meta["source"] == "agent"`. `position_actions` = `slot.position_actions` restricted to `agent_held`. `held_scores` = `conviction` of `agent_reviews` rows with `evidence_ok` true, restricted to `agent_held`; the last row per ticker wins.
3. If the status is not `ok`, the candidates frame is empty with `CANDIDATE_COLUMNS`, whatever the rows say.
4. For an `ok` status with `records.namespace == "live"`, rechecks apply, read under `_recheck_session(session)`, which returns `next_session(session)`, filtered to `plan_session == session.isoformat()`. A row without a recheck row is dropped with reason `recheck_missing`. Otherwise call `apply_recheck_rules` with `result = None` when `decision` is null, `ref_price = None` when NaN, and `decision_close` from the plan row itself. A `None` result is dropped with reason `recheck_{decision or 'failed'}`. Namespaces starting `sim-` skip rechecks (sim never runs them, by design).
5. `gate_universe = frozenset(ctx.static_tickers) | kept tickers | set(ctx.book.positions)`, and `score_threshold = slot.score_threshold`.
6. A non-empty recheck, review or plan frame that lacks a required column raises `ValueError` naming the columns. That is a contract break and must be loud.

- [ ] **Step 1: Write the failing tests.** The fixture is a tmp `ParquetCache` plus `_ctx(book)`, which builds `SourceContext(provider=BacktestProvider(cache, Clock(now)), cache, Settings(), ["AAA", "BBB"], LifecycleState(positions=book), 100_000.0, False)`. Set `ROW = {"ticker": "AAA", "score": 0.72, "setup_type": "CAR", "target_weight": 0.04, "run_id": "r1", "report_id": "rep1", "invalidation_price": 9.0, "horizon_sessions": 10, "decision_close": 10.0}` and `D = date(2026, 8, 3)`.

```python
async def test_replay_raises_on_session_without_terminal_record(): ...      # pytest.raises(MissingTerminalRecordError)

@pytest.mark.parametrize("status", ["failed:interrupted", "budget_exhausted", "killswitch", "deadline", "not_run"])
async def test_replay_non_ok_status_yields_no_entries_but_keeps_review_actions(tmp_path, status):
    # slot rows=[ROW], position_actions=[PositionAction("HTZ", "exit", "review_exit", "r1", D)], book HTZ source=agent
    assert out.candidates.empty and out.status == status and out.position_actions["HTZ"].action == "exit"

async def test_replay_counts_sessions_per_status(): ...          # ok, ok, budget_exhausted -> {"ok": 2, "budget_exhausted": 1}
async def test_replay_live_cancels_rows_without_completed_recheck(): ...  # empty; recheck_drops == [(D, "AAA", "recheck_missing")]
async def test_replay_applies_recorded_recheck_shrink():
    # agent_rechecks live__{next_session(D)}: AAA plan_session D.isoformat(), shrink new_weight 0.02 ref_price 10.2
    # plus a decoy row for AAA with plan_session of an older plan (decision cancel) that must be ignored
    assert out.candidates.iloc[0]["target_weight"] == pytest.approx(0.02)
async def test_replay_sim_namespace_needs_no_recheck(): ...      # RecordStore(cache, "sim-x"): target_weight 0.04 kept
async def test_replay_held_scores_come_only_from_evidence_ok_reviews_of_agent_positions():
    # reviews HTZ evidence_ok 0.55, CAR evidence_ok=False 0.9, GME evidence_ok 0.8 but GME factor-owned
    assert out.held_scores == {"HTZ": 0.55}
async def test_replay_uses_recorded_threshold_and_gate_universe():
    # sim namespace, rows [ROW with ticker "ZZZ"], book HTZ
    assert out.score_threshold == 0.6 and out.gate_universe == {"AAA", "BBB", "ZZZ", "HTZ"}
```

- [ ] **Step 2: Run them.** `uv run pytest tests/decision/test_replay_source.py -q`. Expected: FAIL with `ModuleNotFoundError: squeeze_hunter.decision.replay_source`.
- [ ] **Step 3: Implement** `ReplaySource` as pinned above. It does no I/O beyond `RecordStore` reads.
- [ ] **Step 4: Run.** `uv run pytest tests/decision/test_replay_source.py -q`. Expected: PASS.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/decision/replay_source.py tests/decision/
git commit -m 'feat(decision): Add ReplaySource over recorded terminal plans' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 4: Replay through the runner, and the divergence report

**Files:**
- Create: `src/squeeze_hunter/evaluation/__init__.py`, `src/squeeze_hunter/evaluation/divergence.py`
- Create: `tests/evaluation/__init__.py`, `tests/evaluation/test_replay_runner.py`, `tests/evaluation/test_divergence.py`

**Interfaces:**
- Consumes: `run_backtest`, `BacktestConfig(source=...)` (P2), `ReplaySource`, `entry_fills` (Task 1), `exit_decisions/{ns}__{session}` (P2 `ExitLog` layout; not a `RecordStore` kind, so read it with `cache.read_partition("exit_decisions", f"{ns}__{s.isoformat()}")`), `trading_calendar.next_session`.
- Produces:

```python
DivergenceKind = Literal["planned_not_filled_live", "filled_live_not_planned",
                         "held_replay_not_live", "held_live_not_replay"]
@dataclass(frozen=True, order=True)
class Divergence:
    session: date; kind: DivergenceKind; ticker: str
def live_agent_trades(live: RecordStore, sessions: Sequence[date]) -> pd.DataFrame
def holdings_by_session(trades: pd.DataFrame, sessions: Sequence[date]) -> dict[date, frozenset[str]]
def divergence_report(*, replay_trades: pd.DataFrame, planned: Mapping[date, Sequence[str]],
                      live: RecordStore, sessions: Sequence[date]) -> list[Divergence]
def format_divergence(divergences: Sequence[Divergence]) -> str
```

Rules:

- `live_agent_trades` concatenates `entry_fills` and `exit_decisions` rows with `source == "agent"`, adding a `session` column from the partition.
- In `holdings_by_session`, the replay side's session is `ts.date()`. Quantity is cumulative per ticker (buy +qty, sell −qty), and a ticker counts as held while its quantity is > 0 at the end of the session.
- For each planned session D whose `next_session(D)` lies in range: planned tickers minus live fills with `plan_session == D` are `planned_not_filled_live`, and the reverse difference is `filled_live_not_planned`. Per session, the two holdings differences give the remaining two kinds.
- The output is sorted. `format_divergence` starts with `Divergences from live (replay starts flat; live positions opened before --start show as held_live_not_replay): N`, then one line per divergence, `YYYY-MM-DD  kind  TICKER`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_divergence_flags_planned_row_not_filled_live(tmp_path):
    D, D1 = date(2026, 8, 3), date(2026, 8, 4)
    live = RecordStore(ParquetCache(tmp_path), "live")
    live.write("entry_fills", D1, [{"ts": "2026-08-04T13:36:00+00:00", "ticker": "AAA", "side": "buy",
               "qty": 10, "price": 10.0, "reason": "entry", "source": "agent", "run_id": "r1",
               "plan_session": "2026-08-03", "order_id": "o1"}], dedup_keys=["order_id"])
    replay = pd.DataFrame([{"ts": datetime(2026, 8, 4, tzinfo=UTC), "ticker": t, "side": "buy", "qty": 10} for t in ("AAA", "BBB")])
    divs = divergence_report(replay_trades=replay, planned={D: ["AAA", "BBB"]}, live=live, sessions=[D, D1])
    assert Divergence(D, "planned_not_filled_live", "BBB") in divs
    assert Divergence(D1, "held_replay_not_live", "BBB") in divs
    assert not any(d.ticker == "AAA" for d in divs)

def test_divergence_flags_live_position_the_replay_never_held(tmp_path): ...   # live fill CCC, replay none -> held_live_not_replay
def test_holdings_by_session_nets_partial_sells(): ...   # buy 10, sell 5 -> held; sell 5 more -> not held

async def test_replay_backtest_fills_recorded_plan_at_next_open(tmp_path):
    cache = ParquetCache(tmp_path / "parquet"); tickers = build_synthetic_universe(cache)
    start, end = datetime(2023, 3, 1, tzinfo=UTC), datetime(2023, 3, 10, tzinfo=UTC)
    sessions = [d.date() for d in trading_sessions(start, end)]
    records = RecordStore(cache, "sim-test")
    row = ROW | {"ticker": "AAA", "invalidation_price": 1.0}
    for s in sessions:
        records.write_terminal_plan(s, PlanSlot("agent", s, "ok", 0.6, [row] if s == sessions[0] else []))
    src = ReplaySource(records)
    res = await run_backtest(BacktestConfig(tickers, start, end, source=src), cache=cache, settings=Settings())
    buys = res.trade_log[res.trade_log["side"] == "buy"]
    assert list(buys["ticker"]) == ["AAA"] and buys.iloc[0]["ts"].date() == sessions[1]
    assert src.status_counts == {"ok": len(sessions)} and src.planned[sessions[0]] == ("AAA",)
    again = await run_backtest(BacktestConfig(tickers, start, end, source=ReplaySource(records)), cache=cache, settings=Settings())
    pd.testing.assert_frame_equal(res.trade_log, again.trade_log)
```

- [ ] **Step 2: Run them.** `uv run pytest tests/evaluation/test_divergence.py tests/evaluation/test_replay_runner.py -q`. Expected: FAIL with `ModuleNotFoundError: squeeze_hunter.evaluation`.
- [ ] **Step 3: Implement** `evaluation/divergence.py` as specified. The runner itself is not changed: P2's runner already takes `source`, and `MissingTerminalRecordError` propagates out of `run_backtest`.
- [ ] **Step 4: Run.** `uv run pytest tests/evaluation/test_divergence.py tests/evaluation/test_replay_runner.py -q`. Expected: PASS.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/evaluation/ tests/evaluation/
git commit -m 'feat(evaluation): Add replay divergence report against live fills and exits' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 5: `backtest --source factor|replay --namespace`

**Files:**
- Modify: `src/squeeze_hunter/cli.py:250-321` (`backtest`); add `_backtest_replay()` and `_format_replay_report()` after `_format_report` (324–355)
- Test: create `tests/test_cli_backtest_source.py`

**Interfaces:**
- Consumes: Tasks 2–4; `backtest.metrics.sharpe, sortino, max_drawdown, hit_rate_and_payoff`.
- Produces (CLI):

```
squeeze-hunter backtest [--source factor|replay] [--namespace live] [--start D --end D]
    [--train-start --train-end --test-window ... --holdout] [--data PATH] [--config] [--tickers] [--out]
```

- `--source factor` (the default) runs today's walk-forward, unchanged. `--train-start`, `--train-end` and `--holdout` become `str | None = None`, and `--test-window` becomes `list[str] | None = None`. If any of the three required ones is missing, exit 2 with `factor backtest needs --train-start, --train-end and --holdout`. Passing `--start` or `--end` with factor exits 2 with `--start/--end apply to --source replay`. Any other `--source` value also exits 2.
- `--source replay` requires `--start/--end`. `--data` becomes `Path | None = None`. With a `sim-*` namespace the default is `Path(settings.agents.simulation.root) / namespace.removeprefix("sim-") / "parquet"`, otherwise `data/parquet`.
- The replay runs `run_backtest(BacktestConfig(tickers, start, end, initial_cash=100_000.0, source=ReplaySource(RecordStore(cache, namespace))), cache, settings)`.
- It writes `trades.csv`, `equity.csv`, `decisions.parquet` and `replay_report.txt` into `out / f"replay_{namespace}"`, and echoes the report.
- `MissingTerminalRecordError` exits 2 with `ERROR: no terminal plan record for {ns} on {session}; replay needs one per session (live records not_run for down sessions)`. A reproduction mismatch exits 3 after the files are written.
- Report lines, in order:
  - `=== Replay backtest (namespace {ns}) ===`
  - `Sessions: {first}..{last} ({n})`
  - `Statuses: k=v ...` (sorted)
  - `Recheck cancels: {n}`, plus one line per drop
  - `Sharpe=… Sortino=… MaxDD=… Hit=… Payoff=… Trades=…`
  - `Exact reproduction of live entry decisions: {ok}/{with_inputs} sessions match ({without} without recorded inputs)`, plus one `MISMATCH {date}` line each
  - `format_divergence(...)` for `live`, or `Divergences: n/a for sim namespaces`

- [ ] **Step 1: Write the failing tests.** These use the synthetic universe in `tmp/parquet`, a tickers file listing it, `config/settings.example.yml`, and `ok` slots under `sim-test` as in Task 4.

```python
def test_backtest_cli_replay_writes_report_with_status_counts(tmp_path):
    result = CliRunner().invoke(app, ["backtest", "--source", "replay", "--namespace", "sim-test",
        "--start", "2023-03-01", "--end", "2023-03-10", "--data", str(tmp_path / "parquet"),
        "--tickers", str(tickers_file), "--out", str(tmp_path / "out")])
    assert result.exit_code == 0, result.output
    assert "Statuses: ok=8" in result.output and "Divergences: n/a for sim namespaces" in result.output
    assert (tmp_path / "out" / "replay_sim-test" / "trades.csv").is_file()

def test_backtest_cli_replay_missing_terminal_record_exits_2(tmp_path): ...   # delete one session's slot; "no terminal plan record" in output
def test_backtest_cli_replay_without_start_end_exits_2(tmp_path): ...
def test_backtest_cli_factor_without_windows_exits_2(tmp_path): ...
```

- [ ] **Step 2: Run them.** `uv run pytest tests/test_cli_backtest_source.py -q`. Expected: FAIL with exit code 2 from Typer: `No such option: --source`.
- [ ] **Step 3: Implement** the branch, keeping the factor body byte-for-byte equivalent after its new argument check.
- [ ] **Step 4: Run.** `uv run pytest tests/test_cli_backtest_source.py -q`. Expected: PASS. Then run the fast suite: `uv run pytest -m "not slow and not integration" -q`.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/cli.py tests/test_cli_backtest_source.py
git commit -m 'feat(cli): Add backtest --source replay with status, reproduction and divergence report' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 6: Run-capped evaluation ledger

**Files:**
- Create: `src/squeeze_hunter/budget/evaluation.py`, `tests/budget/test_evaluation_ledger.py`

**Interfaces:**
- Consumes: `BudgetLedger`, `Reservation`, `BudgetCfg` (P2).
- Produces:

```python
class EvaluationNamespaceError(ValueError): ...

class RunCappedLedger(BudgetLedger):
    def __init__(self, root: Path, cfg: BudgetCfg, *, clock: Callable[[], datetime], max_usd: float) -> None
    @property
    def run_usd(self) -> float      # open worst-case reservations + settled actuals of this run
    async def reserve(self, *, kind: Literal["llm", "x"], namespace: str, session: date, stage: str,
                      usd: float, evaluation: bool = False) -> Reservation | None
    async def settle(self, res: Reservation, *, actual_usd: float, detail: dict[str, Any]) -> None

def default_run_cap(ledger: BudgetLedger, max_usd: float | None) -> float | None
```

`reserve` raises `EvaluationNamespaceError` unless the namespace starts with `sim-`. It returns `None` (and logs `evaluation_run_cap_reached`) when `run_usd + usd > max_usd`. Otherwise it calls `super().reserve(..., evaluation=True)`, forcing the flag whatever the caller passed, and adds `usd` on success. `settle` calls super, then adds `actual_usd - res.usd`. `default_run_cap` returns the explicit max if given, else `grant_remaining()` if > 0, else `None`.

- [ ] **Step 1: Write the failing tests.** `cfg = load_settings(REPO / "config/settings.example.yml").budget`, and `cfg0` is the same with `evaluation.initial_grant_usd = 0.0` (via `model_copy(update=...)`).

```python
async def test_run_capped_ledger_refuses_live_namespace(tmp_path): ...   # pytest.raises(EvaluationNamespaceError)

async def test_run_capped_ledger_charges_the_evaluation_grant(tmp_path):
    led = RunCappedLedger(tmp_path, cfg, clock=lambda: NOW, max_usd=10.0)
    res = await led.reserve(kind="llm", namespace="sim-t", session=date(2026, 8, 3), stage="research", usd=2.0)
    await led.settle(res, actual_usd=1.5, detail={})
    assert led.grant_remaining() == pytest.approx(298.5) and led.run_usd == pytest.approx(1.5)

async def test_run_capped_ledger_stops_at_the_run_cap(tmp_path):
    # max_usd=1.0: reserve 0.6 ok; reserve 0.6 -> None; settle first at 0.3; reserve 0.6 ok

async def test_run_capped_ledger_counts_sim_spend_in_the_current_month(tmp_path):
    led = RunCappedLedger(tmp_path, cfg0, clock=lambda: datetime(2026, 12, 12, 15, tzinfo=UTC), max_usd=10.0)
    res = await led.reserve(kind="llm", namespace="sim-t", session=date(2026, 8, 3), stage="research", usd=2.0)
    await led.settle(res, actual_usd=2.0, detail={})
    assert led.month_spent(2026, 12) == pytest.approx(2.0) and led.month_spent(2026, 8) == 0.0

def test_default_run_cap_requires_explicit_max_after_grant(tmp_path):
    assert default_run_cap(BudgetLedger(tmp_path, cfg0, clock=lambda: NOW), None) is None
    assert default_run_cap(BudgetLedger(tmp_path, cfg0, clock=lambda: NOW), 5.0) == 5.0
```

- [ ] **Step 2: Run them.** `uv run pytest tests/budget/test_evaluation_ledger.py -q`. Expected: FAIL with `ModuleNotFoundError: squeeze_hunter.budget.evaluation`.
- [ ] **Step 3: Implement** as above. If the month test fails while the rest pass, P2 keys months by `session`: see CONTRACT NOTE 6.
- [ ] **Step 4: Run.** `uv run pytest tests/budget/test_evaluation_ledger.py -q`. Expected: PASS.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/budget/evaluation.py tests/budget/test_evaluation_ledger.py
git commit -m 'feat(budget): Add run-capped evaluation ledger charged to the grant' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 7: Isolated, point-in-time sim environment

**Files:**
- Modify: `src/squeeze_hunter/config.py` (add `AgentSimulationCfg` next to P2's `AgentsCfg`; add the field `simulation: AgentSimulationCfg = Field(default_factory=AgentSimulationCfg)` to `AgentsCfg`), `config/settings.example.yml` (under `agents:`), `.gitignore` (the "Data volumes" block, lines 27–32), `tests/conftest.py`
- Create: `src/squeeze_hunter/evaluation/sim_env.py`, `tests/evaluation/test_sim_env.py`

**Interfaces:**
- Consumes: `ParquetCache` (`data/cache.py:31-88`), `SocialSource`, `SocialPost`, `XPostsSource` (P3).
- Produces:

```python
class AgentSimulationCfg(_StrictSection):
    root: str = "data/sim"
    factor_top_n: int = 10
    training_cutoff: dict[str, date] = Field(default_factory=dict)

SEED_DOMAINS: tuple[str, ...] = ("bars", "short_interest", "earnings", "options", "reference", "social_posts")
class SimIsolationError(RuntimeError): ...
class SimNetworkError(RuntimeError): ...
def new_run_id(now: datetime) -> str                 # f"{now:%Y%m%dT%H%M%S}-{secrets.token_hex(3)}"
def partition_date(partition_key: str) -> date | None   # re r"(?:^|__)(\d{4}-\d{2}-\d{2})$"

@dataclass
class PointInTimeCache(ParquetCache):
    seeded_domains: frozenset[str] = frozenset()
    as_of_session: date | None = None
    # read_partition: key dated after as_of_session -> empty DataFrame, log "sim_future_partition_hidden"
    # write_partition (append_partition goes through it): domain in seeded_domains -> SimIsolationError

@dataclass(frozen=True)
class SimEnvironment:
    run_id: str; namespace: str; shared_root: Path; root: Path; cache: PointInTimeCache

def create_sim_environment(shared_root: Path, sim_base: Path, run_id: str) -> SimEnvironment

@dataclass
class RaisingSocialSource:
    name: str
    async def fetch_posts(self, since: datetime, until: datetime) -> list[SocialPost]   # raises SimNetworkError

class RaisingXSource(XPostsSource):          # keeps P3's full signature so ty accepts the override
    async def search(self, query: str, session: date, max_reads: int, fetched_by: str, *,
                     since: datetime | None = None, stage: str = "x_search") -> list[SocialPost]   # raises SimNetworkError
```

`create_sim_environment` sets `root = sim_base / run_id / "parquet"` and `namespace = f"sim-{run_id}"`. It raises `FileExistsError` if the root exists. Each existing seed domain is copied with `shutil.copytree`, never symlinked or hard-linked, because `ParquetCache.write_partition` truncates files in place and would rewrite the shared file through a link.

YAML (append under `agents:`):

```yaml
  # Historical simulation, consistency and triage-check runs (spec §10).
  simulation:
    root: data/sim                 # one parquet root per run: data/sim/<run_id>/parquet (gitignored)
    factor_top_n: 10               # shortlist size for sessions before the social archive began
    training_cutoff:               # knowledge cutoffs (OpenAI model pages); sessions on/before a used model's
      gpt-6.1-sol: 2026-04-30      # cutoff are flagged contaminated; a model missing here is unknown ->
      gpt-6-luna: 2026-05-18       # every session flagged
```

`.gitignore`: add `data/sim/` to the "Data volumes" block. `tests/conftest.py` gains a `no_network` fixture that monkeypatches `socket.socket.connect`, `socket.socket.connect_ex`, `socket.create_connection` and `socket.getaddrinfo` to raise `AssertionError("network access attempted in an offline test")`. The fixture is **autouse** for every test under `tests/llm`, `tests/agents` and `tests/evaluation` (decided from `request.node.path`); other directories still opt in by name. Together with P2's autouse `no_agent_secrets` fixture (it clears `OPENAI_API_KEY` / `OPENAI_BASE_URL` and stubs `squeeze_hunter.cli._load_dotenv`, so a `CliRunner` invoke such as `agents run`, `explain` or `backtest --source replay` cannot leak the real `.env` into later tests), no test can reach the paid relay. Test `test_agent_dirs_have_no_network_and_no_openai_env` (in `tests/evaluation/test_sim_env.py`) asserts `"OPENAI_API_KEY" not in os.environ` and that `socket.create_connection` raises without the fixture being requested by name.

- [ ] **Step 1: Write the failing tests.**

```python
def test_create_sim_environment_copies_seed_domains_and_never_links(tmp_path):
    shared = tmp_path / "shared"; c = ParquetCache(shared)
    c.write_partition("bars", "AAA", BARS); c.write_partition("agent_plans", "live__2026-08-03", PLAN)
    env = create_sim_environment(shared, tmp_path / "sim", "20261212T000000-abc123")
    assert (env.root / "bars/AAA.parquet").stat().st_ino != (shared / "bars/AAA.parquet").stat().st_ino
    assert not (env.root / "agent_plans").exists() and env.namespace == "sim-20261212T000000-abc123"
def test_create_sim_environment_refuses_an_existing_root(tmp_path): ...       # FileExistsError
def test_point_in_time_cache_hides_partitions_dated_after_the_session(tmp_path):
    # options/AAA__2026-08-04 hidden, reference/market_cap__2026-08-03 visible, bars/AAA visible at as_of 2026-08-03
def test_point_in_time_cache_refuses_writes_to_seeded_domains(tmp_path): ...  # bars -> SimIsolationError; agent_plans ok
async def test_raising_stubs_raise_sim_network_error(): ...
def test_sim_network_error_is_not_a_transient_error():
    caught = (OSError, ConnectionError, TimeoutError, httpx.HTTPError, pydantic.ValidationError)
    assert issubclass(SimNetworkError, RuntimeError) and not issubclass(SimNetworkError, caught)
    assert not is_transient_error(SimNetworkError("x"))        # P2 llm.openai_client
    assert not issubclass(SimIsolationError, caught)
def test_sim_root_social_archive_is_gitignored():
    repo = Path(__file__).resolve().parents[2]
    path = "data/sim/20261212T000000-abc123/parquet/social_posts/2026-08-03.parquet"
    assert subprocess.run(["git", "check-ignore", "-q", path], cwd=repo).returncode == 0
def test_example_yaml_simulation_section():
    s = load_settings(REPO / "config/settings.example.yml").agents.simulation
    assert s.training_cutoff == {"gpt-6.1-sol": date(2026, 4, 30), "gpt-6-luna": date(2026, 5, 18)}
    assert s.factor_top_n == 10 and s.root == "data/sim"
```

- [ ] **Step 2: Run them.** `uv run pytest tests/evaluation/test_sim_env.py -q`. Expected: FAIL with `ModuleNotFoundError: squeeze_hunter.evaluation.sim_env`, and the git-ignore test fails with return code 1.
- [ ] **Step 3: Implement** as specified.
- [ ] **Step 4: Run.** `uv run pytest tests/evaluation/test_sim_env.py tests/test_config_strict.py -q`. Expected: PASS.
- [ ] **Step 5: Commit.**

```bash
git add .gitignore config/settings.example.yml src/squeeze_hunter/config.py src/squeeze_hunter/evaluation/sim_env.py tests/conftest.py tests/evaluation/test_sim_env.py
git commit -m 'feat(evaluation): Add isolated point-in-time sim environment with raising stubs' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 8: `AgentSource` sim mode

**Files:**
- Create: `src/squeeze_hunter/agents/sim.py`, `tests/fakes/stage_llm.py`, `tests/evaluation/fixtures.py`, `tests/agents/test_sim_mode.py`
- Modify: `src/squeeze_hunter/agents/source.py` (P4's `AgentSource`: `__init__` and the social-read, discovery, admission and X-check steps of `decide`)

**Interfaces:**
- Consumes: `AgentSource(client, ledger, records, *, mode, reddit_x, run_id_factory)`, `ShortlistItem(ticker, reason)`, P4's eligibility predicate (`check_eligibility`), `SocialArchive.read(since_session, until_session, *, cutoff, fetched_by)`, `scheduler.list_job_specs()` (job id `agent_run`), `run_scan`, `RunCappedLedger`.
- Produces:

```python
def sim_social_cutoff(session: date) -> datetime          # agent_run's scheduled hour:minute (18:00 ET) on session, as UTC
def archive_start(cache: ParquetCache) -> date | None     # min partition_date() over cache.root/"social_posts"/*.parquet stems
def technicals_only(session: date, first_archive_session: date | None) -> bool   # None or session < first
async def factor_shortlist(provider: DataProvider, static_tickers: list[str], as_of: datetime, settings: Settings,
                           *, top_n: int, eligible: Callable[[str], bool]) -> list[ShortlistItem]
    # run_scan(static_tickers, ...) in score order, eligible only, first top_n; reason f"factor rank {k}, score {s:.2f}"
def sim_admission_reason(cache: ParquetCache, ticker: str, session: date) -> str | None
    # "sim_missing_bars" unless bars/{ticker} holds a bar whose ts.date() == session; never fetches
```

`AgentSource` with `mode == "sim"`:

1. `__init__` raises `ValueError` unless `records.namespace.startswith("sim-")` and `isinstance(ledger, RunCappedLedger)`.
2. The archive is read with `cutoff = sim_social_cutoff(session)` (live keeps `as_of`) and `fetched_by={"ingest"}`. The same cutoff is passed as `ResearchTools.cutoff` (the social cutoff of `get_social_evidence`); the bar clock stays at `as_of`.
3. When `technicals_only(session, archive_start(ctx.cache))` holds, triage, aggregation and discovery are skipped. The shortlist becomes `factor_shortlist(ctx.provider, ctx.static_tickers, as_of, ctx.settings, top_n=ctx.settings.agents.simulation.factor_top_n, eligible=<live's eligibility predicate>)`, and no `universe/dynamic` event is written.
4. `admit_and_fetch` is replaced by `sim_admission_reason`. A non-`None` reason drops the ticker with that reason, recorded like any other drop.
5. X candidate checks are skipped, with `sim_x_checks_skipped` logged once per session. Recheck is not part of `decide` in either mode.
6. `_apply` is never called: the sim never writes `agent_action`, `current_score` or `last_review_session` into `ctx.book` meta, whatever `decision.source` says. The runner applies `position_actions` at the T+1 open (P2); writing them on the decision bar would be a same-bar look-ahead.

`tests/fakes/stage_llm.py`:

```python
@dataclass
class StageScriptedLLM:                                   # LLMClient
    by_stage: dict[str, Callable[[LLMRequest], LLMResponse]]
    requests: list[LLMRequest] = field(default_factory=list)
    async def create(self, request: LLMRequest) -> LLMResponse   # unknown stage -> AssertionError
def refusal(request: LLMRequest) -> LLMResponse          # content=[], stop_reason="refusal", Usage(1000, 0), model=request.model
def json_text(payload: dict[str, Any]) -> Callable[[LLMRequest], LLMResponse]   # one text block, "end_turn", Usage(1000, 200), model=request.model
```

`tests/evaluation/fixtures.py`: `seed_agent_reference(cache, tickers, session, *, market_cap=1e9)` writes a symbol snapshot with `SymbolDirectory(cache).refresh(session, nasdaq_text, other_text)`. The NASDAQ text has header `Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares` and one row `T|T Corp - Common Stock|Q|N|N|100|N|N` per ticker. The other text holds only the `otherlisted.txt` header. The fixture also writes a market-cap snapshot through P4's `agents/reference.py` writer. Stage names follow P4: `triage, discovery, research, review, portfolio, recheck`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_sim_social_cutoff_includes_the_sessions_own_ingest_fetch():
    assert sim_social_cutoff(date(2026, 7, 15)) == datetime(2026, 7, 15, 22, 0, tzinfo=UTC)
    assert sim_social_cutoff(date(2026, 11, 20)) == datetime(2026, 11, 20, 23, 0, tzinfo=UTC)
    fetched = datetime(2026, 11, 20, 17, 34, tzinfo=NY).astimezone(UTC)     # the 17:30 ingest's own fetch
    assert fetched <= sim_social_cutoff(date(2026, 11, 20))
def test_archive_start_is_the_earliest_social_posts_partition(tmp_path): ...   # 2026-12-14 and -15 -> 12-14; none -> None
def test_technicals_only_before_the_archive_began():
    assert technicals_only(date(2026, 8, 3), date(2026, 12, 14)) and technicals_only(date(2026, 8, 3), None)
    assert not technicals_only(date(2026, 12, 15), date(2026, 12, 14))
async def test_factor_shortlist_takes_top_n_eligible_static_tickers(tmp_path): ...
    # synthetic universe, example-YAML weights, D=2023-03-01: top_n=3 with the scan's #1 ineligible -> 3 items, #1 absent
def test_sim_admission_reason_requires_a_cached_bar_on_the_session(tmp_path): ...   # "sim_missing_bars" / None
def test_agent_source_sim_rejects_live_namespace(tmp_path): ...                     # ValueError
async def test_agent_source_sim_technicals_only_session_skips_triage_and_discovery(tmp_path, no_network):
    llm = StageScriptedLLM({"research": refusal, "review": refusal,
                            "portfolio": json_text({"entries": [], "position_actions": []})})
    out = await agent.decide(date(2023, 3, 1), as_of, ctx)        # env from create_sim_environment, refs seeded
    assert {r.stage for r in llm.requests} <= {"research", "review", "portfolio"}
    assert any(r.stage == "research" for r in llm.requests) and out.candidates.empty
    assert not (env.root / "universe").exists()
async def test_agent_source_sim_never_mutates_the_runner_book(tmp_path, no_network):
    # settings with decision.source="agent"; book holds HTZ (source=agent); review stage returns action "exit"
    before = copy.deepcopy(ctx.book.positions["HTZ"].meta)
    out = await agent.decide(D, as_of, ctx)
    assert out.position_actions["HTZ"].action == "exit" and ctx.book.positions["HTZ"].meta == before
async def test_sim_research_tools_use_the_sim_social_cutoff(tmp_path, no_network):
    # an ingest post for the shortlisted ticker fetched 2026-11-20 18:30 ET (after the 18:00 cutoff, before as_of)
    # -> absent from every get_social_evidence result in llm.requests
```

- [ ] **Step 2: Run them.** `uv run pytest tests/agents/test_sim_mode.py -q`. Expected: FAIL with `ModuleNotFoundError: squeeze_hunter.agents.sim`.
- [ ] **Step 3: Implement** the helpers and the six `AgentSource` changes. Live-mode behaviour must not change: run P4's `tests/agents` unchanged.
- [ ] **Step 4: Run.** `uv run pytest tests/agents -q`. Expected: PASS.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/agents/sim.py src/squeeze_hunter/agents/source.py tests/fakes/stage_llm.py tests/evaluation/fixtures.py tests/agents/test_sim_mode.py
git commit -m 'feat(agents): Add AgentSource sim mode with point-in-time inputs and factor shortlist' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 9: Anonymizing LLM client

**Files:**
- Create: `src/squeeze_hunter/agents/anonymize.py`, `tests/agents/test_anonymize.py`
- Modify: `src/squeeze_hunter/social/symbols.py` (add `SymbolDirectory.names(session: date) -> dict[str, str]`, ticker → `security_name` from the snapshot `as_of` uses), `tests/social/test_symbols.py` (`test_symbol_directory_names_reads_security_name`)

**Interfaces:**
- Consumes: `LLMClient`, `LLMRequest`, `LLMResponse`, `Usage`, `FakeLLMClient` (P2); `normalise_ticker`, `TICKER_RE` (P3); `trading_calendar.trading_sessions`.
- Produces:

```python
ALIAS_RE = re.compile(r"^[A-Z]{5}$")
SESSION_TOKEN_RE = re.compile(r"\[S([+-]\d+)\]")
ANONYMIZE_NOTE: str   # appended to every system prompt: tickers are aliases, names read "Company <ALIAS>",
                      # dates are [S±k] = k NYSE sessions from the current session [S+0]

@dataclass
class AliasMap:
    salt: str
    reserved: frozenset[str]                      # every real symbol; an alias never equals one
    def alias(self, ticker: str) -> str           # 5 letters from sha256(f"{salt}:{ticker}:{n}"), n=0,1,... until free
    def ticker(self, alias: str) -> str | None

def session_token(d: date, session: date) -> str   # "[S-k]" / "[S+0]" / "[S+k]"
def token_date(offset: int, session: date) -> date

@dataclass
class AnonymizingLLMClient:                        # LLMClient
    inner: LLMClient
    aliases: AliasMap
    blocklist: frozenset[str]
    session: date | None = None
    universe: frozenset[str] = frozenset()
    names: dict[str, str] = field(default_factory=dict)
    def begin_session(self, session: date, universe: frozenset[str], names: Mapping[str, str]) -> None
    async def create(self, request: LLMRequest) -> LLMResponse
```

Pinned rules:

- **Forward (what the model sees).** This covers `system` (plus `ANONYMIZE_NOTE`), every `text` block, every `tool_result` content (string or text blocks), and every string leaf of `tool_use.input`.
  - Tickers: a token matching `\$?[A-Za-z]{1,5}(?:\.[A-Za-z])?\b` is replaced, keeping any `$`, when `normalise_ticker(tok.lstrip("$"), cashtag=tok.startswith("$"), blocklist=blocklist)` is in `universe`.
  - Company names: the core name is the name minus a trailing ` - … Common Stock`, `, Inc.`, ` Inc.`, ` Corporation`, ` Corp.`, ` Holdings` or ` Ltd.`. It is replaced case-insensitively on word boundaries by `Company <ALIAS>` when it is at least 4 characters long.
  - Dates: `\b\d{4}-\d{2}-\d{2}` becomes `session_token`. For d ≤ session the offset is −#{NYSE sessions s : d < s ≤ session}; otherwise it is +#{s : session < s ≤ d}.
  - `reasoning` blocks and every `raw` provider item are never touched, in either direction: reasoning is encrypted and opaque, and a `raw` item is the model's own output, already in alias space, which the adapter replays verbatim. `commentary` text is mapped exactly like `text`, forward and reverse.
  - Setup vocabulary: `CAR` and `GME` are both setup labels and listed tickers. Before ticker aliasing, the setup labels are renamed everywhere the model sees them, including `output_schema` enums and the tool `input_schema`s: `CAR`→`SETUP_A`, `GME`→`SETUP_B`, `Mixed`→`SETUP_C`, but only where the token is a setup label: an `enum` member, a JSON value under a `setup_type` key, or the system prompt's setup-definition lines (the prompt file marks them with `setup:`). Everywhere else `CAR`/`GME` are tickers and get aliased. On the reverse pass `SETUP_A/B/C` map back in `setup_type` values.
- **Reverse (what the pipeline gets back).** In `text` and `commentary` blocks and `tool_use.input` string leaves, whole-word aliases go back to tickers and `[S±k]` goes back to the ISO date. `reasoning` blocks and `raw` items are untouched.
- **History.** Memoise canonical JSON (`sort_keys=True`) of each reverse-mapped response block, pointing at the original block. When a later request carries an assistant block found in the memo, send the original unchanged, so the history stays byte-identical to what the model produced.

- [ ] **Step 1: Write the failing tests.** `S = date(2026, 8, 4)`; the universe is `{"GME", "AMC"}`; names are `{"GME": "GameStop Corporation - Class A Common Stock"}`; the blocklist is `{"YOLO"}`.

```python
async def test_anonymizer_hides_tickers_names_and_dates_from_the_model():
    # request: system "Research GME."; user text "$gme to the moon, GameStop beat on 2026-08-03. YOLO";
    # assistant tool_use input {"ticker": "GME"}; user tool_result '{"ticker": "GME", "asof": "2026-08-04"}'
    seen = json.dumps([inner.requests[0].system, inner.requests[0].messages])
    assert not re.search(r"\bGME\b|GameStop|\d{4}-\d{2}-\d{2}", seen, re.I)
    assert "[S-1]" in seen and "[S+0]" in seen and "YOLO" in seen
async def test_anonymizer_maps_model_output_back_to_real_tickers_and_dates():
    # inner returns tool_use {"ticker": alias} and text '{"ticker": alias, "session": "[S+0]"}'
    assert resp.content[0]["input"] == {"ticker": "GME"}
    assert json.loads(resp.content[1]["text"]) == {"ticker": "GME", "session": "2026-08-04"}
async def test_anonymizer_round_trips_assistant_history_byte_identical():
    # first response = [commentary "Checking <alias>", reasoning {"raw": {"type": "reasoning", "id": "rs_1",
    #   "summary": [], "content": [], "encrypted_content": "enc"}}, tool_use {"ticker": alias, raw function_call}];
    # the pipeline sees commentary "Checking GME"; the second request appends {"role": "assistant", "content": resp.content}
    assert inner.requests[1].messages[-2]["content"] == first_response_content_as_sent_by_inner
    assert json.dumps(inner.requests[1].messages[-2]["content"][1]) == json.dumps(first_reasoning_block)   # byte-identical
def test_alias_is_letters_only_stable_and_never_a_real_symbol():
    m = AliasMap("run1", frozenset({"GME", "AMC"})); a = m.alias("GME")
    assert ALIAS_RE.match(a) and TICKER_RE.match(a) and a not in {"GME", "AMC"}
    assert a == AliasMap("run1", frozenset({"GME", "AMC"})).alias("GME") and m.ticker(a) == "GME"
async def test_anonymizer_keeps_setup_labels_distinct_from_tickers():
    # universe {"GME", "CAR"}; output_schema enum ["CAR","GME","Mixed"]; tool_result '{"ticker": "CAR", "setup_type": "GME"}'
    sent = inner.requests[0]
    assert sent.output_schema["properties"]["setup_type"]["enum"] == ["SETUP_A", "SETUP_B", "SETUP_C"]
    assert '"setup_type": "SETUP_B"' in json.dumps(sent.messages) and not re.search(r"\b(CAR|GME)\b", json.dumps(sent.messages))
    # inner returns text '{"ticker": <alias of CAR>, "setup_type": "SETUP_A"}' -> {"ticker": "CAR", "setup_type": "CAR"}
def test_session_tokens_count_nyse_sessions():
    S2 = date(2026, 11, 30)                                   # Thanksgiving 2026-11-26 closed
    assert session_token(date(2026, 11, 27), S2) == "[S-1]" and session_token(date(2026, 11, 28), S2) == "[S-1]"
    assert session_token(date(2026, 11, 25), S2) == "[S-2]" and session_token(date(2026, 12, 1), S2) == "[S+1]"
    assert token_date(-2, S2) == date(2026, 11, 25) and token_date(1, S2) == date(2026, 12, 1)
```

- [ ] **Step 2: Run them.** `uv run pytest tests/agents/test_anonymize.py -q`. Expected: FAIL with `ModuleNotFoundError: squeeze_hunter.agents.anonymize`.
- [ ] **Step 3: Implement** as pinned. Compile the company-name alternation once per `begin_session`.
- [ ] **Step 4: Run.** `uv run pytest tests/agents/test_anonymize.py -q`. Expected: PASS.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/agents/anonymize.py tests/agents/test_anonymize.py
git commit -m 'feat(agents): Add anonymizing LLM client with ticker, name and date aliases' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 10: `agents simulate`

**Files:**
- Create: `src/squeeze_hunter/evaluation/simulate.py`, `tests/evaluation/test_simulate.py`
- Modify: `src/squeeze_hunter/agents/cli.py` (P5's `agents` Typer sub-app: add `simulate`)

**Interfaces:**
- Consumes: Tasks 6–9; `run_backtest`; `SymbolDirectory.as_of`; P4 `check_eligibility`; `RecordStore.read("agent_calls", s)` (`model` column).
- Produces:

```python
class SimPreflightError(RuntimeError): ...

@dataclass
class SimSessionSource:                                   # DecisionSource
    inner: AgentSource
    cache: PointInTimeCache
    anonymizer: AnonymizingLLMClient | None = None
    async def decide(self, session: date, as_of: datetime, ctx: SourceContext) -> SourceOutput
    # sets cache.as_of_session = session; anonymizer.begin_session(session,
    #   static ∪ SymbolDirectory(cache).as_of(session) ∪ held, SymbolDirectory(cache).names(session)); then delegates

@dataclass(frozen=True)
class SimulationReport:
    run_id: str; namespace: str; sessions: list[date]
    status_counts: dict[str, int]; technicals_only_sessions: list[date]
    model_cutoffs: dict[str, date | None]; contaminated_sessions: list[date]
    anonymized: bool; spent_usd: float; max_usd: float; grant_remaining_usd: float
    result: BacktestResult

def contaminated_sessions(sessions: Sequence[date], model_cutoffs: Mapping[str, date | None]) -> list[date]
def format_simulation_report(rep: SimulationReport) -> str
async def run_simulation(*, shared_root: Path, settings: Settings, tickers: list[str], start: date, end: date,
                         client: LLMClient, max_usd: float, anonymize: bool, run_id: str,
                         clock: Callable[[], datetime]) -> SimulationReport
```

`run_simulation` runs in this order:

1. `create_sim_environment(shared_root, Path(settings.agents.simulation.root), run_id)`.
2. **Preflight:** run P4 eligibility for every static ticker at the first session. If none passes, raise `SimPreflightError` with the reason counts, before any LLM call.
3. Build `RunCappedLedger(shared_root, settings.budget, clock=clock, max_usd=max_usd)` and `RecordStore(env.cache, env.namespace)`. If `anonymize`, wrap the client as `AnonymizingLLMClient(client, AliasMap(run_id, SymbolDirectory(env.cache).as_of(end) | set(tickers)), frozenset(settings.social.reddit.ticker_blocklist))`.
4. Build `AgentSource(..., mode="sim", reddit_x=(RaisingSocialSource("reddit"), RaisingXSource(bearer_token="", ledger=ledger, namespace=env.namespace, price_per_read=0.0, author_salt="sim")), run_id_factory=lambda: f"{run_id}-{secrets.token_hex(3)}")`.
5. Run `run_backtest(BacktestConfig(tickers, start, end, source=SimSessionSource(...)), cache=env.cache, settings=settings)`.
6. Statuses come from `read_terminal_plan` per session. Models are the distinct `agent_calls.model` values, falling back to the configured research model. Cutoffs come from `training_cutoff` (missing → `None`).
7. Write `report.txt`, `trades.csv`, `equity.csv` and `decisions.parquet` to `env.root.parent`.

Contamination: if any used model's cutoff is `None`, every session is contaminated; otherwise the sessions ≤ max(cutoff) are. Report lines, in order:

- `=== Agent simulation {namespace} ===`
- `Sessions: {a}..{b} ({n})`
- one `Model {m}: training cutoff {date|unknown}` line per model
- `Contaminated (on or before a model's training cutoff): {k}/{n} sessions`
- `Technicals and fundamentals only (no social archive): {m}/{n} sessions`
- `Recheck: not run in sim; fill-time gap and invalidation rules applied at the next open`
- `X candidate checks: not run in sim`
- `Anonymized: yes (tickers, company names, ISO dates)` or `Anonymized: no`
- `Spend: ${spent:.2f} of run cap ${max:.2f}; evaluation grant remaining ${g:.2f}`
- `Statuses: k=v ...`
- the metrics line, as in Task 5

CLI: `agents simulate --start D --end D [--anonymize] [--max-usd FLOAT] [--data data/parquet] [--config] [--tickers]`.

- It computes `cap = default_run_cap(BudgetLedger(data, settings.budget, clock=now), max_usd)`. If that is `None`, it exits 2 with `the evaluation grant is spent; pass --max-usd to charge the monthly cap`.
- It builds the real client exactly as P5's `agents run` does, calls `run_simulation` with `run_id = new_run_id(now)`, and maps `SimPreflightError` to exit 2.

- [ ] **Step 1: Write the failing tests.** `_settings(tmp)` is the example YAML with `agents.simulation.root = str(tmp / "sim")`, `training_cutoff = {"gpt-6.1-sol": date(2023, 3, 2), "gpt-6-luna": date(2023, 3, 2)}` and `data.state_path = ""`. `_hashes(root)` maps each relative path to the sha256 of its bytes, skipping `budget/.lock`.

```python
@pytest.mark.parametrize("anonymize", [False, True])
async def test_simulation_is_isolated_offline_and_namespaced(tmp_path, no_network, anonymize):
    shared = tmp_path / "shared"; cache = ParquetCache(shared)
    tickers = build_synthetic_universe(cache); seed_agent_reference(cache, tickers, date(2023, 2, 1))
    before = _hashes(shared)
    llm = StageScriptedLLM({"research": refusal, "review": refusal,
                            "portfolio": json_text({"entries": [], "position_actions": []})})
    rep = await run_simulation(shared_root=shared, settings=_settings(tmp_path), tickers=tickers,
        start=date(2023, 3, 1), end=date(2023, 3, 3), client=llm, max_usd=5.0, anonymize=anonymize,
        run_id="20261212T000000-abc123", clock=lambda: NOW)
    after = _hashes(shared)
    assert set(before) <= set(after)
    assert all(p.parts[0] == "budget" for p in after if after[p] != before.get(p))
    root = tmp_path / "sim/20261212T000000-abc123/parquet"
    for d in ("2023-03-01", "2023-03-02", "2023-03-03"):
        assert (root / f"agent_plans/sim-20261212T000000-abc123__{d}.parquet").is_file()
    assert not list(root.rglob("live__*")) and sum(rep.status_counts.values()) == 3
    assert rep.technicals_only_sessions == rep.sessions
    assert rep.contaminated_sessions == [date(2023, 3, 1), date(2023, 3, 2)]
    if anonymize:
        seen = json.dumps([[r.system, r.messages] for r in llm.requests])
        assert not re.search(r"\b(AAA|BBB|CCC|DDD|EEE|FFF|GGG|HHH|III|JJJ)\b|\d{4}-\d{2}-\d{2}", seen)

async def test_sim_session_source_passes_company_names_to_the_anonymizer(tmp_path):
    # seed_agent_reference(cache, ["AAA"], S) writes "AAA Corp - Common Stock"; a recording anonymizer stub
    assert stub.calls[0][2] == {"AAA": "AAA Corp - Common Stock"}

async def test_simulation_preflight_stops_before_any_llm_call_when_nothing_is_eligible(tmp_path, no_network):
    # no seed_agent_reference -> pytest.raises(SimPreflightError); llm.requests == []
def test_contaminated_sessions_up_to_latest_cutoff_and_all_when_unknown():
    s = [date(2026, 6, 29), date(2026, 6, 30), date(2026, 7, 1)]
    assert contaminated_sessions(s, {"gpt-6.1-sol": date(2026, 6, 30)}) == s[:2]
    assert contaminated_sessions(s, {"gpt-6.1-sol": date(2026, 6, 30), "gpt-unknown": None}) == s
    july = [date(2026, 7, 1), date(2026, 11, 30)]                 # the funded simulation window
    assert contaminated_sessions(july, {"gpt-6.1-sol": date(2026, 4, 30), "gpt-6-luna": date(2026, 5, 18)}) == []
def test_simulation_report_header_names_cutoffs_modes_and_spend(): ...
    # contains "Model gpt-6.1-sol: training cutoff 2026-04-30", "Model gpt-6-luna: training cutoff 2026-05-18", "Contaminated (on or before a model's
    # training cutoff): 0/3 sessions", "Technicals and fundamentals only (no social archive): 3/3 sessions",
    # "Recheck: not run in sim; fill-time gap and invalidation rules applied at the next open",
    # "Spend: $1.25 of run cap $300.00"
def test_simulate_cli_refuses_without_grant_or_max_usd(tmp_path): ...
    # YAML copy with budget.evaluation.initial_grant_usd: 0 -> exit 2, "pass --max-usd" in output
```

- [ ] **Step 2: Run them.** `uv run pytest tests/evaluation/test_simulate.py -q`. Expected: FAIL with `ModuleNotFoundError: squeeze_hunter.evaluation.simulate`.
- [ ] **Step 3: Implement** as specified.
- [ ] **Step 4: Run.** `uv run pytest tests/evaluation/test_simulate.py -q`. Expected: PASS. Then run the fast suite.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/evaluation/simulate.py src/squeeze_hunter/agents/cli.py tests/evaluation/test_simulate.py
git commit -m 'feat(evaluation): Add agents simulate with isolation, contamination header and run cap' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 11: `agents consistency`

**Files:**
- Create: `src/squeeze_hunter/evaluation/consistency.py`, `tests/evaluation/test_consistency.py`
- Modify: `src/squeeze_hunter/agents/cli.py` (add `consistency`)

**Interfaces:**
- Consumes: P4's `research_candidate(client, ledger, records, tools, *, ticker, last_close, session, run_id, namespace, settings) -> ResearchOutcome`, `ToolLedger`, `check_report`, `ResearchReport`; Tasks 6–8.
- Produces:

```python
@dataclass(frozen=True)
class ConsistencyRow:
    ticker: str
    live_conviction: float | None; live_setup: str | None
    convictions: tuple[float | None, ...]
    labels: tuple[str, ...]              # per run: setup_type, "no_trade", or "none" (no report)
    evidence_passed: int
    conviction_spread: float | None      # max - min over runs with a trade report; None if fewer than 2
    label_agreement: float               # share of runs equal to the modal label (ties: first seen)

def summarize_runs(ticker: str, live: Mapping[str, Any] | None,
                   runs: Sequence[tuple[ResearchReport | None, bool]]) -> ConsistencyRow
async def run_consistency(*, shared_root: Path, settings: Settings, session: date, runs: int, client: LLMClient,
                          max_usd: float, run_id: str, clock: Callable[[], datetime]) -> list[ConsistencyRow]
def format_consistency(session: date, rows: Sequence[ConsistencyRow]) -> str
```

`run_consistency` behaves as follows:

- Tickers are the first-seen unique `ticker`s of `RecordStore(ParquetCache(shared_root), "live").read("agent_reports", session)`. If there are none, it raises `ValueError(f"no recorded research for {session}")`.
- The environment is `create_sim_environment(shared, sim_base, f"consistency-{run_id}")`, with `as_of_session = session`.
- Tools use `BacktestProvider(env.cache, Clock(sim_social_cutoff(session)), finra lag)`. Spend goes through `RunCappedLedger`.
- Each ticker gets `runs` research runs, each with a fresh `ToolLedger` and run id `f"{run_id}-{ticker}-{k}"`. Each run is followed by `check_report` for the evidence flag.
- The live row supplies `conviction`, `setup_type` and `no_trade = (status == "no_trade")` (P4's `agent_reports` has a `status` column, not a `no_trade` column).

CLI: `agents consistency --session D [--runs 3] [--max-usd] [--data] [--config]` prints `format_consistency` and writes it to `{root}/consistency-{run_id}/report.txt`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_summarize_runs_reports_spread_and_label_agreement():
    row = summarize_runs("AAA", {"conviction": 0.66, "setup_type": "CAR", "no_trade": False},
                         [(_report(0.70, "CAR"), True), (_report(0.62, "CAR"), False), (None, False)])
    assert row.conviction_spread == pytest.approx(0.08) and row.labels == ("CAR", "CAR", "none")
    assert row.label_agreement == pytest.approx(2 / 3) and row.evidence_passed == 1

async def test_consistency_reruns_research_per_recorded_ticker_in_a_sim_namespace(tmp_path, no_network):
    # shared synthetic universe; live agent_reports rows for AAA, BBB on 2023-03-01
    rows = await run_consistency(..., runs=3, client=StageScriptedLLM({"research": refusal}), max_usd=5.0, run_id="t1")
    assert [r.ticker for r in rows] == ["AAA", "BBB"] and all(r.labels == ("none",) * 3 for r in rows)
    assert sum(q.stage == "research" for q in llm.requests) == 6
    assert not list((tmp_path / "shared").glob("budget/live__*"))
```

- [ ] **Step 2: Run them.** `uv run pytest tests/evaluation/test_consistency.py -q`. Expected: FAIL with `ModuleNotFoundError`.
- [ ] **Step 3: Implement** as specified.
- [ ] **Step 4: Run.** `uv run pytest tests/evaluation/test_consistency.py -q`. Expected: PASS.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/evaluation/consistency.py src/squeeze_hunter/agents/cli.py tests/evaluation/test_consistency.py
git commit -m 'feat(evaluation): Add agents consistency research reruns' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 12: `agents compare`

**Files:**
- Create: `src/squeeze_hunter/evaluation/compare.py`, `tests/evaluation/test_compare.py`
- Modify: `src/squeeze_hunter/agents/cli.py` (add `compare`)

**Interfaces:**
- Consumes: `run_backtest`, `FactorModelSource()` (P2), `ReplaySource`, `backtest.metrics`.
- Produces:

```python
@dataclass(frozen=True)
class CompareRow:
    label: str; final_equity: float; total_return: float; sharpe: float; sortino: float
    max_drawdown: float; n_buys: int; hit_rate: float | None
@dataclass(frozen=True)
class CompareReport:
    start: date; end: date; sessions: int; namespace: str
    rows: list[CompareRow]; replay_status_counts: dict[str, int]; notes: list[str]
def buy_and_hold_equity(cache: ParquetCache, ticker: str, sessions: Sequence[pd.Timestamp],
                        initial_cash: float) -> pd.Series | None
async def compare_sources(*, cache: ParquetCache, settings: Settings, tickers: list[str], start: date, end: date,
                          namespace: str = "live", benchmark: str = "SPY",
                          initial_cash: float = 100_000.0) -> CompareReport
def format_compare(rep: CompareReport) -> str
```

- The row labels, in order, are `agent replay ({namespace})`, `factor model` and `{benchmark} buy-and-hold`. All three cover `trading_sessions(start, end)`.
- The benchmark curve is indexed by the runner's day labels, with values `initial_cash × close_t / close_first`. Close is matched by `bar.ts.date()`, and missing sessions are forward-filled. If there are no bars, or none on the first session, the result is `None` plus the note `{benchmark}: no bars in the cache; ingest them with squeeze-hunter ingest bars`. The format labels the benchmark "gross of costs".
- CLI: `agents compare --start D --end D [--namespace live] [--benchmark SPY] [--data] [--config] [--tickers] [--out data/backtests]` writes `compare_{namespace}_{start}_{end}.txt`. The default `--data` for `sim-*` namespaces is chosen as in Task 5, and `MissingTerminalRecordError` exits 2. The README notes the weekly cadence (§10.4).

- [ ] **Step 1: Write the failing tests.**

```python
async def test_compare_runs_replay_factor_and_benchmark_over_the_same_sessions(tmp_path):
    # synthetic universe + bars/SPY with close 400.0 + i on the i-th of the 8 sessions; ok empty slots under "sim-test"
    rep = await compare_sources(cache=cache, settings=settings, tickers=tickers,
                                start=date(2023, 3, 1), end=date(2023, 3, 10), namespace="sim-test")
    assert [r.label for r in rep.rows] == ["agent replay (sim-test)", "factor model", "SPY buy-and-hold"]
    assert rep.rows[0].final_equity == 100_000.0 and rep.rows[0].n_buys == 0
    direct = await run_backtest(BacktestConfig(tickers, START, END, source=FactorModelSource()), cache=cache, settings=settings)
    assert rep.rows[1].final_equity == pytest.approx(float(direct.equity_curve.iloc[-1]))
    assert rep.rows[2].total_return == pytest.approx(spy_last / spy_first - 1)
    assert rep.replay_status_counts == {"ok": rep.sessions}
def test_buy_and_hold_without_bars_returns_none(tmp_path): ...
```

- [ ] **Step 2: Run them.** `uv run pytest tests/evaluation/test_compare.py -q`. Expected: FAIL with `ModuleNotFoundError`.
- [ ] **Step 3: Implement** as specified.
- [ ] **Step 4: Run.** `uv run pytest tests/evaluation/test_compare.py -q`. Expected: PASS.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/evaluation/compare.py src/squeeze_hunter/agents/cli.py tests/evaluation/test_compare.py
git commit -m 'feat(evaluation): Add agents compare of replay, factor model and buy-and-hold' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 13: `agents triage-check`, and the README

**Files:**
- Create: `src/squeeze_hunter/evaluation/triage_check.py`, `tests/evaluation/test_triage_check.py`
- Modify: `src/squeeze_hunter/agents/cli.py` (add `triage-check`), `README.md` (new "Evaluation" section)

**Interfaces:**
- Consumes: P4 `triage_posts` (its labels are indexed by `post_id`), `PostLabel` (`tickers`, `squeeze_related`, `stance`), `SocialArchive.read`, Tasks 6–8.
- Produces:

```python
@dataclass(frozen=True)
class TriageAgreement:
    n_sampled: int; n_compared: int
    squeeze_related: float; stance: float; tickers_exact: float; tickers_jaccard: float   # NaN if n_compared == 0
def sample_posts(posts: Sequence[SocialPost], n: int, seed: int) -> list[SocialPost]
    # sorted by (platform, post_id), then random.Random(seed).sample(k=min(n, len(posts)))
def agreement(a: Mapping[str, PostLabel], b: Mapping[str, PostLabel]) -> TriageAgreement
async def run_triage_check(*, shared_root: Path, settings: Settings, session: date, sample: int, client: LLMClient,
                           max_usd: float, run_id: str, clock: Callable[[], datetime]) -> TriageAgreement
def format_triage_agreement(session: date, models: tuple[str, str], rep: TriageAgreement) -> str
```

`run_triage_check` takes its posts from `SocialArchive(env.cache).read(session, session, cutoff=sim_social_cutoff(session), fetched_by={"ingest"})` in environment `triagecheck-{run_id}`. It samples them with `seed = int(session.strftime("%Y%m%d"))`, then triages the **same** sample twice through P4's `triage_posts`, first with `settings` (the triage model, `gpt-6-luna`) and then with `settings.model_copy(update={"agents": settings.agents.model_copy(update={"models": settings.agents.models.model_copy(update={"triage": settings.agents.models.research})})})` (the research model, `gpt-6.1-sol`; its effort stays the triage effort, so only the model differs). The two passes use distinct run ids and namespaces `sim-triagecheck-{run_id}-triage` / `sim-triagecheck-{run_id}-research` (both match the `sim-` rule of `RunCappedLedger`), and the comparison uses the returned `TriageResult.labels`, never the `social_labels` records.

In `agreement`, the Jaccard index of two empty ticker sets is 1.0, posts missing from either side are excluded from `n_compared`, and `n_sampled = len(set(a) | set(b))`. `run_triage_check` overrides `n_sampled` with the sample size. CLI: `agents triage-check --session D [--sample 200] [--max-usd] [--data] [--config]`.

The README "Evaluation" section lists the five commands with one line each. It also states that `data/sim/` holds copies of the social archive and must never be committed or shared.

- [ ] **Step 1: Write the failing tests.**

```python
def test_agreement_rates():
    a = {"p1": _l(["GME"], True, "bullish"), "p2": _l(["AMC", "GME"], True, "bullish"),
         "p3": _l([], False, "neutral"), "p4": _l(["BB"], True, "bearish")}
    b = {"p1": _l(["GME"], True, "bullish"), "p2": _l(["GME"], True, "bearish"), "p3": _l([], False, "neutral")}
    r = agreement(a, b)
    assert r.n_compared == 3 and r.tickers_exact == pytest.approx(2 / 3)
    assert r.tickers_jaccard == pytest.approx(2.5 / 3) and r.squeeze_related == 1.0 and r.stance == pytest.approx(2 / 3)
def test_sample_posts_is_deterministic_and_capped(): ...   # 300 -> same 200 ids twice; 50 -> 50
async def test_triage_check_labels_one_sample_with_the_triage_and_research_models(tmp_path, no_network):
    # SocialArchive(cache).append(D, posts) with fetched_at 17:35 ET, fetched_by "ingest"; llm triage -> refusal
    assert {q.model for q in llm.requests} == {"gpt-6-luna", "gpt-6.1-sol"}
    assert rep.n_sampled == len(posts) and rep.n_compared == 0
```

- [ ] **Step 2: Run them.** `uv run pytest tests/evaluation/test_triage_check.py -q`. Expected: FAIL with `ModuleNotFoundError`.
- [ ] **Step 3: Implement** as specified, and add the README section.
- [ ] **Step 4: Run.** `uv run pytest tests/evaluation/test_triage_check.py -q`. Expected: PASS. Then run the full suite: `uv run pytest -q`.
- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/evaluation/triage_check.py src/squeeze_hunter/agents/cli.py tests/evaluation/test_triage_check.py README.md
git commit -m 'feat(evaluation): Add agents triage-check and document evaluation commands' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 14: Backfill reference snapshots for the simulation window

For July–November 2026 there are no `reference/market_cap__*` or `reference/symbols__*` snapshots: they start when P3/P4 deploy. Eligibility fails closed, so the funded first simulation would reject every ticker. This task fills the gap for the **static universe only**. That matches the sim's technicals-only mode, which shortlists from the static universe because the social archive does not reach back either (spec §10.3).

**Files:**
- Create: `src/squeeze_hunter/evaluation/backfill_reference.py`, `tests/evaluation/test_backfill_reference.py`
- Modify: `src/squeeze_hunter/agents/cli.py` (command `agents backfill-reference --start --end [--data] [--config]`), `src/squeeze_hunter/agents/sim.py` (report header line), `src/squeeze_hunter/agents/reference.py` (`backfilled: bool` column, default False, on both snapshot kinds)

**Interfaces:**
- Consumes: P3 `SymbolDirectory`; P4 `reference/market_cap__{session}` layout; `trading_calendar.trading_sessions`; cached `bars/{ticker}`.
- Produces:
  - `class HistoricalSharesSource(Protocol): async def shares_history(self, ticker: str, start: date, end: date) -> list[tuple[date, int]]`, with a live implementation over yfinance `Ticker.get_shares_full` run under `asyncio.to_thread`.
  - `async def backfill_reference(cache: ParquetCache, tickers: list[str], start: date, end: date, source: HistoricalSharesSource) -> BackfillReport(written_sessions: int, missing: dict[str, str])`.
- Rules:
  - For each NYSE session D in `[start, end]`, write `reference/market_cap__{D}` only when no snapshot for D exists. Never overwrite a real snapshot.
    - Row per ticker: `shares_outstanding` = the latest `shares_history` value dated ≤ D; `close` = the cached bar close on D; `market_cap` = their product; `backfilled = True`.
    - If either value is missing, write no row and record `missing[t]` (`no_shares` | `no_bar`). Eligibility then fails closed for that ticker on D.
  - `reference/symbols__{D}` is written only when no snapshot ≤ D exists. It is a copy of the **earliest** real snapshot, restricted to the static tickers it lists, with `backfilled = True`. Tickers missing from it stay ineligible.
  - The simulation report gains the line `Reference snapshots: {k}/{n} sessions backfilled (shares × close; symbol list from {earliest}, survivorship caveat)`. It is shown whenever any snapshot used is `backfilled`.
  - Live never reads a backfilled row: live sessions always have their own real snapshot, written first by P3/P4. A test pins that a backfill run refuses sessions ≥ the earliest real snapshot.

- [ ] **Step 1: Write the failing tests**

```python
async def test_backfill_writes_point_in_time_market_cap_from_shares_and_close(tmp_path):
    # bars AAA close 10.0 on 2026-08-03; shares history [(2026-06-30, 50_000_000), (2026-08-10, 60_000_000)]
    rep = await backfill_reference(cache, ["AAA"], date(2026, 8, 3), date(2026, 8, 3), FakeShares(...))
    row = cache.read_partition("reference", "market_cap__2026-08-03").iloc[0]
    assert row["market_cap"] == 500_000_000 and bool(row["backfilled"])        # the August 10 count is not visible yet

async def test_backfill_never_overwrites_or_reaches_into_real_snapshot_dates(tmp_path):
    # real symbols snapshot 2026-12-14 and real market_cap__2026-12-14
    with pytest.raises(ValueError, match="2026-12-14"):
        await backfill_reference(cache, ["AAA"], date(2026, 12, 1), date(2026, 12, 15), FakeShares(...))

async def test_backfill_missing_shares_leaves_ticker_ineligible(tmp_path):
    # no shares history for BBB -> rep.missing == {"BBB": "no_shares"}; check_eligibility(BBB, D) not eligible
```

- [ ] **Step 2: Run to fail.** `uv run pytest tests/evaluation/test_backfill_reference.py -q`. Expected FAIL: module missing.
- [ ] **Step 3: Implement** as specified above.
- [ ] **Step 4: Run to pass.** Same command, then `uv run pytest tests/agents tests/evaluation -q`.
- [ ] **Step 5: Commit**

```bash
git add src/squeeze_hunter/evaluation/backfill_reference.py src/squeeze_hunter/agents/cli.py src/squeeze_hunter/agents/sim.py src/squeeze_hunter/agents/reference.py tests/evaluation/test_backfill_reference.py
git commit -m 'feat(evaluation): Backfill reference snapshots for the simulation window' -m 'The first funded simulation covers July to November 2026, before any dated market-cap or symbol snapshot existed, so eligibility rejected every ticker. Backfill static-universe snapshots from historical shares times close, flag them, never touch real snapshot dates, and state the survivorship caveat in the report.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

## Self-review

| Spec requirement (owned by P6) | Task |
| --- | --- |
| §6.1 `ReplaySource(namespace)`: reads plans, reviews and rechecks by session | 3 |
| §6.1 a session with no terminal record raises | 3, with the CLI exit in 5 |
| §6.1 a non-`ok` status replays as no entries plus its committed review actions | 3 |
| §6.1 replay reports sessions per status | 3, 5 |
| §10.2 `backtest --source replay --namespace live` through the runner, deterministic and free | 4, 5 |
| §10.2 divergences (plan rows not filled live; held in replay but not live) | 1, 4, 5 |
| §10.2 exact reproduction on stored `PortfolioState` + `GateContext` | 2, with the report in 5 |
| §10.3 isolation: separate root seeded read-only | 7, 10 |
| §10.3 isolation: raising stubs plus a test | 7, 8, 10 (`no_network`) |
| §10.3 isolation: no writes to shared or `live`; ledger entries tagged `sim` | 6, 10 |
| §10.3 point-in-time snapshots; a missing snapshot rejects | 7 (`PointInTimeCache`), 8 |
| §10.3 social cutoff, `fetched_by=ingest` | 8 (CONTRACT NOTE 4) |
| §10.3 empty-archive discovery: static universe plus factor top N, admission off, labelled | 8, 10 |
| §10.3 recheck not run in sim, and stated | 8, 10 |
| §10.3 `--anonymize` | 9, 10 |
| §10.3 header: training cutoff and contamination | 7 (YAML), 10 |
| §8 one-time evaluation grant, then the monthly cap | 6, used by 10, 11, 13 |
| §10.4 `agents compare` (replay vs factor vs SPY, through the runner) | 12 |
| §10.5 `agents consistency --session D --runs 3` | 11 |
| §10.6 triage check, `gpt-6-luna` vs `gpt-6.1-sol` agreement | 13 |

Could not place:

- **Historical reference snapshots for the funded first simulation.** For July–November 2026 there are no `reference/market_cap__*` or `reference/symbols__*` snapshots (they start when P3/P4 deploy). Eligibility fails closed, so the $300 simulation would reject every ticker. Task 10's preflight stops such a run before any spend, but it does not fill the gap. Task 14 fills it for the static universe (Claude's call, flagged for the owner): market cap from historical shares outstanding × close, and the earliest symbol snapshot for earlier sessions, with a survivorship caveat in the report.
- **Model knowledge cutoffs.** Resolved by the provider amendment (2026-12-13): both models' cutoffs are published (`gpt-6.1-sol` 2026-04-30, `gpt-6-luna` 2026-05-18) and pinned in YAML. If the owner switches a stage to a model missing from `training_cutoff`, every session of a sim that calls it is flagged contaminated until the date is added.
- **Weekly cadence of `agents compare` (§10.4).** It is documented as an operator command in the README, not scheduled. The daemon should not run multi-session backtests.
