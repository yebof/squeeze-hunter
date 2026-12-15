# Agent Layer Phase 5: Runtime Wiring Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the agent pipeline from the live runtime, with scheduled `agent_run` and recheck jobs that end every trading session with exactly one terminal plan record, and make it observable (metrics, alerts, digest, `explain`) and switchable (shadow mode, source switch) without changing the factor path.

**Architecture:** A small session runner (`agents/run.py`) owns the cross-process run lock, a `started` marker, a backstop deadline, the statuses `AgentSource` cannot write itself (`failed:interrupted`, `failed:<ExceptionType>`), and closes interrupted sessions before the next run. `RuntimeContext` gains `agent_run_safe` and `agent_recheck_safe`. Both call P4's `AgentSource.decide` / `recheck_plan` through an injected `AgentStack`, publish `plan_slots["agent"]`, and hand `AgentSource` a copy of the book in shadow mode. Observability is additive: six Prometheus families, a metering LLM-client wrapper, a ledger subclass that records denials and X reads, a Slack digest, and an `explain` chain over records, the decision log and the exit log.

**Tech Stack:** Python 3.12 asyncio (`asyncio.timeout` / `timeout_at`, `fcntl.flock`), pandas/pyarrow through `ParquetCache` and `RecordStore`, prometheus_client, Typer, pytest (asyncio_mode=auto).

**Spec:** `docs/superpowers/specs/2026-12-12-agent-decision-layer-design.md` (§5 schedule, §5.11, §6.1, §8, §9, §12) and the index `docs/superpowers/plans/2026-12-12-agent-layer-00-index.md` (contract section "P5"; P2–P4 names used verbatim). The P3 and P4 plans, as written, are inputs.

> **CONTRACT NOTE 1 (terminal records, follows P4 NOTE 11):** `AgentSource.decide` writes the terminal record for every status it returns and backfills `not_run`. P5's runner writes one only when none exists after `decide` ends, for one of these reasons:
> - `decide` raised: `failed:<ExceptionType>`.
> - The run was cancelled or killed: `failed:interrupted`.
> - Equity is unknown and `decide` was never called: `failed:no_equity`.
> - P5's backstop fired (the agent deadline + 60 s): `deadline`.
> - `decide` returned without writing a record: its output.
>
> The runner closes interrupted sessions (a `started` marker but no record) **before** calling `decide`, so P4's backfill never relabels such a session `not_run`.
>
> **CONTRACT NOTE 2 (records P5 reads):** the column sets are P4's:
> - `agent_reports`: `report_id, run_id, loop_id, ticker, status, reason, report_json, ...`
> - `agent_reviews`: `run_id, loop_id, ticker, action, conviction, evidence_ok, reason, review_json`
> - `agent_plan_drops`: `ticker, reason, run_id, session`
> - `agent_tool_calls`: by `loop_id`
> - `agent_rechecks`: keyed by the **trade** session, with a `plan_session` column (P4 NOTE 6)
>
> P6's `ReplaySource` reads `agent_rechecks` the same way (resolved in the index's contract amendments). `agent_runs` (markers) is a P5-private kind. A missing kind or column reads as "no rows"; it never raises.
>
> **CONTRACT NOTE 3 (recheck):** P5 calls P4's `AgentSource.recheck_plan(slot, now, ctx, *, ref_prices)` through `AgentStack.recheck` and writes no `agent_rechecks` rows. P5 adds the job, the reference quotes, a backstop (07:58 ET + 60 s), and fails closed (`rows=[]`) on backstop, error or cancellation.
>
> **CONTRACT NOTE 4 (run ids):** `AgentSource(..., run_id_factory=...)` receives P5's `RunIdIssuer`. `agent_run` issues `live-YYYYMMDD-xxxxxxxx` before `decide`, so markers, the terminal record and P4's records share one id. `agent_recheck` issues `recheck-YYYYMMDD-xxxxxxxx` before `recheck_plan`, so a restart between the two jobs never leaves the factory empty.
>
> **CONTRACT NOTE 5 (social jobs):** P3 owns `social_ingest(_safe)` and `social_premarket(_safe)` on `RuntimeContext`, and P3 wires `social_ingest` itself, ungated, because spec §3 says to archive from day one. P5 wires only `social_premarket`, `agent_run` and `agent_recheck`, as the index says, gated by `agents.enabled`. P5 also gives P3's jobs the watched ledger (`budget_ledger`) and a budget-alert hook. The task brief asked to gate `social_ingest` too; that is deliberately not done.
>
> **CONTRACT NOTE 6 (actions on the book):** P4 applies in-run actions to `ctx.book` and P5 never re-applies them (P4 NOTE 11). P5 applies a terminal record's `position_actions` only where no in-process `decide` did: a slot loaded from a record another process wrote (manual `agents run`), and sessions closed as `failed:interrupted`. `apply_position_actions` (Task 5) is idempotent and never softens a pending exit; P4's `_apply` may delegate to it.

## Global Constraints

All constraints in the index's Global Constraints section apply. Phase-specific values:

- Job times (ET; the specs come from P3): `agent_run` 18:00, `social_premarket` 07:30 and `agent_recheck` 07:45, all mon–fri, and all `None` unless `settings.agents.enabled`. `social_ingest` (17:30, mon–sun) stays wired by P3. `agent_run` and `agent_recheck` no-op unless `is_trading_day(now.astimezone(NY).date())`. The session a run serves is that ET date at job start, and every record of the run uses it.
- Deadlines: `agents.deadline_et: "21:30"` and `agents.recheck.deadline_et: "07:58"` are enforced inside `AgentSource` (P4). P5's backstop is `DEADLINE_GRACE = timedelta(seconds=60)` past each of them; it is a safety net, not a tuning knob.
- Terminal statuses: `ok`, `budget_exhausted`, `killswitch`, `deadline`, `not_run`, `failed:<reason>` (P4: `failed:triage`, `failed:discovery_refused`, …; P5: `failed:interrupted`, `failed:no_equity`, `failed:<ExceptionType>`). Any non-`ok` status carries `rows == []`. P5-written failure records carry the session's committed trim/exit reviews as `position_actions`.
- Run lock: `{cache.root}/agent_runs/live.lock` (`fcntl.flock`, non-blocking), shared by the daemon and `agents run`. Markers go in `agent_runs/live__{session}`.
- Shadow mode (`agents.enabled` with `decision.source: factor`): records, the terminal plan and `plan_slots["agent"]` are written; the live book is never mutated, because `AgentSource` gets a copy.
- Rows published to `plan_slots` are plain Python scalars (`plain_rows`).
- New YAML keys: `budget.monthly_alert_fraction: 0.8` and `agents.no_bar_alert_sessions: 2`. Alerts:
  - LOW, once per calendar month, at ≥ 80 % of `budget.monthly_usd`.
  - HIGH, once per job, when a reservation is denied.
  - HIGH from every `ingest_eod` while an agent-owned held ticker has had no bar for ≥ 2 sessions.
- `squeeze-hunter agents run` never writes the runtime state snapshot, and only accepts today's ET session before `agents.deadline_et`.
- P5 tests drive the runtime with `ScriptedSource` and `FakeRecheck`, never the real `AgentSource`.

## Review Focus

Index items owned here:

1. **Process killed in the middle of `agent_run`.** Test `test_restart_mid_agent_run_leaves_no_plan_and_keeps_spend` (Task 9).
5. **A held agent ticker stops returning bars (alert part).** Test `test_alert_when_held_agent_ticker_has_no_bar_for_two_sessions` (Task 13).

Phase-specific failure modes no listed test covers:

- **Ctrl-C or graceful shutdown during `agent_run`.** `paper()` / `live()` await every pending task before `rc.shutdown()`, so a run would hold shutdown for up to 3.5 h and still end with no record. Test `test_shutdown_cancels_agent_run_and_records_interrupted` (Task 9).
- **numpy scalars in plan-slot rows.** `JsonStateStore` dumps with `default=str`, so an `np.int64` `horizon_sessions` would return from a restart as `"10"`. Test `test_slot_rows_are_plain_python_scalars` (Task 3).
- **A manual `agents run` that the daemon never trades.** The CLI writes D's terminal record, but the daemon's in-memory slot stays stale, and its own 18:00 run skips D as already recorded. Test `test_recheck_loads_slot_from_terminal_record_when_memory_is_stale` (Task 10).

## File Structure

Create:

| File | Responsibility |
| --- | --- |
| `src/squeeze_hunter/llm/metered.py` | `MeteredLLMClient`: an `LLMClient` wrapper that counts calls and tokens |
| `src/squeeze_hunter/budget/watch.py` | `WatchedBudgetLedger(BudgetLedger)`, which records denials and X reads; `BudgetDenial` |
| `src/squeeze_hunter/agents/stack.py` | `AgentStack`, `RunIdIssuer`, `RecheckPlanFn`, `build_live_agent_stack`, `AgentStackConfigError` |
| `src/squeeze_hunter/agents/run.py` | `RunLock`, `AgentRunResult`, `run_agent_session`, `close_interrupted_sessions`, `plain_rows`, slot helpers, `agent_deadline`, `DEADLINE_GRACE` |
| `src/squeeze_hunter/agents/digest.py` | `DigestInput`, `collect_digest_input`, `build_digest` |
| `src/squeeze_hunter/agents/explain.py` | `explain_chain`: discovery → research → review → plan → recheck → premarket → fills/exits |
| `src/squeeze_hunter/agents/cli.py` | `agents_app` (Typer), `run`, `readonly_runtime`, `run_manual`; P6 adds its commands here |
| `tests/fakes/fake_source.py` | `ScriptedSource`, `FakeRecheck`, `agent_output`, `agent_settings`, `make_stack`, `source_ctx`, `agent_runtime`, `agent_slot`, `position`, `seed_close`, `ROW_ABC`, `D`, `NOW` |
| `tests/fakes/alerts.py` | `RecordingAlerts(AlertSender)` |
| `tests/agents/test_run_session.py`, `test_interrupted_sessions.py`, `test_digest.py`, `test_explain_chain.py`, `test_agents_cli.py` | runner, closing, digest, explain, CLI |
| `tests/runtime/test_agent_run_job.py`, `test_agent_restart.py`, `test_agent_recheck_job.py`, `test_agent_alerts.py` | runtime jobs and alerts |
| `tests/monitor/test_agent_metrics.py`, `tests/budget/test_watch.py`, `tests/execution/test_agent_meta_apply.py`, `tests/test_docs_agent_layer.py` | metrics, ledger, meta, docs guard |

Modify: `monitor/metrics.py`, `execution/agent_meta.py` (P2), `runtime.py`, `cli.py`, `config.py` + `config/settings.example.yml`, `tests/test_cli_callbacks.py`, `CLAUDE.md`, `AGENTS.md`, `docs/superpowers/specs/2026-05-10-squeeze-hunter-design.md`, `README.md`.

Line numbers below are as of commit `4f53ee7`. P1–P4 move them, so locate each edit by the method name given next to the numbers.

---

### Task 1: Agent metric families and the metering LLM client

**Files:**
- Modify: `src/squeeze_hunter/monitor/metrics.py:14-79` (append to `__post_init__`), `:81-104` (helpers before `render`)
- Create: `src/squeeze_hunter/llm/metered.py`, `tests/monitor/test_agent_metrics.py`

**Interfaces:**
- Consumes: `LLMClient`, `LLMRequest`, `LLMResponse`, `Usage` (P2); `FakeLLMClient` (P2, `tests/fakes/fake_llm.py`).
- Produces (metric names from the index P5 section):
```python
# MetricsRegistry attributes
llm_spend: Gauge               # sh_llm_spend_usd{period}; period in {"session", "month"}
llm_calls: Counter             # sh_llm_calls_total{stage,model,status}
llm_tokens: Counter            # sh_llm_tokens_total{model,kind}; kind in {input,output,cache_read,cache_write,reasoning}
llm_over_reservation: Counter  # sh_llm_over_reservation_total{stage}: settles above their reservation (provider amendment)
x_reads: Counter               # sh_x_reads_total
agent_run_last_success: Gauge  # sh_agent_run_last_success_timestamp (unix seconds)
def record_llm_call(self, stage: str, model: str, status: str, *, input_tokens: int = 0,
                    output_tokens: int = 0, cache_read: int = 0, cache_write: int = 0,
                    reasoning: int = 0) -> None
def add_over_reservation(self, stage: str) -> None
def set_llm_spend(self, period: Literal["session", "month"], usd: float) -> None
def add_x_reads(self, n: int) -> None
def set_agent_run_success(self, at: datetime) -> None

@dataclass
class MeteredLLMClient:                      # satisfies LLMClient
    inner: LLMClient
    metrics: MetricsRegistry | None = None
    async def create(self, request: LLMRequest) -> LLMResponse
```

- [ ] **Step 1: Write the failing tests**
```python
def _req() -> LLMRequest:
    return LLMRequest(stage="research", model="gpt-6.1-sol", system="s", messages=[], max_tokens=10, effort="medium")

def test_agent_metric_families_render():
    m = MetricsRegistry()
    m.set_llm_spend("session", 2.5); m.set_llm_spend("month", 41.0); m.add_x_reads(40)
    at = datetime(2026, 12, 14, 23, 5, tzinfo=UTC); m.set_agent_run_success(at)
    v = m.registry.get_sample_value
    assert v("sh_llm_spend_usd", {"period": "session"}) == 2.5
    assert v("sh_llm_spend_usd", {"period": "month"}) == 41.0
    assert v("sh_x_reads_total") == 40
    assert v("sh_agent_run_last_success_timestamp") == at.timestamp()

async def test_metered_client_counts_calls_tokens_and_errors():
    ok = LLMResponse(content=[{"type": "text", "text": "{}"}], stop_reason="end_turn",
                     usage=Usage(input_tokens=1000, output_tokens=200, cache_read_input_tokens=500, reasoning_tokens=60),
                     model="gpt-6.1-sol", request_id="r1")
    m = MetricsRegistry()
    client = MeteredLLMClient(inner=FakeLLMClient(script=[ok, TimeoutError("slow")]), metrics=m)
    assert await client.create(_req()) is ok
    with pytest.raises(TimeoutError):
        await client.create(_req())
    v = m.registry.get_sample_value
    labels = {"stage": "research", "model": "gpt-6.1-sol"}
    assert v("sh_llm_calls_total", {**labels, "status": "end_turn"}) == 1
    assert v("sh_llm_calls_total", {**labels, "status": "error"}) == 1
    assert v("sh_llm_tokens_total", {"model": "gpt-6.1-sol", "kind": "input"}) == 1000
    assert v("sh_llm_tokens_total", {"model": "gpt-6.1-sol", "kind": "output"}) == 200
    assert v("sh_llm_tokens_total", {"model": "gpt-6.1-sol", "kind": "cache_read"}) == 500
    assert v("sh_llm_tokens_total", {"model": "gpt-6.1-sol", "kind": "reasoning"}) == 60
```
- [ ] **Step 2: Run** `uv run pytest tests/monitor/test_agent_metrics.py -q`. Expect FAIL with `AttributeError: ... 'set_llm_spend'` and `ModuleNotFoundError: squeeze_hunter.llm.metered`.
- [ ] **Step 3: Implement.**
  - Add the six families with `registry=self.registry`, following the existing `orders_submitted` pattern. Nothing existing is renamed.
  - `MeteredLLMClient.create` sets `status = "error"` and uses `try/finally` with no `except`. On success it sets `status = response.stop_reason` and counts tokens under `response.model or request.model`, with `cache_creation_input_tokens` as `cache_write` and `reasoning_tokens` as `reasoning`. `input` is the inclusive input count (P2 `Usage`: it already contains `cache_read` and `cache_write`), so the kinds are not summed; a response with `usage.reported == False` counts the call but no tokens.
  - With `metrics=None` the client is a pure pass-through.
- [ ] **Step 4: Run** `uv run pytest tests/monitor/test_agent_metrics.py -q`. Expect PASS.
- [ ] **Step 5: Commit**
```bash
git add src/squeeze_hunter/monitor/metrics.py src/squeeze_hunter/llm/metered.py tests/monitor/test_agent_metrics.py
git commit -m 'feat(monitor): Add agent metric families and a metering LLM client' \
  -m 'Adds sh_llm_spend_usd, sh_llm_calls_total, sh_llm_tokens_total, sh_llm_over_reservation_total, sh_x_reads_total and sh_agent_run_last_success_timestamp; no existing metric is renamed.' \
  -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 2: Ledger that records denials and counts X reads

**Files:**
- Create: `src/squeeze_hunter/budget/watch.py`, `tests/budget/test_watch.py` (plus `tests/budget/__init__.py` if P2 did not add it)

**Interfaces:**
- Consumes: `BudgetLedger(root, cfg, *, clock)`, `reserve`, `settle`, `Reservation` (P2). P3's `XPostsSource` settles with `detail={"query", "requested", "returned"}`.
- Produces:
```python
@dataclass(frozen=True)
class BudgetDenial:
    kind: Literal["llm", "x"]; namespace: str; session: date; stage: str; usd: float

class WatchedBudgetLedger(BudgetLedger):
    def __init__(self, root: Path, cfg: BudgetCfg, *, clock: Callable[[], datetime],
                 metrics: MetricsRegistry | None = None) -> None
    async def reserve(self, **kw) -> Reservation | None      # same keyword signature as P2; records a denial on None
    async def settle(self, res: Reservation, **kw) -> None   # same signature as P2; kind "x" adds detail["returned"] to sh_x_reads_total;
                                                             # kind "llm" with actual_usd > res.usd adds 1 to sh_llm_over_reservation_total{stage}
    def drain_denials(self) -> list[BudgetDenial]            # returns and clears
```
Every X read (ingest, premarket, the agent run's candidate checks) goes through this one ledger, so the counter has a single source. `res.kind` comes from P2's `Reservation`.

- [ ] **Step 1: Write the failing test**
```python
async def test_watched_ledger_records_denials_and_counts_x_reads(tmp_path):
    s = Settings.model_validate({"budget": {"llm_usd_per_trading_session": 1.0, "x_usd_per_trading_session": 1.0, "monthly_usd": 10.0}})
    m = MetricsRegistry()
    ledger = WatchedBudgetLedger(tmp_path, s.budget, clock=lambda: datetime(2026, 12, 14, 23, 0, tzinfo=UTC), metrics=m)
    d = date(2026, 12, 14)
    assert await ledger.reserve(kind="llm", namespace="live", session=d, stage="review", usd=0.6) is not None
    assert await ledger.reserve(kind="llm", namespace="live", session=d, stage="research", usd=0.6) is None
    assert [(x.kind, x.stage, x.session, x.usd) for x in ledger.drain_denials()] == [("llm", "research", d, 0.6)]
    assert ledger.drain_denials() == []
    res = await ledger.reserve(kind="x", namespace="live", session=d, stage="social_ingest", usd=0.5)
    await ledger.settle(res, actual_usd=0.015, detail={"query": "q", "requested": 100, "returned": 3})
    assert m.registry.get_sample_value("sh_x_reads_total") == 3
    llm = await ledger.reserve(kind="llm", namespace="live", session=d, stage="review", usd=0.1)
    await ledger.settle(llm, actual_usd=0.15, detail={"model": "gpt-6.1-sol"})   # the relay ignored the ceiling
    assert m.registry.get_sample_value("sh_llm_over_reservation_total", {"stage": "review"}) == 1
```
- [ ] **Step 2: Run** `uv run pytest tests/budget/test_watch.py -q`. Expect FAIL: `ModuleNotFoundError: squeeze_hunter.budget.watch`.
- [ ] **Step 3: Implement** as specified. A denial also logs `budget_reservation_denied`.
- [ ] **Step 4: Run** the same command. Expect PASS.
- [ ] **Step 5: Commit** `git add src/squeeze_hunter/budget/watch.py tests/budget/ && git commit -m 'feat(budget): Record denied reservations, count X reads and LLM overshoots at settle' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'`

### Task 3: Session runner (lock, markers, backstop, failure records)

**Files:**
- Create: `src/squeeze_hunter/agents/stack.py` (types only; Task 11 adds the builder), `src/squeeze_hunter/agents/run.py`, `tests/fakes/fake_source.py`, `tests/agents/test_run_session.py`

**Interfaces:**
- Consumes: `DecisionSource`, `SourceContext`, `SourceOutput`, `PlanSlot`, `PositionAction`, `RecordStore` (P2); `WatchedBudgetLedger` (Task 2).
- Produces:
```python
# agents/stack.py
class RecheckPlanFn(Protocol):     # P4's AgentSource.recheck_plan
    async def __call__(self, slot: PlanSlot, now: datetime, ctx: SourceContext, *,
                       ref_prices: Mapping[str, float | None]) -> PlanSlot: ...
@dataclass
class RunIdIssuer:
    current: str | None = None
    def issue(self, session: date, *, prefix: str = "live") -> str   # f"{prefix}-{session:%Y%m%d}-{uuid4().hex[:8]}"
    def __call__(self) -> str      # run_id_factory; RuntimeError if nothing issued
@dataclass
class AgentStack:
    source: DecisionSource; records: RecordStore; ledger: WatchedBudgetLedger
    run_ids: RunIdIssuer; recheck: RecheckPlanFn

# agents/run.py
DEADLINE_GRACE = timedelta(seconds=60)
SKIPPED_BUSY = "skipped:busy"; SKIPPED_RECORDED = "skipped:already_recorded"
class RunLock:
    def __init__(self, path: Path) -> None   # stores the path only
    def try_acquire(self) -> bool            # mkdir parent, os.open(O_RDWR|O_CREAT), flock(LOCK_EX|LOCK_NB); False on BlockingIOError
    def release(self) -> None                # idempotent; closes the fd
@dataclass(frozen=True)
class AgentRunResult:
    session: date; run_id: str | None; status: str; slot: PlanSlot | None
    output: SourceOutput | None = None
    closed: list[date] = field(default_factory=list)       # sessions closed as failed:interrupted
    error: Exception | None = None
def agent_deadline(session: date, hhmm_et: str) -> datetime                   # UTC
def plain_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]
def committed_review_actions(records: RecordStore, session: date) -> list[PositionAction]
def failure_slot(session: date, status: str, records: RecordStore, settings: Settings) -> PlanSlot
async def run_agent_session(stack: AgentStack, ctx: SourceContext, *, session: date, now: datetime,
                            backstop: datetime, lock: RunLock,
                            precheck_failure: str | None = None) -> AgentRunResult
```
Runner algorithm:
1. If `lock.try_acquire()` fails, return `SKIPPED_BUSY` with no writes. Everything below runs under `try/finally: lock.release()`.
2. If `records.read_terminal_plan(session)` exists, return `SKIPPED_RECORDED`.
3. Task 4 closes interrupted earlier sessions here.
4. Call `run_id = stack.run_ids.issue(session)`. Write `agent_runs` row `{run_id, event: "started", status: None, ts: now}` (dedup `run_id, event`).
5. If `precheck_failure` is set, skip `decide`. Otherwise run `async with asyncio.timeout(max(0.0, (backstop - now).total_seconds())) as cm: out = await stack.source.decide(session, now, ctx)`. Outcomes:
   - `TimeoutError` with `cm.expired()` → `deadline`.
   - Any other `Exception` → `failed:{type(e).__name__}`, returned in `result.error` so the caller re-raises it after persisting.
   - `asyncio.CancelledError` → `failed:interrupted`, then write (step 6) and re-raise.
6. Write only if no terminal record exists yet (CONTRACT NOTE 1):
   - `decide` returned: P2's `slot_from_output(out, session)` (rows only when `ok`, numpy mapped to builtins).
   - Any other outcome: `failure_slot(...)`. Its rows are `[]`, its `score_threshold` is `settings.agents.min_conviction`, and its `position_actions` are `committed_review_actions` (the `agent_reviews` rows with `action` in `{trim, exit}`, as `PositionAction`).
7. Read the record back. Then `slot = replace(record, rows=plain_rows(record.rows))`, `status = record.status`, and write the `finished` marker with that status.

`plain_rows` applies the same value mapping as P2's `slot_from_output` (`np.generic` to `.item()`, NaN to `None`, plus `pd.Timestamp`/`datetime` to an ISO string) to rows read back from a record, because P4 builds its rows directly. If P2 exposes its converter as a helper, `plain_rows` calls it.

- [ ] **Step 1: Write the failing tests.** First the fakes in `tests/fakes/fake_source.py`:
```python
D = date(2026, 12, 14)                                   # Monday
NOW = datetime(2026, 12, 14, 23, 0, tzinfo=UTC)          # 18:00 ET
LATE = datetime(2026, 12, 15, 2, 31, tzinfo=UTC)         # 21:30 ET + 60 s
ROW_ABC = {"ticker": "ABC", "score": 0.72, "conviction": 0.72, "setup_type": "CAR", "target_weight": 0.035,
           "run_id": "r", "report_id": "2026-12-14_ABC_r", "invalidation_price": 8.0, "horizon_sessions": 10,
           "limit_price": None, "decision_close": 10.0, "rationale": "SI 38% of float, borrow fee rising"}

@dataclass
class ScriptedSource:
    output: SourceOutput | None = None
    raises: Exception | None = None
    block: bool = False
    on_enter: Callable[[date, SourceContext], Awaitable[None]] | None = None
    entered: asyncio.Event = field(default_factory=asyncio.Event)
    calls: list[date] = field(default_factory=list)
    contexts: list[SourceContext] = field(default_factory=list)
    async def decide(self, session, as_of, ctx):
        self.calls.append(session); self.contexts.append(ctx)
        if self.on_enter: await self.on_enter(session, ctx)
        self.entered.set()
        if self.block: await asyncio.Event().wait()
        if self.raises: raise self.raises
        return self.output

# agent_output(rows=(), *, actions: dict[str, str] | None = None, status="ok") -> SourceOutput
#     PositionAction reason "test", run_id "r", session D; held_scores {}; score_threshold 0.6
# agent_settings(*, source="agent", llm=9.0, x=5.0, monthly=350.0, state_path="") -> Settings   (agents.enabled True)
# make_stack(cache, settings, source, *, recheck=None, metrics=None) -> AgentStack
#     real RecordStore(cache, "live"), WatchedBudgetLedger(cache.root, settings.budget, clock=lambda: NOW, metrics=metrics)
# source_ctx(cache, settings, *, book=None, equity=100_000.0, kill=False) -> SourceContext
```
Then `tests/agents/test_run_session.py`:
```python
def _lock(tmp_path): return RunLock(tmp_path / "agent_runs" / "live.lock")
async def _run(stack, cache, s, tmp_path, backstop=LATE):
    return await run_agent_session(stack, source_ctx(cache, s), session=D, now=NOW, backstop=backstop, lock=_lock(tmp_path))

async def test_run_session_writes_one_terminal_record_and_markers(tmp_path):
    cache, s = ParquetCache(root=tmp_path), agent_settings()
    stack = make_stack(cache, s, ScriptedSource(output=agent_output([ROW_ABC])))
    res = await _run(stack, cache, s, tmp_path)
    assert res.status == "ok" and res.run_id.startswith("live-20261214-")
    assert [r["ticker"] for r in stack.records.read_terminal_plan(D).rows] == ["ABC"]
    marks = stack.records.read("agent_runs", D)
    assert list(marks["event"]) == ["started", "finished"] and set(marks["run_id"]) == {res.run_id}
    assert agent_deadline(D, "21:30") + DEADLINE_GRACE == LATE

async def test_run_session_keeps_the_record_decide_wrote(tmp_path):
    cache, s = ParquetCache(root=tmp_path), agent_settings()
    kept = PlanSlot(source="agent", session=D, status="killswitch", score_threshold=0.6, rows=[],
                    position_actions=[PositionAction(ticker="B", action="exit", reason="review", run_id="r", session=D)])
    async def writes_own(session, ctx): stack.records.write_terminal_plan(session, kept)
    stack = make_stack(cache, s, ScriptedSource(output=agent_output(status="killswitch"), on_enter=writes_own))
    res = await _run(stack, cache, s, tmp_path)
    assert res.status == "killswitch" and stack.records.read_terminal_plan(D).position_actions == kept.position_actions

def test_slot_rows_are_plain_python_scalars():
    rows = plain_rows([{**ROW_ABC, "horizon_sessions": np.int64(10), "target_weight": np.float64(0.035), "invalidation_price": np.nan}])
    assert type(rows[0]["horizon_sessions"]) is int and type(rows[0]["target_weight"]) is float
    assert rows[0]["invalidation_price"] is None
    assert json.loads(json.dumps(rows)) == rows                      # no default=str needed

async def test_run_session_backstop_records_deadline_with_committed_review_actions(tmp_path):
    cache, s = ParquetCache(root=tmp_path), agent_settings()
    async def commit_exit(session, ctx):
        stack.records.write("agent_reviews", session, [{"ticker": "B", "action": "exit", "reason": "broken",
                            "run_id": stack.run_ids()}], dedup_keys=["ticker", "run_id"])
    stack = make_stack(cache, s, ScriptedSource(block=True, on_enter=commit_exit))
    res = await _run(stack, cache, s, tmp_path, backstop=NOW + timedelta(milliseconds=50))
    plan = stack.records.read_terminal_plan(D)
    assert res.status == plan.status == "deadline" and plan.rows == [] and res.error is None
    assert [(a.ticker, a.action) for a in plan.position_actions] == [("B", "exit")]

async def test_run_session_error_records_failed_status_and_returns_the_error(tmp_path):
    cache, s = ParquetCache(root=tmp_path), agent_settings()
    stack = make_stack(cache, s, ScriptedSource(raises=KeyError("bug")))
    res = await _run(stack, cache, s, tmp_path)
    assert res.status == stack.records.read_terminal_plan(D).status == "failed:KeyError"
    assert isinstance(res.error, KeyError) and _lock(tmp_path).try_acquire()

async def test_run_session_cancel_records_interrupted_and_reraises(tmp_path):
    cache, s = ParquetCache(root=tmp_path), agent_settings(); src = ScriptedSource(block=True)
    stack = make_stack(cache, s, src)
    task = asyncio.create_task(_run(stack, cache, s, tmp_path))
    await asyncio.wait_for(src.entered.wait(), 1); task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stack.records.read_terminal_plan(D).status == "failed:interrupted" and _lock(tmp_path).try_acquire()

async def test_run_session_skips_when_lock_held_or_already_recorded(tmp_path):
    cache, s = ParquetCache(root=tmp_path), agent_settings(); src = ScriptedSource(output=agent_output())
    stack = make_stack(cache, s, src); other = _lock(tmp_path); assert other.try_acquire()
    assert (await _run(stack, cache, s, tmp_path)).status == SKIPPED_BUSY
    assert src.calls == [] and stack.records.read("agent_runs", D).empty
    other.release()
    stack.records.write_terminal_plan(D, PlanSlot(source="agent", session=D, status="ok", score_threshold=0.6, rows=[]))
    assert (await _run(stack, cache, s, tmp_path)).status == SKIPPED_RECORDED and src.calls == []

async def test_non_ok_output_carries_no_entries(tmp_path):
    cache, s = ParquetCache(root=tmp_path), agent_settings()
    stack = make_stack(cache, s, ScriptedSource(output=agent_output([ROW_ABC], status="budget_exhausted")))
    await _run(stack, cache, s, tmp_path)
    assert stack.records.read_terminal_plan(D).rows == []
```
- [ ] **Step 2: Run** `uv run pytest tests/agents/test_run_session.py -q`. Expect FAIL: `ModuleNotFoundError: squeeze_hunter.agents.run`.
- [ ] **Step 3: Implement** `agents/stack.py` types and `agents/run.py` as specified.
- [ ] **Step 4: Run** `uv run pytest tests/agents/test_run_session.py -q`. Expect PASS.
- [ ] **Step 5: Commit**
```bash
git add src/squeeze_hunter/agents/stack.py src/squeeze_hunter/agents/run.py tests/fakes/fake_source.py tests/agents/test_run_session.py
git commit -m 'feat(agents): Add session runner with run lock, markers and failure records' \
  -m 'The runner writes a terminal plan only when AgentSource did not (interrupted, raised, backstop deadline, no equity), keeps committed review exits and trims, and never overwrites the record decide wrote.' \
  -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 4: Close interrupted sessions before `decide` runs

**Files:**
- Modify: `src/squeeze_hunter/agents/run.py` (`run_agent_session` step 3)
- Create: `tests/agents/test_interrupted_sessions.py`

**Interfaces:**
- Consumes: `previous_session` (P1); `agents.not_run_lookback_sessions` (P4 config, 10).
- Produces: `def close_interrupted_sessions(records: RecordStore, current: date, settings: Settings) -> list[date]`.

Rule: take the `not_run_lookback_sessions` NYSE sessions before `current`, which is the same window as P4's `_backfill_not_run`. Every session in that window with an `agent_runs` `started` row and no terminal record gets `failure_slot(s, "failed:interrupted")`. `not_run` stays P4's job. Because this runs first, P4's backfill sees these sessions as recorded and only labels sessions with neither record nor marker.

- [ ] **Step 1: Write the failing tests**
```python
async def test_interrupted_session_is_closed_before_decide_runs(tmp_path):
    cache, s = ParquetCache(root=tmp_path), agent_settings()
    seen: dict[date, str | None] = {}
    async def look(session, ctx):                       # what P4's _backfill_not_run would see
        for d in (date(2026, 11, 25), date(2026, 11, 27)):
            rec = stack.records.read_terminal_plan(d); seen[d] = rec and rec.status
    stack = make_stack(cache, s, ScriptedSource(output=agent_output(), on_enter=look))
    rs = stack.records
    rs.write_terminal_plan(date(2026, 11, 24), PlanSlot(source="agent", session=date(2026, 11, 24), status="ok", score_threshold=0.6, rows=[]))
    rs.write("agent_runs", date(2026, 11, 25), [{"run_id": "live-20261125-dead", "event": "started", "status": None,
             "ts": datetime(2026, 11, 25, 23, 0, tzinfo=UTC)}], dedup_keys=["run_id", "event"])
    rs.write("agent_reviews", date(2026, 11, 25), [{"ticker": "B", "action": "trim", "reason": "r",
             "run_id": "live-20261125-dead"}], dedup_keys=["ticker", "run_id"])
    res = await run_agent_session(stack, source_ctx(cache, s), session=date(2026, 11, 30),
                                  now=datetime(2026, 11, 30, 23, 0, tzinfo=UTC), backstop=datetime(2026, 12, 1, 2, 31, tzinfo=UTC),
                                  lock=RunLock(tmp_path / "agent_runs" / "live.lock"))
    assert res.closed == [date(2026, 11, 25)]
    assert seen == {date(2026, 11, 25): "failed:interrupted", date(2026, 11, 27): None}
    assert [(a.ticker, a.action) for a in rs.read_terminal_plan(date(2026, 11, 25)).position_actions] == [("B", "trim")]
    assert close_interrupted_sessions(rs, date(2026, 11, 30), s) == []                    # idempotent

def test_first_ever_run_closes_nothing(tmp_path):
    rs = RecordStore(ParquetCache(root=tmp_path), "live")
    assert close_interrupted_sessions(rs, date(2026, 12, 14), agent_settings()) == []
```
- [ ] **Step 2: Run** `uv run pytest tests/agents/test_interrupted_sessions.py -q`. Expect FAIL: `ImportError: cannot import name 'close_interrupted_sessions'`.
- [ ] **Step 3: Implement** the function and the runner call. Store the result in `AgentRunResult.closed`.
- [ ] **Step 4: Run** `uv run pytest tests/agents/ -q`. Expect PASS.
- [ ] **Step 5: Commit** `git add src/squeeze_hunter/agents/run.py tests/agents/test_interrupted_sessions.py && git commit -m 'feat(agents): Close interrupted agent sessions before the next run' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'`

### Task 5: Apply recorded actions to agent-owned positions only

**Files:**
- Modify: `src/squeeze_hunter/execution/agent_meta.py` (P2; append)
- Create: `tests/execution/test_agent_meta_apply.py`

**Interfaces:**
- Consumes: `validate_agent_meta`, `agent_action_from` (P2), `PositionAction` (P2).
- Produces: `def apply_position_actions(positions: dict[str, dict[str, Any]], actions: Iterable[PositionAction]) -> list[str]` (the tickers it changed).

Rules:
- Only `meta.get("source") == "agent"` is touched. `hold` is a no-op.
- An existing pending action is never replaced by a less severe one (`hold 0 < trim 1 < exit 2`).
- The written value is P2's `agent_action_from(action)`: `{"action", "session": iso, "run_id"}`, plus `"reason"` only for `agent_review_stale` (P4 NOTE 3). Then `validate_agent_meta(meta)`.

- [ ] **Step 1: Write the failing test**
```python
def test_apply_position_actions_touches_agent_positions_only_and_never_softens_an_exit():
    exit_b = {"action": "exit", "session": "2026-12-11", "run_id": "old"}
    pos = {"A": position("A", source="factor", score=9.1), "B": position("B", source="agent", score=0.7) | {"agent_action": dict(exit_b)},
           "C": position("C", source="agent", score=0.7), "E": position("E", source="adopted", score=0.0)}
    act = lambda t, a, why="x": PositionAction(ticker=t, action=a, reason=why, run_id="r1", session=date(2026, 12, 14))
    changed = apply_position_actions(pos, [act("A", "exit"), act("B", "trim"), act("C", "trim", "agent_review_stale"),
                                           act("E", "exit"), act("Z", "exit")])
    assert changed == ["C"]
    assert "agent_action" not in pos["A"] and "agent_action" not in pos["E"] and pos["B"]["agent_action"] == exit_b
    assert pos["C"]["agent_action"] == {"action": "trim", "session": "2026-12-14", "run_id": "r1", "reason": "agent_review_stale"}
    assert apply_position_actions(pos, [act("C", "trim", "agent_review_stale")]) == []              # idempotent
```
(`position(ticker, *, source, score)` goes into `tests/fakes/fake_source.py`. It is `new_position_meta(ticker=..., qty=100, entry_price=10.0, score=score, setup_type="CAR") | {"source": source}`.)
- [ ] **Step 2: Run** `uv run pytest tests/execution/test_agent_meta_apply.py -q`. Expect FAIL: `ImportError: cannot import name 'apply_position_actions'`.
- [ ] **Step 3: Implement** with the rules above.
- [ ] **Step 4: Run** the same command. Expect PASS.
- [ ] **Step 5: Commit** `git add src/squeeze_hunter/execution/agent_meta.py tests/fakes/fake_source.py tests/execution/test_agent_meta_apply.py && git commit -m 'feat(execution): Apply recorded agent actions to agent-owned positions only' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'`

### Task 6: `RuntimeContext.agent_run` and `agent_run_safe`

**Files:**
- Modify: `src/squeeze_hunter/runtime.py:1-39` (imports), `:67-100` (fields), `:102-110` (`__post_init__`), new methods after `ingest_eod_safe` (`:475-481`)
- Modify: `tests/fakes/fake_source.py` (add `agent_runtime`)
- Create: `tests/runtime/test_agent_run_job.py`

**Interfaces:**
- Consumes: Tasks 3–4; `is_trading_day`, `NY`; `BacktestProvider`, `Clock` (as in `nightly_scan`, `runtime.py:656-661`); `plan_slots` (P2); `budget_ledger`, `social_sources` (P3 fields).
- Produces:
```python
agent_stack: AgentStack | None = None
_agent_run_in_progress: bool = False
_agent_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
_agent_lock: RunLock = field(init=False, repr=False)   # __post_init__: RunLock(self.cache.root / "agent_runs" / "live.lock")
async def agent_run(self, now: datetime) -> AgentRunResult | None
async def agent_run_safe(self, now: datetime) -> bool
async def _agent_equity(self) -> float | None
def _agent_ctx(self, now: datetime, equity: float) -> SourceContext
async def _after_agent_run(self, result: AgentRunResult, now: datetime) -> None
# tests/fakes/fake_source.py
def agent_runtime(tmp_path, source, *, settings=None, recheck=None, social=None, mode="paper",
                  equity=100_000.0) -> RuntimeContext
    # agent_stack=make_stack(...), budget_ledger=stack.ledger, social_sources=social;
    # telemetry.record_equity(datetime(2026, 12, 14, 20, 0, tzinfo=UTC), equity)
```
`agent_run` flow:
1. Return `None` and log when agents are disabled, when the ET date is not a trading day, or when a run is in progress.
2. Raise `RuntimeError("agent_stack missing")` if there is no stack.
3. Set the flag, add `asyncio.current_task()` to `_agent_tasks`, and compute `equity = await self._agent_equity()`. Equity comes from the broker's `get_equity_usd()` (transient `_TRANSIENT_IO_ERRORS` give `None`), else the last `telemetry.equity_history` value, else `None`.
4. Call `run_agent_session(stack, self._agent_ctx(now, equity or 0.0), session, now, backstop=agent_deadline(session, agents.deadline_et) + DEADLINE_GRACE, lock=self._agent_lock, precheck_failure=None if equity else "failed:no_equity")`. `_agent_ctx` builds `SourceContext(BacktestProvider(cache, Clock(now=now), finra lag), cache, settings, list(self.tickers), book=self.lifecycle_state, equity_usd, kill_active=self.kill_switch_active)`.
5. `await self._after_agent_run(result, now)`, which sets `plan_slots["agent"] = result.slot` when it is not `None` and logs `agent_run_complete`. Later tasks extend it.
6. Re-raise `result.error` if set.
7. In `finally`: clear the flag, discard the task, `self._persist()`.

`agent_run_safe` mirrors `nightly_scan_safe` (`runtime.py:690-701`) and logs `agent_run_failed`.

- [ ] **Step 1: Write the failing tests**
```python
async def test_agent_run_noops_on_non_trading_day_and_when_disabled(tmp_path):
    src = ScriptedSource(output=agent_output()); rc = agent_runtime(tmp_path, src)
    assert await rc.agent_run(now=datetime(2026, 12, 12, 23, 0, tzinfo=UTC)) is None   # Saturday
    assert await rc.agent_run(now=datetime(2026, 12, 25, 23, 0, tzinfo=UTC)) is None   # Christmas
    rc.settings.agents.enabled = False
    assert await rc.agent_run(now=NOW) is None and src.calls == []

async def test_agent_run_keys_records_to_et_session_in_winter(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(output=agent_output([ROW_ABC])))
    res = await rc.agent_run(now=datetime(2026, 12, 15, 1, 30, tzinfo=UTC))          # Mon 20:30 ET
    assert res.session == D and rc.plan_slots["agent"].session == D
    assert rc.agent_stack.records.read_terminal_plan(D).status == "ok"
    assert rc.agent_stack.records.read_terminal_plan(date(2026, 12, 15)) is None

async def test_agent_run_leaves_the_factor_slot_alone(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(output=agent_output([ROW_ABC])))
    factor = PlanSlot(source="factor", session=D, status="ok", score_threshold=8.0, rows=[{"ticker": "GME", "score": 9.0, "setup_type": "CAR"}])
    rc.plan_slots["factor"] = factor
    await rc.agent_run(now=NOW)
    assert rc.plan_slots["factor"] is factor and rc.plan_slots["agent"].rows[0]["ticker"] == "ABC"

async def test_overlapping_agent_run_is_skipped(tmp_path):
    src = ScriptedSource(block=True); rc = agent_runtime(tmp_path, src)
    first = asyncio.create_task(rc.agent_run_safe(now=NOW))
    await asyncio.wait_for(src.entered.wait(), 1)
    assert await rc.agent_run(now=NOW) is None and src.calls == [D]
    first.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await first

async def test_agent_run_safe_records_failure_and_returns_false(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(raises=KeyError("bug")))
    assert await rc.agent_run_safe(now=NOW) is False
    assert rc.agent_stack.records.read_terminal_plan(D).status == rc.plan_slots["agent"].status == "failed:KeyError"

async def test_agent_run_without_equity_records_failed_no_equity(tmp_path):
    src = ScriptedSource(output=agent_output()); rc = agent_runtime(tmp_path, src)
    rc.telemetry.equity_history.clear()
    assert (await rc.agent_run(now=NOW)).status == "failed:no_equity" and src.calls == []
```
- [ ] **Step 2: Run** `uv run pytest tests/runtime/test_agent_run_job.py -q`. Expect FAIL: `TypeError: RuntimeContext.__init__() got an unexpected keyword argument 'agent_stack'`.
- [ ] **Step 3: Implement** the fields and methods as specified.
- [ ] **Step 4: Run** `uv run pytest tests/runtime/test_agent_run_job.py -q`, then `uv run pytest -m "not slow and not integration" -q`. Expect PASS.
- [ ] **Step 5: Commit**
```bash
git add src/squeeze_hunter/runtime.py tests/fakes/fake_source.py tests/runtime/test_agent_run_job.py
git commit -m 'feat(runtime): Add agent_run job with in-progress guard and ET session keys' \
  -m 'Publishes plan_slots[agent] from the terminal record; programming errors are re-raised to agent_run_safe after the record is written.' \
  -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 7: Shadow mode and the source switch

**Files:**
- Modify: `src/squeeze_hunter/runtime.py` (`_agent_ctx` from Task 6; new `_agent_book`, `_shadow_book`)
- Modify: `tests/runtime/test_agent_run_job.py`

**Interfaces:**
- Produces:
  - `def _agent_book(self) -> LifecycleState`: the live `lifecycle_state` when `settings.decision.source == "agent"`, else `_shadow_book()`.
  - `def _shadow_book(self) -> LifecycleState`: `dataclasses.replace(self.lifecycle_state, positions=copy.deepcopy(positions), exits=[], in_flight=set(), lock=asyncio.Lock())`. A `deepcopy` of the state itself would try to copy the loop-bound lock.

P4 already skips `_apply` in shadow mode. The copy makes "shadow mode never mutates the live book" hold no matter what a source does. Spec §6.1: on a switch, positions keep their owner and no source rescores positions it does not own.

- [ ] **Step 1: Write the failing tests**
```python
async def _mutate_b(session, ctx):          # a source that writes to the book regardless of decision.source
    ctx.book.positions["B"]["agent_action"] = {"action": "exit", "session": session.isoformat(), "run_id": "r"}
    ctx.book.positions["B"]["current_score"] = 0.1

async def test_shadow_mode_records_plan_but_applies_nothing(tmp_path):
    src = ScriptedSource(output=agent_output([ROW_ABC]), on_enter=_mutate_b)
    rc = agent_runtime(tmp_path, src, settings=agent_settings(source="factor"))
    rc.lifecycle_state.positions["B"] = position("B", source="agent", score=0.7)
    before = copy.deepcopy(rc.lifecycle_state.positions)
    assert (await rc.agent_run(now=NOW)).status == "ok"
    assert rc.lifecycle_state.positions == before and src.contexts[0].book is not rc.lifecycle_state
    assert rc.plan_slots["agent"].rows[0]["ticker"] == "ABC"
    assert rc.agent_stack.records.read_terminal_plan(D).status == "ok"

async def test_source_switch_with_open_positions_keeps_owners(tmp_path):
    s = agent_settings(source="agent")
    src = ScriptedSource(output=agent_output(), on_enter=_mutate_b)
    rc = agent_runtime(tmp_path, src, settings=s)
    rc.lifecycle_state.positions = {"A": position("A", source="factor", score=9.1),
                                    "B": position("B", source="agent", score=0.7),
                                    "C": position("C", source="adopted", score=0.0)}
    await rc.agent_run(now=NOW)
    assert src.contexts[0].book is rc.lifecycle_state and rc.lifecycle_state.positions["B"]["current_score"] == 0.1
    s.decision.source = "factor"                                  # switch with A, B, C open
    rc.lifecycle_state.positions["B"]["current_score"] = 0.7
    await rc.agent_run(now=datetime(2026, 12, 15, 23, 0, tzinfo=UTC))
    assert src.contexts[1].book is not rc.lifecycle_state and rc.lifecycle_state.positions["B"]["current_score"] == 0.7
    rc2 = RuntimeContext(cache=rc.cache, settings=s, tickers=["GME"], mode="paper")
    rc2._restore(json.loads(json.dumps(rc._snapshot(), default=str)))
    assert {t: m["source"] for t, m in rc2.lifecycle_state.positions.items()} == {"A": "factor", "B": "agent", "C": "adopted"}
    assert rc2.lifecycle_state.positions["A"]["current_score"] == 9.1
```
- [ ] **Step 2: Run** `uv run pytest tests/runtime/test_agent_run_job.py -q`. Expect FAIL: the shadow test finds B mutated in the live book.
- [ ] **Step 3: Implement** `_agent_book` and `_shadow_book`, and use `_agent_book()` in `_agent_ctx`.
- [ ] **Step 4: Run** the same command. Expect PASS.
- [ ] **Step 5: Commit** `git add src/squeeze_hunter/runtime.py tests/runtime/test_agent_run_job.py && git commit -m 'feat(runtime): Give agent runs a copy of the book in shadow mode' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'`

### Task 8: Spend and success metrics, and the `agents` snapshot section

**Files:**
- Modify: `src/squeeze_hunter/runtime.py` (`_after_agent_run`; `_snapshot` `:484-500`; `_restore` `:513-541`; `setup` right after the restore at `:252-258`)
- Modify: `tests/runtime/test_agent_run_job.py`

**Interfaces:**
- Consumes: Task 1 metrics; `BudgetLedger.session_spent`, `month_spent` (P2).
- Produces:
  - field `agent_last_success_at: datetime | None = None`
  - `def _refresh_spend_metrics(self, session: date) -> None`: `period="session"` from `session_spent(session, "llm")`, `period="month"` from `month_spent(session.year, session.month)`
  - snapshot key `"agents": {"last_success_at": iso | None, "budget_low_alerted_month": str | None}` (the second field is used in Task 12)
  - `setup()` re-arms the success gauge from the restored value

All metrics are guarded on `metrics_registry is not None`. On `ok`, `_after_agent_run` sets `agent_last_success_at = now` and the gauge, then refreshes the spend gauges. `_restore` tolerates a missing or malformed `"agents"` section and logs it.

- [ ] **Step 1: Write the failing test**
```python
async def test_agent_run_updates_spend_and_success_metrics_and_survives_restart(tmp_path):
    async def spend(session, ctx):
        res = await rc.agent_stack.ledger.reserve(kind="llm", namespace="live", session=session, stage="research", usd=3.0)
        await rc.agent_stack.ledger.settle(res, actual_usd=2.4, detail={})
    rc = agent_runtime(tmp_path, ScriptedSource(output=agent_output(), on_enter=spend))
    rc.metrics_registry = MetricsRegistry()
    await rc.agent_run(now=NOW)
    v = rc.metrics_registry.registry.get_sample_value
    assert v("sh_llm_spend_usd", {"period": "session"}) == pytest.approx(2.4)
    assert v("sh_llm_spend_usd", {"period": "month"}) == pytest.approx(2.4)
    assert v("sh_agent_run_last_success_timestamp") == NOW.timestamp()
    rc2 = RuntimeContext(cache=rc.cache, settings=rc.settings, tickers=["GME"], mode="paper")
    rc2._restore(json.loads(json.dumps(rc._snapshot(), default=str)))
    assert rc2.agent_last_success_at == NOW
```
- [ ] **Step 2: Run** `uv run pytest tests/runtime/test_agent_run_job.py::test_agent_run_updates_spend_and_success_metrics_and_survives_restart -q`. Expect FAIL: the sample value is `None`.
- [ ] **Step 3: Implement** as specified.
- [ ] **Step 4: Run** the same command. Expect PASS.
- [ ] **Step 5: Commit** `git add src/squeeze_hunter/runtime.py tests/runtime/test_agent_run_job.py && git commit -m 'feat(runtime): Export agent spend and last-success metrics across restarts' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'`

### Task 9: Restart in the middle of `agent_run`, graceful shutdown, interrupted actions

**Files:**
- Modify: `src/squeeze_hunter/runtime.py` (new `cancel_agent_jobs` before `shutdown`, `:806-812`; `_after_agent_run`)
- Modify: `src/squeeze_hunter/cli.py:412-421` (`paper` main_loop `finally`) and `:459-464` (`live`): call `await rc.cancel_agent_jobs()` right after `sched.shutdown()`, before gathering `pending_tasks`
- Create: `tests/runtime/test_agent_restart.py`

**Interfaces:**
- Produces: `async def cancel_agent_jobs(self) -> None`. It cancels every task in `_agent_tasks` and awaits each one, suppressing `CancelledError`.
- In agent mode, `_after_agent_run` applies the `position_actions` of every session in `result.closed` (`apply_position_actions`, CONTRACT NOTE 6). The killed process may never have persisted the exits it applied in memory.
- Consumes: `JsonStateStore`; P2's ledger semantics, under which an unsettled reservation stays booked at its worst case.

- [ ] **Step 1: Write the failing tests**
```python
D1 = date(2026, 12, 15)

async def test_restart_mid_agent_run_leaves_no_plan_and_keeps_spend(tmp_path, monkeypatch):
    for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "SLACK_WEBHOOK_URL"):
        monkeypatch.delenv(k, raising=False)
    s, path = agent_settings(), tmp_path / "state.json"
    async def reserve_then_hang(session, ctx):            # a gpt-6.1-sol call in flight
        assert await rc1.agent_stack.ledger.reserve(kind="llm", namespace="live", session=session, stage="research", usd=2.5)
    src1 = ScriptedSource(block=True, on_enter=reserve_then_hang)
    rc1 = agent_runtime(tmp_path, src1, settings=s); rc1.state_store = JsonStateStore(path)
    rc1.plan_slots["agent"] = agent_slot("ABC", session=date(2026, 12, 11)); rc1._persist()
    task = asyncio.create_task(rc1.agent_run_safe(now=NOW))
    await asyncio.wait_for(src1.entered.wait(), 1)
    # What a SIGKILL right now leaves on disk:
    assert rc1.agent_stack.records.read_terminal_plan(D) is None
    assert JsonStateStore(path).load()["plan_slots"]["agent"]["session"] == "2026-12-11"
    rc1._agent_lock.release()                      # the kernel drops a killed process's flock
    # Restart at 20:00 ET with fresh objects over the same disk:
    rc2 = agent_runtime(tmp_path, ScriptedSource(output=agent_output()), settings=s, mode="sim")
    rc2.state_store = JsonStateStore(path)
    await rc2.setup(now=datetime(2026, 12, 15, 1, 0, tzinfo=UTC))
    assert rc2.plan_slots["agent"].session != D
    assert rc2.agent_stack.ledger.session_spent(D, "llm") == pytest.approx(2.5)
    await rc2.agent_run(now=datetime(2026, 12, 15, 23, 0, tzinfo=UTC))
    rec = rc2.agent_stack.records.read_terminal_plan(D)
    assert rec.status == "failed:interrupted" and rec.rows == []
    assert rc2.agent_stack.records.read_terminal_plan(D1).status == "ok"
    assert rc2.agent_stack.ledger.session_spent(D, "llm") == pytest.approx(2.5)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert rc2.agent_stack.records.read_terminal_plan(D).status == "failed:interrupted"   # not overwritten

async def test_shutdown_cancels_agent_run_and_records_interrupted(tmp_path):
    src = ScriptedSource(block=True); rc = agent_runtime(tmp_path, src)
    task = asyncio.create_task(rc.agent_run_safe(now=NOW))
    await asyncio.wait_for(src.entered.wait(), 1)
    await rc.cancel_agent_jobs()
    assert task.cancelled() and rc._agent_run_in_progress is False
    assert rc.agent_stack.records.read_terminal_plan(D).status == "failed:interrupted"
    assert RunLock(tmp_path / "agent_runs" / "live.lock").try_acquire()

async def test_interrupted_session_review_exit_reaches_the_book(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(output=agent_output()))
    rc.lifecycle_state.positions["B"] = position("B", source="agent", score=0.7)
    rs = rc.agent_stack.records
    rs.write("agent_runs", D, [{"run_id": "live-20261214-dead", "event": "started", "status": None, "ts": NOW}], dedup_keys=["run_id", "event"])
    rs.write("agent_reviews", D, [{"ticker": "B", "action": "exit", "reason": "broken", "run_id": "live-20261214-dead"}], dedup_keys=["ticker", "run_id"])
    res = await rc.agent_run(now=datetime(2026, 12, 15, 23, 0, tzinfo=UTC))
    assert res.closed == [D] and rc.lifecycle_state.positions["B"]["agent_action"]["action"] == "exit"
```
(`agent_slot(*tickers, session=D, status="ok", weight=0.04)` builds an agent `PlanSlot` from `ROW_ABC` copies. Add it to `tests/fakes/fake_source.py`. The snapshot layout of `plan_slots` is P2's; adjust that one assertion to P2's serialised form.)
- [ ] **Step 2: Run** `uv run pytest tests/runtime/test_agent_restart.py -q`. Expect FAIL:
  - `AttributeError: ... 'cancel_agent_jobs'`.
  - B has no `agent_action`.
  - The restart test may already pass with Tasks 3–6. If it fails, fix it before going on.
- [ ] **Step 3: Implement** `cancel_agent_jobs`, the `closed`-session application and the two `main_loop` edits.
- [ ] **Step 4: Run** `uv run pytest tests/runtime/test_agent_restart.py -q`. Expect PASS.
- [ ] **Step 5: Commit**
```bash
git add src/squeeze_hunter/runtime.py src/squeeze_hunter/cli.py tests/fakes/fake_source.py tests/runtime/test_agent_restart.py
git commit -m 'fix(runtime): Record interrupted agent runs and cancel them on shutdown' \
  -m 'A run killed mid-flight leaves no plan; the next run records it failed:interrupted, applies its committed review exits and keeps its in-flight reservations booked. Shutdown cancels agent jobs instead of waiting up to 3.5 h.' \
  -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 10: `agent_recheck` job and slot reload from the terminal record

**Files:**
- Modify: `src/squeeze_hunter/runtime.py` (new methods after the agent_run methods; `_after_agent_run` for `SKIPPED_RECORDED`)
- Modify: `tests/fakes/fake_source.py` (add `FakeRecheck`)
- Create: `tests/runtime/test_agent_recheck_job.py`

**Interfaces:**
- Consumes: `AgentStack.recheck` (P4's `recheck_plan`), `previous_session` (P1), `broker.fetch_quote` (`broker/base.py:79`), Task 5. The P4 recheck-stamp filter in `EntryPath.plan()` is unchanged.
- Produces:
```python
_agent_recheck_in_progress: bool = False
async def agent_recheck(self, now: datetime) -> PlanSlot | None
async def agent_recheck_safe(self, now: datetime) -> bool
def _agent_slot_for(self, plan_session: date) -> PlanSlot | None
async def _ref_prices(self, tickers: list[str]) -> dict[str, float | None]   # last, else bid, else ask, if > 0; transient errors -> None
```
- `_agent_slot_for(prev)`:
  - Returns the in-memory slot when its session is `prev`.
  - Otherwise it loads `records.read_terminal_plan(prev)`, stores it (`plain_rows`) as `plan_slots["agent"]`, and in agent mode calls `apply_position_actions` with its actions. It logs `agent_slot_loaded_from_record`.
  - `_after_agent_run` also calls it for a `SKIPPED_RECORDED` result, so a manual run at 17:00 is picked up at 18:00.
- `agent_recheck` flow:
  1. No-op unless enabled and today (ET) is a trading day. Use its own in-progress flag and register the task in `_agent_tasks`.
  2. Set `prev = previous_session(today)` and `slot = _agent_slot_for(prev)`. Unless the slot is `ok` with rows, return it unchanged without calling anything.
  3. `stack.run_ids.issue(today, prefix="recheck")`.
  4. `refs = await _ref_prices(tickers)` and `equity = await self._agent_equity()` (same source as `agent_run`). If `equity` is `None`, fail closed as in step 6 (rows cleared, `agent_recheck_failed_closed` with reason `no_equity`) without calling the model.
  5. `async with asyncio.timeout_at(loop.time() + (agent_deadline(today, recheck.deadline_et) + DEADLINE_GRACE - now).total_seconds()) as cm: new = await stack.recheck(slot, now, self._agent_ctx(now, equity), ref_prices=refs)`.
  6. Fail closed: on backstop expiry, any `Exception`, or `CancelledError`, the stored slot becomes `replace(slot, rows=[])` and logs `agent_recheck_failed_closed`. Exceptions and cancellation are re-raised after `_persist()`.
  7. Otherwise store `new` (`plain_rows`) and persist.

- [ ] **Step 1: Write the failing tests**
```python
TODAY, PREV = date(2026, 12, 15), date(2026, 12, 14)
AT_0745 = datetime(2026, 12, 15, 12, 45, tzinfo=UTC)

# tests/fakes/fake_source.py
@dataclass
class FakeRecheck:
    keep: dict[str, float] = field(default_factory=dict)     # ticker -> new weight
    block: bool = False
    raises: Exception | None = None
    calls: list[tuple[PlanSlot, dict[str, float | None]]] = field(default_factory=list)
    async def __call__(self, slot, now, ctx, *, ref_prices):
        self.calls.append((slot, dict(ref_prices)))
        if self.block: await asyncio.Event().wait()
        if self.raises: raise self.raises
        return replace(slot, rows=[dict(r, target_weight=self.keep[r["ticker"]], recheck="keep")
                                   for r in slot.rows if r["ticker"] in self.keep])

async def test_recheck_job_passes_quotes_and_stores_the_returned_slot(tmp_path):
    fake = FakeRecheck(keep={"ABC": 0.04, "DEF": 0.02})
    rc = agent_runtime(tmp_path, ScriptedSource(), recheck=fake)
    rc.broker = SimulatorBroker(initial_cash=100_000.0); rc.broker.last_marks["ABC"] = 10.3
    rc.plan_slots["agent"] = agent_slot("ABC", "DEF", "GHI", session=PREV)
    out = await rc.agent_recheck(now=AT_0745)
    assert fake.calls[0][1] == {"ABC": 10.3, "DEF": None, "GHI": None}
    assert [(r["ticker"], r["target_weight"]) for r in out.rows] == [("ABC", 0.04), ("DEF", 0.02)]
    assert rc.plan_slots["agent"] is out and rc.agent_stack.run_ids.current.startswith("recheck-20261215-")

async def test_recheck_job_fails_closed_on_backstop_and_on_error(tmp_path):
    fake = FakeRecheck(block=True)
    rc = agent_runtime(tmp_path, ScriptedSource(), recheck=fake)
    rc.plan_slots["agent"] = agent_slot("ABC", session=PREV)
    await rc.agent_recheck(now=datetime(2026, 12, 15, 12, 58, 59, 950_000, tzinfo=UTC))  # 50 ms before 07:58 ET + 60 s
    assert rc.plan_slots["agent"].rows == [] and len(fake.calls) == 1
    rc.plan_slots["agent"] = agent_slot("ABC", session=PREV); fake.block, fake.raises = False, KeyError("bug")
    assert await rc.agent_recheck_safe(now=AT_0745) is False and rc.plan_slots["agent"].rows == []

async def test_recheck_job_skips_holidays_and_non_ok_slots(tmp_path):
    fake = FakeRecheck(keep={"ABC": 0.04}); rc = agent_runtime(tmp_path, ScriptedSource(), recheck=fake)
    rc.plan_slots["agent"] = agent_slot("ABC", session=PREV, status="deadline")
    assert (await rc.agent_recheck(now=AT_0745)).status == "deadline"
    assert await rc.agent_recheck(now=datetime(2026, 12, 25, 12, 45, tzinfo=UTC)) is None and fake.calls == []

async def test_recheck_loads_slot_from_terminal_record_when_memory_is_stale(tmp_path):
    fake = FakeRecheck(keep={"ABC": 0.04}); rc = agent_runtime(tmp_path, ScriptedSource(), recheck=fake)
    rc.lifecycle_state.positions["B"] = position("B", source="agent", score=0.7)
    rc.plan_slots["agent"] = agent_slot("ABC", session=date(2026, 12, 11))               # stale
    rc.agent_stack.records.write_terminal_plan(PREV, replace(agent_slot("ABC", session=PREV), position_actions=[
        PositionAction(ticker="B", action="exit", reason="manual run", run_id="live-20261214-cli", session=PREV)]))
    await rc.agent_recheck(now=AT_0745)
    assert fake.calls[0][0].session == PREV and rc.plan_slots["agent"].rows[0]["recheck"] == "keep"
    assert rc.lifecycle_state.positions["B"]["agent_action"]["action"] == "exit"
```
- [ ] **Step 2: Run** `uv run pytest tests/runtime/test_agent_recheck_job.py -q`. Expect FAIL: `AttributeError: ... 'agent_recheck'`.
- [ ] **Step 3: Implement** as specified.
- [ ] **Step 4: Run** `uv run pytest tests/runtime/test_agent_recheck_job.py -q`. Expect PASS.
- [ ] **Step 5: Commit**
```bash
git add src/squeeze_hunter/runtime.py tests/fakes/fake_source.py tests/runtime/test_agent_recheck_job.py
git commit -m 'feat(runtime): Add fail-closed agent_recheck job and reload plans from records' \
  -m 'The recheck gets broker reference quotes and a 60 s backstop past 07:58 ET; any failure leaves no agent entries. A stale in-memory slot is reloaded from the terminal record, so a manual agents run is traded.' \
  -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 11: Scheduler callbacks and the live agent stack

**Files:**
- Modify: `src/squeeze_hunter/cli.py:53-103` (`_build_runtime_callbacks`: replace P3's three `None` entries and update the docstring)
- Modify: `src/squeeze_hunter/runtime.py:216` (`setup`, right after `self.metrics_registry = MetricsRegistry()`)
- Modify: `src/squeeze_hunter/agents/stack.py` (builder)
- Modify: `tests/test_cli_callbacks.py`

**Interfaces:**
- Consumes: `OpenAIResponsesClient`, `LLMConfigError` (P2 Task 4, provider amendment), `sources_from_env` (P3), `AgentSource` (P4), `MeteredLLMClient` (Task 1).
- Produces:
```python
class AgentStackConfigError(RuntimeError): ...
def build_live_agent_stack(cache: ParquetCache, settings: Settings, *, ledger: WatchedBudgetLedger,
                           social: tuple[SocialSource | None, XPostsSource | None],
                           metrics: MetricsRegistry | None) -> AgentStack
```
- Builder:
  - Import `OpenAIResponsesClient` and `LLMConfigError` inside the function (both imports are safe: P2's module imports `openai` lazily, inside `from_env`). The missing-extra case surfaces as `LLMConfigError("agents.enabled needs the 'agents' extra: uv sync --extra agents")` from `from_env`, and the builder also catches a plain `ImportError` around the `from_env` call; both become `AgentStackConfigError` with that message.
  - `llm = OpenAIResponsesClient.from_env(timeout_s=settings.agents.client.timeout_s, verbosity=settings.agents.client.verbosity)`. It reads `OPENAI_API_KEY` and `OPENAI_BASE_URL` (loaded from `.env` by the CLI; an empty base URL means the official API). Its `LLMConfigError` (missing `OPENAI_API_KEY` or missing extra) becomes `AgentStackConfigError` with the same message, which names the variable and never a value.
  - `records = RecordStore(cache, "live")`, `run_ids = RunIdIssuer()`.
  - `source = AgentSource(MeteredLLMClient(llm, metrics), ledger, records, mode="live", reddit_x=social, run_id_factory=run_ids)`.
  - `recheck = source.recheck_plan`. `AgentStack` gains `aclose: Callable[[], Awaitable[None]] | None = None`, set to `llm.aclose`; `RuntimeContext.shutdown()` awaits it when present. Secrets are read from the environment and never logged.
- `setup()`, when `agents.enabled` and `mode != "sim"`:
  - If there is no `agent_stack`, set `self.budget_ledger = WatchedBudgetLedger(self.cache.root, settings.budget, clock=lambda: datetime.now(UTC), metrics=self.metrics_registry)`, then `self.agent_stack = build_live_agent_stack(self.cache, self.settings, ledger=self.budget_ledger, social=self._social_sources(), metrics=self.metrics_registry)`.
  - In every mode with a stack, `self.budget_ledger = self.agent_stack.ledger`, so P3's social jobs reserve X through the watched ledger.
  - A config error propagates, so the process fails at startup, not at 18:00.
- Callbacks: when `settings.agents.enabled`, `"social_premarket"`, `"agent_run"` and `"agent_recheck"` map to `_job(lambda now: rc.<job>_safe(now=now))`; otherwise `None`. `"social_ingest"` is unchanged (P3, CONTRACT NOTE 5).

- [ ] **Step 1: Write the failing tests** (append to `tests/test_cli_callbacks.py`)
```python
GATED = ("social_premarket", "agent_run", "agent_recheck")

def test_agent_jobs_are_unwired_when_agents_are_disabled(tmp_path):
    rc = RuntimeContext(cache=ParquetCache(root=tmp_path), settings=Settings(), tickers=["GME"], mode="sim")
    cbs = _build_runtime_callbacks(rc)
    assert all(job in cbs and cbs[job] is None for job in GATED) and callable(cbs["social_ingest"])

def test_agent_jobs_are_wired_when_agents_are_enabled(tmp_path):
    cbs = _build_runtime_callbacks(agent_runtime(tmp_path, ScriptedSource(), mode="sim"))
    assert all(callable(cbs[job]) for job in (*GATED, "social_ingest"))

def test_build_live_agent_stack_without_social_credentials(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://relay.invalid/v1")       # never contacted: building sends nothing
    s = agent_settings(); ledger = WatchedBudgetLedger(tmp_path, s.budget, clock=lambda: NOW)
    stack = build_live_agent_stack(ParquetCache(root=tmp_path), s, ledger=ledger, social=(None, None), metrics=MetricsRegistry())
    assert isinstance(stack.source, AgentSource) and stack.ledger is ledger and stack.recheck == stack.source.recheck_plan
    assert stack.aclose is not None

def test_build_live_agent_stack_without_openai_key_fails_at_startup(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = agent_settings(); ledger = WatchedBudgetLedger(tmp_path, s.budget, clock=lambda: NOW)
    with pytest.raises(AgentStackConfigError, match="OPENAI_API_KEY"):
        build_live_agent_stack(ParquetCache(root=tmp_path), s, ledger=ledger, social=(None, None), metrics=None)

def test_build_live_agent_stack_without_the_openai_extra_fails_at_startup(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setitem(sys.modules, "openai", None)                         # `import openai` raises ImportError
    s = agent_settings(); ledger = WatchedBudgetLedger(tmp_path, s.budget, clock=lambda: NOW)
    with pytest.raises(AgentStackConfigError, match="uv sync --extra agents"):
        build_live_agent_stack(ParquetCache(root=tmp_path), s, ledger=ledger, social=(None, None), metrics=None)

async def test_setup_keeps_an_injected_agent_stack_and_shares_its_ledger(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(), mode="sim"); stack = rc.agent_stack
    rc.budget_ledger = None
    await rc.setup()
    assert rc.agent_stack is stack and rc._budget() is stack.ledger
```
- [ ] **Step 2: Run** `uv run pytest tests/test_cli_callbacks.py -q`. Expect FAIL: `cbs["agent_run"]` is `None`, and `ImportError: build_live_agent_stack`.
- [ ] **Step 3: Implement** as specified.
- [ ] **Step 4: Run** `uv run pytest tests/test_cli_callbacks.py tests/test_scheduler.py -q`. Expect PASS.
- [ ] **Step 5: Commit**
```bash
git add src/squeeze_hunter/cli.py src/squeeze_hunter/runtime.py src/squeeze_hunter/agents/stack.py tests/test_cli_callbacks.py
git commit -m 'feat(cli): Wire agent_run, agent_recheck and social_premarket behind agents.enabled' \
  -m 'setup() builds the live agent stack with a metered OpenAI Responses client and a watched ledger shared with the social jobs, and fails at startup when the agents extra or OPENAI_API_KEY is missing. social_ingest stays wired by P3 so the archive starts on day one.' \
  -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 12: Budget alerts (LOW at 80 % of the month, HIGH when a cap stops a stage)

**Files:**
- Modify: `src/squeeze_hunter/config.py` (`BudgetCfg`, P2: `monthly_alert_fraction: float = 0.8`), `config/settings.example.yml` (`budget:` section, with a one-line comment)
- Modify: `src/squeeze_hunter/runtime.py`:
  - new `_check_budget_alerts`;
  - field `budget_low_alerted_month: str | None = None`, kept in the Task 8 snapshot section;
  - calls at the end of `_after_agent_run`, `agent_recheck` and P3's `social_ingest` (session `report.session`) and `social_premarket` (session today).
- Create: `tests/fakes/alerts.py`, `tests/runtime/test_agent_alerts.py`

**Interfaces:**
- Produces: `async def _check_budget_alerts(self, session: date) -> None`.
  - **HIGH (denials):** a non-empty `ledger.drain_denials()` sends one HIGH alert: `f"squeeze-hunter budget cap stopped {stages} for session {session}; session llm ${l:.2f}/${lc:.2f} x ${x:.2f}/${xc:.2f}, month ${m:.2f}/${mc:.2f}"`. `stages` is `", ".join(f"{d.stage} ({d.kind})")` over the denials, with duplicates removed and order kept.
  - **LOW (month):** when `monthly_usd > 0`, `month >= monthly_alert_fraction * monthly_usd` and `budget_low_alerted_month != f"{y:04d}-{m:02d}"`, send one LOW alert `f"squeeze-hunter budget: month spend ${m:.2f} is {m / cap:.0%} of the ${cap:.2f} monthly cap (alert at {fraction:.0%})"` and store the month key.
  - Both go through `_notify`.
- `RecordingAlerts` is a dataclass subclass of `AlertSender` whose three channel fields default to `None`. It adds `sent: list[tuple[str, Severity]]`, and `send` appends to it.

- [ ] **Step 1: Write the failing tests**
```python
async def test_budget_low_alert_at_80_percent_of_monthly_cap_once_per_month(tmp_path):
    spend = [8.5, 0.1]
    async def pay(session, ctx):
        res = await rc.agent_stack.ledger.reserve(kind="llm", namespace="live", session=session, stage="research", usd=spend[0])
        await rc.agent_stack.ledger.settle(res, actual_usd=spend.pop(0), detail={})
    rc = agent_runtime(tmp_path, ScriptedSource(output=agent_output(), on_enter=pay), settings=agent_settings(llm=9.0, monthly=10.0))
    rc.alerts = RecordingAlerts()
    await rc.agent_run(now=NOW)
    await rc.agent_run(now=datetime(2026, 12, 15, 23, 0, tzinfo=UTC))
    low = [t for t, sev in rc.alerts.sent if sev is Severity.LOW and "monthly cap" in t]
    assert low == ["squeeze-hunter budget: month spend $8.50 is 85% of the $10.00 monthly cap (alert at 80%)"]
    assert rc._snapshot()["agents"]["budget_low_alerted_month"] == "2026-12"

async def test_budget_cap_stop_sends_high_alert(tmp_path):
    async def over(session, ctx):
        assert await rc.agent_stack.ledger.reserve(kind="llm", namespace="live", session=session, stage="research", usd=2.0) is None
    rc = agent_runtime(tmp_path, ScriptedSource(output=agent_output(status="budget_exhausted"), on_enter=over), settings=agent_settings(llm=1.0))
    rc.alerts = RecordingAlerts()
    await rc.agent_run(now=NOW)
    high = [t for t, sev in rc.alerts.sent if sev is Severity.HIGH]
    assert len(high) == 1 and high[0].startswith("squeeze-hunter budget cap stopped research (llm) for session 2026-12-14")

async def test_x_cap_stop_during_social_ingest_sends_high_alert(tmp_path):
    @dataclass
    class _RefusedX:                                  # stands in for an X search the cap refuses
        name: str = "reddit"
        async def fetch_posts(self, since, until):
            assert await rc._budget().reserve(kind="x", namespace="live", session=D, stage="social_ingest", usd=99.0) is None
            return []
    rc = agent_runtime(tmp_path, ScriptedSource(), social=(_RefusedX(), None), mode="sim"); rc.alerts = RecordingAlerts()
    await rc.social_ingest(now=datetime(2026, 12, 14, 22, 30, tzinfo=UTC))
    assert any(sev is Severity.HIGH and "budget cap stopped social_ingest (x)" in t for t, sev in rc.alerts.sent)
```
- [ ] **Step 2: Run** `uv run pytest tests/runtime/test_agent_alerts.py -q`. Expect FAIL: no budget alert is sent.
- [ ] **Step 3: Implement** the config field, `_check_budget_alerts` and the four calls.
- [ ] **Step 4: Run** `uv run pytest tests/runtime/test_agent_alerts.py tests/test_config_strict.py tests/runtime/test_social_jobs.py -q`. Expect PASS.
- [ ] **Step 5: Commit** `git add src/squeeze_hunter/config.py config/settings.example.yml src/squeeze_hunter/runtime.py tests/fakes/alerts.py tests/runtime/test_agent_alerts.py && git commit -m 'feat(runtime): Alert at 80% of the monthly budget and when a cap stops a stage' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'`

### Task 13: HIGH alert for a held agent ticker without bars (Review Focus 5)

**Files:**
- Modify: `src/squeeze_hunter/config.py` (`AgentsCfg`, P2: `no_bar_alert_sessions: int = 2`), `config/settings.example.yml` (`agents:` section)
- Modify: `src/squeeze_hunter/runtime.py:463-473` (`ingest_eod`: pass `yahoo=self.bar_source` and call the check after the report alert); new field `bar_source: BarSource | None = None`
- Modify: `tests/fakes/fake_source.py` (add `seed_close`), `tests/runtime/test_agent_alerts.py`

**Interfaces:**
- Consumes: `sessions_after(start, end)` (P4, `agents/universe.py`), `previous_session` (P1), `ingest_eod(..., yahoo=...)` (`ingest/eod.py`).
- Produces: `async def check_agent_bar_gaps(self, now: datetime) -> list[str]` (the alerted items).

Rule:
- Let `through = today if is_trading_day(today) else previous_session(today)`.
- For each held position with `meta.get("source") == "agent"`, take the newest cached bar's ET date.
- With no bars, the item is `"{T} (no bars cached)"`. If `n = sessions_after(newest, through) >= agents.no_bar_alert_sessions`, the item is `"{T} ({n} sessions since {newest})"`.
- Any items produce one HIGH alert: `"squeeze-hunter: held agent tickers without bars: " + ", ".join(items) + "; stops run on broker quotes"`.
- Factor and adopted positions are ignored. The alert repeats at every `ingest_eod` while the gap lasts.

- [ ] **Step 1: Write the failing test**
```python
class _NoBars:
    async def fetch_bars(self, ticker, start, end, resolution="1d"):
        return []

async def test_alert_when_held_agent_ticker_has_no_bar_for_two_sessions(tmp_path, monkeypatch):
    monkeypatch.delenv("FINNHUB_KEY", raising=False)
    rc = agent_runtime(tmp_path, ScriptedSource()); rc.alerts = RecordingAlerts(); rc.bar_source = _NoBars()
    seed_close(rc.cache, ["ZZZ", "GME"], date(2026, 12, 8), 10.0)                       # last bar Tue 12-08
    record_freshness(rc.cache.root, "short_interest", as_of=datetime(2026, 12, 1, tzinfo=UTC), rows=1,
                     now=datetime(2026, 12, 8, tzinfo=UTC))                              # FINRA skipped:fresh
    rc.lifecycle_state.positions = {"ZZZ": position("ZZZ", source="agent", score=0.7),
                                    "NEW": position("NEW", source="agent", score=0.7),
                                    "GME": position("GME", source="factor", score=9.0)}
    await rc.ingest_eod(now=datetime(2026, 12, 9, 22, 0, tzinfo=UTC))                   # Wed: 1 session missing
    wed = [t for t, sev in rc.alerts.sent if sev is Severity.HIGH]
    assert len(wed) == 1 and "NEW (no bars cached)" in wed[0] and "ZZZ" not in wed[0]
    await rc.ingest_eod(now=datetime(2026, 12, 10, 22, 0, tzinfo=UTC))                  # Thu: 2 sessions
    thu = [t for t, sev in rc.alerts.sent if sev is Severity.HIGH][-1]
    assert "ZZZ (2 sessions since 2026-12-08)" in thu and "NEW (no bars cached)" in thu and "GME" not in thu
```
(`seed_close(cache, tickers, session, close)` writes one daily bar per ticker stamped `session 05:00 UTC`. If P4 added more network sources to `ingest_eod`, such as option snapshots or the dynamic universe, inject their fakes the way P4's tests do.)
- [ ] **Step 2: Run** `uv run pytest tests/runtime/test_agent_alerts.py::test_alert_when_held_agent_ticker_has_no_bar_for_two_sessions -q`. Expect FAIL: `AttributeError: ... 'bar_source'`.
- [ ] **Step 3: Implement** the config field, the `bar_source` pass-through and `check_agent_bar_gaps`.
- [ ] **Step 4: Run** the same command plus `uv run pytest tests/ingest/test_eod.py tests/test_config_strict.py -q`. Expect PASS.
- [ ] **Step 5: Commit**
```bash
git add src/squeeze_hunter/config.py config/settings.example.yml src/squeeze_hunter/runtime.py tests/fakes/fake_source.py tests/runtime/test_agent_alerts.py
git commit -m 'feat(runtime): HIGH alert when a held agent ticker has no bar for 2 sessions' \
  -m 'Live stops keep running on broker quotes; the alert repeats at every EOD ingest while the gap lasts. Factor and adopted positions keep today behaviour.' \
  -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 14: Daily digest to Slack

**Files:**
- Create: `src/squeeze_hunter/agents/digest.py`, `tests/agents/test_digest.py`
- Modify: `src/squeeze_hunter/runtime.py` (`_after_agent_run`: digest after the budget alerts; field `last_digest: str | None = None`)

**Interfaces:**
```python
@dataclass(frozen=True)
class DigestInput:
    session: date; mode: Literal["agent", "shadow"]; status: str; run_id: str | None
    shortlist: list[str]; entries: list[dict[str, Any]]; position_actions: list[PositionAction]
    rejected: list[tuple[str, str]]; closed: list[date]
    session_llm_usd: float; session_x_usd: float; month_usd: float
    llm_cap_usd: float; x_cap_usd: float; monthly_cap_usd: float
def collect_digest_input(result: AgentRunResult, *, records: RecordStore, ledger: BudgetLedger, settings: Settings) -> DigestInput
def build_digest(d: DigestInput) -> str
```
- `shortlist`: unique `agent_reports.ticker` values in record order.
- `entries`: the slot rows. `rationale` (P4 row key) is truncated to 120 characters.
- `rejected`: `agent_reports` rows with `status != "accepted"` as `"research {status}"` plus `": {reason}"` when a reason exists, then `agent_plan_drops` rows as `"plan {reason}"`.
- `mode`: `"agent"` when `decision.source == "agent"`, else `"shadow"`.
- Output: one fact per line, in this order: header, shortlist, entries, actions, rejected, closed, spend.
- `_after_agent_run` sends the digest with `_notify(text, severity=Severity.LOW)` for every result that was not skipped, and stores it in `last_digest`.

- [ ] **Step 1: Write the failing tests**
```python
def test_build_digest_lists_shortlist_entries_actions_rejections_and_spend():
    d = DigestInput(session=D, mode="agent", status="ok", run_id="live-20261214-abcd1234", shortlist=["ABC", "DEF", "GHI"],
        entries=[dict(ROW_ABC)], position_actions=[PositionAction(ticker="XYZ", action="exit", reason="thesis invalidated", run_id="r", session=D)],
        rejected=[("DEF", "research rejected: evidence_mismatch:value:c1.close"), ("GHI", "plan ineligible")],
        closed=[date(2026, 12, 11)], session_llm_usd=2.4, session_x_usd=0.2, month_usd=41.1,
        llm_cap_usd=9.0, x_cap_usd=5.0, monthly_cap_usd=350.0)
    lines = build_digest(d).splitlines()
    assert lines[0] == "squeeze-hunter agents 2026-12-14 [agent] status=ok run=live-20261214-abcd1234"
    for expected in ("shortlist (3): ABC, DEF, GHI",
                     "entry ABC w=3.50% conv=0.72 CAR: SI 38% of float, borrow fee rising",
                     "action XYZ exit: thesis invalidated",
                     "rejected DEF: research rejected: evidence_mismatch:value:c1.close",
                     "rejected GHI: plan ineligible", "closed 2026-12-11: failed:interrupted"):
        assert expected in lines
    assert lines[-1] == "spend session llm $2.40/$9.00 x $0.20/$5.00, month $41.10/$350.00"

async def test_agent_run_sends_digest_as_low_alert(tmp_path):
    async def record(session, ctx):
        rid = rc.agent_stack.run_ids()
        rc.agent_stack.records.write("agent_reports", session, [
            {"report_id": "r1", "run_id": rid, "loop_id": "l1", "ticker": "ABC", "status": "accepted", "reason": None},
            {"report_id": "r2", "run_id": rid, "loop_id": "l2", "ticker": "DEF", "status": "rejected", "reason": "evidence_mismatch:value:c1.close"}],
            dedup_keys=["report_id"])
        rc.agent_stack.records.write("agent_plan_drops", session, [{"ticker": "GHI", "reason": "ineligible", "run_id": rid,
                                     "session": session.isoformat()}], dedup_keys=["ticker", "run_id"])
    rc = agent_runtime(tmp_path, ScriptedSource(output=agent_output([ROW_ABC]), on_enter=record)); rc.alerts = RecordingAlerts()
    await rc.agent_run(now=NOW)
    (text, sev), = [(t, s) for t, s in rc.alerts.sent if t.startswith("squeeze-hunter agents 2026-12-14")]
    assert sev is Severity.LOW and rc.last_digest == text
    assert "rejected DEF: research rejected: evidence_mismatch:value:c1.close" in text and "rejected GHI: plan ineligible" in text
```
- [ ] **Step 2: Run** `uv run pytest tests/agents/test_digest.py -q`. Expect FAIL: `ModuleNotFoundError: squeeze_hunter.agents.digest`.
- [ ] **Step 3: Implement** the formatter, the collector and the runtime call.
- [ ] **Step 4: Run** `uv run pytest tests/agents/test_digest.py -q`. Expect PASS.
- [ ] **Step 5: Commit** `git add src/squeeze_hunter/agents/digest.py src/squeeze_hunter/runtime.py tests/agents/test_digest.py && git commit -m 'feat(agents): Send a daily agent digest to Slack after agent_run' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'`

### Task 15: `explain` chain from discovery to fills and exits

**Files:**
- Create: `src/squeeze_hunter/agents/explain.py`, `tests/agents/test_explain_chain.py`
- Modify: `src/squeeze_hunter/cli.py:358-381` (`explain`: new `--namespace` option, default `live`; when `--source` is a directory and both `--ticker` and `--date` are given, append the chain after the unchanged decision-log text)

**Interfaces:**
- Consumes: `RecordStore.read` / `read_terminal_plan` (P2), `next_session` (`trading_calendar.py:58-61`), the decision log partition `decisions/live` (`date` is an ISO string), `ExitLog` partitions `exit_decisions/{ns}__{session}` (P2), and `entry_fills` (P6 Task 1; read when present).
- Produces: `def explain_chain(cache: ParquetCache, *, ticker: str, session: date, namespace: str = "live") -> str | None`. It returns `None` when the session has no agent record of any kind, so factor-only output stays as it is.

Output: a header `agent chain {T} session {D} [{ns}]`, then seven labelled stages in this order. Rows print as `key=value`; text is truncated to 60 characters; `*_json`, `request`, `response` and `evidence` columns are omitted.
1. `discovery input`: `social_features` row for T at D, or `not in social features`.
2. `research`: `agent_reports` row at D plus `tool_calls={n}` (rows of `agent_tool_calls` with its `loop_id`, P4 NOTE 4), or `not shortlisted by discovery`.
3. `review`: `agent_reviews` at D, or `(none)`.
4. `plan`: the terminal status, then T's row or position action, else `not in plan` plus the `agent_plan_drops` reason.
5. `recheck`: `agent_rechecks` at `next_session(D)` with `plan_session == D` (P4 NOTE 6).
6. `premarket`: `decisions` rows with `date == next_session(D)`.
7. `fills/exits`: `entry_fills` and `exit_decisions` rows for T in every partition dated after D (glob `{ns}__*.parquet`).

- [ ] **Step 1: Write the failing tests**
```python
def _invoke(tmp_path, ticker):
    return CliRunner().invoke(app, ["explain", "--ticker", ticker, "--date", "2026-12-14", "--source", str(tmp_path)])

def test_explain_chain_shows_discovery_to_exit(tmp_path):
    cache = ParquetCache(root=tmp_path); rs = RecordStore(cache, "live"); T1 = date(2026, 12, 15)
    rs.write("social_features", D, [{"ticker": "ABC", "mentions_tier1": 12, "unique_authors": 9}], dedup_keys=["ticker"])
    rs.write("agent_reports", D, [{"report_id": "r1", "run_id": "run1", "loop_id": "l1", "ticker": "ABC", "status": "accepted",
             "reason": None, "report_json": "{}"}], dedup_keys=["report_id"])
    rs.write("agent_tool_calls", D, [{"run_id": "run1", "loop_id": "l1", "call_id": i, "name": "get_technicals"} for i in range(3)],
             dedup_keys=["loop_id", "call_id"])
    rs.write_terminal_plan(D, agent_slot("ABC", session=D))
    rs.write("agent_rechecks", T1, [{"run_id": "recheck-1", "ticker": "ABC", "plan_session": "2026-12-14", "trade_session": "2026-12-15",
             "status": "ok", "decision": "shrink", "new_weight": 0.02, "reason": "dilution", "ref_price": 10.3}], dedup_keys=["ticker", "run_id"])
    log = DecisionLog()
    log.record(datetime(2026, 12, 15, 13, 0, tzinfo=UTC), [EntryDecision("ABC", 0.72, "CAR", True, None, 2000.0)], source="premarket:paper")
    cache.append_partition("decisions", "live", log.to_frame(), dedup_keys=["date", "ticker", "source"])
    ExitLog(cache, "live").record({"ts": datetime(2026, 12, 18, 15, 0, tzinfo=UTC), "ticker": "ABC", "side": "sell", "qty": 190, "price": 11.2,
        "reason": "agent_exit", "score": 0.72, "setup_type": "CAR", "realized": 220.0, "pct_return": 0.11, "partial": False, "source": "agent", "run_id": "run1"})
    out = _invoke(tmp_path, "ABC")
    assert out.exit_code == 0, out.output
    idx = [out.output.index(x) for x in ("discovery input", "research", "review", "plan", "recheck", "premarket", "fills/exits")]
    assert idx == sorted(idx)
    for frag in ("unique_authors=9", "status=accepted", "tool_calls=3", "decision=shrink", "reason=agent_exit"):
        assert frag in out.output
    assert "report_json" not in out.output

def test_explain_chain_names_the_stage_that_dropped_the_ticker(tmp_path):
    rs = RecordStore(ParquetCache(root=tmp_path), "live")
    rs.write("social_features", D, [{"ticker": "ABC", "unique_authors": 3}, {"ticker": "DEF", "unique_authors": 5}], dedup_keys=["ticker"])
    rs.write("agent_reports", D, [{"report_id": "r2", "run_id": "run1", "loop_id": "l2", "ticker": "DEF", "status": "rejected",
             "reason": "evidence_mismatch:value:c1.close"}], dedup_keys=["report_id"])
    rs.write_terminal_plan(D, agent_slot(session=D))
    assert "not shortlisted by discovery" in _invoke(tmp_path, "ABC").output
    out = _invoke(tmp_path, "DEF").output
    assert "status=rejected" in out and "not in plan" in out
```
(The `ExitLog` row columns are P2's. Use P2's full set if it differs.)
- [ ] **Step 2: Run** `uv run pytest tests/agents/test_explain_chain.py tests/test_cli_explain.py -q`. Expect FAIL: the new tests fail with `ValueError: substring not found`; the existing explain tests still pass.
- [ ] **Step 3: Implement** `explain_chain` and the CLI extension.
- [ ] **Step 4: Run** the same command. Expect PASS.
- [ ] **Step 5: Commit** `git add src/squeeze_hunter/agents/explain.py src/squeeze_hunter/cli.py tests/agents/test_explain_chain.py && git commit -m 'feat(cli): Show the agent chain from discovery to exits in explain' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'`

### Task 16: `squeeze-hunter agents run --session D`

**Files:**
- Create: `src/squeeze_hunter/agents/cli.py`, `tests/agents/test_agents_cli.py`
- Modify: `src/squeeze_hunter/cli.py:164-165` (`app.add_typer(agents_app, name="agents")` next to `ingest`)

**Interfaces:**
```python
agents_app = typer.Typer(help="Agent decision layer", no_args_is_help=True)
@agents_app.command("run")
def run_cmd(session_str: str = typer.Option(..., "--session"), config_path: Path = ..., parquet_root: Path = ...,
            tickers_file: Path = ...) -> None          # same --config/--data/--tickers options as `paper`
def readonly_runtime(cache: ParquetCache, settings: Settings, tickers: list[str]) -> RuntimeContext
async def run_manual(rc: RuntimeContext, now: datetime) -> int     # 0 ok, 1 other terminal status, 2 refused or skipped
```
- `run_cmd` exits 2, before loading anything, in these cases:
  - `session != now(ET).date()`, with the message `only today's ET session can run live; use agents simulate for past sessions`;
  - a non-trading session;
  - `now >= agent_deadline(session, deadline_et)`.
- Then it loads settings and exits 2 if `agents.enabled` is false. It builds:
  - `rc = readonly_runtime(...)`;
  - `ledger = WatchedBudgetLedger(...)`;
  - `rc.agent_stack = build_live_agent_stack(..., ledger=ledger, social=sources_from_env(settings, ledger), metrics=None)` (`AgentStackConfigError` exits 2);
  - `rc.alerts = _alert_sender_from_env()`.
- Finally `raise typer.Exit(asyncio.run(run_manual(rc, now)))`.
- `readonly_runtime` uses `mode="paper"` and `state_store=None`, and restores `JsonStateStore(settings.data.state_path).load()` through `rc._restore` when the file exists. It never calls `setup()`, so `_persist()` is a no-op.
- `run_manual` returns 2 when `await rc._agent_equity()` is `None`, before any marker is written. Otherwise it runs `res = await rc.agent_run(now)`, echoes the status and `rc.last_digest`, and maps the status to an exit code. The daemon picks the plan up through `_agent_slot_for` (Task 10).

- [ ] **Step 1: Write the failing tests**
```python
def test_agents_run_refuses_a_session_other_than_today():
    out = CliRunner().invoke(app, ["agents", "run", "--session", "2020-01-02"])
    assert out.exit_code == 2 and "only today's ET session" in out.output

async def test_run_manual_reads_the_snapshot_and_never_writes_it(tmp_path):
    s = agent_settings(state_path=str(tmp_path / "state.json")); cache = ParquetCache(root=tmp_path / "parquet")
    seed = RuntimeContext(cache=cache, settings=s, tickers=["GME"], mode="paper")
    seed.lifecycle_state.positions["B"] = position("B", source="agent", score=0.7)
    seed.telemetry.record_equity(datetime(2026, 12, 14, 20, 0, tzinfo=UTC), 100_000.0)
    JsonStateStore(tmp_path / "state.json").save(seed._snapshot()); before = (tmp_path / "state.json").read_bytes()
    src = ScriptedSource(output=agent_output([ROW_ABC]))
    rc = readonly_runtime(cache, s, ["GME"]); rc.agent_stack = make_stack(cache, s, src)
    assert await run_manual(rc, NOW) == 0
    assert src.contexts[0].book.positions["B"]["source"] == "agent"
    assert rc.agent_stack.records.read_terminal_plan(D).status == "ok"
    assert (tmp_path / "state.json").read_bytes() == before

async def test_run_manual_refuses_without_known_equity(tmp_path):
    s = agent_settings(); cache = ParquetCache(root=tmp_path)
    rc = readonly_runtime(cache, s, ["GME"]); rc.agent_stack = make_stack(cache, s, ScriptedSource(output=agent_output()))
    assert await run_manual(rc, NOW) == 2
    assert rc.agent_stack.records.read_terminal_plan(D) is None and rc.agent_stack.records.read("agent_runs", D).empty
```
- [ ] **Step 2: Run** `uv run pytest tests/agents/test_agents_cli.py -q`. Expect FAIL: `ModuleNotFoundError: squeeze_hunter.agents.cli`.
- [ ] **Step 3: Implement** as specified.
- [ ] **Step 4: Run** `uv run pytest tests/agents/test_agents_cli.py -q`. Expect PASS.
- [ ] **Step 5: Commit** `git add src/squeeze_hunter/agents/cli.py src/squeeze_hunter/cli.py tests/agents/test_agents_cli.py && git commit -m 'feat(cli): Add agents run for a manual one-off of today session' -m 'Reads the runtime snapshot read-only and shares the run lock with the daemon; the daemon picks the plan up from the terminal record.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'`

### Task 17: Documentation (spec §12)

**Files:**
- Modify: `CLAUDE.md:14-19` (principles 2 and 3) and the end of `## Areas with known subtleties` (`:45-65`); make the same edits in `AGENTS.md` (the Codex copy)
- Modify: `docs/superpowers/specs/2026-05-10-squeeze-hunter-design.md` (append after the last roadmap bullet, line 629; edit, don't replace)
- Modify: `README.md` sections `## Pipeline` (`:65-78`), `## Module map` (`:80-97`), the jobs table in `## Runtime and scheduling` (`:167-192`), `## Data and storage` (`:194-208`) and `## CLI` (`:253-266`)
- Create: `tests/test_docs_agent_layer.py`

Exact text:
- Principle 2: `2. **Few high-quality data sources.** Reddit and X for discovery, the existing market-data providers (Yahoo, FINRA, Finnhub, IBKR) for analysis. No placeholder sources or factors that depend on paid data we don't have.`
- Principle 3: `3. **Agents decide, scripts constrain.** LLM agents do the analysis and the trading decisions; everything after the bound plan (propose_entries, gates, stops, killswitch, orders, reconciliation) is simple, deterministic and tested, and no agent can bypass it.`
- Subtleties bullet `- **Agent decision layer**` (`agents/`, `decision/`, `budget/`, `records.py`; spec `2026-12-12-agent-decision-layer-design.md`). It covers:
  - Agent scores are convictions in [0, 1] and factor scores are about 8. `meta["source"]` decides who may rescore or act; never cross them.
  - Every ET session ends with exactly one terminal plan, including `not_run` and `failed:interrupted`.
  - Premarket trades only `plan_slots[decision.source]` for the previous session, and agent rows only with a recheck stamp (fail closed).
  - Shadow mode (`agents.enabled` with `decision.source: factor`) records only and gets a copy of the book.
  - `budget/` partitions are the only spend truth.
  - Tests never call a real LLM or social API (`FakeLLMClient`, `ScriptedSource`).
- Base spec: a `### December 2026 decision` subsection, one paragraph:
  - On 2026-12-12 the owner reversed the verdict above for the trading loop.
  - LLM agents (OpenAI models through an OpenAI-compatible relay: `gpt-6-luna` triage; `gpt-6.1-sol` discovery, research, position review, portfolio and pre-market recheck) make the daily decisions, fed by Reddit and X.
  - The deterministic layer in this document (gates, sizing caps, stops, killswitch, order state machine, reconciliation) stays the last word, and Approach A (one process, jobs inside `RuntimeContext`) still holds.
  - It ends with a pointer to `docs/superpowers/specs/2026-12-12-agent-decision-layer-design.md`.
- README:
  - Pipeline: add the agent path `Reddit + X → archive → triage (gpt-6-luna) → discovery / research / review / portfolio (gpt-6.1-sol, read-only tools) → evidence check + plan binder → plan slot → 07:45 recheck → propose_entries → gates`, and say that `decision.source` picks the slot premarket trades.
  - Module map: add rows for `decision/`, `agents/`, `social/`, `llm/`, `budget/` and `records.py`; the scheduler row becomes "The eleven APScheduler jobs".
  - Jobs table: add `social_ingest` 17:30 (every day), `agent_run` 18:00, `social_premarket` 07:30 and `agent_recheck` 07:45 (the last three behind `agents.enabled`).
  - Data and storage: the `agent_*` record partitions keyed `live__{session}`; `data/parquet/social_posts/` is never committed or published.
  - CLI: `agents  Agent decision layer (run: manual one-off for today's session)`.
  - Credentials: `OPENAI_API_KEY` and `OPENAI_BASE_URL` (an OpenAI-compatible relay or the official API); the relay is a third party that sees every agent prompt, positions and posts included.

- [ ] **Step 1: Write the failing test**
```python
ROOT = Path(__file__).resolve().parents[1]

def test_docs_record_the_agent_decision_layer():
    for name in ("CLAUDE.md", "AGENTS.md"):
        text = (ROOT / name).read_text()
        assert "Agents decide, scripts constrain" in text and "Reddit and X for discovery" in text
        assert "**Agent decision layer**" in text and "Conservative bias" in text
    spec = (ROOT / "docs/superpowers/specs/2026-05-10-squeeze-hunter-design.md").read_text()
    assert "### Verdict on the style question" in spec and "### December 2026 decision" in spec
    assert "2026-12-12-agent-decision-layer-design.md" in spec
    readme = (ROOT / "README.md").read_text()
    for token in ("agent_run", "agent_recheck", "social_ingest", "social_premarket", "squeeze-hunter agents", "`agents/`"):
        assert token in readme
```
- [ ] **Step 2: Run** `uv run pytest tests/test_docs_agent_layer.py -q`. Expect FAIL: `AssertionError` on "Agents decide, scripts constrain".
- [ ] **Step 3: Edit** the four documents with the text above. Principle 1 is unchanged; leave `## Phase status` and the historical plans alone.
- [ ] **Step 4: Run** `uv run pytest tests/test_docs_agent_layer.py -q`, then the full suite `uv run pytest -q`. Expect PASS, golden tests included.
- [ ] **Step 5: Commit** `git add CLAUDE.md AGENTS.md docs/superpowers/specs/2026-05-10-squeeze-hunter-design.md README.md tests/test_docs_agent_layer.py && git commit -m 'docs: Record the agent decision layer in CLAUDE.md, the base spec and README' -m 'Principles 2 and 3 follow spec section 12; the base design gains a December 2026 decision subsection pointing to the agent layer spec.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'`

---

## Self-review

| Spec requirement (P5 scope) | Task |
| --- | --- |
| §5 schedule: `agent_run` / `agent_recheck` / `social_premarket` callbacks behind `agents.enabled`, trading-day no-ops | 6, 10, 11 (social jobs themselves: P3) |
| §5 exactly one atomic terminal record per session; non-ok carries no entries | 3 (P4 writes the statuses it returns) |
| §5 `not_run` for sessions the process missed | P4 `_backfill_not_run`; P5 Task 4 closes interrupted sessions first so they are not relabelled |
| §5 / §9 in-progress guard, `wait_for`-style deadline, programming errors reach `agent_run_safe` | 3 (backstop), 6 |
| §5.8 review actions survive a later failure, kill included | 3, 4, 9 |
| §5.11 recheck job: fail closed by 07:58, applied before premarket | 10 (rules, records and stamp filter: P4) |
| §6.1 per-source slots (factor slot untouched), shadow mode, source switch with open positions | 6, 7 |
| §8 cancelled or killed calls keep their reservation (asserted) | 9 |
| §8 alerts: LOW at 80 % monthly, HIGH when a cap stops a stage (LLM and X) | 2, 12 |
| §9 metrics `sh_llm_spend_usd`, `sh_llm_calls_total`, `sh_llm_tokens_total`, `sh_llm_over_reservation_total`, `sh_x_reads_total`, `sh_agent_run_last_success_timestamp` | 1, 2, 8 |
| §9 daily digest (shortlist, entries with rationale and weight, actions, rejections, spend) | 14 |
| §9 `explain --ticker T --date D` chain from discovery to fills and exits | 15 |
| Index P5 contract: four `*_safe` jobs, six metrics, `agents run --session D`, extended `explain` | 1, 2, 6, 10, 11, 15, 16 |
| Review Focus 1 (`test_restart_mid_agent_run_leaves_no_plan_and_keeps_spend`) | 9 |
| Review Focus 5 alert (`test_alert_when_held_agent_ticker_has_no_bar_for_two_sessions`) | 13 |
| §12 CLAUDE.md principles 2/3 and subtleties, base spec §10 subsection, README | 17 |

Not placed fully inside P5:
- **`social_ingest` gating.** It is deliberately not gated by `agents.enabled`; it stays as P3 wired it so the archive starts on day one (CONTRACT NOTE 5).
- **`agent_rechecks` session key.** Resolved: keyed by trade session with a `plan_session` column everywhere (index contract amendments).
- **Fills in `explain`.** The chain shows them only once P6 Task 1 adds the `entry_fills` record.
