# Agent Layer Phase 1: Pre-existing Bug Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the four pre-existing factor-path bugs of spec §12 items 1–4 (no entries on Mondays or after a holiday, premarket planning on a holiday, NaN passing the pre-trade gates, a killswitch frozen by a tick exception). Each fix gets its own commit and a named regression test, and the backtest's Gate 1 numbers stay the same.

**Architecture:** Every fix is local to one place:
- a `previous_session` calendar helper;
- a session-lag freshness rule in `ingest/freshness.py`, read by `RuntimeContext._data_freshness_problems`;
- a trading-day guard at the top of `premarket_verify`;
- finiteness checks at the head of `propose_entries`' row loop and of `evaluate_gates`;
- a `try/finally` in `RuntimeContext._tick_body`.

The backtest runner reaches these changes only through the shared `propose_entries` / `evaluate_gates`. The new checks there cannot fire on factor-model inputs.

**Tech Stack:** Python 3 (uv), numpy `busday_*` with the NYSE holiday table in `trading_calendar`, pydantic v2 settings (`_StrictSection`), pytest (asyncio_mode=auto), `SimulatorBroker`, `JsonStateStore`, `AlertSender` with a mocked `_send_telegram`.

**Spec:** `docs/superpowers/specs/2026-12-12-agent-decision-layer-design.md`: §12 items 1–4, plus the §5 intro (`premarket_verify` checks `is_trading_day`), §6.2 (finiteness), the §7 data-freshness row and §9 tick robustness. **Index:** `docs/superpowers/plans/2026-12-12-agent-layer-00-index.md`.

## Global Constraints

All constraints in the index's Global Constraints section apply. In addition, for Phase 1:

- **Golden test untouched.** Never run `UPDATE_GOLDEN`, and never edit `tests/backtest/test_golden.py` or `tests/backtest/golden/expected.json`. Run `uv run pytest tests/backtest/test_golden.py -q` (it is marked `slow`) after Task 4 and at the end of the phase. It must pass unmodified (see "Why the golden test cannot change" below).
- **Gate 1 line in every commit.** Each commit body has a paragraph that starts with `Gate 1 / factor path:`.
- **Exactly one config change.** `data.bars_max_age_days: 3` (a float, wall-clock days) is replaced by `data.bars_max_lag_sessions: 0` (`int`, `ge=0`). Make the change in both `DataCfg` and `config/settings.example.yml`. `short_interest_max_age_days: 21` and `earnings_max_age_days: 14` stay in wall-clock days.
- **Session date of a stored data point = its UTC calendar date.** This is the convention `build_gate_context` already uses (`bars[-1].ts.date() != as_of.date()`, `execution/context.py:62`). It gives the right session for exchange-midnight stamps (00:00 ET = 05:00 UTC in EST, 04:00 UTC in EDT, which is what the Yahoo provider stores) and for the UTC-midnight stamps used in test fixtures.
- **New runtime tests use realistic bars.** Bars exist only on NYSE sessions and are stamped at 00:00 America/New_York converted to UTC. Test dates (premarket is 08:00 ET):
  - Mon 2026-12-07
  - Fri 2026-11-27 (day after Thanksgiving, a half day)
  - Wed 2026-12-09
  - Fri 2026-12-25 (market closed)
- **Commit commands** use single-quoted `-m` paragraphs with no apostrophes inside them.
- **No new `except` clauses** in this phase. The tick fix uses `try/finally` only, so programming errors still reach `tick_safe`.

## Review Focus

Phase 1 owns none of the index's five Review Focus items; they belong to Phases 2–5. No spec-listed test covers these three phase-specific failure modes:

1. **The freshness gate passes but the gate context silently rejects every candidate.** Mid-week, bars one session behind (say Tuesday's ingest failed) counted as "fresh" under the 3-day wall-clock rule (Wed 08:00 ET minus the Mon bar = 2.33 d). `build_gate_context` then dropped every ticker, so every candidate was rejected as `insufficient_liquidity` and no alert was sent. Expected now: entries are refused with a HIGH alert that names bars. Test: `test_premarket_refuses_bars_one_session_behind_midweek` (Task 2).
2. **A plan restored from the snapshot survives a holiday premarket.** A no-op that returns without clearing `planned_entries` lets the holiday-blind tick buy at 09:35 while the market is closed. Test: `test_holiday_premarket_drops_a_plan_restored_from_the_snapshot` (Task 3).
3. **A tick raises after a position exited earlier in the same tick.** Today the exited position's mark is cleared only after `manage_positions` returns. Once the killswitch evaluates in `finally`, that stale mark could trip `gap_through_stop`. Test: `test_tick_exception_clears_marks_of_positions_exited_before_it` (Task 5).

## Spec note (refinement, not a contract change)

§12 1(b) says the calendar-day `last_session` (`execution/entries.py:78`) breaks after a holiday. It also breaks **every Monday**: Monday minus one day is Sunday, which has no bar. Today 1(a) hides this. No existing test caught either bug because the runtime fixture `tests/runtime/test_session_clamp._seed` writes a bar for every calendar day, weekends included. Task 1 tests Monday explicitly, and Task 2's Monday premarket test only passes when both fixes are in.

## Why the golden test cannot change

The golden test runs `run_backtest` on the synthetic universe with `config/settings.example.yml`. Here is how each task relates to it:

- **Tasks 1, 2, 3 and 5 touch only live-runtime code** (`EntryPath.plan`, `_data_freshness_problems`, `premarket_verify`, `_tick_body`), which the runner never calls. The runner builds its gate context for its own loop session `cur` (`backtest/runner.py:232`). It never reads freshness stamps or `data.bars_*`, and it evaluates its own killswitch (`runner.py:269`). The renamed YAML key only has to load, which `tests/test_config_strict.py` already checks.
- **Task 4 changes the shared core, but none of the new checks can fire in the golden run:**
  - Factor scores are always finite. `cross_sectional_z` maps NaN/Inf to 0 and clips at ±3 (`signals/normalize.py:19-31`), and `combine` multiplies by finite YAML weights, with unmapped factors weighted 0 (`score/combiner.py:42`).
  - Kelly targets reach `evaluate_gates` only when they are > 0 (`kelly_zero`, `decisions.py:251`).
  - The simulator's equity and gross exposure are finite, and equity is positive.

  So no decision, reason or size in the golden run changes.

## File structure

| File | Change | Responsibility |
| --- | --- | --- |
| `src/squeeze_hunter/trading_calendar.py` | Modify | add `previous_session` (Task 1) |
| `src/squeeze_hunter/execution/entries.py` | Modify | gate context for the previous NYSE session (Task 1) |
| `src/squeeze_hunter/ingest/freshness.py` | Modify | add `dataset_session_lag` (Task 2) |
| `src/squeeze_hunter/config.py` | Modify | `DataCfg.bars_max_lag_sessions` replaces `bars_max_age_days` (Task 2) |
| `config/settings.example.yml` | Modify | same key in YAML (Task 2) |
| `src/squeeze_hunter/runtime.py` | Modify | session-aware `_data_freshness_problems` (Task 2), trading-day guard in `premarket_verify` (Task 3), `try/finally` in `_tick_body` plus a `_evaluate_killswitch` helper (Task 5) |
| `src/squeeze_hunter/risk/gates.py` | Modify | non-finite equity / exposure / score / size rejected first (Task 4) |
| `src/squeeze_hunter/execution/decisions.py` | Modify | `invalid_score` for every row (Task 4) |
| `tests/runtime/test_premarket_sessions.py` | Create | realistic-session fixture; premarket regression tests (Tasks 1–3) |
| `tests/runtime/test_tick_killswitch_finally.py` | Create | tick exception regression tests (Task 5) |
| `tests/test_trading_calendar.py`, `tests/ingest/test_freshness.py`, `tests/test_config_strict.py`, `tests/risk/test_gates.py`, `tests/execution/test_decisions.py` | Modify | unit regression tests |

---

### Task 1: `previous_session` and the premarket gate context (spec §12 1b)

**Files:**
- Modify `src/squeeze_hunter/trading_calendar.py:58-61`: add `previous_session` directly after `next_session`.
- Modify `src/squeeze_hunter/execution/entries.py:32` (import) and `:76-78` (the `last_session` line and its comment).
- Create `tests/runtime/test_premarket_sessions.py`.
- Modify `tests/test_trading_calendar.py`.

**Interfaces:**
- Produces `trading_calendar.previous_session(d: date) -> date`: the last NYSE session strictly before `d`. This is the index contract, verbatim. Task 2 uses it, and so does Phase 2's slot check in `premarket_verify`.
- Consumes `nyse_holidays_dt64()`, `is_trading_day`, `trading_sessions` and `NY` (all already in `trading_calendar.py`). Also consumes the `EntryPath.plan(now, candidates, *, kill_active, kill_reason)` signature, unchanged here. Phase 2 replaces `candidates` with a slot.

- [ ] **Step 1: Write the failing tests.**

`tests/test_trading_calendar.py` (add):

```python
def test_previous_session_skips_weekends_and_holidays() -> None:
    cases = {
        date(2026, 12, 7): date(2026, 12, 4),    # Mon -> Fri
        date(2026, 12, 8): date(2026, 12, 7),
        date(2026, 11, 27): date(2026, 11, 25),  # day after Thanksgiving
        date(2026, 11, 26): date(2026, 11, 25),  # holiday input
        date(2026, 12, 26): date(2026, 12, 24),  # Saturday after Christmas
        date(2026, 12, 6): date(2026, 12, 4),    # Sunday input
        date(2024, 4, 1): date(2024, 3, 28),     # over Good Friday
    }
    for d, want in cases.items():
        assert previous_session(d) == want, d
    d = date(2026, 1, 2)
    while d <= date(2026, 12, 31):             # strictly before, a session, none skipped
        p = previous_session(d)
        assert p < d and is_trading_day(p)
        assert not any(is_trading_day(p + timedelta(days=k)) for k in range(1, (d - p).days))
        d += timedelta(days=1)
```

`tests/runtime/test_premarket_sessions.py`: fixture plus tests. Keep the fixture as written; the stamps are the point of the test.

```python
def _et(d: date, hh: int, mm: int = 0) -> datetime:
    return datetime.combine(d, time(hh, mm), tzinfo=NY).astimezone(UTC)

def _seed_sessions(cache: ParquetCache, through: date, n: int = 30) -> None:
    sessions = trading_sessions(
        datetime.combine(through - timedelta(days=90), time(), tzinfo=UTC),
        datetime.combine(through, time(), tzinfo=UTC),
    )[-n:]
    stamps = [datetime.combine(s.date(), time(0), tzinfo=NY).astimezone(UTC) for s in sessions]
    rows = [{"ticker": "GME", "ts": ts, "open": 18.0, "high": 18.5, "low": 17.5,
             "close": 18.0, "volume": 1_000_000} for ts in stamps]
    cache.write_partition("bars", "GME", pd.DataFrame(rows))
    # empty short_interest / earnings partitions exactly as tests/runtime/test_session_clamp._seed
    record_freshness(cache.root, "bars", as_of=stamps[-1], rows=n, now=_et(through, 17))

async def _rc(tmp_path: Path, through: date) -> RuntimeContext:
    # Settings() defaults except score.weights = {"f6_bollinger_breakout": 1.0, "f7_volume_spike": 1.0}
    # and execution.auto_enter = True; mode="sim"; await rc.setup(); then
    # rc.alerts = AlertSender(telegram_bot_token="t", telegram_chat_id="c", slack_webhook_url=None)
    # rc.alerts._send_telegram = AsyncMock()
    # rc.last_candidates = pd.DataFrame([{"ticker": "GME", "score": 99.0, "setup_type": "CAR"}])

@pytest.mark.parametrize(("now_day", "last_bar_day"), [
    (date(2026, 11, 27), date(2026, 11, 25)),  # after Thanksgiving
    (date(2026, 12, 7), date(2026, 12, 4)),    # Monday
    (date(2026, 12, 8), date(2026, 12, 7)),    # control: Tuesday
])
async def test_entry_plan_uses_previous_nyse_session_not_yesterday(tmp_path, now_day, last_bar_day):
    rc = await _rc(tmp_path, through=last_bar_day)
    decisions = await rc.entries.plan(
        _et(now_day, 8), rc.last_candidates, kill_active=False, kill_reason=None
    )
    assert [(d.ticker, d.accepted, d.reason) for d in decisions] == [("GME", True, None)]

async def test_premarket_plans_entries_after_thanksgiving(tmp_path):
    rc = await _rc(tmp_path, through=date(2026, 11, 25))
    await rc.premarket_verify(now=_et(date(2026, 11, 27), 8))
    assert [p.ticker for p in rc.planned_entries] == ["GME"]
    rc.alerts._send_telegram.assert_not_awaited()
```

- [ ] **Step 2: Run and expect FAIL.** `uv run pytest tests/test_trading_calendar.py tests/runtime/test_premarket_sessions.py -q`. Expected failures:
  - The calendar module fails with `ImportError` (`previous_session` does not exist yet).
  - The Fri 11-27 and Mon 12-07 plan cases fail with reason `insufficient_liquidity`, because the gate context is built for Thu 11-26 or Sun 12-06, neither of which has a bar.
  - `test_premarket_plans_entries_after_thanksgiving` fails because `planned_entries == []`.
  - The Tuesday control passes.

- [ ] **Step 3: Implement.**
  - `previous_session(d: date) -> date` returns `np.busday_offset(np.datetime64(d), -1, roll="forward", holidays=nyse_holidays_dt64())` as a `date`. **Pin `roll="forward"`.** For a weekend or holiday `d`, it rolls forward to the next session first, so −1 lands on the last session before `d`. `roll="backward"` would skip one session too many (Sat 2026-12-26 would give Wed 2026-12-23).
  - In `entries.py:78`, set `last_session = previous_session(now.astimezone(NY).date())` and import it next to `NY, SESSION_OPEN`. `timedelta` is still used elsewhere in the file. Update the comment at `:76-77` to say "the last NYSE session before today's ET date".

- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/test_trading_calendar.py::test_previous_session_skips_weekends_and_holidays -q` and `uv run pytest tests/runtime/test_premarket_sessions.py -q`, then the fast suite `uv run pytest -m "not slow and not integration" -q`.

- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/trading_calendar.py src/squeeze_hunter/execution/entries.py tests/test_trading_calendar.py tests/runtime/test_premarket_sessions.py
git commit -m 'fix(entries): Build the premarket gate context for the previous NYSE session' -m 'EntryPath.plan took the last session as today minus one calendar day. On a Monday that is Sunday and after a holiday it is the closed day; neither has a bar, so build_gate_context dropped every ticker and every candidate was rejected as insufficient_liquidity. Adds trading_calendar.previous_session (the last NYSE session strictly before a date) and uses it. Spec 2026-12-12 section 12 item 1(b).' -m 'Gate 1 / factor path: live premarket only. The backtest runner builds its gate context for its own loop session and is unchanged; tests/backtest/test_golden.py passes unmodified. Live factor entries become possible after holidays, and on Mondays once the session-aware freshness fix lands.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 2: Session-aware bar freshness (spec §12 1a, §7 freshness row)

**Files:**
- Modify `src/squeeze_hunter/ingest/freshness.py`:
  - module docstring `:1-8` (bars are judged in sessions);
  - import `previous_session`, `nyse_holidays_dt64` and `NY`;
  - add `dataset_session_lag` after `dataset_age_days` (`:82-87`).
- Modify `src/squeeze_hunter/config.py:119-126`: the `DataCfg` comment and field.
- Modify `config/settings.example.yml:80-87`.
- Modify `src/squeeze_hunter/runtime.py`:
  - `:26` (import);
  - `:34-39` (import `previous_session`);
  - `_data_freshness_problems` at `:441-461`.
- Modify `tests/ingest/test_freshness.py`, `tests/test_config_strict.py` and `tests/runtime/test_premarket_sessions.py`.

**Interfaces:**
- Consumes `previous_session` (Task 1).
- Produces `freshness.dataset_session_lag(root: Path, dataset: str, now: datetime) -> int | None`.
- Produces `DataCfg.bars_max_lag_sessions: int = Field(default=0, ge=0)`.
- Removes `DataCfg.bars_max_age_days`. With the strict section, a custom YAML that still has the old key now fails to load. The default `--config` is `config/settings.example.yml` (`cli.py:128`), which this task updates.
- `RuntimeContext._data_freshness_problems(now, *, critical_only=False) -> list[str]`: the signature is unchanged.

**The rule (pinned):**
- `newest = as_of.astimezone(UTC).date()`, where `as_of` comes from the bars freshness stamp.
- `expected = previous_session(now.astimezone(NY).date())`.
- `lag` = the number of NYSE sessions `s` with `newest < s <= expected`, or 0 when `newest >= expected`. For example: `max(0, int(np.busday_count(newest + 1 day, expected + 1 day, holidays=nyse_holidays_dt64())))`.
- Bars are a problem when `lag is None`. Message: `"bars: never ingested (max lag {n} sessions)"`.
- Bars are also a problem when `lag > bars_max_lag_sessions`. Message: `f"bars: {lag} session(s) behind {expected.isoformat()} (max {n})"`.
- Short interest and earnings keep using `dataset_age_days` against their day budgets.

**Why the default is 0:** `build_gate_context` needs each ticker's bar for exactly the previous session. With a lag of 1 or more, the gate would pass and every candidate would then be rejected without an alert. Compared with the old rule:
- Lag 0 is always fresh now. Under the old rule a Monday (3.33 d) and a Tuesday after a Monday holiday (4.33 d) counted as stale.
- Lag ≥ 1 is always stale now. Under the old rule mid-week lag 1 (2.33 d) counted as fresh.

`nightly_scan` (22:00 ET on day T) uses the same rule, so it requires the T−1 bar and not T's. It only warns, and the next premarket catches a missing T bar.

- [ ] **Step 1: Write the failing tests.**

`tests/ingest/test_freshness.py`:

```python
@pytest.mark.parametrize(("newest", "now", "lag"), [
    (datetime(2026, 12, 4, 5, tzinfo=UTC), datetime(2026, 12, 7, 13, tzinfo=UTC), 0),    # Mon, Fri bar (3.33 wall days)
    (datetime(2026, 11, 25, 5, tzinfo=UTC), datetime(2026, 11, 27, 13, tzinfo=UTC), 0),  # after Thanksgiving
    (datetime(2026, 12, 4, tzinfo=UTC), datetime(2026, 12, 7, 13, tzinfo=UTC), 0),       # UTC-midnight stamp
    (datetime(2026, 6, 5, 4, tzinfo=UTC), datetime(2026, 6, 8, 12, tzinfo=UTC), 0),      # EDT stamp
    (datetime(2026, 12, 7, 5, tzinfo=UTC), datetime(2026, 12, 8, 3, tzinfo=UTC), 0),     # Mon 22:00 ET scan
    (datetime(2026, 12, 7, 5, tzinfo=UTC), datetime(2026, 12, 9, 13, tzinfo=UTC), 1),    # Wed, Tue bar missing
    (datetime(2026, 12, 3, 5, tzinfo=UTC), datetime(2026, 12, 7, 13, tzinfo=UTC), 1),    # Mon, Fri bar missing
    (datetime(2026, 11, 25, 5, tzinfo=UTC), datetime(2026, 11, 30, 13, tzinfo=UTC), 1),  # half day 11-27 counts
])
def test_dataset_session_lag_counts_nyse_sessions(tmp_path, newest, now, lag) -> None:
    record_freshness(tmp_path, "bars", as_of=newest, rows=1, now=newest)
    assert dataset_session_lag(tmp_path, "bars", now) == lag
    assert dataset_session_lag(tmp_path, "earnings", now) is None
```

`tests/test_config_strict.py`:

```python
def test_bar_freshness_is_measured_in_sessions() -> None:
    yaml_path = Path(__file__).resolve().parents[1] / "config" / "settings.example.yml"
    assert load_settings(yaml_path).data.bars_max_lag_sessions == 0 == Settings().data.bars_max_lag_sessions
    with pytest.raises(ValidationError):
        Settings.model_validate({"data": {"bars_max_age_days": 3}})
    with pytest.raises(ValidationError):
        Settings.model_validate({"data": {"bars_max_lag_sessions": -1}})
```

`tests/runtime/test_premarket_sessions.py`:

```python
async def test_premarket_plans_entries_on_monday(tmp_path):
    rc = await _rc(tmp_path, through=date(2026, 12, 4))
    await rc.premarket_verify(now=_et(date(2026, 12, 7), 8))
    assert [p.ticker for p in rc.planned_entries] == ["GME"]
    rc.alerts._send_telegram.assert_not_awaited()

async def test_premarket_refuses_bars_one_session_behind_midweek(tmp_path):
    rc = await _rc(tmp_path, through=date(2026, 12, 7))
    await rc.premarket_verify(now=_et(date(2026, 12, 9), 8))
    assert rc.planned_entries == []
    rc.alerts._send_telegram.assert_awaited_once()
    assert "bars: 1 session(s) behind 2026-12-08" in rc.alerts._send_telegram.await_args.args[0]
```

- [ ] **Step 2: Run and expect FAIL.** Expected failures:
  - `ImportError` for `dataset_session_lag`.
  - The config test fails: `bars_max_lag_sessions` does not exist yet, and the old key still loads.
  - The Monday test fails: it is refused with alert text `bars: 3.3d old (max 3d)`.
  - The mid-week test fails: no alert is sent (2.3 d counts as fresh), even though `planned_entries == []`.

  The existing tests in `tests/runtime/test_freshness_gate.py` must keep passing unchanged: 9 days old is lag 6, so it is stale; 14 h old is lag 0, so it is fresh.

- [ ] **Step 3: Implement the rule above.** `_data_freshness_problems` keeps its `critical_only` filtering and its loop over `short_interest` and `earnings`. Only the bars entry switches to `dataset_session_lag`. Replace the YAML line `bars_max_age_days: 3` with `bars_max_lag_sessions: 0`, plus a one-line comment: "NYSE sessions the newest bar may trail the previous session; 0 = the previous session's bar must be on disk by premarket".

- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/ingest/test_freshness.py tests/test_config_strict.py tests/runtime/test_premarket_sessions.py tests/runtime/test_freshness_gate.py -q`, then the fast suite.

- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/ingest/freshness.py src/squeeze_hunter/config.py config/settings.example.yml src/squeeze_hunter/runtime.py tests/ingest/test_freshness.py tests/test_config_strict.py tests/runtime/test_premarket_sessions.py
git commit -m 'fix(runtime): Measure bar freshness in NYSE sessions, not wall-clock days' -m 'The premarket freshness gate compared the newest bar with now in wall-clock days against data.bars_max_age_days: 3. Monday 08:00 ET minus the Friday bar stamp is 3.33 days, so automatic entries were refused and a HIGH data-stale alert was sent every Monday and after a Monday holiday. Bars are now judged by how many NYSE sessions the newest bar trails previous_session(today ET), and data.bars_max_age_days is replaced by data.bars_max_lag_sessions: 0. Mid-week, bars one session behind now refuse entries with an alert instead of passing the gate and being rejected silently as insufficient_liquidity. A custom YAML that still sets bars_max_age_days fails to load. Spec 2026-12-12 section 12 item 1(a).' -m 'Gate 1 / factor path: runtime only. The backtest runner never reads freshness stamps or data.bars_*, the example YAML still loads for the golden test, and tests/backtest/test_golden.py passes unmodified. Short interest and earnings budgets stay in days.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 3: `premarket_verify` no-ops on non-trading days (spec §12 item 2, §5)

**Files:**
- Modify `src/squeeze_hunter/runtime.py:742-769` (`premarket_verify`).
- Modify `tests/runtime/test_premarket_sessions.py`.

**Interfaces:**
- Consumes `is_trading_day` and `NY` (already imported at `runtime.py:34-39`).
- Produces this behaviour: the first statement block of `premarket_verify` computes `et_day = now.astimezone(NY).date()`. If `not is_trading_day(et_day)`, it:
  1. sets `self.planned_entries = []`;
  2. logs `premarket_verify_skipped_non_trading_day` with `date=et_day.isoformat()`;
  3. calls `self._persist()`;
  4. returns before the `auto_enter` check, the freshness gate and `plan`.

  Clearing matters because `planned_entries` are persisted and restored, and `tick` is holiday-blind by design (R3.2, `trading_calendar.is_regular_session`). Phase 2's slot-based `premarket_verify` must keep this guard first.

- [ ] **Step 1: Write the failing tests.**

```python
_XMAS = date(2026, 12, 25)  # Friday, NYSE closed; 12-24 is a session

async def test_premarket_verify_noops_on_a_midweek_holiday(tmp_path):
    rc = await _rc(tmp_path, through=date(2026, 12, 24))
    await rc.premarket_verify(now=_et(_XMAS, 8))
    assert rc.planned_entries == []
    await rc.tick(now=_et(_XMAS, 9, 36))
    assert rc.lifecycle_state.positions == {}
    assert rc.pending_buys.open() == []
    rc.alerts._send_telegram.assert_not_awaited()

async def test_holiday_premarket_drops_a_plan_restored_from_the_snapshot(tmp_path):
    rc = await _rc(tmp_path, through=date(2026, 12, 24))
    rc.planned_entries = [EntryDecision("GME", 99.0, "CAR", True, None, 700.0)]  # as _restore would
    await rc.premarket_verify(now=_et(_XMAS, 8))
    assert rc.planned_entries == []
    await rc.tick(now=_et(_XMAS, 9, 36))
    assert rc.lifecycle_state.positions == {}
```

- [ ] **Step 2: Run and expect FAIL.** Today `premarket_verify` plans GME on 12-25: the 12-24 bar exists, and the data is fresh under the old and the new rule. The 09:36 tick then buys it in the simulator, as `test_auto_enter_plans_then_fills_after_the_open_window` shows, so `positions` contains GME. A naive fix that returns without clearing would still fail the second test.

- [ ] **Step 3: Implement** the guard exactly as described under Interfaces.

- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/runtime/test_premarket_sessions.py -q`, then the fast suite.

- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/runtime.py tests/runtime/test_premarket_sessions.py
git commit -m 'fix(runtime): Plan no entries on non-trading days' -m 'premarket_verify did not check is_trading_day, and the intraday tick is holiday-blind by design, so on a mid-week holiday such as Friday 2026-12-25 entries were planned at 08:00 and buy orders submitted at 09:35 against a closed market. premarket_verify now clears any planned entries, including a plan restored from the snapshot, persists and returns on a non-trading ET date. Spec 2026-12-12 section 12 item 2.' -m 'Gate 1 / factor path: runtime only. The backtest loops over NYSE sessions and never calls premarket_verify; tests/backtest/test_golden.py passes unmodified.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 4: Non-finite values fail the pre-trade gates (spec §12 item 3, §6.2)

**Files:**
- Modify `src/squeeze_hunter/risk/gates.py`: `:1-7` (`import math`) and `:60-65` (head of `evaluate_gates`).
- Modify `src/squeeze_hunter/execution/decisions.py`: `:17-23` (`import math`) and `:221-227` (head of the row loop).
- Modify `tests/risk/test_gates.py` and `tests/execution/test_decisions.py`.

**Interfaces:**
- Produces these checks at the head of `evaluate_gates`, in this order, before the existing checks (which stay unchanged):
  1. `invalid_equity`: `not math.isfinite(state.equity_usd)`.
  2. The existing `equity_nonpositive` check.
  3. `invalid_exposure`: `not math.isfinite(state.gross_exposure_pct)`.
  4. `invalid_score`: `not math.isfinite(p.score)`.
  5. `invalid_size`: `not math.isfinite(p.target_position_usd) or p.target_position_usd <= 0`.
- Produces this check in `propose_entries`: the first check in the row loop, before `daily_new_position_cap`. A row whose `score` is not finite becomes `EntryDecision(ticker, score, setup, False, "invalid_score", 0.0)`.
- Phase 2's contract relies on the name `invalid_score`. Phase 2 adds `invalid_size_cap` and `invalid_setup`; do not add them here.
- The signatures of `evaluate_gates` and `propose_entries` are unchanged.

- [ ] **Step 1: Write the failing tests.**

`tests/risk/test_gates.py`:

```python
NAN, INF = float("nan"), float("inf")

@pytest.mark.parametrize(("proposal_kw", "state_kw", "reason"), [
    ({"score": NAN}, {}, "invalid_score"),
    ({"score": INF}, {}, "invalid_score"),
    ({"size": NAN}, {}, "invalid_size"),
    ({"size": INF}, {}, "invalid_size"),
    ({"size": 0.0}, {}, "invalid_size"),
    ({"size": -5_000.0}, {}, "invalid_size"),
    ({}, {"equity_usd": NAN}, "invalid_equity"),
    ({}, {"equity_usd": INF}, "invalid_equity"),
    ({}, {"gross_exposure_pct": NAN}, "invalid_exposure"),
])
def test_nonfinite_inputs_do_not_pass_the_gates(proposal_kw, state_kw, reason) -> None:
    res = evaluate_gates(_proposal(**proposal_kw), _ctx(), dataclasses.replace(_state(), **state_kw),
                         score_threshold=8.0)
    assert (res.accepted, res.reason, res.adjusted_size_usd) == (False, reason, None)
```

`tests/execution/test_decisions.py`:

```python
def test_nan_score_does_not_pass_propose_entries() -> None:
    state = PortfolioState(equity_usd=100_000, cash_usd=100_000, gross_exposure_pct=0.0)
    out = propose_entries(
        _ranked(("GME", float("nan"), "CAR"), ("AMC", float("inf"), "CAR")),
        state, _ctx(), Settings(), score_threshold=8.0,
        stats_for_setup=lambda s: SetupStats(0, 0, None),
    )
    assert [(d.ticker, d.accepted, d.reason, d.size_usd) for d in out] == [
        ("GME", False, "invalid_score", 0.0),
        ("AMC", False, "invalid_score", 0.0),
    ]
```

- [ ] **Step 2: Run and expect FAIL.** Today:
  - NaN and +inf scores, NaN size, zero or negative size, and NaN or inf equity are all accepted.
  - NaN gross exposure is accepted.
  - Inf size is rejected, but as `position_cap_exceeded` rather than `invalid_size`.
  - In `propose_entries`, both rows are accepted.

- [ ] **Step 3: Implement** the checks listed under Interfaces.

- [ ] **Step 4: Run and expect PASS.**
  - `uv run pytest tests/risk/test_gates.py::test_nonfinite_inputs_do_not_pass_the_gates tests/execution/test_decisions.py::test_nan_score_does_not_pass_propose_entries -q`
  - The fast suite.
  - `uv run pytest tests/backtest/test_golden.py -q`, which must pass with no file changed.

- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/risk/gates.py src/squeeze_hunter/execution/decisions.py tests/risk/test_gates.py tests/execution/test_decisions.py
git commit -m 'fix(risk): Reject non-finite score, size and equity before the pre-trade gates' -m 'NaN compares false against every threshold, so a NaN score, size or equity passed every gate and could be accepted with a NaN size. propose_entries now rejects a row with a non-finite score as invalid_score before any other check. evaluate_gates first rejects non-finite equity (invalid_equity) or gross exposure (invalid_exposure), a non-finite score (invalid_score) and a non-finite or non-positive size (invalid_size). Spec 2026-12-12 section 12 item 3 and section 6.2.' -m 'Gate 1 / factor path: shared core, no decision changes. Factor scores are finite by construction (cross_sectional_z maps NaN and Inf to 0 and clips at 3, combine multiplies by finite YAML weights), Kelly targets reach evaluate_gates only when positive, and simulator equity is finite and positive. tests/backtest/test_golden.py passes unmodified.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

### Task 5: Killswitch evaluation and persist in a `finally` (spec §12 item 4, §9)

**Files:**
- Modify `src/squeeze_hunter/runtime.py:313-439` (`_tick_body`). Extract `:422-438` into a new method.
- Create `tests/runtime/test_tick_killswitch_finally.py`.

**Interfaces:**
- Consumes `KillswitchController.evaluate`, `PortfolioTelemetry.to_killswitch_inputs`, `_notify`, `_persist` and `manage_positions` (imported at `runtime.py:22`, which is the patch target in the test).
- Produces `RuntimeContext._evaluate_killswitch(self, now: datetime) -> None` (private). Its body is lines `:422-438` verbatim: evaluate, log the trip with a HIGH `_notify`, or log the clear.

**Structure (decided):** on the success path the statements run in today's order; the only addition is the two `finally` blocks.

```python
positions_before = set(self.lifecycle_state.positions)
try:
    await self.entries.settle_pending(now)
    await self.entries.execute_planned(now, kill_active=self.kill_switch_active)
    try:
        await manage_positions(self.lifecycle_state, self.broker, now)
    finally:
        for exited in positions_before - set(self.lifecycle_state.positions):
            self.telemetry.clear_position(exited)
    ...  # health, reconcile, marks, equity, gauges: today's :337-420, unchanged
finally:
    await self._evaluate_killswitch(now)
    self._persist()
```

There is no `except`, so the exception still reaches `tick_safe`. Record one accepted consequence in the `_tick_body` docstring. The broker heartbeat is recorded after `manage_positions`. So if `manage_positions` raises on every tick for `broker_outage_max_seconds` (300 s), the killswitch trips as `broker_outage` and sends a HIGH alert. In that state, stops are not running for the positions after the failing one, so blocking new entries is the conservative outcome. A single failing tick (60 s) does not trip it.

- [ ] **Step 1: Write the failing tests.**

The fixture follows `tests/runtime/test_persistence_and_reconcile._rc`: `_seed` cache, `SimulatorBroker(initial_cash=100_000.0, cost_model=StockCostModel())`, and `JsonStateStore`.

```python
_IN_SESSION = datetime(2026, 5, 14, 14, 0, tzinfo=UTC)  # Thu 10:00 ET

async def test_killswitch_evaluates_and_persists_when_manage_positions_raises(tmp_path):
    store = JsonStateStore(tmp_path / "state.json")
    rc = ...  # mode="sim", broker=SimulatorBroker(...), state_store=store; await rc.setup()
    rc.alerts = AlertSender(telegram_bot_token="t", telegram_chat_id="c", slack_webhook_url=None)
    rc.alerts._send_telegram = AsyncMock()
    rc.lifecycle_state.positions["GME"] = new_position_meta(
        ticker="GME", qty=100, entry_price=18.0, score=9.0, setup_type="CAR")
    rc.telemetry.record_equity(datetime(2026, 5, 8, 20, tzinfo=UTC), 100_000.0)
    rc.telemetry.record_equity(datetime(2026, 5, 13, 20, tzinfo=UTC), 85_000.0)  # -15% > 10% kill
    rc.broker.fetch_quote = AsyncMock(side_effect=TypeError("malformed quote"))  # not transient
    assert await rc.tick_safe(now=_IN_SESSION) is False
    assert rc.kill_switch_active and rc._kill_reason == "monthly_drawdown"
    snap = store.load()
    assert snap["killswitch"]["active"] is True
    assert snap["killswitch"]["reason"] == "monthly_drawdown"
    rc.alerts._send_telegram.assert_awaited_once()
    assert "killswitch tripped: monthly_drawdown" in rc.alerts._send_telegram.await_args.args[0]
    assert rc._tick_in_progress is False

async def test_tick_exception_clears_marks_of_positions_exited_before_it(tmp_path):
    rc = ...  # sim, no store; await rc.setup()
    rc.lifecycle_state.positions["AMC"] = new_position_meta(
        ticker="AMC", qty=10, entry_price=10.0, score=9.0, setup_type="GME")
    rc.telemetry.record_position("AMC", 10.0, 7.0)  # -30%, past gap_through_stop_max -0.25

    async def exit_amc_then_raise(state, broker, now):
        state.positions.pop("AMC")
        raise TypeError("malformed meta on the next ticker")

    with patch("squeeze_hunter.runtime.manage_positions", exit_amc_then_raise):
        assert await rc.tick_safe(now=_IN_SESSION) is False
    assert "AMC" not in rc.telemetry.position_marks
    assert rc.kill_switch_active is False
```

`setup()` stamps the heartbeat and quote freshness at the real wall clock, which is later than `_IN_SESSION`. So the outage and data-stale arms read 0, and only the arm under test can trip.

- [ ] **Step 2: Run and expect FAIL.** In the first test the killswitch is never evaluated (`kill_switch_active is False`) and the snapshot still shows it inactive. In the second, `"AMC"` is still in `position_marks`.

- [ ] **Step 3: Implement** the structure above.

- [ ] **Step 4: Run and expect PASS.** Run `uv run pytest tests/runtime/test_tick_killswitch_finally.py tests/runtime/test_tick_safe.py -q`, then the fast suite.

- [ ] **Step 5: Commit.**

```bash
git add src/squeeze_hunter/runtime.py tests/runtime/test_tick_killswitch_finally.py
git commit -m 'fix(runtime): Evaluate the killswitch and persist state even when a tick raises' -m 'An exception inside manage_positions (one malformed position, a broker contract error) aborted _tick_body before killswitch evaluation and _persist, so every arm and the cooldown froze for as long as the error repeated and nothing was saved. The killswitch step and the snapshot now run in a finally, and the exception still propagates to tick_safe. Marks of positions that exited earlier in the same tick are cleared in an inner finally so the gap-through-stop arm never reads them. Spec 2026-12-12 section 9 and section 12 item 4.' -m 'Gate 1 / factor path: runtime only. The backtest runner evaluates its own killswitch once per session and is unchanged; tests/backtest/test_golden.py passes unmodified.' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

- [ ] **Phase exit:** `uv run pytest -q` (full suite, including `tests/backtest/test_golden.py`) is green, and `git status` shows `tests/backtest/golden/expected.json` unmodified.

---

## Findings outside this phase (flagged, not fixed)

- **`trading_calendar.next_session` overshoots for non-session input.** It uses `roll="forward"` with an offset of +1, so a weekend or holiday input returns the second session after it (Sat 2025-01-04 gives Tue 2025-01-07, while its docstring says "first session strictly after"). Its only caller, `backtest/metrics.captured_events`, passes the 8 YAML validation-event dates, which are all sessions, so Gate 1 is unaffected today. Fixing it is a Gate 1-relevant change, so it would need its own commit.
- **The bars freshness stamp is the newest bar over all tickers** (`ingest/eod.py:116-130`). A single stale ticker is still caught only by `build_gate_context`, as a silent `insufficient_liquidity`. Unchanged in Phase 1.

## Self-review

| Spec / index requirement | Task |
| --- | --- |
| §12 1(b): `last_session` = calendar day − 1 (`entries.py:78`); `trading_calendar.previous_session` (index P1 contract) | Task 1 |
| §12 1(a), §7 freshness row: session-aware bar freshness; tests with default settings and exchange-midnight stamps for a Monday and Fri 2026-11-27 | Task 2 (Monday), Task 1 (2026-11-27) |
| §12 item 2, §5 intro: `premarket_verify` no-ops on non-trading days (Fri 2026-12-25) | Task 3 |
| §12 item 3, §6.2: `propose_entries` rejects non-finite scores (`invalid_score`) for every row; `evaluate_gates` rejects non-finite size or equity | Task 4 |
| §12 item 4, §9: killswitch evaluation and persist in a `finally` | Task 5 |
| §12: separate commits, named regression tests, Gate 1 impact stated | every task's Step 5 |
| §12 and index: the factor path's golden summary is unchanged | Global Constraints; golden run in Task 4 and at phase exit |

**Not placed in Phase 1:**
- §12 item 5 (persisted per-source plan slots that replace `last_candidates`) belongs to Phase 2 by the index's design.
- §6.2's `invalid_size_cap` and `invalid_setup` reasons for agent rows also belong to Phase 2.
- The golden decision-log test is added in Phase 2.
