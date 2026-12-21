# Agent Team Phase 3: Factor Manager

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Once a month an agent proposes one change to the radar; scripts test it, adopt it, and roll it back if it does worse, with nobody in the loop.

**Architecture:** Radar versions are numbered files that are never edited. A trial ledger records each proposal before its test. One pure function decides adoption, another one confirms or rolls back.

**Tech Stack:** pandas, numpy, scipy, the shared `call_agent`.

**Spec:** `docs/superpowers/specs/2026-12-22-agent-team-design.md` §5.6, §6. Constraints: `2026-12-22-agent-team-00-index.md`. Phases 1 and 2 are complete.

---

### Task 1: Radar versions and the trial ledger

**Files:** Create `src/squeeze_hunter/team/versions.py`, `tests/team/test_versions.py`. Modify `team/pipeline.py` (reads the active version), `team/cli.py` (`team revert`).

**Interfaces — Produces:** `data/team/radar/v{n}.yml` (v1 is copied from `config/radar.yml` on first use) and append-only `data/team/trials.jsonl` with events `proposed`, `tested`, `adopted`, `confirmed`, `rolled_back`, `owner_reverted`; `Versions(root)`: `active() -> RadarCfg`, `on_trial() -> RadarCfg | None`, `propose(cfg, hypothesis) -> int`, `record(event, version, detail)`, `trials_since(day) -> int`, `queued() -> list[int]`.

- [ ] **Step 1: Failing tests:** `test_a_proposal_is_on_disk_before_its_test`; `test_only_one_version_is_on_trial`; `test_revert_returns_to_the_last_confirmed_version`; `test_a_version_file_is_never_rewritten` (`FileExistsError`); `test_a_repeated_proposal_still_counts_as_a_trial`.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS. **Step 5:** Commit `feat(team): Version the radar and log every trial`.

### Task 2: The test

**Files:** Create `src/squeeze_hunter/team/improve.py`, `tests/team/test_improve.py`.

**Interfaces — Consumes:** Phase 1 history from `team backfill`, `pool_on`, `rank`, `episodes`. **Produces:** `history_test(old: RadarCfg, new: RadarCfg, cache, cfg, trials_12m: int, seed=0) -> TestResult(passed, years_better, years, p_value, alpha, x2_old, x2_new, n_old, n_new)`.

Method: replay the pool on the last session of every week since 2018; take each version's top 10 by score (no heat places, no forced breakouts); build 126-session episodes; compare 2x rates inside each month. Pass needs a better rate in at least two thirds of the years with data and `p < 0.05 / max(1, trials_12m)`, one-sided, from 5,000 permutations of the version label within months.

- [ ] **Step 1: Failing tests** (synthetic history of 9 years, 200 names)

```python
def test_a_column_that_predicts_doubles_passes(): assert history_test(V1, with_weight("momentum_20", 3), good_world(), CFG, 1).passed
def test_noise_passes_at_most_as_often_as_alpha_allows():
    assert sum(history_test(V1, V2, noise_world(seed=s), CFG, 1).passed for s in range(40)) <= 5
def test_more_trials_make_the_bar_higher(): assert history_test(V1, V2, w, CFG, 10).alpha == pytest.approx(0.005)
def test_one_lucky_year_is_not_enough(): ...        # large gain in 2020 only -> passed False
def test_the_test_never_reads_a_bar_after_the_episode_window(): ...
```

- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS. **Step 5:** Commit `feat(team): Test radar changes on history with a rising bar`.

### Task 3: Adoption and rollback

**Files:** Modify `team/improve.py`, `team/score.py` (a row per radar version), `tests/team/test_improve.py`.

**Interfaces — Produces:** `next_action(versions, results, scores) -> Literal["adopt", "wait", "confirm", "roll_back", "none"]`. The previous version keeps ranking in the background each night and both lists are stored, so both collect episodes over the same period.

- [ ] **Step 1: Failing tests:** `test_a_passed_change_is_adopted_without_asking`; `test_in_approve_mode_it_waits_for_the_owner`; `test_nothing_else_is_adopted_during_a_trial`; `test_rollback_after_thirty_counted_episodes_each_when_worse`; `test_twenty_nine_episodes_decide_nothing`; `test_equal_rates_confirm_the_new_version`.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS. **Step 5:** Commit `feat(team): Adopt and roll back radar versions automatically`.

### Task 4: The agent and the monthly step

**Files:** Create `src/squeeze_hunter/team/agents/factor/{__init__.py,prompt.md,agent.py}`, `tests/team/test_factor_agent.py`. Modify `team/pipeline.py` (step `improve` on the first run of a month), `team/report.py`.

**Interfaces — Produces:** `Proposal(change: Literal["none", "weight"], column: RadarColumn | None, new_weight: float | None, hypothesis: str, cites: list[str])`, weights 0 to 5; `async propose_change(deps, scoreboard, column_report, trials) -> Proposal | None`. `column_report` is a script table: per column, the 2x rate by quintile and by year, over history up to 12 months ago and separately since then. Effort `high`, ceiling 8,000 tokens.

In v1 a change is one column's weight. Thresholds of the pool and the breakout are hard limits, so they are not offered.

- [ ] **Step 1: Failing tests:** `test_runs_once_a_month_even_after_missed_days`; `test_no_change_is_a_valid_answer`; `test_a_proposal_cannot_name_an_unknown_column_or_a_limit`; `test_failure_leaves_the_radar_alone`; `test_report_shows_the_change_its_test_and_how_to_undo_it`.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run, then the full suite. Expected: PASS. **Step 5:** Commit `feat(team): Add the monthly factor manager`.
- [ ] **Step 6:** Independent review of the branch, fixes with tests, pull request, CI green, merge. Run the step once by hand (`team improve --dry-run`) and send the owner the proposal and its test.
