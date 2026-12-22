# Agent Team — Implementation Plan Index

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement the phase plans task-by-task, in phase order. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A fully automatic daily run in which four LLM agents pick heavily shorted breakouts that may double within 126 sessions, on a paper book, with every judgement scored.

**Architecture:** A new package `squeeze_hunter/team/` beside the old code, with its own data root `data/team/`. Scripts collect data, rank the market, enforce limits, replay the paper book and keep score; agents make single structured calls through the existing `structured_call`. The paper book and the scoreboard are recomputed from stored orders and split-adjusted bars, so no position state needs split repair.

**Tech Stack:** Python 3.12 (uv), pydantic v2, pandas / pyarrow through `ParquetCache`, httpx, yfinance, the existing OpenAI Responses client, typer, systemd user timer, pytest.

**Spec:** `docs/superpowers/specs/2026-12-22-agent-team-design.md` (approved 2026-12-22)

| # | Plan | Delivers | Model spend |
| --- | --- | --- | --- |
| 1 | `2026-12-22-agent-team-p1-data-radar-score.md` | Sources, radar, limits, paper book, scoreboard, baselines, study reproduction, `team collect` | none |
| 2 | `2026-12-22-agent-team-p2-agents-daily-run.md` | Social, technical and portfolio agents, model comparison, daily run, report, owner commands, timer | about $1 a day; model comparison at most $20 once, from the evaluation grant |
| 3 | `2026-12-22-agent-team-p3-factor-manager.md` | Factor manager, trial ledger, automatic adoption and rollback | one call a month |
| 4 | written later | Deleting the old code, after 20 clean sessions and after asking the owner. `llm/tool_loop.py` imports `agents.evidence`, `agents.tools` and `agents.prompts`, so those move first | none |

## Global Constraints

Every task includes these.

- Branch `feat/agent-team` from `main`. The repository is public: before each push scan the diff for the key value, the relay host, `sk-` patterns and the owner's e-mail. `data/team/`, price data and real posts are never committed.
- Commits pass pre-commit without `--no-verify` and end with `Co-Authored-By: Claude Code <noreply@anthropic.com>` and `Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7`.
- Test first; watch it fail; then code. After each task run `uv run pytest -p no:warnings -o addopts="" -q`; it stays green. Tests under `tests/team/` never use the network, a real key or the wall clock.
- The old code keeps its behaviour. Only the shared files named in Phase 1 Task 1 and Phase 2 Task 2 change.
- Catch only `DATA_FETCH_ERRORS` (`data/providers/errors.py`) around a source, and return `no_data`. Programming errors propagate.
- Every tunable is in `config/settings.example.yml` under `team:` or in `config/radar.yml`; both are strict. Code defaults spend nothing.
- Sessions are New York trading dates (`datetime.date`); timestamps are UTC. No synchronous I/O on the event loop.
- Files stay under about 400 lines. No module in `team/` imports `runtime`, `scheduler`, `broker`, `score`, `signals`, `backtest` or `risk`.

**Values fixed by the spec**

| Topic | Value |
| --- | --- |
| Success | close ≥ 2x entry open within 126 sessions, entry day included; also 3x, 5x |
| Pool | short interest ≥ 10% of shares; as-traded close ≥ $2; 20-day median dollar volume ≥ $2M |
| Breakout | close > highest close of the prior 60 sessions, volume ≥ 3x prior 20-day mean, short interest ≥ 15%; valid for 5 sessions |
| Short interest | usable 8 business days after settlement, stale after 50 calendar days |
| Buy blocks | no breakout in 5 sessions; short interest < 15%; stale data; offering filing in 10 sessions; not traded today; 4 open positions with the same 2-digit SIC; no technical card or fuel sheet |
| Size | 2% of equity, 15 positions, 3 new a day, 1% round-trip cost, no fill if the open is > 15% above the decision close |
| Exits | −30% stop; 40% trail once the peak close is > 50% above entry; 126 sessions |
| Old exits, scored beside them | −12% stop; 20% trail once the peak is above entry; 21 sessions |
| Drawdown pause | 20% below the high-water mark: 20 sessions without buys, then the mark restarts at current equity |
| Radar | 10 names: breakouts first, 2 heat places, rest by score `si_shares` 3, `volume_ratio` 1, `near_high` 1; top 50 stored |
| Scoreboard | an episode counts only after 126 full sessions; "too early to judge" below 30 |
| Budget | $3 a session, $60 a month, at most 12 social calls a day |

## Review Focus

Conditions the spec implies that are most likely to bite, each with a test in the owning task.

1. **Yahoo throttles or returns part of the pool.** Names without fresh bars are left out of tonight's radar and listed in the report; a held name is frozen, not sold. P1 Task 5 (`test_partial_fetch_keeps_old_bars_and_lists_the_missing`), P1 Task 9 (`test_missing_bars_freeze_a_holding`).
2. **A split between entry and today.** Entry price, stop, peak and episode result stay correct because they are read from re-adjusted bars. P1 Task 5 (`test_a_split_triggers_a_full_refetch`), P1 Task 9 (`test_replay_is_unchanged_by_a_split`).
3. **The machine wakes at 11:00 New York time and the timer fires late.** Data, book and scores catch up; no buy is made for the missed session. P2 Task 6 (`test_a_late_run_catches_up_but_does_not_buy`).
4. **Two runs at once, or a second run the same day.** The second stops before spending anything. P2 Task 6 (`test_second_run_for_a_session_spends_nothing`).
5. **Early winners.** A stock that doubled in week one does not lift the success rate until its 126 sessions are over. P1 Task 11 (`test_early_winner_is_running_not_counted`).
