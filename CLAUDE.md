# CLAUDE.md — project-level guidance for Claude Code

This is a **production-bound quantitative trading system**. Bugs cost real money.
Treat correctness as a hard constraint, never a target.

## Design principles (load-bearing)

These were established during brainstorming and have governed every fix in the
codebase. They override Claude's defaults when they conflict.

1. **Conservative bias.** Smaller Kelly fractions, tighter stops, lower position
   caps, fewer concurrent positions. When choosing between two parameters,
   prefer the more conservative one unless backtest evidence says otherwise.
2. **Few high-quality data sources.** Reddit and X for discovery, the existing
   market-data providers (Yahoo, FINRA, Finnhub, IBKR) for analysis. No
   placeholder sources or factors that depend on paid data we don't have.
3. **Agents decide, scripts constrain.** LLM agents do the analysis and the
   trading decisions; everything after the bound plan (propose_entries, gates,
   stops, killswitch, orders, reconciliation) is simple, deterministic and
   tested, and no agent can bypass it.
4. **Same code path for backtest / paper / live.** Divergence is a bug — the
   `IBroker` and `DataProvider` Protocols exist precisely to enforce this.
5. **One config file (`config/settings.example.yml`) for all tuning.** No
   scattered constants in code.

## Style

- Write **TDD-style fixes**: write the failing test first, run it, then
  implement, then run it again. The fix-then-write-test order has caught
  fewer bugs in this codebase historically.
- Each bug fix gets a **regression test** named after the bug or its review
  finding (e.g., `test_lifecycle_skips_position_when_quote_is_zero` for I2).
- **Don't catch `Exception` broadly.** Catch the specific exceptions you expect
  to handle (`ConnectionError`, `TimeoutError`, `OSError` for transient broker
  errors). Programming errors (`AttributeError`, `NotImplementedError`,
  `TypeError`) MUST propagate up to `tick_safe` so they appear in structured
  logs.
- **Time:** internal timestamps are UTC. Display layers convert to ET. Backtest
  loops over **trading days** (`pd.bdate_range`), not calendar days.
- **Async:** never block the event loop with synchronous I/O. Wrap PRAW /
  yfinance / `_ib.disconnect()` etc. in `asyncio.to_thread`.
- **Pre-commit hooks must pass without `--no-verify`.** ruff, ruff-format, and
  ty run on every commit; pytest runs on pre-push. Fix the underlying issue
  rather than skipping.

## Areas with known subtleties

- **`signals/normalize.cross_sectional_z`** — drops NaN/Inf before computing
  mean/std so a single bad ticker doesn't pollute the universe.
- **`backtest/runner.py` daily loop** — uses `pd.bdate_range` (trading days),
  not `+= timedelta(days=1)` (calendar days). The 21-day time stop counts
  trading days. Don't change this without re-reading the C7 commit.
- **Kelly priors** — per-setup-type via `kelly_priors_for_setup`. CAR is
  (0.25, 3.5), GME is (0.15, 8.0), Mixed is (0.20, 5.5). All produce positive
  raw Kelly. Don't fall back to fixed (0.20, 2.0) — that's negative and
  bypasses the model.
- **Killswitch telemetry** — the 5 inputs come from `PortfolioTelemetry`,
  populated by `RuntimeContext.tick`. Never feed all-zero inputs to
  `evaluate_killswitch` (that disables the safety layer).
- **`f1_si_pct`** — depends on `si_pct_float` being merged from a Yahoo float
  lookup at INGEST time (see `ingest/backfill_finra.py`). The signal returns 0
  for tickers with `si_pct_float <= 0`, so old parquet data without the merge
  produces a dead factor. Re-run ingest after pulling the C5 fix.
- **`f5_call_oi_velocity`** — reads the 5-trading-day-prior chain via
  `provider.fetch_option_chain_at`. If you don't have an options-chain ingest
  job (Phase 4), the signal returns 0 in backtest. That's accepted.
- **Agent decision layer** (`agents/`, `decision/`, `budget/`, `records.py`;
  spec `docs/superpowers/specs/2026-12-12-agent-decision-layer-design.md`).
  Agent scores are convictions in [0, 1]; factor scores are around 8.
  `meta["source"]` decides who may rescore or act on a position; never cross
  them. Every ET session ends with exactly one terminal plan record, including
  `not_run` and `failed:interrupted`. Premarket trades only
  `plan_slots[decision.source]` for the previous session, and agent rows only
  with a recheck stamp (fail closed). Shadow mode (`agents.enabled` with
  `decision.source: factor`) records only and gets a copy of the book. The
  `budget/` partitions are the only spend truth. Tests never call a real LLM
  or social API (`FakeLLMClient`, `ScriptedSource`).

- **Agent team** (`team/`; spec `docs/superpowers/specs/2026-12-22-agent-team-design.md`,
  runbook `docs/runbooks/agent-team.md`). The successor of `agents/`, with its
  own data root `data/team/` and no broker. Success is a close at 2x the entry
  within 126 sessions, before the stock trades 30% below it; never a short-term
  move, and never shown without the return. Agents judge only breakouts that pass
  every rule about the stock itself (also when the book is full or buying is paused)
  and holdings with a sale reason a script confirmed; apart from the weekly reviewer
  they are not called otherwise. Each runs one short tool loop through
  `team/agents/call.py` (the reviewer one call without tools) and may cite only its
  packet. A script draws the technical card. How they think
  is fixed (spec `2026-12-22-agent-reasoning-design.md`): steps before conclusions,
  numbers only from `team/desk.py` through tools, one rule in `team/method.py`; an
  agent may be stricter than the script, never looser. Prompts name limits as
  `limits.*`, never as numbers, also those of exits, sales and success; learning
  can change only `team.method`. Missed winners are followed with what stopped them
  (`misses.py`); a lesson or a looser limit comes in only through `learning.py`.
  The portfolio manager is scored by what it wanted to buy and skipped. The second
  share source (`shares_average`) is for live use only, never for the study. Hard
  limits are in `team/limits.py`, exits in `team/exits.py` (shared by study, book and
  score; "same code path" means this here). The book is replayed from stored
  orders and current bars, so never store prices of a position. An episode
  counts only after its 126 sessions. `team/` must not import `runtime`,
  `scheduler`, `broker`, `score`, `signals`, `backtest` or `risk`. Never commit
  prices or real posts.

## Phase status

- The factor path was backtested on 2026-12-21: 0 trades in 8 years. It is not
  developed further.
- The IBKR paths (`paper`, `live`, `emergency-flatten`) have open safety
  problems and must not be connected to any account.
- The agent team (`team/`) is the active line of work. It has no broker.

## Files I don't want regenerated

- `docs/superpowers/specs/2026-05-10-squeeze-hunter-design.md` is the source
  of truth for design decisions. Edit, don't replace.
- `docs/superpowers/plans/*.md` are historical implementation plans. Keep
  intact.

## When asked to add features

- Follow the plan structure: design → spec update → implementation plan →
  TDD fixes. Don't skip stages.
- New factors go in `signals/`, exposed via `compute_all_factors` and weighted
  in `config/settings.example.yml`. Don't put them inline in `score/combiner.py`.
- New data sources implement `DataProvider`. Don't extend an existing provider
  to do double duty.

## When asked to change risk parameters

- Change `config/settings.example.yml` first. Re-run backtest. Then propagate
  the same value into `risk/kelly.py` / `risk/gates.py` defaults if the YAML
  override is meant to be permanent.
- Document the change rationale in the commit message.
