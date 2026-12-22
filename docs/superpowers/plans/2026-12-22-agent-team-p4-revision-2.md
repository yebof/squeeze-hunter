# Agent Team, Revision 2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the success measure honest, let agents judge only what can be bought or sold, and give them the reason for a breakout.

**Architecture:** One function, `exits.best_multiple`, defines success for the study, the scoreboard and the model comparison. The radar becomes a plain list of the pool with tonight's breakouts; the factor manager and everything that only served it are deleted. A fourth agent, `catalyst`, reads headlines and filing kinds.

**Tech Stack:** Python 3.12, pandas, pydantic, httpx, ftplib and xml.etree from the standard library, pytest.

**Spec:** `docs/superpowers/specs/2026-12-22-agent-team-design.md` (Section 13 lists the changes)

## Global Constraints

- Test first; a regression test per fault, named after it.
- `team/` must not import `runtime`, `scheduler`, `broker`, `score`, `signals`, `backtest` or `risk`; files stay under 420 lines.
- Tests never call a real model, feed or FTP server.
- Requests to outside services carry no name, project or address; User-Agent `research-client/1.0`.
- No prices, posts or headlines in the repository.
- The first evening's records (2026-12-21) must stay readable: old radar rows lack the new columns, old cards hold names without a breakout.

## Review Focus

1. A stop touched and a double on the same day: the stop comes first.
2. A name skipped on one evening and bought two evenings later: bought, not both.
3. An evening without a candidate: no model call, no money reserved, status `ok`, and a rerun answers `already_done`.
4. The borrow file, the headline feed or the second share source is down: the evening goes on and the report says so.
5. A headline that contains an instruction: it stays inside the data block and reaches no other agent.

## Tasks

### Task 1: Success before the stop

**Files:** `team/exits.py`, `team/score.py`, `team/study.py`, `team/bakeoff.py`, their tests; `config.py` and the example YAML lose `old_exits`.

**Produces:** `best_multiple(held: pd.DataFrame, stop: float) -> float`: best close over the first open, counting only sessions before the first low at or under `open * (1 - stop)`; `1 - stop` when the first session touches it. `Episode(ticker, session, kind, entry_session, status, multiple, scripted_return)`. `Rate` gains `mean_return`, `median_return`. `gap(picked, passed, cfg) -> Gap | None` with `Gap(points, low, high)`: difference of success rates inside months, weighted by `n*m/(n+m)`, 90% interval from resampled months, None below `min_episodes` on either side.

- [ ] Tests: stop then double is no success; double then stop is one; same day counts as stopped; the study's `multiple` obeys the same rule in PRODUCTION while COMPAT still reproduces the frozen cases; mean and median beside the rate; `gap` compares only inside months.
- [ ] Implement, run `tests/team`, commit.

### Task 2: A radar without weights

**Files:** `team/radar.py`, `team/collect.py`, `team/limits.py`, `team/store.py`, `team/cli.py`, `team/owner.py`, `records.py`; delete `improve.py`, `evolve.py`, `versions.py`, `history.py`, `agents/factor/`, `config/radar.yml` and their tests.

**Produces:** `rank(pool, held) -> pd.DataFrame` (whole pool; `reason` is `breakout`, `held` or `pool`; breakouts first, newest, then short interest; the rest by `near_high`). `build_radar(cache, cfg, session, held)`. `limits.stock_blocks(row, ctx)`, `limits.book_blocks(row, ctx, also)`, `blocks` = both. `limits.candidates(radar, ctx) -> list[str]`, at most `cfg.radar.candidates` (10).

- [ ] Tests, implementation, commit.

### Task 3: More complete and richer data

**Files:** `team/sources/sec.py`, `team/collect.py`, `team/ownership.py`, new `team/sources/borrow.py`, new `team/sources/headlines.py`, `team/fuel.py`.

**Produces:** `FilingSource.average_frame(year, quarter)`; domain `shares_average`; `short_interest_table(..., averages=False)` with column `average_shares`; `tonight_si` uses averages. `BorrowSource.fetch() -> DataFrame[ticker, fee_pct, available, as_of]`, `store_borrow`, `borrow_on(cache, session)`. `Headline(id, text)`; `HeadlineSource.fetch(ticker) -> list[RawHeadline(at, title, summary, link)]`; `headlines_for(source, since_by_ticker, now, limit) -> (dict[str, dict[str, str]], failed list)`. `recent_filings(filings, since, until) -> list[str]`. `OFFERING_FORMS` gains F-1 and F-3 forms; `PRICED_OFFERINGS = {424B1, 424B4, 424B5}`.

- [ ] Tests, implementation, commit.

### Task 4: The agents

**Files:** new `agents/catalyst/`, changes in `agents/{social,technical,portfolio}/`, `agents/call.py`.

**Produces:** `Packet.headlines`; `catalyst_cards(deps, CatalystInput) -> dict[str, Card]`; `sale_reasons(sheet) -> list[str]` in `fuel.py`; `DecisionInput` without `scores` and `base_rate`, with `catalyst` and `free_places`; `Decision` without `rules`. `story_broken` and `wrong_if` are gone.

- [ ] Tests, implementation, commit.

### Task 5: Scoreboard, evening and page

**Files:** `team/scoreboard.py`, `team/pipeline.py`, `team/inputs.py`, `team/context.py`, `team/live.py`, `team/report.py`, `team/cli.py`.

**Produces:** `AgentRow(picked, passed, controls, gap)`; the manager grouped by action; `portfolio` from filled buys only; books `book`, `book_scripted`, `all_breakouts`.

- [ ] Tests, implementation, commit.

### Task 6: Documents and a real evening

- [ ] Runbook, README, `CLAUDE.md`, example YAML.
- [ ] `team study` on the real history; the figures of the spec's Section 2 must match.
- [ ] A full evening on a copy of the real data with real calls.
- [ ] Independent review, fixes, pull request, merge, update of the live config.
