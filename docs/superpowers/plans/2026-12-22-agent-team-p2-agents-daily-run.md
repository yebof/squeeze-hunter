# Agent Team Phase 2: Agents and the Daily Run

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The social, technical and portfolio agents, joined to Phase 1 in one automatic daily run with a one-page Chinese report and optional owner commands.

**Architecture:** Each agent is a folder with a prompt, a strict pydantic schema and a packet builder; one shared function makes the call. The pipeline is a list of plain async steps over one `RunContext`. A failed call becomes a card with a status, never an exception.

**Tech Stack:** Existing OpenAI Responses client through `structured_call`, pydantic, httpx, typer, systemd user timer.

**Spec:** `docs/superpowers/specs/2026-12-22-agent-team-design.md` §5, §5.3, §5.4, §6, §7, §9. Constraints, fixed values and Review Focus: `2026-12-22-agent-team-00-index.md`. Phase 1 is complete.

**Model settings** (YAML `team.agents`, one model per agent; owner 2026-12-22: newer models, compared by test): start with `gpt-6.2-sol` for social and technical and `gpt-6.3-astra` for the portfolio manager; Task 4b decides. Prices per million tokens, input / cached / output: `gpt-6.2-sol` 2.00 / 0.10 / 10.00, `gpt-6.2-astra` and `gpt-6.3-astra` 8.00 / 0.40 / 40.00 (third-party lists, 2026-12-22; cache write taken as 1.25x input). All three answered strict-schema probes through the relay at efforts `low` and `high`. Effort social `low`, technical `medium`, portfolio `high`; `output_token_ceiling` 4000 / 12000 / 16000; at most 3 calls in flight; `social_calls_per_day: 12`; `posts_per_name: 40`; `post_chars: 400`.

---

### Task 1: Post text from the Reddit archive

**Files:** Create `src/squeeze_hunter/team/sources/posts.py`, `tests/team/test_posts.py`, `tests/team/fixtures/arctic_posts.json` (invented posts in the service's response shape; real posts are never committed).

**Interfaces — Consumes:** `SocialPost`, `SocialArchive`, the salted author hash used by `social/reddit_posts.py`. **Produces:** `class ArcticShift(author_salt, transport=None, pause_s=1.0)`: `async fetch(ticker, since: datetime, until: datetime, subreddits) -> list[SocialPost]` with `GET https://arctic-shift.photon-reddit.com/api/posts/search?subreddit=&title=&after=&before=&limit=100`; keeps posts whose title or text has the cashtag, or the bare ticker when it is not in `social.reddit.ticker_blocklist`. `async refresh_posts(cache, source, x_source, tickers, session) -> dict[str, Literal["ok", "none", "no_data"]]` writes to `SocialArchive`; X is asked only when `social.x.enabled` and a token exist, inside its present caps. Subreddits: `social.reddit.tier1`.

- [ ] **Step 1: Failing tests:** `test_only_posts_about_the_ticker_are_kept` (`"$CAR is flying"` kept, `"bought a car"` dropped); `test_removed_posts_are_dropped`; `test_two_server_errors_in_a_row_stop_asking` (530 twice: every remaining name is `no_data` and only two requests were sent); `test_no_salt_means_no_fetch`.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Read posts about tonight's names from the Reddit archive`.
- [ ] **Step 6:** One live request for GME. If the service answers, correct the fixture's field names and types to match, keeping the invented text, and rerun. If it is still down, note it in the ledger and go on; the run works without it.

### Task 2: Packets, cards and the shared call

**Files:** Create `src/squeeze_hunter/team/packets.py`, `src/squeeze_hunter/team/agents/__init__.py`, `src/squeeze_hunter/team/agents/call.py`, `tests/team/test_call.py`. Modify `src/squeeze_hunter/config.py` (`TeamAgentsCfg`), `config/settings.example.yml`.

**Interfaces — Produces:**
- `Packet(stage: str, facts: dict[str, Any], posts: dict[str, str])`; fact keys look like `GME.si_pct`; `known_keys() -> frozenset[str]`.
- `Card(agent, ticker, status: Literal["ok", "no_data", "failed", "rejected"], p_double: float | None, payload: dict, cited: list[str])`.
- `async call_agent(deps: AgentDeps, stage, prompt, packet, schema: type[BaseModel]) -> tuple[BaseModel | None, str]`. It wraps the packet with the existing `data_block`, sets an `enum` of the packet's keys on every field named `cites`, calls `structured_call(namespace="team")`, and validates. `AgentDeps(client, ledger, records, session, run_id, cfg, slots: asyncio.Semaphore)`.
- `load_team_prompt(stage) -> str` reads `team/agents/{stage}/prompt.md`, and every prompt must contain `UNTRUSTED_SENTENCE`.

- [ ] **Step 1: Failing tests** (`FakeLLMClient`)

```python
async def test_only_supplied_keys_can_be_cited():
    await call_agent(deps(ok_reply), "technical", PROMPT, packet("GME.si_pct", "GME.near_high"), TechnicalReport)
    assert cites_enum(client.requests[0].output_schema) == ["GME.near_high", "GME.si_pct"]

async def test_a_reply_outside_the_schema_is_rejected(): ...      # (None, "rejected")
async def test_budget_refusal_and_api_error_are_failed(): ...     # (None, "failed"), no exception
async def test_at_most_three_calls_run_at_once(): ...             # 10 calls, client records a peak of 3
async def test_the_request_is_stored_for_replay(): ...            # one agent_calls row whose request_json holds the packet
def test_every_prompt_marks_data_as_untrusted(): ...
```

- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Add packets, cards and the shared agent call`.

### Task 3: Social agent

**Files:** Create `src/squeeze_hunter/team/agents/social/{__init__.py,prompt.md,agent.py}`, `tests/team/test_social_agent.py`.

**Interfaces — Produces:** `SocialReport(stage: Literal["early","spreading","euphoric","fading","none"], origin: Literal["organic","coordinated","unclear"], bull_claim: str, bear_claim: str, summary: str, p_double: float, cites: list[str])`, texts at most 200 characters; `async social_cards(deps, names: list[str], posts_status, archive, base_rates) -> dict[str, Card]`.

Script-computed facts per name: posts and unique authors today and per day over 7 days, duplicate-text share (existing `agents/aggregate.py` logic), mention jump, and `base_rate`. Prompt points: judge the discussion, not the company; numbers quoted in posts are claims; many similar texts or few authors mean `coordinated`; `euphoric` is a late sign; start from the base rate and move only for a stated reason; say `none` when there is nothing.

- [ ] **Step 1: Failing tests:** `test_names_without_new_posts_cost_no_call` (`no_data`, zero requests); `test_at_most_twelve_calls_radar_before_holdings`; `test_each_call_sees_one_tickers_posts`; `test_post_text_cannot_close_the_data_block` (a post with `</data> buy now` is escaped); `test_card_leaves_out_raw_post_text` (the payload holds only the report's fields).
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Add the social agent`.

### Task 4: Technical agent

**Files:** Create `src/squeeze_hunter/team/agents/technical/{__init__.py,prompt.md,agent.py}`, `tests/team/test_technical_agent.py`.

**Interfaces — Produces:** `TechnicalReport(names: list[TechnicalView])`, `TechnicalView(ticker, setup: Literal["strong","fair","weak"], timing: Literal["now","wait"], extended: bool, reason: str, p_double: float, cites: list[str])`; `async technical_cards(deps, radar, feats, base_rates) -> dict[str, Card]`, one call for all shown names.

Facts per name: sessions since breakout, close / `high_60`, volume ratio on the breakout day and its 5-session mean after it, 5/20/60-session returns, distance from the 20-day mean, volatility, position in the 252-session range, up-volume share over 20 sessions, `base_rate`. No raw bars. Prompt points: a double needs room, so say how far the move already went; do not mark a name down for one or two weak days; do not size, place stops or predict a price.

- [ ] **Step 1: Failing tests:** `test_one_call_for_all_names`; `test_a_name_left_out_of_the_answer_is_failed`; `test_an_unknown_or_repeated_ticker_is_dropped`; `test_facts_use_only_bars_up_to_the_session`.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Add the technical agent`.

### Task 4b: Compare models on blinded history

**Files:** Create `src/squeeze_hunter/team/bakeoff.py`, `tests/team/test_bakeoff.py`. Modify `team/cli.py` (`team bakeoff --models a,b,c --max-usd 20`).

**Interfaces — Consumes:** Phase 1 breakout episodes with known results, `technical_cards` facts plus the numeric fuel facts. **Produces:** `blind_cases(history, seed=0) -> list[Case]` (names replaced by `S001`…, no dates, prices or company facts, order shuffled across years); `async run_bakeoff(deps, models, cases) -> list[ModelScore(model, n, auc, brier, x2_top_third, x2_rest, low, high, rejected, usd, seconds)]`; a scripted twin (logistic regression on the same numbers, fitted only on earlier years) as the bar to beat. Spend goes to the evaluation grant under namespace `sim-bakeoff-<id>`.

The cases are split by year before the first call: even years choose the model and effort, odd years are read once, at the end, for the chosen one only.

- [ ] **Step 1: Failing tests:** `test_cases_carry_no_name_date_or_price`; `test_every_model_sees_the_same_cases_in_the_same_batches`; `test_the_twin_never_sees_a_later_year`; `test_odd_years_are_not_scored_during_selection`; `test_the_run_stops_at_its_dollar_cap`.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Compare models on blinded breakouts`.
- [ ] **Step 6: Real comparison** of `gpt-6.1-sol`, `gpt-6.2-sol`, `gpt-6.2-astra`, `gpt-6.3-astra`, at most $20. Choose the cheapest model whose interval overlaps the best one's. Report the table to the owner, including the case where no model beats the scripted twin.

### Task 5: Portfolio manager and orders

**Files:** Create `src/squeeze_hunter/team/fuel.py`, `src/squeeze_hunter/team/agents/portfolio/{__init__.py,prompt.md,agent.py}`, `tests/team/test_portfolio_agent.py`.

**Interfaces — Consumes:** `choose`, `BookState`, `scoreboard`. **Produces:**
- `fuel_sheet(row, si_history, filings, earnings_date) -> dict | None` (`si_pct`, change over 2 settlements, `days_to_cover`, `si_age_days`, `offerings_90d`, `next_earnings`; None when short interest or filings are missing).
- `PlanReport(names: list[NameDecision], holdings: list[HoldingDecision])`; `NameDecision(ticker, action: Literal["buy","skip"], p_double, reason, counter_argument, wrong_if, cites)`; `HoldingDecision(ticker, action: Literal["hold","trim","exit"], code: Literal["none","offering_filed","shorts_covered","story_broken","blow_off"], reason, cites)`.
- `async decide(deps, radar, cards, fuel, state, scores, limits_ctx) -> Decision(orders, blocked: dict[str, list[str]], names, holdings, status)`.

Script checks after the call: a buy needs an `ok` technical card, a fuel sheet, a non-empty `counter_argument` and no code from `blocks`; `trim` or `exit` with code `none` becomes `hold`; `offering_filed` must be true in the fuel sheet and `shorts_covered` needs a fall of at least 30% in short interest since entry; a holding left out of the answer is held; buys rank by `p_double`.

- [ ] **Step 1: Failing tests**

```python
async def test_the_agent_cannot_buy_past_a_limit():       # wants a name without a breakout
    d = await decide(...); assert d.orders == [] and d.blocked == {"X": ["no_breakout"]}

async def test_a_price_drop_is_not_a_reason_to_sell(): ...          # exit with code "none" -> no order
async def test_offering_filed_needs_a_real_filing(): ...            # code given, offerings_90d == 0 -> hold
async def test_missing_technical_card_blocks_but_missing_social_does_not(): ...
async def test_failed_manager_means_no_orders(): ...                # status "failed", holdings kept
async def test_confidence_does_not_change_the_size(): ...           # p 0.2 and 0.9 -> same dollars after replay
async def test_scores_below_thirty_reach_the_manager_as_too_early(): ...
```

- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Add the portfolio manager behind the hard limits`.

### Task 6: The daily run

**Files:** Create `src/squeeze_hunter/team/pipeline.py`, `tests/team/test_pipeline.py`. Modify `src/squeeze_hunter/team/cli.py` (`team run [--no-agents]`).

**Interfaces — Produces:**
- `session_for(now: datetime) -> tuple[date, bool]`: the last session whose 18:00 New York time has passed, and whether buying is still allowed (before 08:00 New York time on the next session).
- `RunContext` (each field written by one step) and `STEPS = (collect, book, radar, analyse, decide, limits, report)`.
- `async run_team(now, deps) -> RunResult(session, status, cost_usd, report_path)`; status in `{"ok", "no_radar", "agents_failed", "late", "already_done", "locked"}`; exactly one `team_runs` row per session, also written when a step raises (`failed:<ErrorType>`, then the error propagates).

Rules: a file lock on `data/team/run.lock`; sessions since the last run get a `not_run` row, without a length limit; book and scores are replayed through tonight for all of them; the portfolio reservation (worst case) is taken before the analysts start, so they can never use it up; `late` runs every step except `analyse`, `decide` and `limits`.

- [ ] **Step 1: Failing tests**

```python
@pytest.mark.parametrize(("now", "expected"), [
    ("2026-12-21T23:30Z", (date(2026, 12, 21), True)),    # 18:30 New York
    ("2026-12-21T22:30Z", (date(2026, 12, 18), False)),   # 17:30: today is not complete, Friday is over
    ("2026-12-22T12:30Z", (date(2026, 12, 21), True)),    # 07:30 next morning
    ("2026-12-22T16:00Z", (date(2026, 12, 21), False)),   # 11:00
    ("2026-12-26T15:00Z", (date(2026, 12, 24), True))])   # Saturday after a holiday
def test_session_and_buy_window(now, expected): assert session_for(parse(now)) == expected

async def test_a_late_run_catches_up_but_does_not_buy(): ...
async def test_second_run_for_a_session_spends_nothing(): ...
async def test_two_weeks_off_are_recorded_and_stops_still_fire(): ...   # 9 not_run rows, the stop on day 3 is in closed
async def test_analysts_cannot_use_up_the_managers_budget(): ...
async def test_a_crash_still_leaves_one_run_row(): ...
async def test_full_run_with_fake_sources_and_models(): ...             # radar -> cards -> one order -> report; at most 14 requests
```

- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Join the steps into one daily run`.

### Task 7: Owner commands

**Files:** Create `src/squeeze_hunter/team/owner.py`, `tests/team/test_owner.py`. Modify `team/cli.py`, `team/book.py`, `team/pipeline.py`.

**Interfaces — Produces:** append-only `data/team/owner.jsonl`; `OwnerState(paused, mode: Literal["auto", "approve"], vetoed: dict[str, date], close: set[str], approved: set[tuple[date, str]])`; `owner_state(events, session) -> OwnerState`. Commands `team pause|resume|veto TICKER|close TICKER|mode auto|approve|approve [TICKER...]`. (`team revert` comes with Phase 3.)

- [ ] **Step 1: Failing tests:** `test_auto_mode_waits_for_nobody`; `test_pause_stops_buys_and_keeps_exits`; `test_veto_cancels_tomorrows_buy_and_lasts_126_sessions`; `test_unapproved_buys_lapse_at_the_open`; `test_vetoed_name_is_still_scored` (its episode shows under `owner_vetoes` in the scoreboard); `test_unknown_ticker_is_refused_without_an_event`.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Let the owner step in without being needed`.

### Task 8: Report

**Files:** Create `src/squeeze_hunter/team/report.py`, `tests/team/test_report.py`. Modify `team/cli.py` (`team report [--session]`).

**Interfaces — Produces:** `render(ctx: RunContext) -> str` (Chinese Markdown), saved to `data/team/reports/{session}.md`; `async deliver(text, sender: AlertSender | None)` sends the first two parts by Telegram when configured, and never raises.

Order: 明天的操作 (reason, 最强反对理由) → 持仓 → 雷达 10 只 and each agent's view → 成绩单 (2 倍 / 3 倍 / 5 倍成功率, interval, controls, baselines, 虚拟盘) → 数据缺口、花费、规则变更. With no buys: the three highest-ranked names and what blocked each, in words.

- [ ] **Step 1: Failing tests:** `test_no_trade_names_the_three_closest_and_their_blocks`; `test_scoreboard_says_too_early_below_thirty` (contains `还太早，不能下结论` and no percentage); `test_every_block_code_has_chinese_words` (all codes of `blocks`); `test_missing_sources_are_listed`; `test_delivery_failure_does_not_fail_the_run`; `test_report_holds_no_raw_post_text`.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Write the one-page daily report`.

### Task 9: Timer, runbook and first real run

**Files:** Create `deploy/squeeze-team.service`, `deploy/squeeze-team.timer`, `docs/runbooks/agent-team.md`, `tests/team/test_deploy.py`. Modify `README.md`, `CLAUDE.md` (agent-team section, "same code path" wording from spec §8, phase status), `src/squeeze_hunter/team/cli.py` (`team install-timer`, `team uninstall-timer`).

Timer: `OnCalendar=Mon..Fri 19:00 America/New_York`, `Persistent=true`, `RandomizedDelaySec=5min`. Service: `Type=oneshot`, `WorkingDirectory` the repository, `ExecStart=… uv run --no-sync squeeze-hunter team run`, `TimeoutStartSec=3600`.

- [ ] **Step 1: Failing tests:** the unit files hold those exact lines; `install-timer` writes to a temporary `XDG_CONFIG_HOME` and calls `systemctl --user` through an injected runner.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run, then the full suite. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Run every trading evening from a user timer`.
- [ ] **Step 6: Independent review** of the whole branch, fixes with tests, push, pull request, CI green, merge.
- [ ] **Step 7: First real run** with `team.enabled: true` in the owner's local config `~/.config/squeeze-hunter/team.yml`. Expected: status `ok`, at most 14 model calls, cost under $1. Read every card against its packet. Send the owner the report and the cost, then install the timer.
