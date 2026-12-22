# Agent Team Phase 1: Data, Radar, Paper Book, Score

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Everything the agents stand on, with no model call: market-wide short interest, a nightly radar, buy limits, a paper book, and a scoreboard that reproduces the base-rate study.

**Architecture:** Thin source clients write raw tables to `ParquetCache(root=settings.team.data_root)`. Pure functions turn those tables into a pool, features, a radar, fills and scores. Only the sources and `collect.py` do I/O.

**Tech Stack:** pandas, httpx, yfinance, typer, pytest.

**Spec:** `docs/superpowers/specs/2026-12-22-agent-team-design.md` §2, §5.1, §5.2, §5.4, §5.5. Constraints, fixed values and Review Focus: `2026-12-22-agent-team-00-index.md`.

**Tables** (`domain/partition`): `short_interest/{settlement}`, `shares/{YYYYQn}`, `companies/all`, `filings/{ticker}`, `bars/{ticker}`, `heat/{session}`.

**Shared test helper** (Task 5 creates it): `tests/team/helpers.py::make_bars(closes, *, opens=None, lows=None, volumes=None, splits=None, start=date(2024, 1, 2)) -> pd.DataFrame`, one row per NYSE session, lows and opens defaulting to the close, volume to 1,000,000.

---

### Task 1: Configuration, namespace and record kinds

**Files:** Modify `src/squeeze_hunter/config.py`, `config/settings.example.yml`, `src/squeeze_hunter/budget/ledger.py:116,267`, `src/squeeze_hunter/records.py:27`, `.gitignore`. Create `src/squeeze_hunter/team/__init__.py`, `tests/team/__init__.py`, `tests/team/test_config.py`. Modify `tests/conftest.py` (`_OFFLINE_DIRS` gains `"team"`).

**Interfaces — Produces:**
- `TeamCfg` as `Settings.team`: `enabled: bool = False`, `data_root: str = "data/team"`, `start_equity: float = 100_000`, `pool: TeamPoolCfg(min_si_pct=0.10, min_price=2.0, min_dollar_volume=2e6)`, `breakout: TeamBreakoutCfg(min_si_pct=0.15, high_sessions=60, volume_multiple=3.0, valid_sessions=5)`, `short_interest: (publish_lag_bdays=8, max_age_days=50)`, `book: TeamBookCfg(position_weight=0.02, max_positions=15, max_new_per_day=3, max_per_industry=4, cost_round_trip=0.01, max_gap_up=0.15, drawdown_pause=0.20, pause_sessions=20)`, `exits: TeamExitCfg(stop=0.30, trail=0.40, trail_arm=0.50, max_sessions=126)`, `old_exits: TeamExitCfg(stop=0.12, trail=0.20, trail_arm=0.0, max_sessions=21)`, `offering_block_sessions: int = 10`, `score: (horizon=126, min_episodes=30, controls=3)`, `usd_per_session: float = 0.0`, `usd_per_month: float = 0.0` (YAML: 3 and 60).
- `Settings.team_budget() -> BudgetCfg`: `budget` with the two caps replaced by the team's.
- Namespace `team`; record kinds `team_radar`, `team_cards`, `team_decisions`, `team_orders`, `team_exits`, `team_runs`.

- [ ] **Step 1: Failing tests**

```python
def test_team_is_off_and_spends_nothing_by_default():
    s = Settings()
    assert (s.team.enabled, s.team.usd_per_session, s.team.usd_per_month) == (False, 0.0, 0.0)

def test_example_yaml_pins_the_approved_values():
    t = load_settings(REPO / "config/settings.example.yml").team
    assert (t.pool.min_si_pct, t.breakout.min_si_pct, t.breakout.volume_multiple) == (0.10, 0.15, 3.0)
    assert (t.book.position_weight, t.book.max_positions, t.book.max_new_per_day) == (0.02, 15, 3)
    assert (t.exits.stop, t.exits.trail, t.exits.trail_arm, t.exits.max_sessions) == (0.30, 0.40, 0.50, 126)
    assert (t.usd_per_session, t.usd_per_month) == (3, 60)

async def test_team_spend_uses_the_caps_not_the_evaluation_grant(tmp_path):
    cfg = settings_with_team().team_budget()          # grant 300, team caps 3 / 60
    ledger = BudgetLedger(tmp_path, cfg, clock=lambda: NOW)
    kw = dict(kind="llm", namespace="team", session=D, stage="pm")
    assert await ledger.reserve(**kw, usd=2.0) is not None
    assert await ledger.reserve(**kw, usd=1.5) is None        # 3.50 > 3
    assert ledger.grant_remaining() == 300

def test_team_data_is_git_ignored():
    assert "data/team/" in (REPO / ".gitignore").read_text().splitlines()
```

- [ ] **Step 2:** Run `uv run pytest tests/team/test_config.py -q`. Expected: FAIL, `Settings` has no `team`.
- [ ] **Step 3:** Add the models and YAML; `NAMESPACE_RE = ^(live|team|sim-…)$`; in `reserve`, replace `evaluation = namespace != "live"` with `evaluation = namespace.startswith("sim-")`; add the record kinds and the ignore line.
- [ ] **Step 4:** Run the new tests, then `tests/budget tests/test_records.py tests/test_config_strict.py`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Add team settings, namespace and record kinds`.

### Task 2: Whole-market short interest from FINRA

**Files:** Create `src/squeeze_hunter/team/sources/__init__.py`, `src/squeeze_hunter/team/sources/finra.py`, `tests/team/test_finra.py`.

**Interfaces — Produces:**
- `settlement_candidates(first: date, last: date) -> list[date]`: per month the 15th and the last calendar day, each moved back with `session_on_or_before`.
- `class FinraMarket(transport=None, page_size=5000)`: `async settlement(self, day: date) -> pd.DataFrame` with columns `ticker, name, market, si_shares, adv, days_to_cover, settlement`; same endpoint and headers as `data/providers/finra_api.py`, filtered on `settlementDate`, paged by `offset`, `OTC` rows dropped, `days_to_cover >= 999` stored as NaN.
- `async refresh_short_interest(cache, source, today, first=date(2018, 1, 1)) -> list[date]`: fetches candidates not on disk whose settlement is at least 8 business days old; an empty answer writes nothing and is retried next run.
- `usable_settlement(settlements: list[date], session: date, cfg) -> date | None`: newest settlement with `busday_offset(settlement, 8) <= session` (NYSE holidays) and age ≤ 50 days.

- [ ] **Step 1: Failing tests** (httpx `MockTransport`)

```python
def test_candidates_move_back_to_a_trading_day():
    assert settlement_candidates(date(2026, 11, 1), date(2026, 11, 30)) == [date(2026, 11, 13), date(2026, 11, 30)]

async def test_settlement_reads_every_page_and_drops_otc():      # pages of 2, 2, 1 rows; one OTC
    df = await FinraMarket(transport=pages, page_size=2).settlement(date(2026, 11, 30))
    assert (len(df), pages.offsets) == (4, [0, 2, 4])

async def test_missing_days_to_cover_marker_is_not_a_number():   # FINRA sends 999.99
    assert math.isnan((await one_row(days_to_cover=999.99)).days_to_cover.iloc[0])

def test_short_interest_is_invisible_before_publication():
    s = [date(2026, 10, 30), date(2026, 11, 13)]
    assert usable_settlement(s, date(2026, 11, 24), CFG) == date(2026, 10, 30)
    assert usable_settlement(s, date(2026, 11, 25), CFG) == date(2026, 11, 13)
    assert usable_settlement(s, date(2027, 1, 15), CFG) is None      # stale
```

- [ ] **Step 2:** Run. Expected: FAIL, module missing. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Fetch whole-market short interest by settlement date`.

### Task 3: SEC share counts, company directory and filings

**Files:** Create `src/squeeze_hunter/team/sources/sec.py`, `tests/team/test_sec.py`, `tests/team/fixtures/sec_submissions_gme.json` (trimmed to 12 filings).

**Interfaces — Produces:**
- `class SecClient(transport=None, min_interval_s=0.2, sleep=asyncio.sleep)`; User-Agent from `SEC_USER_AGENT`, default `research-client/1.0`; only `data.sec.gov` (the `www.sec.gov` ticker list answers 403). `async frame(year, quarter) -> pd.DataFrame[cik, name, end, shares]`; `async submissions(cik) -> Submissions(cik, name, tickers, exchanges, sic, filings)` with `filings: pd.DataFrame[form, filed, accepted, items]`.
- `async refresh_shares(cache, client, today) -> list[str]`: every quarter since 2017Q1 once, the newest three every run.
- `async refresh_companies(cache, client, today, max_requests=1500) -> int`: one `submissions` call per CIK of the newest three frames that is unknown or older than 90 days; the directory therefore fills over a few runs.
- `async refresh_filings(cache, client, tickers) -> list[str]` (returns failures).
- `OFFERING_FORMS = {"S-1", "S-1/A", "S-3", "S-3/A", "S-3ASR", "424B1", "424B2", "424B3", "424B4", "424B5"}`; `DELISTING_FORMS = {"25", "25-NSE"}`; `last_offering(filings, session) -> date | None`; `delisted_on(filings, exchanges) -> date | None` (a delisting form **and** no exchange left, since issuers also file Form 25 for single securities).

- [ ] **Step 1: Failing tests**

```python
async def test_submissions_carry_ticker_industry_and_forms():
    s = await client(fixture).submissions(1326380)
    assert (s.tickers, s.sic, "424B5" in set(s.filings.form)) == (["GME"], 5734, True)

def test_a_filing_accepted_after_the_session_close_is_not_visible():
    f = filings(("424B5", "2026-12-15T21:30:00Z"))        # 16:30 New York
    assert last_offering(f, date(2026, 12, 14)) is None
    assert last_offering(f, date(2026, 12, 15)) == date(2026, 12, 15)   # the run starts after 18:00

def test_form_25_for_a_still_listed_company_is_not_a_delisting():
    f = filings(("25-NSE", "2026-12-10T15:00:00Z"))
    assert delisted_on(f, ["NYSE"]) is None
    assert delisted_on(f, [None]) == date(2026, 12, 10)

async def test_requests_are_spaced(): assert recorded_sleeps == [0.2, 0.2]
```

- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Read share counts, industries and filings from the SEC`.

### Task 4: Short interest as a share of shares outstanding

**Files:** Create `src/squeeze_hunter/team/ownership.py`, `tests/team/test_ownership.py`.

**Interfaces — Consumes:** Task 2 and 3 tables. **Produces:**
- `normalise_name(raw: str) -> str` (rules of `/home/yebo/squeeze-study/match.py`: upper case, legal suffixes, share-class words and punctuation removed).
- `si_table(si: pd.DataFrame, shares: pd.DataFrame, companies: pd.DataFrame, splits: Mapping[str, list[tuple[date, float]]], *, share_lag_days: int = 5) -> pd.DataFrame[ticker, cik, sic, settlement, si_shares, si_pct, days_to_cover, adv]`.

Rules: match by ticker through `companies` first, then by unique normalised name; the share count is the newest with `end + share_lag_days <= settlement` and at most 200 days old; multiply it by every split dated after `end` and on or before the settlement; drop ratios outside (0, 1.5).

- [ ] **Step 1: Failing tests**

```python
def test_gme_january_2021_is_above_85_percent():
    t = si_table(si("GME", "2021-01-15", 61_782_730), shares(1326380, "2020-12-01", 69_746_960), GME, {})
    assert t.si_pct.iloc[0] == pytest.approx(0.886, abs=0.001)

def test_split_between_share_date_and_settlement_is_applied():     # the study's SEZL error
    t = si_table(si("SEZL", "2025-04-15", 3_600_000), shares(1, "2025-02-20", 5_600_000), SEZL, {"SEZL": [(date(2025, 3, 31), 6.0)]})
    assert t.si_pct.iloc[0] == pytest.approx(0.107, abs=0.001)

def test_a_future_share_count_is_never_used(): ...   # only count has end 2021-03-17, settlement 2021-01-15 -> no row
def test_ambiguous_names_are_not_matched(): ...      # two CIKs normalise to the same name, no ticker match -> no row
```

- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement (write the two `...` bodies as described). **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Compute point-in-time short interest per share outstanding`.

### Task 5: Bars and features

**Files:** Create `src/squeeze_hunter/team/sources/bars.py`, `src/squeeze_hunter/team/features.py`, `tests/team/helpers.py`, `tests/team/test_bars.py`, `tests/team/test_features.py`.

**Interfaces — Produces:**
- `class YahooBars(sleep=asyncio.sleep, pause_s=0.25)`: `async fetch(ticker, start: date, end: date) -> pd.DataFrame[session, open, high, low, close, volume, split]`, split-adjusted as Yahoo sends them, through `asyncio.to_thread`. On `YFRateLimitError` it waits 60, 120, then 240 s and then raises.
- `async refresh_bars(cache, source, tickers, through: date, first=date(2017, 6, 1)) -> BarReport(updated, missing, refetched)`: fetch from 10 sessions before the last stored one; if an overlapping close differs by more than 1%, refetch and replace the whole history. A third rate-limit failure stops the loop and puts all remaining names in `missing`.
- `features(bars) -> pd.DataFrame` indexed by session: `as_traded_close` (close times all later splits), `dollar_volume_20` (median), `high_60` (highest close of the 60 sessions before), `volume_ratio` (against the mean of the 20 before), `near_high` (close / `high_60`), `momentum_20`, `volatility_60` (std of daily returns), `breakout_raw` (close > `high_60` and `volume_ratio` ≥ 3).

- [ ] **Step 1: Failing tests**

```python
def test_breakout_needs_a_new_high_and_triple_volume():
    b = make_bars([10.0] * 60 + [10.5], volumes=[100] * 60 + [300])
    assert features(b).breakout_raw.iloc[-1]
    assert not features(make_bars([10.0] * 60 + [10.5], volumes=[100] * 60 + [299])).breakout_raw.iloc[-1]
    assert not features(make_bars([10.0] * 60 + [10.0], volumes=[100] * 60 + [300])).breakout_raw.iloc[-1]

def test_as_traded_close_undoes_later_splits():        # GME 2020-08-31: 1.67 adjusted, 6.68 traded
    b = make_bars([1.67, 2.0, 2.0], splits=[0, 0, 4.0])
    assert features(b).as_traded_close.tolist() == pytest.approx([6.68, 8.0, 2.0])

async def test_a_split_triggers_a_full_refetch(cache): ...            # stored closes 100, source now 25 -> refetched == ["X"], all rows 25-based
async def test_partial_fetch_keeps_old_bars_and_lists_the_missing(cache): ...  # third name rate-limited three times -> missing has it and every later name; stored rows untouched
```

- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Add bars with split repair and breakout features`.

### Task 6: Discussion heat

**Files:** Create `src/squeeze_hunter/team/sources/heat.py`, `tests/team/test_heat.py`.

**Interfaces — Produces:** `class ApeWisdom(transport=None)`: `async fetch() -> pd.DataFrame[ticker, mentions, upvotes]` over all pages of `https://apewisdom.io/api/v1.0/filter/all-stocks/page/{n}`; `store_heat(cache, session, df)`; `heat_jump(cache, session, min_mentions=20) -> pd.Series`: mentions divided by the mean of up to 30 earlier stored sessions (absent = 0, floor 1); with fewer than 5 earlier sessions it uses the source's `mentions_24h_ago`, which is therefore stored too.

- [ ] **Step 1: Failing tests:** `test_all_pages_are_read`; `test_jump_compares_with_the_names_own_average` (history 10, today 50 gives 5.0); `test_few_mentions_are_not_heat` (19 mentions is absent from the result); `test_source_down_gives_no_data` (503 returns an empty frame and the pool still gets a radar).
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Store daily discussion counts`.

### Task 7: Radar

**Files:** Create `config/radar.yml`, `src/squeeze_hunter/team/radar.py`, `tests/team/test_radar.py`.

**Interfaces — Consumes:** `si_table`, `features`, `heat_jump`. **Produces:**
- `RadarCfg` (strict): `version: int`, `weights: dict[RadarColumn, float]`, `names: 10`, `heat_places: 2`, `stored: 50`; `RadarColumn = Literal["si_shares", "si_change", "days_to_cover", "volume_ratio", "near_high", "momentum_20"]`; `load_radar(path) -> RadarCfg`.
- `pool_on(session, si, feats: Mapping[str, pd.DataFrame], cfg: TeamCfg) -> pd.DataFrame`, one row per eligible ticker with every radar column, `si_pct`, `si_age_days`, `sic`, `as_traded_close`, `volatility_60`, `breakout_session` (newest within 5 sessions, else None).
- `rank(pool, heat, held: set[str], cfg: RadarCfg) -> pd.DataFrame`: adds `score`, `reason` in `{"breakout", "heat", "score", "held", "stored"}` and `shown: bool`. Breakouts by newest, then `si_pct`; if there are more than 10, all remaining ones are still stored. Ties break by ticker.

`config/radar.yml`: version 1; weights 3 / 0 / 0 / 1 / 1 / 0 in the column order above.

- [ ] **Step 1: Failing tests**

```python
def test_breakouts_come_first_then_two_heat_places_then_score():
    r = rank(pool(30, breakouts=["B1", "B2"]), heat({"H1": 9, "H2": 5, "H3": 4}), {"OLD"}, CFG)
    assert r[r.shown].reason.value_counts().to_dict() == {"score": 6, "breakout": 2, "heat": 2, "held": 1}

def test_breakout_expires_after_five_sessions(): ...      # breakout 4 sessions ago is kept, 5 sessions ago is None
def test_a_name_without_todays_bar_is_not_in_the_pool(): ...
def test_reused_ticker_is_dropped(): ...                  # FINRA adv 2.1x the Yahoo 20-day mean before settlement -> not in pool
def test_unknown_weight_column_is_refused(): ...          # ValidationError
def test_more_than_ten_breakouts_are_all_stored(): ...
```

- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Rank the short-interest pool into a nightly radar`.

### Task 8: Exit rules

**Files:** Create `src/squeeze_hunter/team/exits.py`, `tests/team/test_exits.py`.

**Interfaces — Produces:** `ExitResult(session: date, price: float, reason: Literal["stop", "trail", "time"], sessions: int)`; `run_exit(bars: pd.DataFrame, entry: date, rules: TeamExitCfg) -> ExitResult | None` (None while open); `net_return(entry_price, exit_price, cost) -> float`.

Semantics, identical to the study's `simulate`: entry at the open; the entry day counts as session 1; the peak starts at the entry open and uses closes of earlier sessions only; level = max(stop, trail when peak > entry × (1 + arm)); if low ≤ level the fill is `min(open, level)`; after `max_sessions` the exit is that session's close.

- [ ] **Step 1: Failing tests**

```python
def test_gap_through_the_stop_fills_at_the_open():
    b = make_bars([10, 5], opens=[10, 6], lows=[10, 5])
    assert run_exit(b, b.session[0], WIDE) == ExitResult(b.session[1], 6.0, "stop", 2)

def test_trail_is_not_armed_at_exactly_plus_50_percent(): ...   # peak 15 from 10, low 8 -> still open
def test_trail_uses_the_previous_closes_not_todays(): ...       # closes 10, 20 with low 11 on day 2 -> open; day 3 low 12 -> exit at 12.0
def test_time_exit_is_the_close_of_session_126(): ...
def test_wide_and_old_rules_match_the_study_on_gme(): ...       # needs the study folder; 2020-09-01 entry: wide +27.55, old -0.13 (abs 0.01)
```

- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS. The GME test reads `/home/yebo/squeeze-study/bars.pkl` and is skipped where that file is absent: price data is not committed to this public repository.
- [ ] **Step 5:** Commit `feat(team): Add the shared exit rules`.

### Task 9: Paper book

**Files:** Create `src/squeeze_hunter/team/book.py`, `tests/team/test_book.py`.

**Interfaces — Consumes:** `run_exit`. **Produces:**
- `Order(session: date, ticker: str, action: Literal["buy", "trim", "exit"], reason: str, decision_close: float | None = None)`; `session` is the decision session, the fill is at the next session's open.
- `Holding(ticker, entry_session, entry_price, dollars, share_left, last_price, value, sessions, stop_level, frozen: bool)`; `ClosedTrade(ticker, entry_session, exit_session, reason, net_return, peak_multiple, dollars)`.
- `replay(orders, bars: Mapping[str, pd.DataFrame], cfg: TeamCfg, through: date, *, delisted: Mapping[str, date], vetoed: set[tuple[date, str]] = frozenset()) -> BookState(equity, cash, holdings, closed, skipped, high_water, paused_until, curve)`.

Rules: each buy invests 2% of equity at the previous close; half the round-trip cost is charged on each side; an open above `decision_close * 1.15` or a missing next bar skips the buy with a reason; a trim sells half and is allowed once per holding; scripted exits run before agent exits on the same day; a name with no bar for a session is frozen at its last price; a delisted name closes at half its last price.

- [ ] **Step 1: Failing tests**

```python
def test_buy_fills_at_the_next_open_with_two_percent(): ...       # equity 100_000 -> dollars 2_000, entry_price = next open
def test_gap_over_fifteen_percent_is_skipped(): ...               # skipped == [("X", "gap_up")]
def test_replay_is_unchanged_by_a_split(): ...                    # same path, all prices / 4 -> same equity curve
def test_missing_bars_freeze_a_holding(): ...                     # frozen True, value unchanged, still open
def test_confirmed_delisting_closes_at_half_price(): ...
def test_winner_is_not_cut_and_can_outgrow_its_two_percent(): ... # 10x -> about 17% of equity, still held
def test_drawdown_pause_ends_and_the_mark_restarts():
    s = replay(orders_down_21_percent, bars, CFG, through=day(45), delisted={})
    assert s.paused_until == day(20 + trip) and s.high_water == pytest.approx(s.curve.loc[day(20 + trip)])
```

- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Replay the paper book from stored orders`.

### Task 10: Buy limits

**Files:** Create `src/squeeze_hunter/team/limits.py`, `tests/team/test_limits.py`.

**Interfaces — Produces:** `blocks(row: pd.Series, session: date, *, last_offering: date | None, state: BookState, sic_of: Mapping[str, int], cfg: TeamCfg) -> list[str]` with codes `no_breakout`, `short_interest_low`, `short_interest_stale`, `offering_filed`, `not_traded`, `industry_full`, `already_held`, `book_full`, `paused`; `choose(wanted: list[str], ...) -> tuple[list[Order], dict[str, list[str]]]` keeps the order given, at most 3.

- [ ] **Step 1: Failing test**

```python
@pytest.mark.parametrize(("change", "code"), [
    ({"breakout_session": None}, "no_breakout"), ({"si_pct": 0.149}, "short_interest_low"),
    ({"si_age_days": 51}, "short_interest_stale"), ({"last_offering": sessions_ago(10)}, "offering_filed"),
    ({"volume": 0}, "not_traded"), ({"same_industry": 4}, "industry_full"),
    ({"held": True}, "already_held"), ({"positions": 15}, "book_full"), ({"paused": True}, "paused")])
def test_each_limit_blocks_alone(change, code):
    assert blocks_for(good_row(), **change) == [code]
```

plus `test_a_clean_breakout_is_not_blocked`, `test_offering_eleven_sessions_ago_does_not_block`, `test_only_three_new_positions_a_day`.

- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Enforce the hard buy limits`.

### Task 11: Episodes and scoreboard

**Files:** Create `src/squeeze_hunter/team/score.py`, `tests/team/test_score.py`.

**Interfaces — Produces:**
- `Episode(ticker, session, kind: Literal["breakout", "other"], entry_session, status: Literal["running", "counted", "no_entry"], multiple: float, doubled, tripled, fivefold: bool, wide_return, old_return)`.
- `episodes(sightings: pd.DataFrame[session, ticker, kind], bars, delisted, cfg, through) -> list[Episode]`: per ticker and kind, a new episode opens only after the last one's 126 sessions.
- `controls(ep, radar_history, bars, n=3) -> list[Episode]`: names of the same calendar month's pool without a breakout, nearest by `|ln volatility ratio| + |ln price ratio|`.
- `rate(eps, seed=0) -> Rate(n, running, doubled_so_far, x2, x3, x5, low, high) | TooEarly(n, running, doubled_so_far)`; the 90% interval is a bootstrap over calendar months, 2,000 draws.
- `scoreboard(...) -> dict`: rows `radar_breakouts`, `radar_top50`, `social`, `technical`, `portfolio_buys`, `all_breakouts_passing_limits`, `random_breakout`, each with its controls; an analyst's row covers episodes where its first card had `p_double >= 0.20`, next to its remaining episodes, plus a Brier score; and the paper book's total return, worst drawdown, return without the best trade, and return under `old_exits`.

- [ ] **Step 1: Failing tests**

```python
def test_early_winner_is_running_not_counted():
    e = one_episode(closes=[10, 25] + [25] * 48)             # doubled on day 2, 50 sessions old
    assert (e.status, e.doubled) == ("running", True)
    assert rate([e]) == TooEarly(n=0, running=1, doubled_so_far=1)

def test_double_is_measured_on_closes_from_the_entry_open(): ...   # open 10, high 25, best close 19.9 -> not doubled
def test_second_breakout_inside_126_sessions_is_not_a_new_episode(): ...
def test_breakout_opens_its_own_episode_inside_an_other_episode(): ...
def test_delisted_loser_is_counted_at_half_its_last_price(): ...
def test_rate_needs_thirty_counted_episodes(): ...                 # 29 -> TooEarly, 30 -> Rate
```

- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Score episodes against matched names and baselines`.

### Task 12: Reproduce the study

**Files:** Create `src/squeeze_hunter/team/study.py`, `tests/team/test_study.py`, `tests/team/fixtures/study_expected.json` (results for a seeded synthetic market of 12 stocks, computed once with the study's own `analyze.py` logic; numbers only, no market data).

**Interfaces — Produces:** `run_study(source, mode: Literal["compat", "production"]) -> StudyResult(n, x2, x3, x5, wide_mean, wide_median, old_mean, by_year)`. `compat` reads the frozen pickles with the study's settings: usable 14 calendar days after settlement, dropped after 50 days, no split repair of share counts, no reuse check, 126-session lock per ticker. `production` uses Tasks 2–5 as built.

- [ ] **Step 1: Failing tests:** `test_synthetic_market_matches_the_study_code` (all 12 rows: same signal session, `m126`, `CUR`, `WIDE` within 1e-4; runs in CI) and, marked `slow` and skipped when `/home/yebo/squeeze-study/bars.pkl` is absent, `test_compat_mode_reproduces_all_386_cases`:

```python
r = run_study(StudyFiles(Path("/home/yebo/squeeze-study")), "compat")
assert (r.n, round(r.x2, 3), round(r.x3, 3), round(r.x5, 3)) == (386, 0.189, 0.060, 0.026)
assert (round(r.wide_mean, 3), round(r.old_mean, 3)) == (0.146, 0.014)
```

- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement on top of `features` and `run_exit`; do not copy `analyze.py`. A mismatch is a bug in Tasks 5 or 8. **Step 4:** Run, including `-m slow`. Expected: PASS.
- [ ] **Step 5:** Commit `test(team): Reproduce the base-rate study from team code`.

### Task 13: `team collect` and the backfill

**Files:** Create `src/squeeze_hunter/team/collect.py`, `src/squeeze_hunter/team/cli.py`, `tests/team/test_collect.py`. Modify `src/squeeze_hunter/cli.py:180` (`app.add_typer(team_app, name="team")`), `README.md`.

**Interfaces — Produces:** `Sources(finra, sec, bars, heat)`; `async collect(cache, sources, cfg, session, *, also: set[str]) -> CollectReport(settlement, pool_size, missing_bars, failures: dict[str, str])`; `async build_radar(cache, cfg, radar_cfg, session, held) -> pd.DataFrame`, stored as `team_radar`. Commands: `team collect [--session]`, `team backfill --first 2018-01-01` (resumable, prints progress), `team study --mode compat|production`.

- [ ] **Step 1: Failing tests:** `test_one_failing_source_does_not_stop_the_others` (heat raises `httpx.ConnectError`; the radar is still written and `failures == {"heat": "ConnectError"}`); `test_bars_are_fetched_only_for_the_pool_and_open_names`; `test_collect_twice_is_idempotent` (same radar rows, no second FINRA request); `test_no_short_interest_means_no_radar` (`failures` has `short_interest`, nothing is ranked on stale data).
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run, then the full suite. Expected: PASS.
- [ ] **Step 5:** Commit `feat(team): Add the collect, backfill and study commands`.
- [ ] **Step 6: Real run (free).** `uv run squeeze-hunter team backfill`, then `team collect`, then `team study --mode production`. Expected: a pool of roughly 200 to 600 names, a radar of 10, and a study table. Write the production figures and the share-count match rate into spec §2 with the date, whatever they are, and commit `docs(spec): Record the production base rates`. Tell the owner if the 2x rate leaves the 13–18% range.
