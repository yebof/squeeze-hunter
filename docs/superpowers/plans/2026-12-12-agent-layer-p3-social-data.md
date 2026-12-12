# Agent Layer Phase 3: Social Data Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Archive Reddit and X posts point-in-time under ET trading-session partitions, keep dated NYSE/NASDAQ symbol snapshots, and run the social ingest jobs, so the Phase 4 agents get social input that is complete where possible, leak-free and replayable.

**Architecture:** A new `squeeze_hunter.social` package beside `data/`. It holds a small `SocialSource` protocol (implemented by `RedditPostsSource`, PRAW in a worker thread), an `XPostsSource` that reserves X spend in the P2 `BudgetLedger` before every request, a `SocialArchive` over `ParquetCache` (`social_posts/{session}`), a `SymbolDirectory` of weekly NASDAQ Trader snapshots, and `ingest_social()`, which keeps whatever was fetched when a source fails part-way. `RuntimeContext` gains `social_ingest_safe` and `social_premarket_safe`. The scheduler gains a per-job `day_of_week` and the four new job specs.

**Tech Stack:** Python 3.12, pydantic v2, pandas/pyarrow (`ParquetCache`), PRAW 7.8 / prawcore 2.4 (optional extra `data`, already in `uv.lock`), httpx 0.28 (`MockTransport` in tests), APScheduler 3.11, pytest (asyncio_mode=auto).

**Spec:** `docs/superpowers/specs/2026-12-12-agent-decision-layer-design.md` (§3 date keys, §5 schedule, §5.1, the ticker rule of §5.2, §9 errors, §11 `social`). **Index:** `docs/superpowers/plans/2026-12-12-agent-layer-00-index.md` (contract section "P3"; it is binding).

**CONTRACT NOTE 1 (wiring):** The index's P3 line says only `social_premarket`, `agent_run` and `agent_recheck` are wired in P5. So Task 9 wires `social_ingest` to its callback here, which starts the archive as early as possible (spec §3: archive "from day one"). The other three get job specs here and explicit `None` callbacks, and P5 replaces those `None`s. `social_premarket_safe` exists after Task 8 but stays unwired.
**CONTRACT NOTE 2 (partial results):** `social/protocol.py` adds `SocialFetchIncomplete(posts, failures)`. `RedditPostsSource.fetch_posts` and `XPostsSource.search` raise it when a unit failed or the X budget refused. It carries the posts already fetched. P4 candidate checks must catch it and keep `e.posts`.
**CONTRACT NOTE 3 (additive parameters, no renames):**
- `XPostsSource(bearer_token, ledger, namespace, *, price_per_read, author_salt, transport=None, clock=utc_now)`.
- `search(query, session, max_reads, fetched_by, *, since=None, stage="x_search")`.
- `ingest_social(..., symbol_fetch=None)`.
- `SocialArchive.read(..., fetched_by: AbstractSet[str] | None = frozenset({"ingest"}))`. Ruff B006 rejects the contract's `{"ingest"}` set default.
- `SocialArchive.for_ticker(ticker, until_session, cutoff, limit, *, since_session, namespace="live", fetched_by=frozenset({"ingest"}))`. It needs a lower bound and a namespace to read `social_labels/{namespace}__{session}`.
- `SocialIngestReport` gains a leading `session: date` and `symbols: str`.

**CONTRACT NOTE 4 (keys):** `social_posts` partitions are keyed `{YYYY-MM-DD}` with no namespace, as in spec §5.1 (`social_posts/{session}`). The archive is shared raw data that only live jobs write; sim reads a seeded copy. The index's `{namespace}__` rule applies to records. A run on a non-trading day keys to `next_session`, so Saturday's Reddit ingest lands in Monday's partition.
**CONTRACT NOTE 5 (for P4):** `for_ticker` reads `social_labels/{namespace}__{session}` as one row per (post, ticker), with at least the columns `platform, post_id, ticker`. P4's triage writer must use that layout.
**CONTRACT NOTE 6 (for P6):** `fetched_at` is stamped when a fetch completes, so it is always after 17:30:00 ET. A sim cutoff at the literal scheduled 17:30 would hide the whole session's ingest. P6 should use the scheduled `agent_run` start (18:00 ET) with `fetched_by={"ingest"}`. That selects exactly what the live 18:00 run could see.
**CONTRACT NOTE 7 (runtime):** `RuntimeContext` gains the fields `social_sources`, `budget_ledger` and `symbol_fetch`, plus the helpers `_social_sources()` and `_budget()`. P5 reuses them. If P2 already added a ledger field to `RuntimeContext`, use that field and do not add `budget_ledger`.
**CONTRACT NOTE 8 (config):** P2 creates `SocialCfg`, `RedditCfg` and `XCfg`. This plan owns their fields (listed below). There is no `social.retention` subsection: v1 has no retention behaviour (the owner keeps everything and syncs no deletions), and a key that no code reads is dead config (round-12 removed exactly that).

## Global Constraints

All constraints in the index's Global Constraints section apply. Phase-specific:

- **Prerequisites:** P1 (`trading_calendar.previous_session`) and P2 (`BudgetLedger`, `BudgetCfg.prices.x_post_read_usd`, `Settings.social` / `Settings.budget`, `decision.source.PlanSlot`, `RuntimeContext.plan_slots`, `tests/fakes/`) are merged on the branch.
- **Session rule:** `social_session(now)` is the ET calendar date of `now` when that date is a trading day, and otherwise `next_session(that date)`. The premarket job keys to today, which is a trading day.
- **`fetched_by` values:** `"ingest"` (the 17:30 job), `"premarket"` (the 07:30 job), or a run id (P4 candidate checks). Only `ingest` rows feed aggregation.
- **Dedup rule:** one row per `(platform, post_id)` per partition. An `ingest` row beats any other row. Among rows of the same kind, the earliest `fetched_at` wins. On read, the cutoff and `fetched_by` filters run first, then the same rule dedups across partitions.
- **X spend:** X makes no request and no reservation unless the ET calendar date of the source's clock is a trading day.
  - Each request first reserves `max_results × settings.budget.prices.x_post_read_usd`.
  - The reservation settles at `len(data) × price`.
  - Any error after sending calls `keep_reserved`.
  - A job stops X at the first `SocialFetchIncomplete`, because each failure books up to $0.50.
- **Reddit:** PRAW calls run only inside `asyncio.to_thread`. Only `social/reddit_posts.py` imports `praw` / `prawcore`, and `social/ingest.py` imports that module lazily.
- **Privacy:** an author is stored only as `author_hash = sha256(f"{salt}|{platform}|{key.strip().lower()}").hexdigest()`. The salt comes from `SOCIAL_AUTHOR_SALT` and must be at least 16 characters. Without a valid salt no social source is built. Secret-holding dataclass fields use `field(repr=False)`.
- **Archive writes** are atomic (tmp file in the same directory, then `os.replace`), and `data/parquet/social_posts/` stays git-ignored.
- **Failure strings** take the form `"{platform}:{unit}:{reason}"`, e.g. `reddit:r/Shortsqueeze:ResponseException:429`, `x:q0:HTTPStatusError:429`, `x:q1:budget_exhausted`, `symbols:ConnectError`.
- **Config fields** (the code default equals the YAML unless noted):
  - `RedditCfg`: `tier1: [wallstreetbets, Shortsqueeze, smallstreetbets, Superstonk]`, `tier2: [stocks, options, StockMarket]`, `tier1_comment_posts: 30`, `tier2_hot_limit: 100`, `ticker_blocklist` (the Task 2 list).
  - `XCfg`: `enabled: false`, `discovery_queries` (code `[]`; YAML has the 4 queries in Task 6), `discovery_reads_per_day: 600`, `reads_per_candidate: 40`, `use_cashtag_operator: true`.
  - `SocialCfg`: `lookback_hours: 24`, `premarket_lookback_hours: 14`, `symbols_refresh_days: 7`.
- **Line numbers** below are as of commit `4f53ee7`. P1 and P2 shift them, so locate code by the names cited.

## Review Focus

| Item | Test | Task |
| --- | --- | --- |
| Index RF2: Reddit/X rate-limits part-way through ingest | `test_social_ingest_keeps_partial_results_on_rate_limit` | 7 |
| Index RF4: odd ticker strings from social text | `test_ticker_normalisation_edge_cases` | 2 |
| P3-a: a later fetch hides or post-dates an ingest row. Example: a premarket targeted fetch, a candidate check or an ingest re-run replaces the 17:30 ingest row, so aggregation loses the post or a point-in-time read stops seeing it. | `test_archive_dedup_keeps_ingest_row_and_earliest_fetch` | 4 |
| P3-b: Saturday's ingest keys to Monday, which is a trading session. A trading-day check on the session (not on today's date) would buy X reads on a weekend. | `test_social_ingest_on_saturday_keys_monday_and_reads_no_x` | 7 |
| P3-c: a truncated download or an HTML error page from NASDAQ Trader becomes the latest symbol snapshot, and every ticker turns ineligible. | `test_symbol_refresh_rejects_truncated_file_and_keeps_previous_snapshot` | 3 |

## File structure

Create (`src/squeeze_hunter/social/`):

| File | Responsibility |
| --- | --- |
| `__init__.py` | Package marker (empty) |
| `schema.py` | `SocialPost`, `author_hash()`, `utc_now()` |
| `protocol.py` | `SocialSource` protocol, `SocialFetchIncomplete` |
| `tickers.py` | `TICKER_RE`, `normalise_ticker()`, `extract_candidates()`, `make_blocklist()` |
| `symbols.py` | `SymbolDirectory`, `fetch_symbol_files()`, `SymbolFetch` alias, NASDAQ Trader URLs |
| `archive.py` | `SocialArchive` (atomic append with the dedup rule, `read` with cutoff, `for_ticker`) |
| `reddit_posts.py` | `RedditPostsSource` (PRAW, tiers, comments of the top posts) |
| `x_posts.py` | `XPostsSource`, `cashtag_query()` |
| `ingest.py` | `social_session()`, `SocialIngestReport`, `ingest_social()`, `sources_from_env()` |

Create (tests):

| File | Contents |
| --- | --- |
| `tests/social/__init__.py` | Package marker |
| `tests/social/test_schema.py`, `test_tickers.py`, `test_symbols.py`, `test_archive.py`, `test_reddit_posts.py`, `test_x_posts.py`, `test_ingest.py` | Tests per module |
| `tests/fakes/fake_social.py` | `make_post()`, `FakeRedditSource`, `tweet()`, `x_transport()` |
| `tests/fakes/fake_praw.py` | `FakeReddit`, `FakeSubreddit`, `FakeSubmission`, `FakeComment`, `FakeCommentForest`, `FakeRedditor` |
| `tests/runtime/test_social_jobs.py` | Runtime social job tests |

Modify:

| File | Change |
| --- | --- |
| `src/squeeze_hunter/config.py` | Social config fields |
| `config/settings.example.yml` | `social:` block |
| `.env.example` | `SOCIAL_AUTHOR_SALT`, `X_BEARER_TOKEN`, Reddit comment |
| `.gitignore` | Explicit archive line |
| `src/squeeze_hunter/runtime.py` | Fields and the four social methods |
| `src/squeeze_hunter/scheduler.py` | `day_of_week` and the four specs |
| `src/squeeze_hunter/cli.py` | `social_ingest` callback and three `None`s |
| `tests/test_scheduler.py`, `tests/test_cli_callbacks.py` | Updated for the new jobs |

The existing `data/providers/reddit.py` (f4) is left untouched (spec §5.1).

---

### Task 1: SocialPost schema, author hashing, source protocol

**Files:**
- Create: `src/squeeze_hunter/social/__init__.py`, `src/squeeze_hunter/social/schema.py`, `src/squeeze_hunter/social/protocol.py`, `tests/social/__init__.py`, `tests/social/test_schema.py`, `tests/fakes/fake_social.py` (create `tests/fakes/__init__.py` too if P2 did not).

**Interfaces:**
- Consumes: none.
- Produces:
```python
class SocialPost(BaseModel):                       # ConfigDict(extra="forbid", frozen=True)
    post_id: str            # ^[A-Za-z0-9_]{1,40}$  (Reddit fullname "t3_x"/"t1_x", X tweet id)
    platform: Literal["reddit", "x"]
    source: str             # "r/<subreddit>" or "x"
    parent_id: str | None
    created_at: AwareDatetime   # validator: .astimezone(UTC)
    fetched_at: AwareDatetime   # validator: .astimezone(UTC)
    fetched_by: str         # min_length=1
    author_hash: str        # ^([0-9a-f]{64})?$  ("" = deleted/unknown author)
    title: str | None
    text: str
    url: str
    score: int              # may be negative (Reddit)
    num_comments: int       # ge=0

def utc_now() -> datetime
def author_hash(platform: Literal["reddit", "x"], author_key: str | None, salt: str) -> str

class SocialSource(Protocol):
    name: str
    async def fetch_posts(self, since: datetime, until: datetime) -> list[SocialPost]: ...

class SocialFetchIncomplete(Exception):
    def __init__(self, posts: list[SocialPost], failures: list[str]) -> None   # .posts, .failures
```
`tests/fakes/fake_social.py`:
- `make_post(**overrides) -> SocialPost`. Defaults: `post_id="t3_p1"`, `platform="reddit"`, `source="r/wallstreetbets"`, `parent_id=None`, `created_at=2026-12-11 20:00 UTC`, `fetched_at=2026-12-11 22:31 UTC`, `fetched_by="ingest"`, `author_hash="0"*64`, `title="GME squeeze"`, `text="$GME borrow fee up"`, `url="https://www.reddit.com/r/wallstreetbets/comments/p1/"`, `score=10`, `num_comments=2`.
- `@dataclass FakeRedditSource(script: list[list[SocialPost] | BaseException], name: str = "reddit")`. It records `calls: list[tuple[datetime, datetime]]`. Each `fetch_posts` pops the next script item and raises it or returns it.

- [ ] **Step 1: Write the failing tests** in `tests/social/test_schema.py`:
```python
def test_social_post_rejects_raw_author_handle():
    with pytest.raises(ValidationError):
        make_post(author_hash="u/someone")
    with pytest.raises(ValidationError):
        make_post(author_hash="A" * 64)          # author_hash() only emits lower-case hex
    assert make_post(author_hash="").author_hash == ""
    with pytest.raises(ValidationError):
        make_post(post_id="../x")

def test_author_hash_is_salted_platform_scoped_and_refuses_weak_salt():
    salt = "s" * 16
    h = author_hash("reddit", "Alice", salt)
    assert re.fullmatch(r"[0-9a-f]{64}", h)
    assert h == author_hash("reddit", " alice ", salt)     # Reddit names are case-insensitive
    assert h != author_hash("x", "alice", salt)
    assert h != author_hash("reddit", "alice", "t" * 16)
    assert author_hash("reddit", None, salt) == author_hash("reddit", "[deleted]", salt) == ""
    with pytest.raises(ValueError):
        author_hash("reddit", "alice", "short")

def test_social_post_requires_aware_timestamps_and_stores_utc():
    with pytest.raises(ValidationError):
        make_post(created_at=datetime(2026, 12, 11, 20, 0))
    p = make_post(created_at=datetime(2026, 12, 11, 15, 0, tzinfo=NY))
    assert p.created_at.utcoffset() == timedelta(0) and p.created_at.hour == 20
```
- [ ] **Step 2: Run** `uv run pytest tests/social/test_schema.py::test_social_post_rejects_raw_author_handle tests/social/test_schema.py::test_author_hash_is_salted_platform_scoped_and_refuses_weak_salt tests/social/test_schema.py::test_social_post_requires_aware_timestamps_and_stores_utc -q`. Expect FAIL: `ModuleNotFoundError: No module named 'squeeze_hunter.social'`.
- [ ] **Step 3: Implement** the signatures above.
  - `author_hash` returns `""` for `None`, `""` and `"[deleted]"`, and raises `ValueError` when `len(salt) < 16`.
  - `SocialFetchIncomplete`'s message is `"; ".join(failures)`.
  - The failure entries carry no platform prefix; the caller adds it.
- [ ] **Step 4: Run** the Step 2 command; expect PASS. Then run `uv run pytest -m "not slow and not integration" -q`.
- [ ] **Step 5: Commit**
```bash
git add src/squeeze_hunter/social/__init__.py src/squeeze_hunter/social/schema.py src/squeeze_hunter/social/protocol.py tests/social/__init__.py tests/social/test_schema.py tests/fakes/fake_social.py
git commit -m 'feat(social): Add SocialPost schema, author hashing and SocialSource protocol' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 2: Ticker normalisation and blocklist

**Files:**
- Create: `src/squeeze_hunter/social/tickers.py`, `tests/social/test_tickers.py`.
- Modify: `src/squeeze_hunter/config.py` (`RedditCfg.ticker_blocklist` exists from P2 with an empty default: set the default to the list below); `config/settings.example.yml` (`social.reddit.ticker_blocklist`, same list). This list is final; the P6 anonymizer consumes it too.

**Interfaces:**
- Consumes: none.
- Produces:
```python
TICKER_RE = re.compile(r"^[A-Z]{1,5}(\.[A-Z])?$")
def normalise_ticker(raw: str, *, cashtag: bool, blocklist: frozenset[str]) -> str | None
def extract_candidates(text: str, *, blocklist: frozenset[str]) -> dict[str, bool]   # ticker -> seen as cashtag
def make_blocklist(words: Iterable[str]) -> frozenset[str]                          # strip + upper, drop empties
```
`RedditCfg.ticker_blocklist: list[str]`. The code default and the YAML both hold this list:
```
A AI ALL AM AN AND ANY APE ARE AT ATH BE BIG BUY BY CALL CAN CEO CFO CPI DD DO DTC EOD EPS ETF EV FD FDA FED
FOMO FOR FTD GDP GO HODL HOLD I IMO IN IPO IS IT ITM IV LFG LOL ME MOON MY NEW NO NOW NYSE OF OK ON ONE OR
OTC OTM PE PM PSA PUT SEC SELL SI SO TA THE TLDR TO UP US USA USD WE WSB YOLO
```

- [ ] **Step 1: Write the failing tests** in `tests/social/test_tickers.py`:
```python
ROOT = Path(__file__).resolve().parents[2]
BL = frozenset({"YOLO", "CEO"})

def test_ticker_normalisation_edge_cases():
    assert normalise_ticker("$gme", cashtag=True, blocklist=BL) == "GME"
    assert normalise_ticker("gme", cashtag=False, blocklist=BL) == "GME"
    assert normalise_ticker("BRK.B", cashtag=False, blocklist=BL) == "BRK.B"
    assert normalise_ticker("$brk.b", cashtag=True, blocklist=BL) == "BRK.B"
    assert normalise_ticker("YOLO", cashtag=False, blocklist=BL) is None
    assert normalise_ticker("CEO", cashtag=False, blocklist=BL) is None
    assert normalise_ticker("$YOLO", cashtag=False, blocklist=BL) == "YOLO"   # a "$" prefix is a cashtag
    assert normalise_ticker("$AMC!", cashtag=True, blocklist=BL) == "AMC"
    assert normalise_ticker("GME.", cashtag=False, blocklist=BL) == "GME"
    for bad in ["../etc", "GM E", "ABCDEF", "BRK.BB", "BRK/B", "BRK-B", "", "$", "A1", "GM\nE", "ÄBC", "G\x00"]:
        assert normalise_ticker(bad, cashtag=True, blocklist=BL) is None, bad
    found = extract_candidates("$gme and BRK.B, YOLO $YOLO $AMC! CEO said ../etc $5 $TSLA1", blocklist=BL)
    assert found == {"GME": True, "BRK.B": False, "YOLO": True, "AMC": True}
    assert all(TICKER_RE.fullmatch(t) for t in found)

def test_blocklist_config_defaults_match_yaml():
    yaml_cfg = load_settings(ROOT / "config" / "settings.example.yml").social.reddit
    assert yaml_cfg.ticker_blocklist == Settings().social.reddit.ticker_blocklist
    assert {"YOLO", "CEO", "DD", "ON"} <= make_blocklist(yaml_cfg.ticker_blocklist)
```
- [ ] **Step 2: Run** `uv run pytest tests/social/test_tickers.py::test_ticker_normalisation_edge_cases tests/social/test_tickers.py::test_blocklist_config_defaults_match_yaml -q`. Expect FAIL: `ModuleNotFoundError` (`squeeze_hunter.social.tickers`).
- [ ] **Step 3: Implement** the signatures above.
  - `normalise_ticker` runs these steps in order: `strip()`; set `cashtag |= raw.lstrip().startswith("$")`; drop one leading `$`; `rstrip(".,!?;:)]}'\"")`; `upper()`; keep only if `TICKER_RE.fullmatch` (never `.match`, because `$` also matches before a trailing newline); finally apply the blocklist, only when `cashtag` is False.
  - `extract_candidates` uses two patterns:
    - cashtags: `(?<![A-Za-z0-9$])\$([A-Za-z]{1,5}(?:\.[A-Za-z])?)(?![A-Za-z0-9])`
    - bare upper-case words of 2 to 5 letters: `(?<![A-Za-z0-9$.])([A-Z]{2,5}(?:\.[A-Z])?)(?![A-Za-z0-9])`
    - A cashtag mention sets the value to `True`, and a bare mention never downgrades it.
  - Add the config field and the YAML list.
- [ ] **Step 4: Run** the Step 2 command; expect PASS. Then run the fast suite (includes `tests/test_config_strict.py`).
- [ ] **Step 5: Commit**
```bash
git add src/squeeze_hunter/social/tickers.py tests/social/test_tickers.py src/squeeze_hunter/config.py config/settings.example.yml
git commit -m 'feat(social): Normalise social ticker strings against a YAML blocklist' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 3: SymbolDirectory (dated NASDAQ Trader snapshots)

**Files:**
- Create: `src/squeeze_hunter/social/symbols.py`, `tests/social/test_symbols.py`. The fixture texts are module constants in the test.

**Interfaces:**
- Consumes: `ParquetCache` (`data/cache.py:31`), `TICKER_RE`.
- Produces:
```python
NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
SymbolFetch = Callable[[], Awaitable[tuple[str, str]]]          # -> (nasdaq_text, other_text)
async def fetch_symbol_files(*, transport: httpx.AsyncBaseTransport | None = None,
                             timeout_s: float = 30.0) -> tuple[str, str]
@dataclass
class SymbolDirectory:
    cache: ParquetCache
    def refresh(self, session: date, nasdaq_text: str, other_text: str) -> int
    def as_of(self, session: date) -> frozenset[str]
    def exchange(self, ticker: str, session: date) -> str | None     # "NASDAQ" | "NYSE" | None
```
**Storage:**
- Domain `reference`, partition `symbols__{session.isoformat()}`, columns `ticker, exchange, security_name`.
- The snapshot stores only rows that pass the rules below, so `refresh` returns that row count.
- Re-running `refresh` for the same session overwrites only that one key. No other key is ever touched.

**Rules:**
- **Header check:** the nasdaq header must start with `Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares`. The other header must start with `ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol`.
- **Footer check:** the last non-empty line of each file must start with `File Creation Time:`.
- If either check fails, `refresh` raises `ValueError` and writes nothing.
- **Which symbol:** take the symbol from `Symbol` (nasdaq) or `ACT Symbol` (other). Keep it only if `TICKER_RE.fullmatch` holds; this drops preferreds like `ABR$D` and warrants like `XYZ.WS`.
- **Which rows:** drop `ETF == "Y"` and `Test Issue == "Y"`. Also drop any `Security Name` that matches `(?i)\b(warrants?|units?|rights?|preferred|notes?|debentures?)\b`.
- **Which exchange:** keep every nasdaq row as `"NASDAQ"`; keep other rows only for exchange code `N`, as `"NYSE"`. NYSE American, Arca, Cboe and IEX are excluded (spec §5.5: "NYSE or NASDAQ").
- **Reading:** `as_of` uses the latest `symbols__*.parquet` key that is ≤ `session`. It returns `frozenset()` when none exists (fail closed). Loaded snapshots are memoised per key on the instance.

- [ ] **Step 1: Write the failing tests.**
  - Fixture `NASDAQ` rows:
    - `AAPL|Apple Inc. - Common Stock|Q|N|N|100|N|N`
    - `QQQ|Invesco QQQ Trust, Series 1|G|N|N|100|Y|N`
    - `ZXZZT|NASDAQ TEST STOCK|G|Y|N|100|N|N`
    - `ABCDW|Abcd Corp - Warrant|S|N|N|100|N|N`
    - `ABCDU|Abcd Corp - Units|S|N|N|100|N|N`
    - `ABCDR|Abcd Corp - Rights|S|N|N|100|N|N`
    - `ABCD|Abcd Corp - Class A Common Stock|S|N|N|100|N|N`
    - footer `File Creation Time: 1211202617:31|||||||`
  - Fixture `OTHER` rows:
    - `GME|GameStop Corporation Common Stock|N|GME|N|100|N|GME`
    - `BRK.B|Berkshire Hathaway Inc. Class B|N|BRK.B|N|100|N|BRK.B`
    - `SPY|SPDR S&P 500 ETF Trust|P|SPY|Y|100|N|SPY`
    - `ABR$D|Arbor Realty Trust 6.375% Series D Preferred|N|ABRpD|N|100|N|ABR-D`
    - `XYZ.U|XYZ Acquisition Corp Units|N|XYZ.U|N|100|N|XYZ=`
    - `IMO|Imperial Oil Limited Common Stock|A|IMO|N|100|N|IMO`
    - the same footer.
```python
def test_symbol_snapshot_keeps_common_nyse_nasdaq_only(tmp_path):
    d = SymbolDirectory(ParquetCache(root=tmp_path))
    assert d.refresh(date(2026, 12, 14), NASDAQ, OTHER) == 4
    assert d.as_of(date(2026, 12, 14)) == {"AAPL", "ABCD", "GME", "BRK.B"}
    assert (d.exchange("GME", date(2026, 12, 14)), d.exchange("AAPL", date(2026, 12, 14))) == ("NYSE", "NASDAQ")
    assert d.exchange("SPY", date(2026, 12, 14)) is None

def test_symbol_as_of_uses_latest_snapshot_on_or_before_session(tmp_path):
    d = SymbolDirectory(ParquetCache(root=tmp_path))
    d.refresh(date(2026, 12, 7), NASDAQ, OTHER)
    d.refresh(date(2026, 12, 14), NASDAQ, OTHER.replace("GME|GameStop Corporation Common Stock|N|GME|N|100|N|GME\n", ""))
    assert "GME" in d.as_of(date(2026, 12, 11)) and "GME" not in d.as_of(date(2026, 12, 14))
    assert d.as_of(date(2026, 12, 4)) == frozenset()

def test_symbol_refresh_rejects_truncated_file_and_keeps_previous_snapshot(tmp_path):
    d = SymbolDirectory(ParquetCache(root=tmp_path))
    d.refresh(date(2026, 12, 7), NASDAQ, OTHER)
    truncated = NASDAQ.rsplit("File Creation Time", 1)[0]
    for nasdaq, other in [(truncated, OTHER), ("<html><body>Error</body></html>", OTHER), (NASDAQ, "")]:
        with pytest.raises(ValueError):
            d.refresh(date(2026, 12, 14), nasdaq, other)
    assert not (tmp_path / "reference" / "symbols__2026-12-14.parquet").exists()
    assert d.as_of(date(2026, 12, 14)) == d.as_of(date(2026, 12, 7)) != frozenset()

async def test_fetch_symbol_files_reads_both_nasdaq_trader_urls():
    seen = []
    def handler(req):
        seen.append(str(req.url))
        return httpx.Response(200, text=NASDAQ if "nasdaqlisted" in str(req.url) else OTHER)
    assert await fetch_symbol_files(transport=httpx.MockTransport(handler)) == (NASDAQ, OTHER)
    assert seen == [NASDAQ_LISTED_URL, OTHER_LISTED_URL]
    with pytest.raises(httpx.HTTPStatusError):
        await fetch_symbol_files(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
```
- [ ] **Step 2: Run** `uv run pytest tests/social/test_symbols.py::test_symbol_snapshot_keeps_common_nyse_nasdaq_only tests/social/test_symbols.py::test_symbol_as_of_uses_latest_snapshot_on_or_before_session tests/social/test_symbols.py::test_symbol_refresh_rejects_truncated_file_and_keeps_previous_snapshot tests/social/test_symbols.py::test_fetch_symbol_files_reads_both_nasdaq_trader_urls -q`. Expect FAIL: `ModuleNotFoundError`.
- [ ] **Step 3: Implement** as specified. Parse with `csv`/`pandas` using `sep="|"` and all columns as `str`. `fetch_symbol_files` does two GETs with `raise_for_status()`, in the order nasdaq then other.
- [ ] **Step 4: Run** the Step 2 command; expect PASS. Then run the fast suite.
- [ ] **Step 5: Commit**
```bash
git add src/squeeze_hunter/social/symbols.py tests/social/test_symbols.py
git commit -m 'feat(social): Store dated NYSE/NASDAQ symbol snapshots from NASDAQ Trader files' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 4: SocialArchive

**Files:**
- Create: `src/squeeze_hunter/social/archive.py`, `tests/social/test_archive.py`.
- Modify: `.gitignore`. After line 26 (`data/parquet/`), add the comment `# Social archive: full post text, never committed or published (agent spec §5.1)` and the line `data/parquet/social_posts/`.

**Interfaces:**
- Consumes: `SocialPost`, `ParquetCache.read_partition` / `write_partition` (`data/cache.py:41-60`), `extract_candidates`, `TICKER_RE`, `trading_calendar.is_trading_day`.
- Produces:
```python
@dataclass
class SocialArchive:
    cache: ParquetCache
    write_table: Callable[[pa.Table, Path], None] = pq.write_table      # tests inject a failing writer
    def append(self, session: date, posts: list[SocialPost]) -> int     # rows new to the partition
    def read(self, since_session: date, until_session: date, *, cutoff: datetime,
             fetched_by: AbstractSet[str] | None = frozenset({"ingest"})) -> list[SocialPost]
    def for_ticker(self, ticker: str, until_session: date, cutoff: datetime, limit: int, *,
                   since_session: date, namespace: str = "live",
                   fetched_by: AbstractSet[str] | None = frozenset({"ingest"})) -> list[SocialPost]
```
**Layout and append:**
- The archive lives at domain `social_posts`, key `session.isoformat()`, and its columns are the `SocialPost` fields.
- `append` merges the existing partition with the new rows. It normalises `created_at`/`fetched_at` to UTC on both sides, the same way `ParquetCache.append_partition` does at `data/cache.py:71-83`.
- It then sorts by (`fetched_by != "ingest"`, `fetched_at`) and runs `drop_duplicates(["platform", "post_id"], keep="first")`.
- It writes the result to a temp file in the same directory through `self.write_table`, then `os.replace`s it into place, and unlinks the temp file on any error (the pattern in `ingest/freshness.py:61-69`).
- An empty `posts` list returns 0 and writes nothing.
- `append` stays synchronous. No `to_thread`: that keeps the read-merge-write atomic within the event loop.

**read:**
- `read` iterates the trading days in `[since_session, until_session]`.
- It filters `fetched_at <= cutoff` and the `fetched_by` set (`None` means all values), then dedups across partitions with the same rule.
- It returns `SocialPost` objects ordered by `created_at`. Convert NaN/NaT to `None` and Timestamps to `datetime` before `model_validate`.

**for_ticker:**
- It raises `ValueError` unless `TICKER_RE.fullmatch(ticker)`.
- It reads `social_labels/{namespace}__{session}` (columns `platform, post_id, ticker`) for the same sessions.
- It returns the posts from `read(...)` that either appear in a label row for the ticker, or carry the ticker as a cashtag in `title + text` (`extract_candidates(..., blocklist=frozenset())[t] is True`). The cashtag branch covers untriaged candidate-check posts.
- Results are sorted by `score` desc, then `created_at` desc, and cut to `[:limit]`.

- [ ] **Step 1: Write the failing tests.** `D = date(2026, 12, 11)`, `FAR = datetime(2030, 1, 1, tzinfo=UTC)`.
```python
def test_archive_round_trips_posts_by_session(tmp_path):
    a = SocialArchive(ParquetCache(root=tmp_path))
    p1 = make_post(post_id="t3_a", created_at=datetime(2026, 12, 11, 19, tzinfo=UTC))
    p2 = make_post(post_id="t3_b", platform="x", source="x", title=None)
    assert a.append(D, [p2, p1]) == 2 and a.append(D, [p1]) == 0
    assert a.read(D, D, cutoff=FAR, fetched_by=None) == [p1, p2]

def test_archive_read_applies_cutoff_and_fetched_by_before_dedup(tmp_path):
    a = SocialArchive(ParquetCache(root=tmp_path))
    d2 = date(2026, 12, 14)
    a.append(D, [make_post(post_id="t3_a", fetched_at=datetime(2026, 12, 11, 22, 31, tzinfo=UTC)),
                 make_post(post_id="t3_r", fetched_by="run-1")])
    a.append(d2, [make_post(post_id="t3_a", fetched_at=datetime(2026, 12, 14, 22, 31, tzinfo=UTC), score=99)])
    early = a.read(D, d2, cutoff=datetime(2026, 12, 11, 23, tzinfo=UTC))
    assert [(p.post_id, p.score) for p in early] == [("t3_a", 10)]
    assert [p.post_id for p in a.read(D, d2, cutoff=FAR)] == ["t3_a"]          # deduped across partitions
    assert {p.post_id for p in a.read(D, d2, cutoff=FAR, fetched_by=None)} == {"t3_a", "t3_r"}

def test_archive_dedup_keeps_ingest_row_and_earliest_fetch(tmp_path):
    a = SocialArchive(ParquetCache(root=tmp_path))
    at = lambda h, m=0: datetime(2026, 12, 11, h, m, tzinfo=UTC)
    a.append(D, [make_post(fetched_by="premarket", fetched_at=at(12, 30), score=1)])
    a.append(D, [make_post(fetched_by="ingest", fetched_at=at(22, 31), score=50)])
    a.append(D, [make_post(fetched_by="ingest", fetched_at=at(23, 59), score=99)])   # re-run
    a.append(D, [make_post(fetched_by="run-1", fetched_at=at(23, 30), score=70)])     # candidate check
    (only,) = a.read(D, D, cutoff=FAR, fetched_by=None)
    assert (only.fetched_by, only.fetched_at, only.score) == ("ingest", at(22, 31), 50)
    assert len(a.read(D, D, cutoff=at(23, 0))) == 1          # still visible to an 18:00 ET read

def test_archive_append_failure_leaves_previous_partition_intact(tmp_path):
    cache = ParquetCache(root=tmp_path)
    SocialArchive(cache).append(D, [make_post(post_id="t3_a")])
    def boom(table, where):
        Path(where).write_bytes(b"partial")
        raise OSError("disk full")
    with pytest.raises(OSError):
        SocialArchive(cache, write_table=boom).append(D, [make_post(post_id="t3_b")])
    assert [p.post_id for p in SocialArchive(cache).read(D, D, cutoff=FAR)] == ["t3_a"]
    assert [f.name for f in (tmp_path / "social_posts").iterdir()] == ["2026-12-11.parquet"]

def test_for_ticker_matches_labels_or_cashtags_within_cutoff(tmp_path):
    cache = ParquetCache(root=tmp_path)
    cache.write_partition("social_labels", "live__2026-12-11",
                          pd.DataFrame([{"platform": "reddit", "post_id": "t3_a", "ticker": "GME"}]))
    a = SocialArchive(cache)
    a.append(D, [make_post(post_id="t3_a", text="the stock", score=5),
                 make_post(post_id="t3_b", text="$gme moon", score=9),
                 make_post(post_id="t3_c", text="AMC only"),
                 make_post(post_id="t3_d", text="$GME", fetched_at=datetime(2026, 12, 12, 2, tzinfo=UTC))])
    cut = datetime(2026, 12, 11, 23, tzinfo=UTC)
    assert [p.post_id for p in a.for_ticker("GME", D, cut, 10, since_session=D)] == ["t3_b", "t3_a"]
    assert [p.post_id for p in a.for_ticker("GME", D, cut, 1, since_session=D)] == ["t3_b"]
    with pytest.raises(ValueError):
        a.for_ticker("../x", D, cut, 10, since_session=D)

def test_social_archive_path_is_git_ignored():
    root = Path(__file__).resolve().parents[2]
    r = subprocess.run(["git", "check-ignore", "--no-index", "-q",
                        "data/parquet/social_posts/2026-12-11.parquet"], cwd=root, check=False)
    assert r.returncode == 0
```
- [ ] **Step 2: Run** `uv run pytest tests/social/test_archive.py::test_archive_round_trips_posts_by_session tests/social/test_archive.py::test_archive_read_applies_cutoff_and_fetched_by_before_dedup tests/social/test_archive.py::test_archive_dedup_keeps_ingest_row_and_earliest_fetch tests/social/test_archive.py::test_archive_append_failure_leaves_previous_partition_intact tests/social/test_archive.py::test_for_ticker_matches_labels_or_cashtags_within_cutoff tests/social/test_archive.py::test_social_archive_path_is_git_ignored -q`.
  - Expect FAIL with `ModuleNotFoundError` for the archive tests.
  - The git-ignore guard already passes, because `.gitignore:26` ignores `data/parquet/`. It pins the rule against a future narrowing.
- [ ] **Step 3: Implement** as specified and add the `.gitignore` line.
- [ ] **Step 4: Run** the Step 2 command; expect PASS. Then run the fast suite.
- [ ] **Step 5: Commit**
```bash
git add src/squeeze_hunter/social/archive.py tests/social/test_archive.py .gitignore
git commit -m 'feat(social): Add point-in-time social archive with ingest-first dedup' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 5: RedditPostsSource

**Files:**
- Create: `src/squeeze_hunter/social/reddit_posts.py`, `tests/fakes/fake_praw.py`, `tests/social/test_reddit_posts.py`.
- Modify: `src/squeeze_hunter/config.py` (`RedditCfg`: `tier1`, `tier2` and `tier1_comment_posts` already exist from P2 with the Global Constraints values; add only `tier2_hot_limit: int = 100`); `config/settings.example.yml` (`social.reddit.tier2_hot_limit: 100`).

**Interfaces:**
- Consumes: `SocialPost`, `author_hash`, `utc_now`, `SocialFetchIncomplete`, `RedditCfg`.
- Produces:
```python
@dataclass
class RedditPostsSource:                      # implements SocialSource
    reddit: Any                               # praw.Reddit-like: .subreddit(name).new(limit=None) / .hot(limit=n)
    cfg: RedditCfg
    author_salt: str = field(repr=False)
    clock: Callable[[], datetime] = utc_now
    fetched_by: str = "ingest"
    name: str = "reddit"
    @classmethod
    def from_credentials(cls, client_id: str, client_secret: str, user_agent: str, *,
                         cfg: RedditCfg, author_salt: str) -> RedditPostsSource
    async def fetch_posts(self, since: datetime, until: datetime) -> list[SocialPost]
```
**Fakes (`tests/fakes/fake_praw.py`)**, hand-written dataclasses with the PRAW surface only:
- `FakeRedditor(name)`.
- `FakeComment(id, body, author, created_utc, score, permalink, parent_id)` with `.fullname == f"t1_{id}"`.
- `FakeCommentForest(comments, error=None)`, with `replace_more(limit)` recording into `replace_more_calls`. `__iter__` raises `error` when it is set.
- `FakeSubmission(id, title, selftext, author, created_utc, score, num_comments, permalink, comments)` with `.fullname == f"t3_{id}"`.
- `FakeSubreddit(new_items=(), hot_items=(), error=None, fail_after=None)`. Its `.new(limit)` and `.hot(limit)` are generators that record `new_limit` / `hot_limit`, count `consumed`, append `threading.get_ident()` to `thread_ids`, and raise `error` after `fail_after` items.
- `FakeReddit(subs: dict[str, FakeSubreddit])` with `.subreddit(name)` recording `requested`.
- `submission(i, until, hours_before_until, score, author="alice", comments=()) -> FakeSubmission`. It sets `id=f"s{i}"`, `selftext="$GME"`, `created_utc=(until - timedelta(hours=hours_before_until)).timestamp()`, `permalink=f"/r/wallstreetbets/comments/s{i}/"` and `num_comments=len(comments)`. `author=None` means a deleted author. Task 7 reuses it.

**Algorithm:**
- **One unit per subreddit:** tier1 first, then tier2, in config order. Each unit is one `await asyncio.to_thread(self._fetch_one, name, tier, since, until)` that returns `(posts, failure | None)`, keeping posts gathered before an exception.
- **Tier1:** iterate `.new(limit=None)`, `continue` past items with `created_at >= until`, and `break` at the first `< since`. Log `reddit_listing_cap_reached` if 1000 items were read and the window was never left. Then load comments for the `tier1_comment_posts` highest-`score` posts in the window: `comments.replace_more(limit=0)` and iterate the top-level comments, applying the same window.
- **Tier2:** use `.hot(limit=cfg.tier2_hot_limit)` posts in the window only, with no comments.
- **Return order per subreddit:** posts in listing order, then comments.
- **Timestamps:** one `self.clock()` reading taken after the unit's fetch completes becomes every row's `fetched_at`.
- **Field mapping:**
  - Posts: `post_id=fullname`, `source=f"r/{name}"`, `url="https://www.reddit.com"+permalink`, `title=title`, `text=selftext`, `num_comments=num_comments`.
  - Comments: `parent_id=parent_id`, `title=None`, `text=body`, `num_comments=0`.
  - Both: `author_hash("reddit", author.name if author else None, salt)`.
- **Errors caught per unit:** `prawcore.exceptions.RequestException`, `prawcore.exceptions.ResponseException`, `TimeoutError`, `OSError`.
  - The failure string is `r/{name}:{ExcName}[:{status}]`.
  - A `ResponseException` with `response.status_code == 429` stops the remaining units, each recorded as `r/{name}:skipped_after_429`.
  - Any failure ends `fetch_posts` with `SocialFetchIncomplete(all_posts, failures)`.
  - Posts are deduped by `post_id` (first wins).
- **`from_credentials`:** imports `praw` inside the method and builds `praw.Reddit(client_id=..., client_secret=..., user_agent=..., ratelimit_seconds=60, check_for_async=False)` with `read_only = True`.

- [ ] **Step 1: Write the failing tests.**
  - `UNTIL = datetime(2026, 12, 10, 22, 30, tzinfo=UTC)`, `SINCE = UNTIL - timedelta(hours=24)`, `SALT = "s" * 16`.
  - `YAML = Path(__file__).resolve().parents[2] / "config" / "settings.example.yml"`.
  - `_sub = lambda i, h, s, **kw: submission(i, UNTIL, h, s, **kw)`.
```python
async def test_reddit_tier1_reads_new_window_and_top_post_comments():
    c1 = FakeComment("c1", "borrow fee 80%", FakeRedditor("bob"), (UNTIL - timedelta(minutes=30)).timestamp(),
                     3, "/r/wallstreetbets/comments/s2/x/c1/", "t3_s2")
    wsb = FakeSubreddit(new_items=[_sub(1, 1, 10), _sub(2, 2, 50, comments=[c1]), _sub(5, 3, 5, author=None),
                                   _sub(3, 25, 99), _sub(4, 26, 1)])
    src = RedditPostsSource(FakeReddit({"wallstreetbets": wsb}),
                            RedditCfg(tier1=["wallstreetbets"], tier2=[], tier1_comment_posts=1), SALT, clock=lambda: UNTIL)
    posts = await src.fetch_posts(SINCE, UNTIL)
    assert [p.post_id for p in posts] == ["t3_s1", "t3_s2", "t3_s5", "t1_c1"]
    assert wsb.consumed == 4 and wsb.new_limit is None            # stopped at the first post older than since
    p, c = posts[1], posts[3]
    assert (p.source, p.url, p.fetched_by, p.fetched_at) == (
        "r/wallstreetbets", "https://www.reddit.com/r/wallstreetbets/comments/s2/", "ingest", UNTIL)
    assert re.fullmatch(r"[0-9a-f]{64}", p.author_hash) and posts[2].author_hash == ""
    assert (c.parent_id, c.title, c.num_comments) == ("t3_s2", None, 0)
    assert wsb.new_items[0].comments.replace_more_calls == []     # only the top-scoring post was expanded

async def test_reddit_tier2_reads_hot_only_and_runs_off_the_event_loop():
    c9 = FakeComment("c9", "nice", None, (UNTIL - timedelta(minutes=5)).timestamp(), 1, "/c9/", "t3_s1")
    stocks = FakeSubreddit(hot_items=[_sub(1, 1, 10, comments=[c9]), _sub(2, 30, 99)])
    src = RedditPostsSource(FakeReddit({"stocks": stocks}), RedditCfg(tier1=[], tier2=["stocks"]), SALT)
    posts = await src.fetch_posts(SINCE, UNTIL)
    assert [p.post_id for p in posts] == ["t3_s1"] and stocks.hot_limit == 100 and stocks.new_limit is None
    assert stocks.hot_items[0].comments.replace_more_calls == []
    assert stocks.thread_ids and all(t != threading.get_ident() for t in stocks.thread_ids)

async def test_reddit_partial_failure_raises_incomplete_with_fetched_posts():
    subs = {"a": FakeSubreddit(new_items=[_sub(1, 1, 1)]),
            "b": FakeSubreddit(new_items=[_sub(2, 1, 1), _sub(3, 2, 1)], fail_after=1,
                               error=RequestException(OSError("reset"), (), {})),
            "c": FakeSubreddit(new_items=[_sub(4, 1, 1)])}
    src = RedditPostsSource(FakeReddit(subs), RedditCfg(tier1=["a", "b", "c"], tier2=[], tier1_comment_posts=0), SALT)
    with pytest.raises(SocialFetchIncomplete) as ei:
        await src.fetch_posts(SINCE, UNTIL)
    assert [p.post_id for p in ei.value.posts] == ["t3_s1", "t3_s2", "t3_s4"]
    assert ei.value.failures == ["r/b:RequestException"]

async def test_reddit_stops_remaining_subreddits_after_429():
    subs = {"a": FakeSubreddit(new_items=[_sub(1, 1, 1)]),
            "b": FakeSubreddit(fail_after=0, error=ResponseException(SimpleNamespace(status_code=429))),
            "c": FakeSubreddit(new_items=[_sub(4, 1, 1)])}
    fake = FakeReddit(subs)
    src = RedditPostsSource(fake, RedditCfg(tier1=["a", "b", "c"], tier2=[], tier1_comment_posts=0), SALT)
    with pytest.raises(SocialFetchIncomplete) as ei:
        await src.fetch_posts(SINCE, UNTIL)
    assert ei.value.failures == ["r/b:ResponseException:429", "r/c:skipped_after_429"]
    assert "c" not in fake.requested

def test_reddit_cfg_defaults_match_spec_and_yaml():
    for cfg in (Settings().social.reddit, load_settings(YAML).social.reddit):
        assert cfg.tier1 == ["wallstreetbets", "Shortsqueeze", "smallstreetbets", "Superstonk"]
        assert cfg.tier2 == ["stocks", "options", "StockMarket"]
        assert (cfg.tier1_comment_posts, cfg.tier2_hot_limit) == (30, 100)
```
- [ ] **Step 2: Run** `uv run pytest tests/social/test_reddit_posts.py::test_reddit_tier1_reads_new_window_and_top_post_comments tests/social/test_reddit_posts.py::test_reddit_tier2_reads_hot_only_and_runs_off_the_event_loop tests/social/test_reddit_posts.py::test_reddit_partial_failure_raises_incomplete_with_fetched_posts tests/social/test_reddit_posts.py::test_reddit_stops_remaining_subreddits_after_429 tests/social/test_reddit_posts.py::test_reddit_cfg_defaults_match_spec_and_yaml -q`. Expect FAIL: `ModuleNotFoundError` (`squeeze_hunter.social.reddit_posts`).
- [ ] **Step 3: Implement** as specified. Add the config fields and the YAML.
- [ ] **Step 4: Run** the Step 2 command; expect PASS. Then run the fast suite.
- [ ] **Step 5: Commit**
```bash
git add src/squeeze_hunter/social/reddit_posts.py tests/fakes/fake_praw.py tests/social/test_reddit_posts.py src/squeeze_hunter/config.py config/settings.example.yml
git commit -m 'feat(social): Read tiered subreddits and top-post comments through PRAW off the event loop' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 6: XPostsSource

**Files:**
- Create: `src/squeeze_hunter/social/x_posts.py`, `tests/social/test_x_posts.py`.
- Modify: `tests/fakes/fake_social.py` (add `tweet()`, `x_transport()`); `src/squeeze_hunter/config.py` (`XCfg` fields); `config/settings.example.yml` (`social.x`).

**Interfaces:**
- Consumes: `BudgetLedger.reserve/settle/keep_reserved` (P2), `SocialPost`, `author_hash`, `SocialFetchIncomplete`, `TICKER_RE`, `trading_calendar.NY` / `is_trading_day`.
- Produces:
```python
X_SEARCH_URL = "https://api.x.com/2/tweets/search/recent"
X_MAX_RESULTS, X_MIN_RESULTS = 100, 10            # API limits, not tunables
@dataclass
class XPostsSource:
    bearer_token: str = field(repr=False)
    ledger: BudgetLedger
    namespace: str
    _: KW_ONLY
    price_per_read: float
    author_salt: str = field(repr=False)
    transport: httpx.AsyncBaseTransport | None = None
    clock: Callable[[], datetime] = utc_now
    timeout_s: float = 30.0
    name: str = "x"
    async def search(self, query: str, session: date, max_reads: int, fetched_by: str, *,
                     since: datetime | None = None, stage: str = "x_search") -> list[SocialPost]
def cashtag_query(ticker: str, *, use_operator: bool) -> str
```
**XCfg:** `enabled: bool = False`, `discovery_queries: list[str] = []`, `discovery_reads_per_day: int = 600`, `reads_per_candidate: int = 40`, `use_cashtag_operator: bool = True`.
**YAML** `social.x`: `enabled: false` and these `discovery_queries`:
- `'"short squeeze" -is:retweet lang:en'`
- `'"short interest" (squeeze OR borrow) -is:retweet lang:en'`
- `'"days to cover" -is:retweet lang:en'`
- `'"gamma squeeze" -is:retweet lang:en'`

The rest as above. Add a comment saying the cashtag operator's availability on pay-per-use is unverified (spec §5.1); set it to false if X answers 400 to `$` queries.

**`search` algorithm:**
- If `not is_trading_day(self.clock().astimezone(NY).date())`, return `[]` with no request and no reservation.
- Otherwise loop while `remaining >= X_MIN_RESULTS`:
  1. `n = min(X_MAX_RESULTS, remaining)`.
  2. Reserve `kind="x", namespace, session, stage, usd=n*price`. A `None` result raises `SocialFetchIncomplete(posts, ["budget_exhausted"])`.
  3. GET with `Authorization: Bearer …` and params `query`, `max_results=n`, `tweet.fields=created_at,author_id,public_metrics,referenced_tweets`, `sort_order=recency`, `start_time` (if `since`; ISO with `Z`) and `next_token` (after page 1).
  4. On `httpx.HTTPError`, or `ValueError` from `.json()`, call `keep_reserved(res, reason=...)` and raise `SocialFetchIncomplete(posts, ["HTTPStatusError:429" | "<ExcName>"])`.
  5. Otherwise `settle(res, actual_usd=len(data)*price, detail={"query": query, "requested": n, "returned": len(data)})`.
  6. `remaining -= n` (the requested count, never the returned count). Even endless empty pages with a `next_token` then end within `ceil(max_reads/10)` requests.
  7. Stop when there is no `next_token`.
- **Tweet mapping:** `post_id=id`, `platform="x"`, `source="x"`, `parent_id` = the `referenced_tweets` entry with `type == "replied_to"` (else `None`), `author_hash("x", author_id, salt)`, `title=None`, `url=f"https://x.com/i/web/status/{id}"`, `score=like_count`, `num_comments=reply_count`, `fetched_at` = the clock read after the response. Dedup by id.

**`cashtag_query`:**
- Raises `ValueError` unless `TICKER_RE.fullmatch(ticker)`.
- For an undotted ticker with `use_operator`, it returns `f"${ticker} -is:retweet"`.
- Otherwise (dotted ticker, or no operator) it returns `f'"{ticker}" -is:retweet'`.

**Fakes (`tests/fakes/fake_social.py`):**
- `tweet(i, likes=1) -> dict`: id `str(1000+i)`, created_at `"2026-12-10T21:00:00.000Z"`, author_id `f"u{i}"`, `reply_count` 2.
- `x_transport(responses: list[dict | int], seen: list[httpx.Request], events: list[str] | None = None) -> httpx.MockTransport`. It pops the next response (an `int` means that status), appends the request to `seen`, and appends `f"request:{max_results}"` to `events`.

- [ ] **Step 1: Write the failing tests.**
  - `NOW = datetime(2026, 12, 10, 22, 30, tzinfo=UTC)` (Thu 17:30 ET), `D = date(2026, 12, 10)`.
  - `_SpyLedger(BudgetLedger)` overrides `reserve`/`settle`/`keep_reserved` to append `f"reserve:{usd:.3f}"`, `f"settle:{actual_usd:.3f}"` and `"keep_reserved"` to `self.events`, then call `super()`.
  - `_ledger(tmp_path, x_cap)` builds it with `Settings().budget.model_copy(update={"x_usd_per_trading_session": x_cap, "monthly_usd": 350.0})`, `clock=lambda: NOW`, and sets `events = []`.
```python
async def test_x_search_reserves_before_each_request_and_settles_actual_reads(tmp_path):
    ledger, seen = _ledger(tmp_path, 5.0), []
    t = x_transport([{"data": [tweet(1), tweet(2), tweet(3)], "meta": {"next_token": "n2"}},
                     {"data": [tweet(4), tweet(5)], "meta": {}}], seen, ledger.events)
    src = XPostsSource("tok", ledger, "live", price_per_read=0.005, author_salt="s" * 16, transport=t, clock=lambda: NOW)
    posts = await src.search("q", D, 150, "ingest", since=NOW - timedelta(hours=24), stage="social_ingest")
    assert ledger.events == ["reserve:0.500", "request:100", "settle:0.015",
                             "reserve:0.250", "request:50", "settle:0.010"]
    assert seen[0].headers["Authorization"] == "Bearer tok"
    assert seen[0].url.params["start_time"] == "2026-12-09T22:30:00Z" and "next_token" not in seen[0].url.params
    assert seen[1].url.params["next_token"] == "n2"
    p = posts[0]
    assert (p.post_id, p.platform, p.source, p.score, p.num_comments, p.fetched_at) == ("1001", "x", "x", 1, 2, NOW)
    assert p.url == "https://x.com/i/web/status/1001" and p.author_hash not in ("", "u1")
    assert ledger.session_spent(D, "x") == pytest.approx(0.025)

async def test_x_search_stops_with_partial_posts_when_budget_refuses(tmp_path):
    ledger, seen = _ledger(tmp_path, 0.6), []
    t = x_transport([{"data": [tweet(i) for i in range(100)], "meta": {"next_token": "n2"}}], seen)
    src = XPostsSource("tok", ledger, "live", price_per_read=0.005, author_salt="s" * 16, transport=t, clock=lambda: NOW)
    with pytest.raises(SocialFetchIncomplete) as ei:
        await src.search("q", D, 200, "ingest")
    assert len(ei.value.posts) == 100 and ei.value.failures == ["budget_exhausted"] and len(seen) == 1

async def test_x_search_keeps_reservation_when_request_fails(tmp_path):
    ledger, seen = _ledger(tmp_path, 5.0), []
    src = XPostsSource("tok", ledger, "live", price_per_read=0.005, author_salt="s" * 16,
                       transport=x_transport([429], seen), clock=lambda: NOW)
    with pytest.raises(SocialFetchIncomplete) as ei:
        await src.search("q", D, 100, "ingest")
    assert ei.value.posts == [] and ei.value.failures == ["HTTPStatusError:429"]
    assert ledger.events[-1] == "keep_reserved" and ledger.session_spent(D, "x") == pytest.approx(0.5)

async def test_x_search_never_requests_on_non_trading_day_and_always_terminates(tmp_path):
    ledger, seen = _ledger(tmp_path, 5.0), []
    sat = datetime(2026, 12, 12, 22, 30, tzinfo=UTC)
    src = XPostsSource("tok", ledger, "live", price_per_read=0.005, author_salt="s" * 16,
                       transport=x_transport([], seen), clock=lambda: sat)
    assert await src.search("q", date(2026, 12, 14), 600, "ingest") == [] and seen == [] and ledger.events == []
    endless, seen2 = [{"meta": {"result_count": 0, "next_token": "again"}}] * 10, []
    src2 = XPostsSource("tok", ledger, "live", price_per_read=0.005, author_salt="s" * 16,
                        transport=x_transport(endless, seen2), clock=lambda: NOW)
    assert await src2.search("q", D, 250, "ingest") == []
    assert [r.url.params["max_results"] for r in seen2] == ["100", "100", "50"]

def test_cashtag_query_validates_ticker_and_repr_hides_secrets(tmp_path):
    assert cashtag_query("GME", use_operator=True) == "$GME -is:retweet"
    assert cashtag_query("GME", use_operator=False) == '"GME" -is:retweet'
    assert cashtag_query("BRK.B", use_operator=True) == '"BRK.B" -is:retweet'
    with pytest.raises(ValueError):
        cashtag_query("GME OR $AMC", use_operator=True)
    src = XPostsSource("secret-token", _ledger(tmp_path, 5.0), "live", price_per_read=0.005, author_salt="salt-salt-salt-16")
    assert "secret-token" not in repr(src) and "salt-salt-salt-16" not in repr(src)
```
- [ ] **Step 2: Run** `uv run pytest tests/social/test_x_posts.py::test_x_search_reserves_before_each_request_and_settles_actual_reads tests/social/test_x_posts.py::test_x_search_stops_with_partial_posts_when_budget_refuses tests/social/test_x_posts.py::test_x_search_keeps_reservation_when_request_fails tests/social/test_x_posts.py::test_x_search_never_requests_on_non_trading_day_and_always_terminates tests/social/test_x_posts.py::test_cashtag_query_validates_ticker_and_repr_hides_secrets -q`. Expect FAIL: `ModuleNotFoundError` (`squeeze_hunter.social.x_posts`).
- [ ] **Step 3: Implement** as specified. Add the config fields and the YAML.
- [ ] **Step 4: Run** the Step 2 command; expect PASS. Then run the fast suite.
- [ ] **Step 5: Commit**
```bash
git add src/squeeze_hunter/social/x_posts.py tests/social/test_x_posts.py tests/fakes/fake_social.py src/squeeze_hunter/config.py config/settings.example.yml
git commit -m 'feat(social): Search recent X posts with a ledger reservation before every request' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 7: ingest_social (partial failures, sessions, symbols, freshness)

**Files:**
- Create: `src/squeeze_hunter/social/ingest.py`, `tests/social/test_ingest.py`.
- Modify: `src/squeeze_hunter/config.py` (`SocialCfg`: `lookback_hours: int = 24`, `symbols_refresh_days: int = 7`); `config/settings.example.yml`; `.env.example` lines 37-41.
- The `.env.example` section is renamed to "Social ingest (agent layer)". It keeps the three `REDDIT_*` keys, with the comment that the f4 factor stays dormant and these now feed `social_ingest`. It adds:
  - `SOCIAL_AUTHOR_SALT=` with the comment: at least 16 random chars, e.g. `openssl rand -hex 16`; no social source runs without it; changing it breaks unique-author counts across the change.
  - `X_BEARER_TOKEN=` with the comment: X pay-per-use token, used only when `social.x.enabled` is true.

**Interfaces:**
- Consumes: Tasks 1-6, `BudgetLedger.session_spent` (P2), `record_freshness` / `read_freshness` / `recorded_age_days` (`ingest/freshness.py:31-95`), `trading_calendar.NY` / `is_trading_day` / `next_session`.
- Produces:
```python
def social_session(now: datetime) -> date
@dataclass
class SocialIngestReport:
    session: date
    reddit_posts: int = 0
    x_posts: int = 0
    failures: list[str] = field(default_factory=list)
    symbols: str = "skipped"               # "updated" | "skipped:fresh" | "skipped:no_fetcher" | "failed:<Exc>"
    @property
    def ok(self) -> bool                   # not failures
async def ingest_social(cache: ParquetCache, settings: Settings, now: datetime, *,
                        reddit: SocialSource | None, x: XPostsSource | None, ledger: BudgetLedger,
                        symbol_fetch: SymbolFetch | None = None) -> SocialIngestReport
def sources_from_env(settings: Settings, ledger: BudgetLedger, *, namespace: str = "live"
                     ) -> tuple[SocialSource | None, XPostsSource | None]
```
**Order inside `ingest_social`** (a naive `now` is treated as UTC; `session = social_session(now)`; `since = now - lookback_hours`):
1. **Symbols:**
   - If `symbol_fetch` is None, set `"skipped:no_fetcher"`.
   - Otherwise, if `recorded_age_days(root, "symbols", now)` is not None and `< symbols_refresh_days`, set `"skipped:fresh"`.
   - Otherwise fetch, call `SymbolDirectory(cache).refresh(session, ...)`, call `record_freshness(root, "symbols", as_of=now, rows=n, now=now)` and set `"updated"`.
   - Catch `(httpx.HTTPError, OSError, ValueError)`: set `symbols = f"failed:{Exc}"` and append the failure `symbols:{Exc}`.
2. **Reddit** (if `reddit`):
   - Call `fetch_posts(since, now)`.
   - On `SocialFetchIncomplete`, keep `e.posts` and prefix each failure with `reddit:`.
   - On `(httpx.HTTPError, TimeoutError, OSError)`, record `reddit:{Exc}`.
   - `archive.append(session, posts)` happens immediately, and `reddit_posts = len(posts)`.
3. **X** (only if `x` and `settings.social.x.enabled` and `is_trading_day(now.astimezone(NY).date())`):
   - `per_query = discovery_reads_per_day // len(discovery_queries)`.
   - For each query `i`, call `x.search(q, session, per_query, "ingest", since=since, stage="social_ingest")` and append its posts.
   - The first failure (`SocialFetchIncomplete`, archiving `e.posts` and prefixing `x:q{i}:`; or the transport errors above) stops the remaining queries.
4. **Freshness:** `record_freshness(root, "social_posts", ...)` with:
   - `as_of` = the newest `created_at` archived this run, else the previous stamp's `as_of`, else `since`;
   - `rows = reddit_posts + x_posts`;
   - `note = "partial: " + "; ".join(failures)` when there are failures, else `None`.

   Then log `social_ingest_complete` and return the report. Programming errors propagate.

**`sources_from_env`:**
- Read `SOCIAL_AUTHOR_SALT` with `os.environ.get`. If it is missing or shorter than 16, log `social_author_salt_missing` and return `(None, None)`.
- **Reddit:** when `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET` and `REDDIT_USER_AGENT` are all set, use a lazy `from squeeze_hunter.social.reddit_posts import RedditPostsSource` and call `from_credentials(...)`.
- **X:** build `XPostsSource(token, ledger, namespace, price_per_read=settings.budget.prices.x_post_read_usd, author_salt=salt)` only when `settings.social.x.enabled` and `X_BEARER_TOKEN` is set. Never log values.

- [ ] **Step 1: Write the failing tests.**
  - `NOW = datetime(2026, 12, 10, 22, 30, tzinfo=UTC)`, `D = date(2026, 12, 10)`, `SALT = "s" * 16`.
  - `_budget(x)` is `Settings().budget.model_copy(update={"x_usd_per_trading_session": x, "monthly_usd": 350.0})`.
  - `submission` comes from `tests/fakes/fake_praw.py` (Task 5).
```python
async def test_social_ingest_keeps_partial_results_on_rate_limit(tmp_path):
    cache, ledger = ParquetCache(root=tmp_path), BudgetLedger(tmp_path, _budget(5.0), clock=lambda: NOW)
    s = Settings()
    s.social.reddit.tier1, s.social.reddit.tier2, s.social.reddit.tier1_comment_posts = ["wallstreetbets", "Shortsqueeze"], [], 0
    s.social.x.enabled, s.social.x.discovery_queries, s.social.x.discovery_reads_per_day = True, ["q-one", "q-two"], 400
    praw = FakeReddit({"wallstreetbets": FakeSubreddit(new_items=[submission(1, NOW, 1, 10), submission(2, NOW, 2, 5)]),
                       "Shortsqueeze": FakeSubreddit(fail_after=0, error=ResponseException(SimpleNamespace(status_code=429)))})
    reddit = RedditPostsSource(praw, s.social.reddit, SALT, clock=lambda: NOW)
    seen = []
    x = XPostsSource("tok", ledger, "live", price_per_read=0.005, author_salt=SALT, clock=lambda: NOW,
                     transport=x_transport([{"data": [tweet(1), tweet(2)], "meta": {"next_token": "n2"}}, 429], seen))
    report = await ingest_social(cache, s, NOW, reddit=reddit, x=x, ledger=ledger)
    assert (report.session, report.reddit_posts, report.x_posts) == (D, 2, 2)
    assert report.failures == ["reddit:r/Shortsqueeze:ResponseException:429", "x:q0:HTTPStatusError:429"]
    assert len(seen) == 2                                    # q-two never sent after the failure
    posts = SocialArchive(cache).read(D, D, cutoff=NOW + timedelta(hours=1))
    assert sorted(p.platform for p in posts) == ["reddit", "reddit", "x", "x"]
    stamp = read_freshness(tmp_path)["social_posts"]
    assert stamp["rows"] == 4
    assert stamp["note"] == "partial: reddit:r/Shortsqueeze:ResponseException:429; x:q0:HTTPStatusError:429"
    assert ledger.session_spent(D, "x") == pytest.approx(2 * 0.005 + 100 * 0.005)   # settled page + kept 429 reservation

async def test_social_ingest_on_saturday_keys_monday_and_reads_no_x(tmp_path):
    sat, mon = datetime(2026, 12, 12, 22, 30, tzinfo=UTC), date(2026, 12, 14)
    cache, ledger = ParquetCache(root=tmp_path), BudgetLedger(tmp_path, _budget(5.0), clock=lambda: sat)
    s = Settings()
    s.social.x.enabled, s.social.x.discovery_queries = True, ["q-one"]
    post = make_post(created_at=sat - timedelta(hours=1), fetched_at=sat)
    fake, seen = FakeRedditSource([[post]]), []
    x = XPostsSource("tok", ledger, "live", price_per_read=0.005, author_salt=SALT,
                     transport=x_transport([], seen), clock=lambda: sat)
    report = await ingest_social(cache, s, sat, reddit=fake, x=x, ledger=ledger)
    assert (report.session, report.failures, report.x_posts) == (mon, [], 0)
    assert fake.calls == [(sat - timedelta(hours=24), sat)]
    assert seen == [] and ledger.session_spent(mon, "x") == 0.0
    assert [p.post_id for p in SocialArchive(cache).read(mon, mon, cutoff=sat)] == [post.post_id]
    stamp = read_freshness(tmp_path)["social_posts"]
    assert (stamp["note"], stamp["rows"], stamp["as_of"]) == (None, 1, post.created_at.isoformat())

def test_social_session_uses_et_date_and_rolls_non_trading_days_forward():
    assert social_session(datetime(2026, 12, 11, 22, 30, tzinfo=UTC)) == date(2026, 12, 11)   # Fri 17:30 ET
    assert social_session(datetime(2026, 12, 12, 0, 30, tzinfo=UTC)) == date(2026, 12, 11)    # Fri 19:30 ET, Sat UTC
    assert social_session(datetime(2026, 12, 12, 22, 30, tzinfo=UTC)) == date(2026, 12, 14)   # Sat -> Mon
    assert social_session(datetime(2026, 12, 24, 22, 30, tzinfo=UTC)) == date(2026, 12, 24)   # half day trades
    assert social_session(datetime(2026, 12, 25, 22, 30, tzinfo=UTC)) == date(2026, 12, 28)   # Christmas

async def test_ingest_social_refreshes_symbols_weekly_and_survives_fetch_failure(tmp_path):
    calls = []
    async def fetch():
        calls.append(1)
        return NASDAQ, OTHER          # import the fixtures from tests.social.test_symbols
    s, ledger = Settings(), BudgetLedger(tmp_path, _budget(0.0), clock=lambda: NOW)
    run = lambda now: ingest_social(ParquetCache(root=tmp_path), s, now, reddit=None, x=None, ledger=ledger, symbol_fetch=fetch)
    assert (await run(NOW)).symbols == "updated"
    assert (await run(NOW + timedelta(days=2))).symbols == "skipped:fresh"
    assert (await run(NOW + timedelta(days=7))).symbols == "updated" and len(calls) == 2
    async def down():
        raise httpx.ConnectError("down")
    r = await ingest_social(ParquetCache(root=tmp_path / "b"), s, NOW, reddit=FakeRedditSource([[make_post()]]),
                            x=None, ledger=ledger, symbol_fetch=down)
    assert r.symbols == "failed:ConnectError" and r.failures == ["symbols:ConnectError"] and r.reddit_posts == 1

def test_sources_from_env_requires_salt_and_enabled_x(tmp_path, monkeypatch):
    for k in ("SOCIAL_AUTHOR_SALT", "REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "REDDIT_USER_AGENT", "X_BEARER_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    s, ledger = Settings(), BudgetLedger(tmp_path, _budget(0.0), clock=lambda: NOW)
    s.social.x.enabled = True
    monkeypatch.setenv("X_BEARER_TOKEN", "tok")
    assert sources_from_env(s, ledger) == (None, None)
    monkeypatch.setenv("SOCIAL_AUTHOR_SALT", "short")
    assert sources_from_env(s, ledger) == (None, None)
    monkeypatch.setenv("SOCIAL_AUTHOR_SALT", SALT)
    reddit, x = sources_from_env(s, ledger)
    assert reddit is None and isinstance(x, XPostsSource) and x.price_per_read == s.budget.prices.x_post_read_usd
    for k, v in (("REDDIT_CLIENT_ID", "id"), ("REDDIT_CLIENT_SECRET", "sec"), ("REDDIT_USER_AGENT", "ua")):
        monkeypatch.setenv(k, v)
    s.social.x.enabled = False
    reddit, x = sources_from_env(s, ledger)
    assert isinstance(reddit, RedditPostsSource) and x is None
```
- [ ] **Step 2: Run** `uv run pytest tests/social/test_ingest.py::test_social_ingest_keeps_partial_results_on_rate_limit tests/social/test_ingest.py::test_social_ingest_on_saturday_keys_monday_and_reads_no_x tests/social/test_ingest.py::test_social_session_uses_et_date_and_rolls_non_trading_days_forward tests/social/test_ingest.py::test_ingest_social_refreshes_symbols_weekly_and_survives_fetch_failure tests/social/test_ingest.py::test_sources_from_env_requires_salt_and_enabled_x -q`. Expect FAIL: `ModuleNotFoundError` (`squeeze_hunter.social.ingest`).
- [ ] **Step 3: Implement** as specified. Add the config fields, the YAML (`lookback_hours: 24`, `symbols_refresh_days: 7` with one-line comments) and the `.env.example` text.
- [ ] **Step 4: Run** the Step 2 command; expect PASS. Then run the fast suite.
- [ ] **Step 5: Commit**
```bash
git add src/squeeze_hunter/social/ingest.py tests/social/test_ingest.py src/squeeze_hunter/config.py config/settings.example.yml .env.example
git commit -m 'feat(social): Ingest Reddit and X into session partitions and keep partial results on failure' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 8: RuntimeContext social jobs

**Files:**
- Modify: `src/squeeze_hunter/runtime.py`:
  - imports at lines 34-39: add `previous_session`;
  - new fields after `state_store` (line 100);
  - new methods after `ingest_eod_safe` (lines 475-481), mirroring its shape.
- Modify: `src/squeeze_hunter/config.py` (`SocialCfg.premarket_lookback_hours: int = 14`); `config/settings.example.yml`.
- Create: `tests/runtime/test_social_jobs.py`.

**Interfaces:**
- Consumes: `ingest_social`, `sources_from_env`, `SocialArchive`, `cashtag_query`, `extract_candidates`, `make_blocklist`, `TICKER_RE`, `fetch_symbol_files`, `BudgetLedger(root, cfg, *, clock)` (P2), `PlanSlot` and `RuntimeContext.plan_slots` (P2), `previous_session` (P1), and the existing `_notify` (`runtime.py:266`).
- Produces (fields are `None` by default; P5 reuses them):
```python
social_sources: tuple[SocialSource | None, XPostsSource | None] | None = None
budget_ledger: BudgetLedger | None = None
symbol_fetch: SymbolFetch | None = None
def _social_sources(self) -> tuple[SocialSource | None, XPostsSource | None]
def _budget(self) -> BudgetLedger
async def social_ingest(self, now: datetime) -> SocialIngestReport
async def social_ingest_safe(self, now: datetime) -> bool
async def social_premarket(self, now: datetime) -> None
async def social_premarket_safe(self, now: datetime) -> bool
```
**Helpers:**
- `_social_sources()` caches `(None, None)` when `mode == "sim"` (sim never builds network clients from env); otherwise it caches `sources_from_env(self.settings, self._budget())`.
- `_budget()` lazily builds `BudgetLedger(self.cache.root, self.settings.budget, clock=lambda: datetime.now(UTC))`.

**`social_ingest`:**
- The symbol fetcher is `self.symbol_fetch`; when that is `None`, it is `fetch_symbol_files` in paper/live and `None` in sim.
- It calls `ingest_social(...)`. When `report.failures` is non-empty it sends `_notify(f"squeeze-hunter social ingest problems (session {report.session}): " + "; ".join(report.failures), severity=Severity.LOW)`.

**`social_premarket`:**
1. Let `today = now.astimezone(NY).date()`. If it is not a trading day, log `social_premarket_skipped_non_trading_day` and return.
2. Read `slot = self.plan_slots.get("agent")`. Unless `slot` exists with `slot.session == previous_session(today)`, `slot.status == "ok"` and non-empty rows, log `social_premarket_no_plan` and return.
3. Tickers are the sorted unique `row["ticker"]` values that pass `TICKER_RE.fullmatch`; log any that are dropped. Let `since = now - premarket_lookback_hours`.
4. **Reddit:** call `fetch_posts(since, now)`, with the same catches as `ingest_social`. Keep posts whose `extract_candidates(f"{title or ''} {text}", blocklist=make_blocklist(cfg.ticker_blocklist))` keys meet the planned tickers, rewrite them with `model_copy(update={"fetched_by": "premarket"})`, and append them to partition `today`.
5. **X** (if a source exists and `x.enabled`): for each ticker, call `search(cashtag_query(t, use_operator=cfg.x.use_cashtag_operator), today, cfg.x.reads_per_candidate, "premarket", since=since, stage="social_premarket")`. Stop at the first failure.
6. If anything failed, send a LOW alert.

The `*_safe` wrappers catch `Exception`, call `log.exception("social_ingest_failed" / "social_premarket_failed", as_of=...)` and return `False`. This is the existing `*_safe` contract, and programming errors surface here.

- [ ] **Step 1: Write the failing tests.**
  - `_rc(tmp_path, **kw)` builds `RuntimeContext(cache=ParquetCache(root=tmp_path), settings=Settings(), tickers=[], mode="sim", **kw)`.
  - `_budget` is the same helper as in Task 7.
  - `_Alerts` is a dataclass with `sent: list = field(default_factory=list)`; its `async def send(self, text, severity)` appends `(text, severity)` to `sent`.
  - `MON = datetime(2026, 12, 14, 12, 30, tzinfo=UTC)` (07:30 ET).
```python
async def test_social_ingest_safe_archives_and_sends_low_alert_on_failures(tmp_path):
    post = make_post(created_at=datetime(2026, 12, 10, 21, tzinfo=UTC), fetched_at=datetime(2026, 12, 10, 22, 31, tzinfo=UTC))
    rc = _rc(tmp_path, social_sources=(FakeRedditSource([SocialFetchIncomplete([post], ["r/b:RequestException"])]), None),
             symbol_fetch=None)
    rc.alerts = _Alerts()
    assert await rc.social_ingest_safe(datetime(2026, 12, 10, 22, 30, tzinfo=UTC)) is True
    assert [p.post_id for p in SocialArchive(rc.cache).read(date(2026, 12, 10), date(2026, 12, 10), cutoff=MON)] == ["t3_p1"]
    (text, sev), = rc.alerts.sent
    assert sev is Severity.LOW and "reddit:r/b:RequestException" in text

async def test_social_ingest_safe_returns_false_on_programming_error(tmp_path):
    rc = _rc(tmp_path, social_sources=(FakeRedditSource([AttributeError("bug")]), None))
    assert await rc.social_ingest_safe(datetime(2026, 12, 10, 22, 30, tzinfo=UTC)) is False

def test_runtime_sim_mode_never_builds_social_sources_from_env(tmp_path, monkeypatch):
    for k, v in (("SOCIAL_AUTHOR_SALT", "s" * 16), ("REDDIT_CLIENT_ID", "id"), ("REDDIT_CLIENT_SECRET", "x"),
                 ("REDDIT_USER_AGENT", "ua"), ("X_BEARER_TOKEN", "tok")):
        monkeypatch.setenv(k, v)
    assert _rc(tmp_path)._social_sources() == (None, None)

async def test_social_premarket_archives_planned_ticker_posts_as_premarket(tmp_path):
    rc = _rc(tmp_path)
    rc.settings.social.x.enabled = True
    rc.budget_ledger = BudgetLedger(tmp_path, _budget(5.0), clock=lambda: MON)
    seen = []
    x = XPostsSource("tok", rc.budget_ledger, "live", price_per_read=0.005, author_salt="s" * 16, clock=lambda: MON,
                     transport=x_transport([{"data": [tweet(1)], "meta": {}}], seen))
    reddit = FakeRedditSource([[make_post(post_id="t3_g", text="$GME overnight"), make_post(post_id="t3_a", text="AMC only")]])
    rc.social_sources = (reddit, x)
    rc.plan_slots["agent"] = PlanSlot(source="agent", session=date(2026, 12, 11), status="ok",
                                      score_threshold=0.6, rows=[{"ticker": "GME"}])
    assert await rc.social_premarket_safe(MON) is True
    got = SocialArchive(rc.cache).read(date(2026, 12, 14), date(2026, 12, 14), cutoff=MON, fetched_by=None)
    assert {p.post_id for p in got} == {"t3_g", "1001"} and {p.fetched_by for p in got} == {"premarket"}
    assert reddit.calls == [(MON - timedelta(hours=14), MON)]
    assert [(r.url.params["query"], r.url.params["max_results"]) for r in seen] == [("$GME -is:retweet", "40")]

async def test_social_premarket_noops_on_holiday_and_on_stale_or_failed_slot(tmp_path):
    reddit = FakeRedditSource([])
    rc = _rc(tmp_path, social_sources=(reddit, None))
    rc.plan_slots["agent"] = PlanSlot(source="agent", session=date(2026, 12, 24), status="ok",
                                      score_threshold=0.6, rows=[{"ticker": "GME"}])
    assert await rc.social_premarket_safe(datetime(2026, 12, 25, 12, 30, tzinfo=UTC)) is True   # Christmas
    rc.plan_slots["agent"] = PlanSlot(source="agent", session=date(2026, 12, 10), status="ok",
                                      score_threshold=0.6, rows=[{"ticker": "GME"}])
    assert await rc.social_premarket_safe(MON) is True                                         # stale slot
    rc.plan_slots["agent"] = PlanSlot(source="agent", session=date(2026, 12, 11), status="failed:deadline",
                                      score_threshold=0.6, rows=[])
    assert await rc.social_premarket_safe(MON) is True
    assert reddit.calls == []
```
- [ ] **Step 2: Run** `uv run pytest tests/runtime/test_social_jobs.py::test_social_ingest_safe_archives_and_sends_low_alert_on_failures tests/runtime/test_social_jobs.py::test_social_ingest_safe_returns_false_on_programming_error tests/runtime/test_social_jobs.py::test_runtime_sim_mode_never_builds_social_sources_from_env tests/runtime/test_social_jobs.py::test_social_premarket_archives_planned_ticker_posts_as_premarket tests/runtime/test_social_jobs.py::test_social_premarket_noops_on_holiday_and_on_stale_or_failed_slot -q`. Expect FAIL: `TypeError: RuntimeContext.__init__() got an unexpected keyword argument 'social_sources'`.
- [ ] **Step 3: Implement** as specified. Add `premarket_lookback_hours: 14` to the config and the YAML.
- [ ] **Step 4: Run** the Step 2 command; expect PASS. Then run the fast suite.
- [ ] **Step 5: Commit**
```bash
git add src/squeeze_hunter/runtime.py tests/runtime/test_social_jobs.py src/squeeze_hunter/config.py config/settings.example.yml
git commit -m 'feat(runtime): Add social ingest and premarket social delta jobs with safe wrappers' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

### Task 9: Per-job day_of_week, new job specs, social_ingest wiring

**Files:**
- Modify: `src/squeeze_hunter/scheduler.py`:
  - `list_job_specs` (lines 16-72): every cron spec gains `"day_of_week": "mon-fri"`, and four specs are added (below);
  - `build_scheduler` line 87: replace `day_of_week="mon-fri"` with `day_of_week=spec.get("day_of_week", "mon-fri")`.
- Modify: `src/squeeze_hunter/cli.py` `_build_runtime_callbacks`: docstring at lines 57-71 and the dict at lines 92-103.
- Modify: `tests/test_scheduler.py` (lines 4-15 and 24-37) and `tests/test_cli_callbacks.py` (lines 57-85).

**Interfaces:**
- Consumes: `RuntimeContext.social_ingest_safe` (Task 8).
- Produces: new specs, all `"trigger": "cron"` with `"tz": _TZ`:

| id | hour:minute | day_of_week | doc |
| --- | --- | --- | --- |
| `social_ingest` | 17:30 | `mon-sun` | "Reddit (every day) + X discovery (trading days) into social_posts/{session}" |
| `agent_run` | 18:00 | `mon-fri` | "Agent pipeline; wired in P5" |
| `social_premarket` | 07:30 | `mon-fri` | "Overnight Reddit + X delta for planned tickers; wired in P5" |
| `agent_recheck` | 07:45 | `mon-fri` | "Pre-market recheck of planned entries; wired in P5" |

Callbacks:
- `"social_ingest": _job(lambda now: rc.social_ingest_safe(now=now))`
- `"social_premarket": None`, `"agent_run": None` and `"agent_recheck": None`, each with the comment `# P5 wires this`.

- [ ] **Step 1: Write the failing tests.**
  - In `tests/test_scheduler.py`, add the four ids to the set in `test_scheduler_has_expected_jobs`, and add `"social_ingest": lambda: None` to `test_build_scheduler_registers_all_jobs`, asserting `"social_ingest"` is registered.
  - Add the following (import `CronTrigger` from `apscheduler.triggers.cron`):
```python
def test_cron_specs_carry_day_of_week():
    specs = {s["id"]: s for s in list_job_specs()}
    assert {k: specs["social_ingest"][k] for k in ("hour", "minute", "day_of_week")} == {
        "hour": 17, "minute": 30, "day_of_week": "mon-sun"}
    assert [(specs[j]["hour"], specs[j]["minute"]) for j in ("agent_run", "social_premarket", "agent_recheck")] == [
        (18, 0), (7, 30), (7, 45)]
    for jid in ("ingest_eod", "nightly_scan", "premarket_data", "premarket_verify", "moc_decision", "eod_close",
                "agent_run", "social_premarket", "agent_recheck"):
        assert specs[jid]["day_of_week"] == "mon-fri", jid
    assert all(s["tz"] == "America/New_York" for s in specs.values() if s["trigger"] == "cron")

def test_build_scheduler_applies_each_spec_day_of_week():
    sched = build_scheduler({s["id"]: (lambda: None) for s in list_job_specs()})
    dow = {j.id: {f.name: str(f) for f in j.trigger.fields}["day_of_week"]
           for j in sched.get_jobs() if isinstance(j.trigger, CronTrigger)}
    assert dow["social_ingest"] == "mon-sun" and dow["eod_close"] == "mon-fri" and dow["agent_run"] == "mon-fri"
```
  - In `tests/test_cli_callbacks.py::test_runtime_callbacks_wires_critical_jobs`, add `assert callable(cbs["social_ingest"])` and `assert cbs["social_premarket"] is None and cbs["agent_run"] is None and cbs["agent_recheck"] is None`. Also add:
```python
async def test_social_ingest_callback_awaits_social_ingest_safe():
    rc = MagicMock()
    rc.social_ingest_safe = AsyncMock(return_value=True)
    pending: set[asyncio.Task[Any]] = set()
    await _build_runtime_callbacks(rc, pending)["social_ingest"]()
    await asyncio.gather(*list(pending))
    rc.social_ingest_safe.assert_awaited_once()
```
- [ ] **Step 2: Run** `uv run pytest tests/test_scheduler.py::test_scheduler_has_expected_jobs tests/test_scheduler.py::test_cron_specs_carry_day_of_week tests/test_scheduler.py::test_build_scheduler_applies_each_spec_day_of_week tests/test_cli_callbacks.py::test_runtime_callbacks_wires_critical_jobs tests/test_cli_callbacks.py::test_social_ingest_callback_awaits_social_ingest_safe -q`. Expect FAIL: `KeyError: 'social_ingest'` / an `AssertionError` on the missing ids.
- [ ] **Step 3: Implement** the spec entries, the `build_scheduler` change and the callbacks dict. Update the `_build_runtime_callbacks` docstring with "P3 wires social_ingest; P5 wires social_premarket, agent_run, agent_recheck".
- [ ] **Step 4: Run** the Step 2 command, plus `uv run pytest tests/test_scheduler_execution.py tests/test_cli_callbacks.py::test_runtime_callbacks_covers_all_scheduler_job_ids -q`; expect PASS. Then run the fast suite and the full suite `uv run pytest -q` (the golden test stays green).
- [ ] **Step 5: Commit**
```bash
git add src/squeeze_hunter/scheduler.py src/squeeze_hunter/cli.py tests/test_scheduler.py tests/test_cli_callbacks.py
git commit -m 'feat(scheduler): Give each job its own day_of_week and run social_ingest daily at 17:30 ET' -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01LgLHZTk96ETU4QhfnhZgM7'
```

---

## Self-review

| Spec / index requirement | Task |
| --- | --- |
| §5: `list_job_specs` per-job `day_of_week`; existing jobs stay `mon-fri` | 9 |
| §5 schedule: `social_ingest` 17:30 daily, with Reddit every day and X on trading days | 7 (behaviour), 9 (spec + wiring) |
| §5 schedule: `social_premarket` 07:30, overnight Reddit + X delta for planned tickers only, `is_trading_day` no-op | 8 (method), 9 (spec); wiring in P5 |
| §5 schedule: `agent_run` 18:00 and `agent_recheck` 07:45 job specs | 9 (specs only; P5 wires them) |
| §5.1 Reddit: PRAW script app, read-only, `to_thread`, tier1 `.new()` over 24 h plus top-level comments of the top 30 posts, tier2 `.hot()` | 5, 7 |
| §5.1 X: httpx bearer `/2/tweets/search/recent`, trading days only, discovery queries up to 600 reads, `reads_per_candidate` 40, reserve `max_results × price` before sending, cashtag fallback | 6, 7, 8 |
| §5.1 archive: one row per post (dedup `platform, post_id`), `SocialPost` schema, `fetched_by`, salted SHA-256 `author_hash` (no raw handles), read with `fetched_at <= cutoff`, kept indefinitely, never committed, git-ignore test | 1, 4 |
| §5.1 symbol directory: weekly dated append-only `reference/symbols__{session}`, as-of reads, ETF/test/warrant/unit/rights exclusion | 3, 7 |
| §5.1: separate `SocialSource` protocol; `RedditProvider` (f4) untouched | 1 |
| §5.2 ticker rule (regex before any cache path, blocklist for non-cashtag mentions) — the symbol-snapshot membership check is P4's | 2 |
| §3 / index: date keys are the ET trading session, never the UTC date | 7 (`social_session`), 4 |
| §9: specific exceptions only; programming errors reach `*_safe` | 5, 6, 7, 8 |
| §11 `social` config and secrets in `.env` read at point of use, never logged | 2, 5, 6, 7, 8 |
| Freshness stamp `social_posts` with the failure note | 7 |
| Index RF2 / RF4 | 7 / 2 |
| Contract: `RuntimeContext.social_ingest_safe`, `social_premarket_safe` | 8 |

**Not placed:**
- **`social.retention`:** omitted on purpose (CONTRACT NOTE 8).
- **Whether X's cashtag operator is available on pay-per-use:** this can't be verified without a live token. The `social.x.use_cashtag_operator` switch and the keyword fallback make it an owner check.
- **Out of scope here:** CLAUDE.md and README edits (spec §12) and the weekend archive's triage on Monday belong to later phases.
- **Pre-existing issue (not fixed here):** `ParquetCache._SAFE_PARTITION_RE` uses `.match` with `$`, so a key ending in `\n` passes the path guard. P3 never builds such a key, because tickers are validated with `TICKER_RE.fullmatch` after `strip()`.
