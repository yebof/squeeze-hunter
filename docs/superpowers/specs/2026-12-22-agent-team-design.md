# Agent Team — Design Document

| Field | Value |
| --- | --- |
| Status | Approved by the owner 2026-12-22 |
| Author | yebof (decisions), Claude (design) |
| Date | 2026-12-22 |
| Supersedes | The serial agent chain and social-first discovery of `2026-12-12-agent-decision-layer-design.md` (its §5.1–5.6, §5.8, §5.9, §5.11). Its evidence, budget and record rules stay. |

## 1. Intent

squeeze-hunter should be **driven by AI agents, fully automatic, and built to catch large moves**: stocks that double or go up several times in a short squeeze. Owner's words, 2026-12-21/22: mainly agent-driven; social-discussion, technical and factor-management agents at the core, more if needed, with a clear structure; simplify and run efficiently; no approval step, but a human may step in; do not fuss over one or two days, look at the success rate.

Four agents analyse and decide. Scripts collect data, do all arithmetic, enforce limits and keep score.

**Success** has one definition everywhere: the stock's close reaches **2x** the entry price within **126 sessions**. 3x and 5x are recorded as well. Daily and weekly moves are never scored.

## 2. What the data says

Base-rate study, 2026-12-22: FINRA short interest for the whole market, SEC share counts at the time, Yahoo prices, 2018 to 2026. Two independent reviews reproduced it and corrected its conclusions. Stocks with short interest of at least 15% of shares outstanding that closed above their 60-day high on 3x volume (386 cases):

| Reached within 126 sessions | 2x | 3x | 5x |
| --- | --- | --- | --- |
| Measured, stocks still listed today | 18.9% | 6.0% | 2.6% |
| Planning figure after a survivorship allowance | 13–18% | – | – |

**Recomputed with the production code on 2026-12-22** (every settlement, SEC directory, better name matching: 58% of liquid symbols matched instead of 38%): **630 cases, 2x 16.7%, 3x 5.6%, 5x 2.5%**, about 70 a year; mean +8.1% a trade, median -31%. Without 2020: 2x 13.4%, mean -0.5%. The rest of this section keeps the study's figures; the conclusions are the same.

- **The rule alone is about break-even.** With a 30% stop, a 40% trail and a 126-session limit the mean was +14.6% a trade, but half of that is one GME trade. Without 2020 entries it was -0.3%. The median trade lost 18%.
- **Luck of the year dominates.** The 2x rate was 0% in 2018 and 2022 and 43% in 2020.
- **The breakout adds a little.** In the same months, similar stocks on ordinary days doubled 14–16% of the time (about 9% without 2020). The breakout adds about 3 to 5 points and no measurable profit.
- **Days to cover does not work as a filter.** At 5 or more it doubled 6.1% of the time, below its low-short-interest control.
- **Today's exits cut winners.** With a 12% stop and 21 sessions the later doublers returned a median of 6%; with the wide exits, 91%. Wide exits are still not proven better on all trades.

**The agents' job in one number:** leaving out 2020, trades that doubled returned +89% on average and the others -15%. Break-even is a 2x rate of about **15%**, and a +10% average trade needs about **24%**. The team must raise the success rate of its buys from about 15% to about 25%.

Not known: how delisted names behaved (30–40% of heavily shorted names have no free price history), and whether any agent can add those ten points. The study matched share counts for only about 38% of liquid symbols, so live there should be more cases than the 13 to 69 a year (average 43) it found.

Study code and logs: `/home/yebo/squeeze-study` (`analyze2.log`, `check_stats/`, `check_code/`, `target.log`), outside the repository.

## 3. Goals, non-goals, anti-goals

**Goals**
- One automatic run per trading day that needs no input and ends with a one-page report in Chinese.
- Every agent judgement is stored and scored, bought or not.
- Low running cost: at most 14 model calls and an estimated less than $1 a day.
- One clear structure: one folder per agent, one short pipeline.

**Non-goals (v1)**: options data, news feeds, broker orders, intraday runs, automatic prompt edits, more than four agents.

**Anti-goals**
- An agent changing a hard limit, sizing by its own confidence, or turning on real money.
- Selling a position only because it dipped.
- Presenting a lucky year as skill.
- Buying on social heat alone.

## 4. Approaches

| | Approach | Trade-off |
| --- | --- | --- |
| A | Add prompts to the current serial chain | Smallest change; one long chain, and nobody can tell which part is right |
| **B** | **A small agent team in this repository** | **Each agent is scored separately; reuses the budget, record and evidence code; replaces the old chain** |
| C | Build it inside `quant-agent` | Ready Alpaca execution, but that code treats the whole account as its own and would sell squeeze positions by its rules |

The owner shaped B on 2026-12-22: first a seven-agent version, then this simplified one, with the approval step removed. Borrowed from `quant-agent` as patterns, not code: parallel analysts, prices computed in Python, replaying a logged input against a new prompt. Avoided: sizing by conviction, a risk agent that can veto the whole plan, and an analyst that reads every stock every day (46% of that project's model spend, about 97% neutral answers).

## 5. Daily run

A systemd user timer fires at 19:00 America/New_York on weekdays (and at 21:00, 23:00 and 06:30 to try again after an outage; a finished evening costs nothing), starts one process and lets it exit (`Persistent=true`, so a machine that was off runs it on wake). `squeeze-hunter team run` is the same thing by hand. It may run at any time between 18:00 ET and 08:00 ET the next session, always for the last completed session. On a non-trading day it exits at once.

```
1 collect   script   bars, short interest, share counts, filings, social counts and posts
2 book      script   bring the paper book and the scoreboard up to date for every session since the last run
3 radar     script   score the market; top 10 plus held names
4 analyse   agents   social and technical, in parallel; script builds the fuel sheet
5 decide    agent    portfolio manager: buy / hold / trim / exit
6 limits    script   hard rules; plan stored for the next open
7 report    script   one page, optional Telegram message
First run of a month only: 8 factor manager (agent)   9 test, adopt or roll back (script)
```

Missed sessions: prices and stops are caught up for every trading day; nothing is bought for a session that was not run, and it is recorded as `not_run` with no length limit.

### 5.1 Data

| Data | Source | Rule |
| --- | --- | --- |
| Daily bars | Yahoo | For the **pool** only: every name with short interest of at least 10% of shares (about 400, known from FINRA and SEC data alone), plus held names and names still being scored. Slow, with back-off: Yahoo throttled a bulk download |
| Short interest | FINRA Query API, whole market, every settlement (two a month) | Usable 8 business days after settlement, stale after 50 days |
| Shares outstanding | SEC XBRL frames, by filing | Never today's count for a past date; adjusted for splits between the two dates |
| Filings | SEC EDGAR | Offering forms (S-1, S-3, 424B), past earnings (8-K item 2.02), delisting (Form 25), industry code |
| Next earnings date | Yahoo | Shown when known; never blocks a buy |
| Discussion counts | ApeWisdom public API | Heat ranking only; current values only, so our own history starts on day one |
| Post text | Arctic Shift archive API | Only for tonight's names, a few requests, about 36 hours behind; no service guarantee and it was down on 2026-12-22 |
| Post text, optional | X API | Off until the owner adds `X_BEARER_TOKEN`; existing caps apply |

StockTwits is not used (terms). There is no web scraping. A source that is down gives `no_data`, never zero, and never stops the run. SEC company names are matched to tickers by normalised name, and a ticker whose FINRA volume disagrees with its Yahoo volume by more than 2x is dropped as a likely reused ticker.

### 5.2 Radar (script)

**Pool:** US-listed common stock with short interest of at least 10% of shares, last close at least $2 (price as traded), 20-day median dollar volume at least $2M.

**Tonight's 10 names**, in this order:
1. Breakouts of the last 5 sessions: a close above the 60-day high on at least 3x volume, with short interest of at least 15%.
2. Two places for the pool names with the biggest jump in discussion.
3. The rest by score: a weighted sum of percentile ranks inside the pool, from a fixed column registry in `config/radar.yml`: `si_shares` 3, `volume_ratio` 1, `near_high` 1, and at weight 0 `si_change`, `days_to_cover`, `momentum_20`.

Held names are added on top. Every breakout and the top 50 by score are stored and scored, whether or not the agents saw them.

### 5.3 Agents

All are single structured calls with no tools. A script builds each input packet and stores it with the answer, so any call can be replayed. Every fact cited must be a field key or post id from the packet; the script fills in the value.

| Agent | Input | Output |
| --- | --- | --- |
| **Social** (one call per name with new posts, at most 12 a day: radar names first, then held names) | That name's posts, author count, duplicate share, mention trend | Stage (early / spreading / euphoric / fading / none), organic or coordinated, main bull and bear claims, `p_double` |
| **Technical** (one call for all names) | Script-computed trend, breakout, volume, volatility and extension values | Setup quality, enter now or wait, already extended or not, `p_double` |
| **Portfolio manager** (one call) | Both analysts' cards, the fuel sheet, the book, each agent's scoreboard | Per name: buy / skip, `p_double`, strongest counter-argument, what would prove it wrong. Per holding: hold / trim / exit with a reason code |
| **Factor manager** (monthly) | Radar and agent scoreboards, column registry, trial ledger | At most one proposed change to `radar.yml`, with a hypothesis |

`p_double` is the probability of success as defined in Section 1. Packets state the base rate: about 15% for a breakout, about 9% for other pool names, both with the warning that it swings from 0% to 43% by year.

**Fuel sheet (script):** short interest %, its trend, days to cover, data age, offering filings in the last 90 days, next earnings date when known.

Card status is `ok`, `no_data`, `failed` or `rejected`. A missing social card does not block a buy. A missing technical card or fuel sheet does. Post text never goes past the social agent; the portfolio manager sees labels, numbers and a short summary marked as untrusted.

**Model comparison, 2026-12-22** (`team bakeoff`): the technical reading of past breakouts, without names, dates or prices. 335 cases of even years, AUC within a year with a 90% interval; 0.5 is a coin.

| Model (effort medium) | AUC | Interval | 2x in its top third / rest | Cost |
| --- | --- | --- | --- | --- |
| scripted twin (logistic regression) | 0.508 | 0.42-0.58 | 18.0% / 18.3% | 0 |
| gpt-6.1-sol | 0.572 | 0.47-0.68 | 22.5% / 16.1% | $0.86 |
| gpt-6.2-sol | 0.528 | 0.43-0.63 | 19.8% / 17.4% | $0.94 |
| gpt-6.2-astra | 0.547 | 0.47-0.62 | 19.8% / 17.4% | $3.46 |
| gpt-6.3-astra | 0.548 | 0.47-0.64 | 21.6% / 16.5% | $3.18 |

**No model is shown to beat a coin, the script or another model.** The rule "cheapest that is not clearly worse" names gpt-6.1-sol; the owner asked for the newer series, so the technical agent runs gpt-6.2-sol, which the data cannot tell apart from it. Its one-time check on the odd years (295 cases): AUC 0.574 (0.48-0.65), 2x 16.3% in its top third against 14.2%; the twin had 0.557 and 20.4% against 12.2%. Chart numbers alone therefore carry little; the test does not cover the posts, the short-interest sheet or the portfolio manager's choice. Only the live scoreboard can judge those.

### 5.4 Hard limits (scripts, no agent can change them)

- **Buy only if** all of these hold: a breakout in the last 5 sessions, short interest of at least 15% of shares, fresh data, no offering filing in the last 10 sessions, the pool's price and volume floors, the stock traded today, and fewer than 4 open positions in the same industry (first two digits of the SEC code). Social heat alone is never enough. Agents choose **which** breakouts to buy; their views on names without a breakout are scored but not bought.
- These rules live in `team/limits.py`. The old gates are not reused: their $5 floor would block part of the target group, their halt and correlation checks are placeholders, and they halve size before earnings.
- **Size:** 2% of equity each, the same for every buy; at most 15 positions and 3 new ones a day. A full loss of one position costs 2%.
- **Fill:** next open, 1% round-trip cost as in the study; skipped if the open is more than 15% above the decision close.
- **Exits:** -30% stop; 40% trailing stop once the position has been up 50%; 126 sessions. Winners are not trimmed by script.
- **Agent exits** need a reason code: `offering_filed`, `shorts_covered`, `story_broken` or `blow_off`. "Price fell" is not a reason.
- **Pause:** a 20% drawdown stops new buys for 20 sessions. The high-water mark then restarts at the current value, so the pause is a brake and not a permanent stop. The old killswitch (10% in 30 days) would trip on normal swings here; a 2%-per-position replay of the study drew down 36%.

These exits are chosen for the goal, not because they are proven. The scoreboard runs the old exits on the same buys, side by side.

### 5.5 Score (script, every run)

- One **episode** per ticker and 126 sessions, starting at its first breakout, or at its first card if there was no breakout. Repeats inside it are kept but not counted. Breakout and other episodes are reported separately.
- An episode **counts only after its full 126 sessions**, even if it doubled in week one. Counting early winners at once would show a success rate near 100% in the first months. Unfinished ones are listed as "running", with how many have doubled so far.
- Agents are measured from the evening they spoke and buys from their own fill, never from an earlier sighting of the stock.
- For the radar, each analyst and the portfolio manager: number of finished episodes, 2x / 3x / 5x rate, the same rates for pool names of the same month matched on volatility and price, and the interval.
- For the paper book: total return, worst drawdown, result without the best trade.
- Two baselines run beside it: buy every breakout that passes the limits, and buy a random one of them.
- Below 30 finished episodes the scoreboard prints "too early to judge", and the portfolio manager sees that text instead of a rate.
- Delisted names get the last price with a 50% haircut, or the full last price after a completed takeover (8-K item 2.01 or 5.01 around the Form 25, no bankruptcy) or a mere change of ticker. A name counts as delisted only when a Form 25 or its absence from the next FINRA list confirms it. Missing bars alone freeze the position and show in the report.

### 5.6 Automatic improvement

1. Once a month the factor manager proposes one change to `radar.yml`: the weight of one registry column (raising a zero weight adds that column). It is written to an append-only trial ledger before any test.
2. A script tests it on 2018 to today against the current version: 2x rate of the names it ranks highest, matched by month. It must be better in at least two thirds of the years, with a significance level of 5% divided by the number of trials in the last 12 months, and it must stay significant without its best year (added during the build: in a test with one lucky year the first two rules alone let a useless change through).
3. If it passes, it is **adopted automatically** as a new version. The old version keeps being scored in the background.
4. After 30 counted episodes each, the new version is either confirmed or, if its 2x rate is lower, **rolled back automatically**. Until then nothing else is adopted, so there are at most about two changes a year. Proposals keep being tested and queued.

The discussion places have no history and stay outside this loop until we have collected a year of our own. The test also misses delisted stocks, like the study.

A radar change only affects which names the agents look at. Hard limits, position size and prompts cannot be changed this way.

## 6. Human in the loop, optional

The default mode is `auto`: nothing waits for the owner. They can step in at any time:

| Command | Effect |
| --- | --- |
| `team pause` / `team resume` | Stop or allow new buys; exits keep running |
| `team veto TICKER` | Cancel tomorrow's buy, or keep a name out for 126 sessions |
| `team close TICKER` | Sell at the next open |
| `team revert` | Go back to the previous radar version |
| `team mode approve` | Hold buys and radar changes until approved; unapproved buys lapse at the open |

Every intervention is recorded and scored separately, so the owner can see whether stepping in helped.

**One thing stays manual: real money.** v1 has no broker. Connecting one is a later design that only the owner can start.

## 7. Report

One page in Chinese, saved per session and optionally sent by Telegram: tomorrow's buys and sells with one-sentence reasons and the strongest counter-argument; holdings with gain, distance to stop and days held; the 10 radar names with each agent's view; the scoreboard; data gaps, spend and any radar change. If nothing is bought, it says what blocked the three closest names.

## 8. Code

New package `src/squeeze_hunter/team/`: `pipeline.py` (one function per step, one context object where every field has one writer), `radar.py`, `packets.py`, `limits.py`, `book.py`, `score.py`, `improve.py`, `report.py`, `cli.py`, and `agents/{social,technical,portfolio,factor}/` with a prompt and a schema each. No file over about 400 lines.

- **Reuse:** `llm/` (`structured_call`), `budget/`, `records.py` (new record kinds, namespace `team`), the evidence idea, Yahoo and FINRA clients, the trading calendar, the social archive.
- **New sources:** FINRA by settlement date, SEC frames and filings, ApeWisdom, Arctic Shift.
- **Switched off, then deleted** after 20 clean sessions, behind a git tag and after asking the owner: the serial chain, the factor trader with Kelly and Gate 1, the old gates, the scheduler and daemon runtime, the IBKR path, the database and Docker files.
- `CLAUDE.md` changes with it: limits and agents as described here, and "same code path" then means the study, the paper book and the scoreboard share one exit function.

## 9. Failures

- One agent call fails: that card is `failed`, the run continues. The portfolio manager fails: no new buys; stops and time limits still run.
- Bars for a held name are missing: frozen and reported, closed only once the delisting is confirmed (5.5).
- Budget cap reached ($3 a session, $60 a month): the portfolio manager's share is reserved first; analysts are skipped.
- A run always ends with exactly one stored result, including failures, and a message if an alert channel is set.

## 10. Order of work

1. **Data and radar**: sources, radar, paper book, scoreboard and baselines. Acceptance: in a compatibility mode it reproduces the study's 386 cases exactly from the frozen study data (CI runs the same comparison on a synthetic market, since price data is not committed). The production rules are then run over the same years and their figures replace those in Section 2, with no target to hit. No model spend.
2. **Agents**: social, technical, portfolio manager, limits, report, timer, owner commands. From here it runs by itself every day.
3. **Improvement**: factor manager, tests, adoption and rollback.
4. **Clean-up** of the old code.

## 11. How long until we know

Telling a 25% success rate from 15% needs roughly 90 finished buys. The production data has 29 to 114 breakouts a year (about 70 on average), and the 15-position limit let the study's replay take about 29. **On the buys alone that is about three years.** Earlier signs come from the scores the agents give to every breakout, bought or not: first counted results after about six months, a useful picture after one to two years. The scoreboard shows the interval at every stage.

## 12. Calls made by Claude for the owner to check

- 2% per position, 15 positions, and the three exit numbers.
- A breakout and short interest of at least 15% of shares as hard conditions: it buys less often, but the 15% base rate only holds for that group.
- The run time of 19:00 New York, which is 08:00 in winter and 07:00 in summer on this machine.
- Automatic changes limited to the radar in v1, about two a year at most; prompts are not edited automatically.
- Monthly model cap lowered from $350 to $60.
