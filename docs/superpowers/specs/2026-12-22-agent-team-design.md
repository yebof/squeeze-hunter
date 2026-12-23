# Agent Team — Design Document

| Field | Value |
| --- | --- |
| Status | Approved by the owner 2026-12-22; revision 2 approved the same day (Section 13 lists what changed and why). Revision 3, how the agents think and learn, is `2026-12-22-agent-reasoning-design.md` (here: the reasoning spec) |
| Author | yebof (decisions), Claude (design) |
| Date | 2026-12-22 |
| Supersedes | The serial agent chain and social-first discovery of `2026-12-12-agent-decision-layer-design.md` (its §5.1–5.6, §5.8, §5.9, §5.11). Its evidence, budget and record rules stay. |

## 1. Intent

squeeze-hunter should be **driven by AI agents, fully automatic, and built to catch large moves**: stocks that double or go up several times in a short squeeze. Owner's words, 2026-12-21/22: mainly agent-driven; social-discussion, technical and factor-management agents at the core, more if needed, with a clear structure (the factor manager was replaced in revision 2, Section 13); simplify and run efficiently; no approval step, but a human may step in; do not fuss over one or two days, look at the success rate.

Three agents analyse and decide, a fourth looks back at missed winners. Scripts collect data, do all arithmetic, read the chart, enforce limits and keep score.

**Success** has one definition everywhere: within **126 sessions** the stock's close reaches **2x** the entry price **before the stock has traded 30% below it**. A stock that falls to the stop first and doubles later is a failure: we would have sold it. 3x and 5x are recorded in the same way. Daily and weekly moves are never scored. A success rate is never shown alone: the mean and median return of the same trades under the scripted exits stand beside it.

## 2. What the data says

Base-rate study, 2026-12-22: FINRA short interest for the whole market, SEC share counts at the time, Yahoo prices, 2018 to 2026. Two independent reviews reproduced it and corrected its conclusions. Stocks with short interest of at least 15% of shares outstanding that closed above their 60-day high on 3x volume (386 cases):

| Reached within 126 sessions | 2x | 3x | 5x |
| --- | --- | --- | --- |
| Measured, stocks still listed today | 18.9% | 6.0% | 2.6% |
| Planning figure after a survivorship allowance | 13–18% | – | – |

**Recomputed with the production code on 2026-12-22** (every settlement, SEC directory, better name matching: 58% of liquid symbols matched instead of 38%): **630 cases, 2x 16.7%, 3x 5.6%, 5x 2.5%**, about 70 a year; mean +8.1% a trade, median -31%. Without 2020: 2x 13.4%, mean -0.5%.

**Under the success definition of Section 1** (2x before -30%): **14.0%, without 2020 11.2%**, from 0% in 2022 to 30% in 2020. By daily volatility over 60 sessions:

| Daily volatility | Cases | 2x at any time | Success | Mean return | Median |
| --- | --- | --- | --- | --- | --- |
| up to 3% | 124 | 1.6% | 1.6% | -3% | -8% |
| 3-5% | 207 | 19% | 17% | +10% | -16% |
| 5-8% | 208 | 19% | 18% | +19% | -31% |
| above 8% | 91 | 26% | 13% | -6% | -31% |

So "2x at any time" can be raised by choosing wilder stocks without earning more; success as defined now cannot. The rest of this section keeps the first study's figures.

- **The rule alone is about break-even.** With a 30% stop, a 40% trail and a 126-session limit the mean was +14.6% a trade, but half of that is one GME trade. Without 2020 entries it was -0.3%. The median trade lost 18%.
- **Luck of the year dominates.** The 2x rate was 0% in 2018 and 2022 and 43% in 2020.
- **The breakout adds a little.** In the same months, similar stocks on ordinary days doubled 14–16% of the time (about 9% without 2020). The breakout adds about 3 to 5 points and no measurable profit.
- **Days to cover does not work as a filter.** At 5 or more it doubled 6.1% of the time, below its low-short-interest control.
- **Today's exits cut winners.** With a 12% stop and 21 sessions the later doublers returned a median of 6%; with the wide exits, 91%. Wide exits are still not proven better on all trades.

**The agents' job in one number:** leaving out 2020, successes returned +115% on average and the others -15%. Break-even is a success rate of about **12%**, and a +10% average trade needs about **19%**. The rule alone gives 11%. The team must pick names that succeed clearly more often than the ones it skips.

**What to expect in money.** At most 30% of the account is invested (15 positions of 2%). Even +10% a trade adds only about 7% a year to the whole account.

**Against comparable stocks** (same month, matched on volatility and price, 613 cases) the breakout shows no measurable gain in 2x (17.0% against 15.8%) or in money. It shows more very large winners: 5x in 2.6% against 1.2% (90% interval of the gap +0.5 to +2.4 points, 16 cases). That is a hint and the reason to keep the rule, not a proof.

Not known: how delisted names behaved (30–40% of heavily shorted names have no free price history), and whether any agent can add those ten points. The study matched share counts for only about 38% of liquid symbols, so live there should be more cases than the 13 to 69 a year (average 43) it found.

Study code and logs: `/home/yebo/squeeze-study` (`analyze2.log`, `check_stats/`, `check_code/`, `target.log`), outside the repository.

## 3. Goals, non-goals, anti-goals

**Goals**
- One automatic run per trading day that needs no input and ends with a one-page report in Chinese.
- Every agent judgement is stored and scored, bought or not.
- Low running cost: no model call on an evening without a decision, except the weekly review of missed winners; an estimated less than $1 on the others.
- One clear structure: one folder per agent, one short pipeline.

**Non-goals (v1)**: options data, paid news feeds, broker orders, intraday runs, automatic changes to prompts or hard limits.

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

A systemd user timer fires at 19:00 America/New_York on weekdays (and at 21:00, 23:00 and 06:30 to try again after an outage; a finished evening costs nothing), starts one process and lets it exit (`Persistent=true`, so a machine that was off runs it on wake). `squeeze-hunter team run` is the same thing by hand. A run always belongs to the last completed session. It may buy between 18:00 ET and 08:00 ET before the next open; a first run after that only brings the records up to date (`late`). On a non-trading day it finishes the last session if that is still open; otherwise it exits at once.

```
1 collect   script   bars, short interest, share counts, borrow fees, filings, social counts and posts
2 book      script   bring the paper book up to date for every session since the last run
3 radar     script   the pool, tonight's breakouts and what the hard rules say about each; what became of earlier ones
4 analyse   agents   breakout reason and social, in parallel; script builds the fact sheets and reads the chart
5 decide    agent    portfolio manager: buy or skip each candidate; hold, trim or exit where a sale is possible
6 limits    script   hard rules; plan stored for the next open
7 review    agent    at most once a week, after a new missed winner (reasoning spec, Section 7)
8 report    script   scoreboard and one page, optional Telegram message
```

**Steps 4 and 5 run only if there is something to decide**: a candidate (Section 5.2) or a holding with a proven reason to sell (Section 5.4). On about 40% of evenings there is no candidate. Such an evening ends with `ok` and costs nothing, except the weekly review when there is a new missed winner. It is tried again later that night when more than a tenth of the pool has no price or the SEC did not answer for a breakout or a holding. If at least one stock can be judged, the evening is decided once and stands; a stock whose filings could not be read waits for the next evening. Two exceptions: if more than half of the pool has no price, nobody is asked and the evening is tried again, even with a candidate; and Section 9 of the reasoning spec names the evenings on which news or agents failed.

Missed sessions: prices and stops are caught up for every trading day; nothing is bought for a session that was not run, and it is recorded as `not_run` with no length limit.

### 5.1 Data

| Data | Source | Rule |
| --- | --- | --- |
| Daily bars | Yahoo | For the **pool** only: every name with short interest of at least 10% of shares (about 750, known from FINRA and SEC data alone; about 100 of them rest on quarterly averages), plus held names and names still being scored. Slow, with back-off: Yahoo throttled a bulk download |
| Short interest | FINRA Query API, whole market, every settlement (two a month) | Usable 8 business days after settlement, stale after 50 days. Only tickers of one to five letters |
| Shares outstanding | SEC XBRL frames, by the date on the cover page | Used from 5 days after that date, never today's count for a past date; adjusted for splits between the two dates. A count more than 200 days older than the settlement is not used, so about 40 companies that mostly report once a year are out for part of it. A result of 150% or more is dropped as a data error |
| Shares, second source | SEC XBRL frames, weighted average of a quarter | Live only, and only at a settlement for which the cover page gives no usable count: it is too old by then, or the company has several share classes and reports it per class, which the frames leave out (Hims, SoundHound, AST SpaceMobile). When only one of two settlements rests on the average, the change in short interest is unknown: it would compare two different share counts. Used up to 230 days after the quarter's end, never across a split, and only when it is within 1.5x of the quarter reported before: the first average after a listing covers weeks without shares and showed 92% short interest where 4% was true. Checked on 2026-12-22: 329 more liquid names, 41 of them above 15%; where both sources exist 91% agree within 15%. The study does not use it, so the base rates do not cover these names |
| Borrow fee | Interactive Brokers' public short-stock file (FTP, no key), once a run | Annual fee and shares available. It has no history, so ours starts now. A fee of at least 10% opens the squeeze route and adds points (reasoning spec, Section 4.4); the 10% is a published figure, not measured by us |
| Headlines | Yahoo Finance RSS feed per ticker, no key | Only for tonight's candidates: from 10 days before the breakout to now. Company press releases are in it. Texts are untrusted and are stored only inside the logged model call |
| Filings | SEC EDGAR | Offering forms (S-1, S-3, F-1, F-3, 424B), 8-K items, large holders (13D, 13G), tender offers, delisting (Form 25), industry code. Only the kind and items of a filing: the texts are on a server that asks for a contact address |
| Next earnings date | Yahoo | Shown when known; never blocks a buy |
| Discussion counts | ApeWisdom public API | A fact for the social agent and the manager; current values only, so our own history starts on day one. It does not say how it reads Reddit; a list whose counts are the same as on the last stored day counts as down. A jump is computed only from 20 mentions a day on, and few names reach that |
| Post text | Arctic Shift archive API | Every new post of the four configured forums, read once a run, at most 15 pages of 100 each. Scripts look for tickers in them; an agent sees only the posts about tonight's names. About 36 hours behind; no service guarantee. Its owner reports that Reddit shut it out on 2026-12-17 (issue 99 of its GitHub project); offline since 2026-12-21. Each run reads on from the last one. An archive that answers but has nothing from the last 3 days counts as down, and after more than 10 days without a post only the last 3 days are read |
| Post text, optional | X API | Not built for the team: a key alone changes nothing. A candidate if attention is tested again (below) |

**Reddit is closing (checked 2026-12-23).** Reddit takes no new requests for its public interface since 2026-10-31, begins to remove unregistered users on 2027-01-12 and ends the rest in March 2027; RSS ended in November (press reports and Reddit's changelog, which could be read in excerpts only). So Reddit text is an extra that may never come back, and nothing may depend on it: without posts the demand step uses the counts alone, and without those it is neutral. No replacement was bought, for three reasons. Tonight's names are hardly discussed there: the three breakouts of the first two evenings had 0, 0 and 1 mentions a day, and 1 of 585 pool names had 20 or more. The amount of attention did not tell past winners from losers: Wikipedia page views, the one free history that was at hand and clearly allowed, gave an AUC of 0.49 (95% interval 0.41 to 0.57) on 363 past breakouts, 54 of them winners; that cannot rule out a small effect and says nothing about what people write. And the paid services do not name a licence from Reddit. If attention is to be tested again, daily counts of posts from the X API are the candidate: official, back to 2006, about $7 for all past cases.

StockTwits is not used (terms). There is no web scraping. A source that is down gives `no_data`, never zero, and never stops the run. SEC company names are matched to tickers by normalised name, and a ticker whose FINRA volume disagrees with its Yahoo volume by more than 2x is dropped as a likely reused ticker.

### 5.2 Radar (script)

**Pool:** US-listed common stock with short interest of at least 10% of shares, last close at least $2 (price as traded), 20-day median dollar volume at least $2M.

**Breakout:** in the last 5 sessions, a close above the highest close of the 60 sessions before, on at least 3x the average volume of the 20 sessions before, with short interest of at least 15%.

**Days without trading** (volume 0 or a broken price) are left out of the high, the averages, the volatility and the technical facts, in the radar and in the study, and of what the tools tell about a day or an industry; they are never a breakout. A stock halted tonight stays in the pool and is blocked as not traded. Two figures do count such days, as days on which nothing was sold: the 20-day dollar volume, so that a long halt takes a stock out of the pool, and the average that is compared with FINRA's volume, as FINRA's does.

**Candidates** are the breakouts that pass every rule about the stock itself (Section 5.4: fresh data, no recent offering filing, traded today, not held), newest first, then by short interest, at most 10. Only these go to the agents. A full book, a full industry, a drawdown pause or the owner's veto does not remove a candidate: judging it costs little, and every judged breakout is evidence about the agents.

The whole pool is stored every night, because the scoreboard draws its comparison names from it. The report also lists the five names closest to a breakout, by script and for the owner only. There are no ranking weights any more.

### 5.3 Agents

The reasoning spec describes their chains, tools and answers (Sections 4 to 7). In short:

| Agent | Asked | Reads |
| --- | --- | --- |
| **Breakout reason** | Once per candidate with a headline or a filing | Headlines, kinds of filings, the breakout in numbers |
| **Social** | Once per name with new posts, at most 12 an evening: candidates first, then holdings up for a decision | That name's posts, their number and authors, mentions |
| **Portfolio manager** | Once | The analysts' cards, the fact sheets, free places, holdings up for a decision |
| **Reviewer** | At most once a week, after a new missed winner | The stored evidence of missed winners, and what each step kept out |

The technical card is drawn by a script. A script also builds each input packet, and every call is stored with its input and answer, so it can be replayed. An answer may cite only fact keys, posts and headlines of its packet. The analysts give verdicts and no probability. The manager's probability, of success as defined in Section 1, is worked out by script. Agents do not see the scoreboard: until years have passed it is noise.

**Fact sheet of a candidate (script):** the breakout-day rise and volatility, short interest %, its change, data age, whether the share count is a quarterly average, borrow fee and shares available, mentions and their jump, offering filings in the last 90 days, next earnings date when known. Days to cover is given to no agent: it does not work (Section 2).

Card status is `ok`, `no_data`, `failed` or `rejected`. A missing social card does not block a buy. A missing technical card or an unknown filing record does. A reason nobody could look up is neutral for the probability but opens no route: without scarce shares it stops the buy (`reason_unknown`), and the evening is tried again if nothing was bought. Posts and headlines never go past the agent that reads them; the portfolio manager sees labels, numbers and the analysts' own short sentences marked as untrusted, but not the retold `timeline` of the headlines.

**Model comparison, 2026-12-22** (`team bakeoff`, which tests models on reading the chart only): past breakouts without names, dates or prices. 335 cases of even years, AUC within a year with a 90% interval; 0.5 is a coin. The target was still "2x at any time".

| Model (effort medium) | AUC | Interval | 2x in its top third / rest | Cost |
| --- | --- | --- | --- | --- |
| scripted twin (logistic regression) | 0.508 | 0.42-0.58 | 18.0% / 18.3% | 0 |
| gpt-6.1-sol | 0.572 | 0.47-0.68 | 22.5% / 16.1% | $0.86 |
| gpt-6.2-sol | 0.528 | 0.43-0.63 | 19.8% / 17.4% | $0.94 |
| gpt-6.2-astra | 0.547 | 0.47-0.62 | 19.8% / 17.4% | $3.46 |
| gpt-6.3-astra | 0.548 | 0.47-0.64 | 21.6% / 16.5% | $3.18 |

**No model is shown to beat a coin, the script or another model.** The later test against the start score ended the same way (reasoning spec, Section 8), so a script reads the chart. Neither test covers the posts, the headlines or the portfolio manager's choice; only the live scoreboard can judge those.

### 5.4 Hard limits (scripts, no agent can change them)

- **Buy only if** all of these hold: a breakout in the last 5 sessions, short interest of at least 15% of shares, fresh data, no offering filing (S-1, S-3, F-1, F-3 or 424B) in the last 10 sessions, the pool's price and volume floors, the stock traded today, and fewer than 4 open positions in the same industry (first two digits of the SEC code). Social heat alone is never enough. Agents choose **which** breakouts to buy.
- These rules live in `team/limits.py`. The old gates are not reused: their $5 floor would block part of the target group, their halt and correlation checks are placeholders, and they halve size before earnings.
- **Size:** 2% of equity each, the same for every buy; at most 15 positions and 3 new ones a day. A full loss of one position costs 2%.
- **Fill:** next open, 1% round-trip cost as in the study; skipped if the open is more than 15% above the decision close. A day with volume 0 (Yahoo repeats the last close during a halt) or with a broken price counts as no bar, in the book, the score and the study (for the breakout itself see Section 5.2).
- **Exits:** -30% stop; 40% trailing stop once the position has been up 50%; 126 NYSE sessions, days without a bar included; a stock that is halted then is sold at the close of the first day it trades. A sale that an agent or the owner ordered, whole or half, waits for the open of that day; if both wait, all is sold. While half a sale waits, a new fact is still put to the manager. Winners are not trimmed by script.
- **Agent exits** need a reason code whose fact a script has confirmed. The manager is asked about a holding only when at least one of them holds: `offering_filed` (a priced offering, 424B1, 424B4 or 424B5, since the purchase), `shorts_covered` (at most 70% of the shares sold short at the purchase are left; counted in shares, since new shares lower the percentage without anybody covering) or `blow_off` (at least 1.5x the entry price after a rise of at least 50% within 5 sessions; sells half, once). These numbers are in the config (`team.sales`). Each fact is put to the manager once, retries of the same evening included (only an answer that a crash kept from being carried out is asked for again): a new question needs a newer filing, a newer short-interest report or, for a blow-off, five sessions since the question. "The story is broken" was removed in revision 2: nothing could check it, and it could sell the rare big winner. "Price fell" is not a reason.
- **Pause:** a 20% drawdown stops new buys for 20 sessions. The high-water mark then restarts at the current value, so the pause is a brake and not a permanent stop. The old killswitch (10% in 30 days) would trip on normal swings here; a 2%-per-position replay of the study drew down 36%.

These exits are chosen for the goal, not because they are proven. Six variants and three market filters were tested on the 630 cases on 2026-12-22; none was reliably better.

### 5.5 Score (script, every run)

- One **episode** per ticker and 126 sessions, starting at its first breakout. Repeats inside it are kept but not counted.
- An episode **counts only after its full 126 sessions**, even if it doubled in week one. Counting early winners at once would show a success rate near 100% in the first months. Unfinished ones are listed as "running", with how many have doubled so far.
- Agents are measured from the evening they spoke and buys from their own fill, never from an earlier sighting of the stock.
- For all breakouts, each agent and the filled buys: number of finished episodes, success / 3x / 5x rate with an interval, mean and median return under the scripted exits, and the same for pool names of the same month matched on volatility and price.
- An analyst's picks are the names with the verdict `for`, those it passed over the ones with `against`; `neutral` is in neither group. Only cards it wrote itself count: a verdict that a script put on a `no_data` card is scored for the step, not for the agent. The line for the chart scores the card the script draws.
- **The portfolio manager is judged by what it wanted**: buy against skip, whatever the probability. A buy that a limit or the owner stopped still counts as its choice; an order that found no fill (gap, no bar, no cash) does not. A name skipped one evening and wanted within the next five sessions counts as wanted.
- The line that decides whether an agent is useful: success of its picks minus success of the names it passed over in the same months, with an interval.
- Comparison names had no breakout of their own in the 126 sessions before.
- Intervals are widened for few months, and the gap needs at least six months that hold both sides.
- For the paper book: total return, worst drawdown, result without the best trade. Two books run beside it: buy every breakout that passes the limits, and the same buys sold by script alone, which shows what the sales ordered by the agents and by the owner are worth. The first also buys on evenings that started too late and stocks whose filings could not be read.
- Below 30 finished episodes the scoreboard prints "too early to judge".
- Delisted names get the last price with a 50% haircut, or the full last price after a completed takeover (8-K item 2.01 or 5.01 around the Form 25, no bankruptcy) or a mere change of ticker. A name counts as delisted only when a Form 25 or its absence from the next FINRA list confirms it. Missing bars alone freeze the position and show in the report.

### 5.6 Changes to the rules

Version 1 had a factor manager that proposed radar weights once a month, with a test on history, adoption and rollback. It was removed in revision 2. The weights only ordered names without a breakout, and those can never be bought, so no change could ever reach a trade; it also proposed and tested on the same history. Of nine changes tried by hand none passed, and the one that came close (rank by volatility) raised the 2x rate and lowered the return.

Only one thing changes by itself: a limit of the agents' chains can be loosened after a test, and is tightened again if that fails (reasoning spec, Section 7). Everything else changes by hand, on evidence, at the review point of Section 11.

## 6. Human in the loop, optional

The default mode is `auto`: nothing waits for the owner. They can step in at any time:

| Command | Effect |
| --- | --- |
| `team pause` / `team resume` | Stop or allow new buys; exits keep running |
| `team veto TICKER` | Cancel tomorrow's buy, or keep a name out for 126 sessions |
| `team close TICKER` | Sell at the next open |
| `team mode approve` | Hold buys until approved; unapproved buys lapse at the open |

Every intervention is recorded. What a veto stopped is scored, so the owner can see whether it helped; pauses, lapsed approvals and sales by the owner have no score of their own.

**One thing stays manual: real money.** v1 has no broker. Connecting one is a later design that only the owner can start.

## 7. Report

One page in Chinese, saved per session: tomorrow's buys and sells with one-sentence reasons and the strongest counter-argument; holdings with gain, distance to stop and days held; tonight's breakouts with the borrow fee, each agent's view, the manager's steps and what blocks a buy; the names closest to a breakout; missed winners and what was learned; the scoreboard; data gaps and spend. If Telegram is set up, every run that worked on the evening sends the first two parts, the actions and the holdings. Scores, data gaps and spend are on the page only.

## 8. Code

New package `src/squeeze_hunter/team/`: `pipeline.py` (one function per step, one context object where every field has one writer), `radar.py`, `fuel.py` (fact sheets), `limits.py`, `book.py`, `score.py`, `scoreboard.py`, `report.py`, `cli.py`, and `agents/{catalyst,social,technical,portfolio,reviewer}/` with a prompt and a schema each. The reasoning spec adds the files of its own Sections 4 to 7. No file over about 400 lines.

- **Reuse:** `llm/` (`structured_call`), `budget/`, `records.py` (new record kinds, namespace `team`), the evidence idea, Yahoo and FINRA clients, the trading calendar, the social archive.
- **New sources:** FINRA by settlement date, SEC frames and filings, ApeWisdom, Arctic Shift, Interactive Brokers' borrow file, Yahoo headlines.
- **Switched off, then deleted** after 20 clean sessions, behind a git tag and after asking the owner: the serial chain, the factor trader with Kelly and Gate 1, the old gates, the scheduler and daemon runtime, the IBKR path, the database and Docker files.
- `CLAUDE.md` changes with it: limits and agents as described here, and "same code path" then means the study, the paper book and the scoreboard share one exit function.

## 9. Failures

- One agent call fails: that card is `failed`, the run continues. The portfolio manager fails: no new buys, and the evening is tried again; stops and time limits still run.
- Bars for a held name are missing: frozen and reported, closed only once the delisting is confirmed (5.5).
- Budget cap reached ($3 a session, $60 a month): the portfolio manager's share is set aside first; if it no longer fits, nobody is asked (`no_budget`). A request the provider refused as busy costs nothing.
- A crash loses no sale: orders are stored before the cards, and the decision record, from which on the evening stands, comes last.
- A run always ends with exactly one stored result, including failures, and a message if an alert channel is set. One exception: a config that cannot be used (unknown key, broken YAML) sends a message and ends with exit code 2 but leaves no record; the next run that works enters the evening as `not_run`.

## 10. Order of work

1. **Data and radar**: sources, radar, paper book, scoreboard and baselines. Acceptance: in a compatibility mode it reproduces the study's 386 cases exactly from the frozen study data (CI runs the same comparison on a synthetic market, since price data is not committed). The production rules are then run over the same years and their figures replace those in Section 2, with no target to hit. No model spend.
2. **Agents**: social, technical, portfolio manager, limits, report, timer, owner commands. From here it runs by itself every day.
3. **Improvement**: factor manager, tests, adoption and rollback. Built, then removed in revision 2 (Section 13).
4. **Clean-up** of the old code.

## 11. How long until we know

The question is whether the names the manager wants to buy succeed more often than the ones it skips. Of about 70 breakouts a year the present rule (reasoning spec, Section 4.4) buys about 15 to 25%, that is 10 to 18: it took 41 of 295 judged past breakouts and 3 of 12 in the experiment. With 90 finished purchases a gap of 10 points shows; a gap of 6 does not yet. The first counted results come after six months.

**Review point:** when 90 names it wanted and 90 it skipped are finished, the owner looks at the gap line. If its interval still includes zero, the agents have shown no benefit, and the owner decides whether to go on. At this rate that takes **5 to 9 years**.

**Proposal, not decided by the owner:** a first look at 30 finished purchases, after about two to three years, to be read as a hint and not as proof.

## 12. Calls made by Claude for the owner to check

- 2% per position, 15 positions, and the three exit numbers.
- A breakout and short interest of at least 15% of shares as hard conditions: it buys less often, but the base rate only holds for that group.
- The run time of 19:00 New York, which is 08:00 in winter and 07:00 in summer on this machine.
- Agents go on judging candidates while the book is full.
- `blow_off` needs a 50% rise within 5 sessions on top of 1.5x the entry price.
- Monthly model cap lowered from $350 to $60.

## 13. Revision 2 (2026-12-22)

The owner asked whether the logic holds. Eight independent reviews and a replay of the 630 cases found four faults; the owner approved the changes.

| Fault | Change |
| --- | --- |
| The success rate rewarded wild stocks: 26% "doubled" above 8% daily volatility, at a mean loss | Success means 2x before -30%, shown with the return and matched names (1, 5.5) |
| The factor manager could not influence any purchase | Replaced by the breakout-reason agent; weights, versions, tests and rollback of weights removed (5.3, 5.6) |
| 8 of the first evening's 10 names could never be bought, and no agent saw why a stock broke out or what borrowing costs | Agents see candidates only, or are not called; headlines, filings, borrow fee, mentions and free places added (5.1-5.3) |
| The scoreboard filed the first purchase under "disliked" and counted unfilled orders; one exit reason could not be checked; a third of the liquid names had no short-interest percentage | Judged by action and by fills (5.5), checked exits (5.4), second share source (5.1) |

Tested and rejected on the same data: other stops and trails, market filters (index trend, VIX), a minimum breakout-day rise, a probability threshold for buys. Whether the new inputs help is not known; borrow fees and headlines have no free history to test on.
