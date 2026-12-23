# Agent Reasoning: Chains, Tools and Skills — Design Document

| Field | Value |
| --- | --- |
| Status | Approved by the owner 2026-12-22, with the reflection on missed chances (Section 7) added at their request |
| Date | 2026-12-22 |
| Changes | Sections 5.3, 5.4 and 5.6 of `2026-12-22-agent-team-design.md` (revision 3). Book, exits, sizes and the definition of success stay |

## 1. Intent

The owner, 2026-12-22: the agents judge unsteadily because they were given no fixed way to think. Being strict is fine, but not at the price of missing many chances: what was missed must be reflected on and be included in future. Give them a specific chain of thought like the one in `quant-agent`, built from what is known about judging squeezes; let them call tools, because language models are poor at arithmetic; give them skills.

Seen the same day: on identical data the manager bought RLAY twice and skipped it once.

**Goals:** the same facts lead to the same decision; every number comes from a script; every step can be read and scored later. **Non-goals:** new sizes or exits; an agent that changes a rule without a test. **Anti-goal:** a chain so strict that nothing is ever bought. It would look perfectly steady.

## 2. What is known

**Studies and official reports**
- Forced buying depends on how scarce the lendable shares are, not on short interest. With a borrow fee under 0.5% a year it happened about once in 10 years per stock, above 10% about every 25 days (Schultz, JFQA 2024; "current lender" squeezes).
- Stocks with crowded shorts squeeze more often **and** earn less on average; short interest alone was negatively related to squeezes (Dusaniwsky and others, working paper 2025).
- Attention, a rising price before and a rising market raise the odds; institutional ownership lowers them (Svoboda and others, 2026; abstract only).
- Covering was a small part of the buying in GameStop; new buyers kept the price up (SEC staff report, 2021).

**Trading sites** agree on an order (short interest, days to cover, borrow cost, float, catalyst) but not on limits, and cite no data. They are used for the order and the questions, never for a number.

**Our 630 past breakouts** (success = 2x before -30%, base 14%)
- *Against pure luck.* A price without direction doubles first with a probability that follows from volatility alone. Breakouts at 3-5% daily volatility succeeded about twice as often as that (11% against 5%, 22% against 10%), above 6.5% less often (16% against 20%, 13% against 23%).
- *A strong breakout day is no fault.* Success by quarter of the day's rise: under 9% 8%, 9-17% 14%, 17-27% 22%, above 27% 13%. The manager has been skipping stocks for having "run too far".
- *A script beats the models on numbers.* A four-fact score (volatility, breakout-day rise, short interest, price as traded), fitted without the year it is tested on, separates successes with AUC 0.63 (90% interval 0.57-0.69), success 18.5% in its top third against 11.7%. Models reading charts had 0.53-0.57 (against the older "2x at any time"). Without 2020 its top third earned no more money than the rest. Five versions were tried, so expect a little less.

## 3. Approaches

| | Approach | Trade-off |
| --- | --- | --- |
| A | Longer prompts only | Cheap; the model still does arithmetic and picks its own weights |
| B | A free research agent with many tools | Finds more; a different search every night, so less steady and harder to score |
| **C** | **Fixed chain, compulsory tools, skills chosen by the cause** | **Same questions and numbers every night, freedom only where text must be understood** |

**Experiment (throwaway), 2026-12-22:** 12 real breakouts of November and December, gpt-6.2-sol and gpt-6.3-astra, whole team per run.

| | Runs | Stocks whose decision changed between runs | Spread of the probability | Cost per evening of 3 stocks |
| --- | --- | --- | --- | --- |
| Today's prompts | 5 | 2 of 12 | 0.6 points | $0.08 |
| Chain, numbers in the packet | 5 | 0 of 12 | 0 | $0.09 |
| Chain, numbers fetched by tools | 3 | 0 of 12 | 0 | about $0.13 |

Two warnings. The first draft demanded that the news had *disproved* the short sellers and bought nothing at all; with the rule of Section 4.4 the stored step verdicts give 3 buys of 12, the same in all 8 runs. And steady is not right: only Section 7 tests whether the choices are better.

## 4. The four chains

Every agent fills its steps **before** its conclusion (the answer format puts them first, so the conclusion is written after them). A step is `why` (one sentence with the deciding fact) and `verdict` (`for`, `neutral`, `against`); `cites` is one list for the stock. All limits are in `config` (`team.method`); an unknown number is `neutral`. Where a verdict follows from numbers the script gives it; the agent explains it and may only be stricter.

### 4.1 Breakout reason
1. `timeline` what was public before the breakout, what only after it
2. `cause` earnings, business, trial, deal, financing, holder, sector, unexplained
3. *reads the skill of that cause* (a script checks that it was the right one; Section 6)
4. `short_thesis` what the short sellers believed; `broken`, `weakened` or `untouched`
5. `lasting` still true in half a year: yes, no, unclear
6. `supply` any sign of new shares
7. `capped` an agreed or offered price limits the rise; not a rumour, nor a deal in which this company is the buyer

### 4.2 Technical
1. `volatility` 3-6.5% for; under 3% or above 8% against
2. `breakout_day` 9-27% for; under 9% against
3. `follow_through` volume since at least 1.5x usual and still at the high for; volume under usual or 3% below the high against
4. `extension` more than 40% above the 20-day average against; otherwise neutral
5. `shape` the agent's own reading of the 26 weekly closes before: a long base, a rebound from a crash, or one spike. Needs an eye: always neutral on the card a script draws, which is the one in use (Section 8)
6. `setup` strong with two or more for and none against, weak with two or more against, otherwise fair

### 4.3 Social
1. `timing` posts from before or after the breakout
2. `breadth` number of authors against usual, repeated texts
3. `argument` a checkable reason, or only a wish
4. `stage` early, spreading, euphoric, fading, none
5. `origin` organic, coordinated, unclear

### 4.4 Portfolio manager

A heavily shorted stock doubles in one of two ways, and a buy must name one:
- **squeeze**: shorts must buy, because shares are scarce;
- **rerating**: news damages the short sellers' story, new buyers pay a new price, covering adds to it.

| Step | For | Against |
| --- | --- | --- |
| 1 `start` | the script's probability; no verdict | |
| 2 `fuel` | short interest at least 19%, or shorts at least 30% under water | - |
| 3 `pressure` | borrow fee at least 10% | - (a lower fee closes the squeeze route) |
| 4 `ignition` | thesis weakened or broken, and lasting | nothing published, unexplained, untouched or not lasting |
| 5 `demand` | discussion spreading, or mentions 3x usual | euphoric or coordinated |
| 6 `supply` | - (being rich was no advantage in the past) | under 12 months of cash, an offering, signs of new shares |
| 7 `room` | technical setup strong | setup weak, or capped by a deal |
| 8 `premortem` | the likeliest reason for -30% in two months; no verdict | |
| 9 `route` | squeeze needs step 3 for; rerating needs step 4 not against and a reason that could be looked up | none |
| 10 `action` | buy: a route, no deal that caps the price, at most one step against, probability at least 10% | otherwise skip |

*Under water*: today's close against the volume-weighted average close of the 60 sessions up to the report, because the short sellers' real prices are unknown. *Usual mentions*: the stock's own average of up to 30 earlier stored days; until five are stored, the source's figure for the day before. Under 20 mentions a day no jump is computed, and few names reach 20, so without posts step 5 is mostly neutral.

*Capped*: at an agreed or offered price a stock cannot double, so it is never bought, however good the other steps are. This stop was added to the approved table on 2026-12-23 (Section 11). An evening stored without the answer counts as not capped.

Probability = start, plus 3 points for each `for`, minus 3 for each `against`; a script adds it up. The 3 points are judgement. The 10% was measured on the 630 breakouts with the numeric steps alone. Under it only about 5% succeeded; above it a higher bar brought no higher success rate (18.0% at 10%, 18.3% at 14%, 19.4% at 17%) and missed more: a bar of 17% catches 67% of the successes, 14% catches 76%, 10% catches 90%, among them all 12 that rose fivefold. So the bar only keeps out the hopeless, and when places are short the highest probabilities get them. The manager may answer `skip` where the rule says buy, with a reason; it may not buy where the rule says skip. Such overrides are counted separately on the scoreboard.

This is a rule inside the manager's method, not one of the hard limits. It replaces the plain "decide" of revision 2; the review of revision 2 rejected a bare probability bar, because then the number came from the model. Here it comes from the script and the steps.

**Holdings** keep the confirmed reasons of revision 2, with a chain of three: is the reason to own it gone, is pressure left, what does selling now give up. The manager gets what the cards said on the evening of the purchase: route, steps and reason from its own card, cause and short thesis from the reason card. What was not stored is null and must not be guessed; without a route it judges by the stored reason alone, and with neither it holds.

## 5. Tools

Read-only, point in time, by script. `Must`: called for every candidate; an answer without it is sent back once, then rejected. Compulsory calls and the first reading of a page are free; the agent may make up to 10 further calls of its own. The prompts ask that numbers in the answer come from a packet or a tool result; no script checks the sentences. Only `cites` is checked. Probability and action are worked out by script and never read from a sentence.

| Tool | Gives | Agent |
| --- | --- | --- |
| `start_probability` | the four-fact score, and the chance by pure luck at this volatility | manager, must |
| `similar_breakouts` | the 60 past cases most alike: success with interval, mean and median return | manager |
| `short_pressure` | short interest and its change, likely loss of the shorts, volume traded since the report against the shares short, borrow fee and its change | manager, must; social |
| `cash_and_dilution` | cash, monthly cash flow, months left, convertible debt, growth of the share count, offerings | manager and breakout reason, must |
| `industry_move` | did similar companies rise the same days | breakout reason, must |
| `price_on` | price and volume on a date, to test a headline against the move | breakout reason |
| `discussion_history` | mentions by day | social, must |
| `add_up` | probability and action from the verdicts | manager, must; asked for with the final verdicts, but the order is not checked, because the script decides from the answer itself |
| `calculate` | arithmetic on given numbers | manager, breakout reason, social |
| `read_skill` | one playbook | breakout reason, must once a cause is named; social (`crowd`) |

The reviewer has no tools. The chart reader, asked only by `team bakeoff`, has `similar_breakouts` (must), `start_probability`, `price_on` and `calculate`.

`cash_and_dilution` uses SEC company data (free, no contact address). The first draft gave Relay Therapeutics 6.6 months of cash where 45 is right, because its bonds are filed under another name. Bonds that run longer than a year count, a corrected report replaces the first, and the months since the balance sheet are taken off. A company whose figures do not add up is `unknown`, never a number. So are all financial and real-estate companies (industry codes 6000 to 6999), whose cash says nothing about their need, and a balance sheet older than 200 days; for them only offerings and signs of new shares speak in step 6.

The existing `llm/tool_loop.py` runs the calls and checks the compulsory ones. The manager's worst case is set aside before any other agent spends.

## 6. Skills

One page each in `team/skills/<name>.md`: when to use it, the questions to ask in order, what short sellers usually say, what counts as broken, typical traps, how such cases go wrong. Seven to start: `earnings`, `drug_trial`, `contract_or_product`, `deal`, `financing`, `crowd`, `unexplained_volume`. The cause decides which one is read (`SKILL_OF` in `team/toolbox.py`; `holder` is a section of `deal`, `sector` one of `unexplained_volume`, `crowd` is read as well when the talk is the news). An answer whose page was not read is sent back once, then rejected. So prompts stay short and a skill can be improved alone. Skills are text we write and review; no agent changes them, and outside text never becomes a skill. Verdicts in a skill are marked as judgement, known facts as published.

## 7. Reflection: what was missed, and how it comes in

**What counts.** *Missed*: a breakout we did not buy that then succeeded. It is known the day it doubles. *Dodged*: one we did not buy that hit -30% first. *Outside*: a pool stock that doubled without ever showing a breakout. A list of missed winners alone always argues for buying more, so every number about misses stands beside the losers the same step kept out.

**Every evening (script).** For each breakout not bought: which steps, rules or full places stopped it, and what became of it. For five sessions after it doubled the page names a winner that was not caught, with the step that stopped it. The totals are of all time: what each reason kept out, missing data among the reasons, and the *catch rate*, how many of the breakouts that succeeded were bought.

**Once a week, if there is something new (agent `reviewer`).** It looks at no more than six misses, the newest first. For each it gets the evidence stored that evening, what stopped it then, the later path, and how many losers the same step kept out. The step verdicts and the probability are worked out under the rules in force today; where they no longer fit what stopped the stock, a rule was changed since. Its chain, for each miss:
1. `known` what pointed to success that evening, from the stored facts only
2. `decided_by` the step or rule that decided
3. `price` how many losers the same step kept out
4. `kind`: `misread` (the facts were there and were read wrongly), `limit` (a number was too strict), `no_data`, or `luck` (nothing pointed to it)

Then `change`, at most one for the whole review: nothing, one lesson, or one looser limit.

**How it comes in.**
- *Lessons* (for `misread`) are short sentences attached to one step. They enter the packets of the agent concerned, and of the portfolio manager, who reads all of them, the next evening. At most eight are active, and one lapses after 126 sessions unless another case supports it. They come only from missed winners, never from losers bought. They may ask to look at something; they cannot change a limit. The reviewer never sees posts or headlines, so outside text cannot become a lesson.
- *Limits* (for `limit`) are replayed by script. One change moves a limit by at most a quarter of its value, and the bar never goes below 8%. The number of steps against can only go from one to two, and "no route, no buy" can only be switched off as a whole. The 3 points and the limits of `follow_through` cannot be changed this way. A change is adopted if it catches more successes, the added buys succeed at least as often as the base rate, and their mean return is above zero. One change a month at most, each written to a ledger with its test.
  - The bar and the limits on short interest and the chart are tested on the 630 past cases. A test needs at least 20 added purchases. One allowed step of a chart limit adds 1 to 8 today, so the past cannot decide these limits; they stay unless the owner changes them in the config. The answer closes the proposal; only a new one is tested again.
  - The need for a route and the limits on borrow fee, cash, discussion, the shorts' loss and the number of steps against are tested on our own finished cases. That needs 30 that this limit helped to stop and 10 that the new value lets in. For cash the 30 are cases stopped by `supply` together with at most `max_against` other steps, with or without too low a probability, or by too low a probability alone. With fewer it waits, and is tested again when the new value would let in ten more.
- *Undone* automatically when 30 finished buys that only the change allowed succeed less often than the base rate. Later steps of the same limit go with it.
- What the owner cancelled is not the team's miss. It is in no catch rate; the page shows it as cancelled by the owner. A purchase counts as caught only if it was made before the stock doubled, and by its own price. A stock is one case in 126 sessions, so a second breakout inside them is not followed.
- *Outside* cases are counted by reason on the page. Like missing data they need new data or a new breakout rule, which stays the owner's decision.

**Watching the strictest rule.** "No route, no buy" cannot be tested on the past. Breakouts stopped only by it are followed as their own group from the first day. From the first one on the page shows how many of the 30 needed are finished, their success rate and mean return, and says when the rule can be decided again.

## 8. How we know it is better

1. **Steady:** 12 or more real breakouts, 5 runs: at most 1 in 12 decisions changes, and between 10% and 50% are buys.
2. **Not worse on the past:** the technical chain on the 630 blinded cases against today's prompt and against the script. If it does not beat the script, the script's score replaces the agent's number and the agent keeps only the words. (Result below: it did not.)
3. **Not too strict:** on the past cases the numeric steps catch at least 70% of the successes.
4. **Live:** the scoreboard also scores every step. A step is judged once its favourable group has 30 finished cases: did `ignition: for` succeed more often? `ignition`, `demand` and `room` compare `for` with `against` and leave `neutral` out. The script never says `against` in `fuel` and `pressure`, nor `for` in `supply`, so there `for` is compared with the rest, and the rest with `against`. Steps that carry nothing are removed. The catch rate is shown from the first success on. The past cannot test the steps about news, fees and discussion; there is no free history.

Expected cost $0.15-0.30 on an evening with candidates; the caps stay ($3 a session, $60 a month).

### The chart reader against the script (2026-12-22)

335 blinded cases of the even years, 51 successes; prediction = start score, plus or minus three points by the setup. AUC within a year:

| | AUC [90%] | Gain over the start score, paired |
| --- | --- | --- |
| start score alone | 0.655 [0.589, 0.719] | |
| `gpt-6.2-sol` medium | 0.661 | +0.003 [-0.018, +0.028] |
| `gpt-6.2-sol` high | 0.667 | +0.007 [-0.013, +0.029] |
| `gpt-6.3-astra` medium | 0.666 | +0.006 [-0.015, +0.027] |

The gains in the last column are over all cases at once, so they differ a little from the first column. The script's own setup, for nothing, gains +0.008 on the same cases. The models agreed with it on 88 to 91% of the charts and with each other on 95%. Without 2020 each model ranked slightly worse than the start score. A test of this size cannot exclude a small gain.

By the rule of point 2 the script now draws the technical card (`agents.chart_by_script`): verdicts and setup, no sentences. The agent stays in the code for `team bakeoff`, and the reviewer writes no lessons for it. The odd years were not used. The test cost $14.6.

### First check on the past (2026-12-22)

The steps that can be computed for the 630 cases were tested, and three reviewers tried to refute the result and a fourth settled their disputes. After correcting for about 20 looks no step is proven to raise or lower the success rate.

- *Positive cash flow and much cash* got points and should not: with cash flow over twelve months, 9.3% of the companies that earn cash succeeded against 17.8% of those that burn it, the same way in 8 of 9 years (one tie). The points are gone.
- *Under 12 months of cash* and *40% above the average* point the right way, weakly. *An offering in 90 days* shows no harm, but the sample lacks most companies that were diluted until they disappeared. *Fuel* adds nothing that the start score does not know. All stay.
- *No news, no buy.* Breakouts without an 8-K were not worse, and in 2020, 2025 and 2026 better (18 of 33 stopped cases won; 3 of 46 in the other years). An 8-K is not news, so this neither confirms nor refutes the rule. It needs dated headlines of the past.
- Two faults were found on the way. A company could be given the share count of another one with the same name: Blue Owl Capital Inc. showed 19% short interest that was not its own. The rule against it drops three tickers in nine years of data, all of them wrong matches. And shops that earn their year at Christmas were called short of cash; cash flow now covers twelve months.

### "No news, no buy" on dated headlines (2026-12-23)

The section above asked for this test. The decision rule was fixed before the first judged call. The production reason agent judged 295 past breakouts (31 winners) from dated headlines, with names, years and dates masked. **Answer: not decided; the rule stays.**

- *What the verdicts say.* `against` won 27 of 208, `neutral` 3 of 71, `for` 1 of 16. Cases stopped by the missing route alone won 15 of 59, the ones the rule buys 2 of 41. Outside 2020, 2025 and 2026 the picture is much weaker: 3 of 27 against 0 of 19, with a mean return of -6.5% for the stopped ones. By the numbers alone the rule would have looked harmful.
- *Why it does not count.* The models remember the past. Asked for a guess from memory only, the same model ranked the winners with an AUC of 0.74 (80% interval 0.70 to 0.79), also among cases it said it did not remember. The amendment written before the test says that the answer is then "not decided".
- *What follows.* No past case can test a judgement of these models, only numbers computed by script. The question is answered by live cases: breakouts that `no_route` alone stopped (Section 7). Look again when 30 of them are finished.

## 9. Failures

A tool without data answers `unknown`, and its step is `neutral`. A manager without `start_probability` buys nothing. A tool loop that ends without an answer is a failed card, as today. If the borrow file or SEC company data are down, the evening goes on and the page names them.

A reason that nobody could look up, because the feed was silent for the stock or the agent failed, is neutral for the probability but opens no rerating route. Without scarce shares the rule stops with `reason_unknown`.

- **The headline feed answers for nobody:** no agent is paid and the evening is tried again later that night (`no_headlines`), unless a holding is up for a decision or a candidate is hard to borrow (fee at least 10%). These can be decided without news.
- **Nothing was bought and `reason_unknown` stopped at least one candidate:** the evening is tried again (`agents_failed`), and then all candidates are judged and paid for again.

## 10. Order of work

1. Calculators as plain functions with tests; the four-fact score, fitted on the library of past cases and renewed every quarter. Each decision stores the start value it used.
2. Chains and answer formats; the scripted check of limits, rule and compulsory tools.
3. Tool loop with the manager's reservation; skills.
4. Page: route, step verdicts and overrides for each candidate.
5. Misses, reviewer, lessons and limits (Section 7)
6. The tests of Section 8, independent review, merge.

## 11. Calls made for the owner to check

- A buy must name a route; a breakout without news and with cheap borrowing is never bought.
- The manager can be stricter than its rule, not looser.
- 3 points per step, 10% to buy, at most one step against.
- **New on 2026-12-23, after the approval:** a stock whose price a signed or offered deal caps is never bought. Before, `capped` was only one step against.
- One more agent, the reviewer, runs at most once a week. Loosening a limit is automatic after its test; tightening one is not.

Sources: [Schultz 2024](https://doi.org/10.1017/S0022109022001533), [Dusaniwsky and others](http://www.efmaefm.org/0EFMAMEETINGS/EFMA%20ANNUAL%20MEETINGS/2025-Greece/papers/Manuscript-with-author-details223.pdf), [Svoboda and others](https://www.sciencedirect.com/science/article/pii/S1062940826000598), [SEC staff report](https://www.sec.gov/files/staff-report-equity-options-market-struction-conditions-early-2021.pdf). Experiment and analysis: `/home/yebo/squeeze-study/cot`, outside the repository.
