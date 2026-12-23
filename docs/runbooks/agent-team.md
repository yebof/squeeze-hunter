# Agent team: running it

The team runs by itself. This page is for looking in, stepping in and fixing.
Design: `docs/superpowers/specs/2026-12-22-agent-team-design.md` and
`2026-12-22-agent-reasoning-design.md` beside it.

## Set up once

1. `.env`: `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `SOCIAL_AUTHOR_SALT` (any 16+
   random characters, keep it). Optional: `TELEGRAM_BOT_TOKEN` and
   `TELEGRAM_CHAT_ID` for a message after every run that worked on an evening. It
   holds the actions and the holdings; scores, data gaps and spend are on the page only.
2. A config with `team.enabled: true`, for example a copy of
   `config/settings.example.yml` at `~/.config/squeeze-hunter/team.yml`. A relative
   `team.data_root` is a folder of this repository, whatever directory a command
   is typed in; every command that uses the records prints their folder. A config file that does
   not exist is refused.
3. `squeeze-hunter team backfill --config ...` for the history since 2018. It
   takes hours; run it again after an interruption and it continues.
4. `squeeze-hunter team fit --config ...` builds the library of past breakouts and
   the start score (six minutes). Later runs renew it every quarter.
5. `squeeze-hunter team run --config ...` once by hand, then read the page.
6. `squeeze-hunter team install-timer --config ...`. It fires at 19:00 New York
   time on weekdays and again at 21:00, 23:00 and 06:30: a finished evening
   answers `already_done` at no cost, an outage is tried again. A machine that
   was off runs it when it is on again.

## Look in

| Question | Command |
| --- | --- |
| What happened today? | `team report` (or `data/team/reports/<session>.md`) |
| Is the timer alive? | `systemctl --user list-timers squeeze-team.timer` |
| Why did a run fail? | `journalctl --user -u squeeze-team.service -n 100` |
| How often do breakouts succeed? | `team study` |

Commands without `--config` use `config/settings.example.yml` of this repository,
from any folder; add `--config` if yours names another `data_root`. Type `team run`
inside the repository: only there it finds `.env`.

Run statuses:

- `ok`: decided, also when nothing had to be decided. Such an evening costs nothing,
  except the weekly review when there is a new missed winner.
- `late`: started after 08:00 New York time. Data, book and scores are updated,
  nothing is bought.
- `no_radar`: no usable short interest.
- `no_bars`: Yahoo gave no price for more than half of the pool (then nobody is
  asked, even with a candidate), or for more than a tenth with nothing to judge.
- `no_filings`: nothing could be judged, and the SEC did not answer for a breakout
  or a holding.
- `no_headlines`: the headline feed answered for no candidate, no holding is up for a
  decision and no candidate is hard to borrow.
- `agents_failed`: the portfolio manager gave no answer, or nothing was bought and a
  breakout reason could not be looked up or the chart cards were missing. The next
  try judges and pays for all candidates again; stops still work.
- `no_budget`: a spending cap is reached.
- `no_client`: the model key is missing. Data, book and page as usual.
- `no_agents`: started with `--no-agents`.
- `not_run`: a missed evening, filled in by the next run.
- `failed:<error>`: a bug; the same evening may be run again.

All but `ok`, `late` and `not_run` are tried again at the next timer. After 06:30
New York time nothing is tried automatically (but a machine that was off then runs
it when it is on again); until 08:00 before the next open a `team run` by hand can
still buy.

## Step in (never needed)

`team pause` / `team resume`, `team veto TICKER`, `team close TICKER`,
`team mode approve` with `team approve [TICKER]`, `team mode auto`. A command
counts for tomorrow's open when it is given before 09:30 New York time.

- `team approve` covers only buys that are decided already, so give it after the
  evening's message. With nothing to approve it says so and records nothing. It does
  not lift a veto, which holds for 126 sessions.
- A stock you closed can be bought again, even the next evening, while its breakout
  is fresh. `team veto TICKER` prevents that for 126 sessions.
- The page scores what a veto stopped. Buys stopped by a pause or not approved in
  time are not scored as vetoes.

## What it has learned

`data/team/learning.jsonl` holds every review of missed chances, lesson, proposed,
tested, adopted and undone limit. `team.method` in the config holds the owner's
limits; adopted ones lie over them. Deleting the file forgets all of it.
A test on the past that adds fewer than 20 purchases decides nothing and closes the
proposal. That holds for every chart limit today: only you can loosen those, in the
config.

## When something is wrong

- **Yahoo throttles.** Names without today's bars are listed in the report and
  are not bought; holdings are frozen, not sold. The next run catches up.
- **The Reddit archive, the headline feed or the borrow file is down.** The page
  names the source and the run goes on; a missing fact is neutral. Without headlines nobody can
  name a reason, so the evening is tried again (`no_headlines`), unless a holding is
  up for a decision or a candidate costs at least 10% a year to borrow.
  A missed borrow file cannot be fetched later: it shows the present only.
  As of 2026-12-23 the Reddit archive itself is offline and may not come back
  (Reddit is reported to end public access in March 2027): `服务器没有响应` or
  `最近 3 天没有新帖子` is then not our fault. `没有配置` is: the salt is missing.
- **After an update of the code**, compare `~/.config/squeeze-hunter/team.yml`
  with `config/settings.example.yml`. An unknown or old key, or broken YAML, stops the
  run at once with a message and exit code 2 and leaves no record; the next run that
  works enters the evening as `not_run`. A missing key takes the default in the code.
  A config file that does not exist ends the run without a message.
- **Costs.** Hard caps: `team.usd_per_session` and `team.usd_per_month`. The
  portfolio manager's share is set aside first. `team bakeoff` costs extra and tests
  models on reading the chart only, which a script does in the daily run.
- **Start over.** Everything is under `data/team/`. The book is recomputed from
  `team_orders` and `owner.jsonl`; deleting `team_exits` and `state.json` is
  harmless, deleting the orders erases the record.

There is no broker and no real money in this version.
