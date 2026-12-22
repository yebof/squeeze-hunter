"""The commands of the runbook against their promises (spec 2026-12-22 §6, §7,
§9 and docs/runbooks/agent-team.md), from the command line to the paper book."""

# ruff: noqa: RUF001 - the page is in Chinese
from __future__ import annotations

import re
import subprocess
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, ClassVar

import httpx
import pandas as pd
import pytest
from typer.testing import CliRunner

from squeeze_hunter.cli import app
from squeeze_hunter.config import Settings
from squeeze_hunter.team import cli as team_cli
from squeeze_hunter.team import library as library_module
from squeeze_hunter.team import live, pipeline
from squeeze_hunter.team.cli import team_app
from squeeze_hunter.team.clock import LAST_CALL
from squeeze_hunter.team.sources.heat import mentions_on
from squeeze_hunter.team.start import load_model
from squeeze_hunter.team.store import TeamStore
from squeeze_hunter.team.study import StudyResult
from squeeze_hunter.team.timer import service_text, timer_text
from squeeze_hunter.trading_calendar import NY
from tests.team.agent_helpers import REPO
from tests.team.test_collect import Bars, breakout_bars, world
from tests.team.test_pipeline import TODAY, Brain, D, News
from tests.team.test_start import GOOD, library

RUNBOOK = (REPO / "docs" / "runbooks" / "agent-team.md").read_text()
DESIGN = (REPO / "docs" / "superpowers" / "specs" / "2026-12-22-agent-team-design.md").read_text()


class Clock:
    """New York time as the commands see it."""

    def __init__(self) -> None:
        self.now = datetime(2026, 12, 3, 0, 5, tzinfo=UTC)

    def set(self, day: date, hour: int, minute: int = 0) -> None:
        self.now = datetime.combine(day, time(hour, minute), tzinfo=NY).astimezone(UTC)

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    c = Clock()
    monkeypatch.setattr(team_cli, "_now", c)
    return c


@pytest.fixture
def config(tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The example settings with the team switched on; every service is made up."""
    text = (REPO / "config" / "settings.example.yml").read_text()
    for old, new in (
        ("team:\n  enabled: false", "team:\n  enabled: true"),
        ("data_root: data/team ", f"data_root: {tmp_path / 'team'} "),
    ):
        assert old in text
        text = text.replace(old, new)
    path = tmp_path / "team.yml"
    path.write_text(text)
    sources = world(bars=Bars({"NA": breakout_bars(), "NB": breakout_bars()}))
    monkeypatch.setattr(team_cli, "live_sources", lambda: sources)
    monkeypatch.setattr(live, "build_client", lambda settings: (Brain(), None))
    for name in ("SOCIAL_AUTHOR_SALT", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(live, "next_earnings", None)
    monkeypatch.setattr(live, "YahooHeadlines", News)
    return path


@pytest.fixture
def team(config: Path) -> Callable[..., str]:
    """Runs `team ...` and expects it to work."""

    def call(*args: str, code: int = 0) -> str:
        out = CliRunner().invoke(app, ["team", *args, "--config", str(config)])
        assert out.exit_code == code, out.output
        return out.output

    return call


@pytest.fixture
def store(config: Path, tmp_path: Path) -> TeamStore:
    return TeamStore(tmp_path / "team")


def holdings(store: TeamStore) -> list[str]:
    return [h["ticker"] for h in store.last_state()["holdings"]]


# ----------------------------------------------------------- the documents
def test_every_command_in_the_documents_exists() -> None:
    known = {c.name for c in team_app.registered_commands}
    # `team.method` and "team report" in running text do not start a code span.
    named = set(re.findall(r"`(?:squeeze-hunter )?team ([a-z-]+)", RUNBOOK + DESIGN))
    assert {"run", "report", "pause", "resume", "veto", "close", "approve", "mode"} <= named
    assert named <= known


# -------------------------------------------------- the owner steps in (§6)
def test_a_veto_before_the_open_cancels_the_buy_and_keeps_the_name_out(
    team: Callable[..., str], clock: Clock, store: TeamStore
) -> None:
    team("run")
    clock.set(D[86], 9, 29)
    team("veto", "NA")
    clock.set(D[86], 19)
    team("run")
    assert holdings(store) == []
    # Still a fresh breakout: chosen again, and still not bought.
    assert "你已否决，不会成交：NA" in team("report")
    clock.set(D[87], 19)
    team("run")
    assert holdings(store) == []


def test_close_sells_at_the_next_open_and_the_page_says_so(
    team: Callable[..., str], clock: Clock, store: TeamStore
) -> None:
    team("run")
    clock.set(D[86], 19)
    team("run")
    clock.set(D[87], 12)  # during the day: too late for today's open
    team("close", "na")
    clock.set(D[87], 19)
    team("run")
    assert holdings(store) == ["NA"]
    assert "**卖出 NA**：你要求卖出" in team("report")
    clock.set(D[88], 19)
    team("run")
    sold = store.exits().iloc[0]
    assert (sold.ticker, sold.reason, sold.exit_session) == ("NA", "owner", D[88])
    assert sold.net_return == pytest.approx(-0.01)  # in and out at 11, 1% cost


@pytest.mark.parametrize(
    ("approve", "bought"),
    [(None, []), (("approve",), ["NA"]), (("approve", "NA"), ["NA"]), (("approve", "NB"), [])],
)
def test_in_approve_mode_only_what_is_approved_in_time_is_bought(
    team: Callable[..., str],
    clock: Clock,
    store: TeamStore,
    approve: tuple[str, ...] | None,
    bought: list[str],
) -> None:
    team("mode", "approve")
    clock.now += timedelta(minutes=1)
    team("run")
    page = team("report")
    assert "等你同意：NA" in page
    assert "**买入 NA**" not in page
    clock.set(D[86], 9, 29)
    if approve is not None:
        team(*approve)
    clock.set(D[86], 19)
    team("run")
    assert holdings(store) == bought


def test_an_approval_does_not_lift_a_veto_and_says_so(
    team: Callable[..., str], clock: Clock, store: TeamStore
) -> None:
    # Review of 2026-12-23: it answered "recorded", and nothing was bought.
    team("mode", "approve")
    clock.now += timedelta(minutes=1)
    team("run")
    team("veto", "NA")
    said = store.owner_path.read_text()
    clock.now += timedelta(minutes=1)
    assert "nothing recorded: NA is vetoed" in team("approve")
    assert store.owner_path.read_text() == said


def test_an_approval_during_a_pause_says_what_is_missing(
    team: Callable[..., str], clock: Clock, store: TeamStore
) -> None:
    team("mode", "approve")
    clock.now += timedelta(minutes=1)
    team("run")
    team("pause")
    clock.now += timedelta(minutes=1)
    out = team("approve")
    assert "recorded: approve NA" in out
    assert "team resume" in out
    clock.now += timedelta(minutes=1)
    team("resume")
    assert "team resume" not in team("approve")
    clock.set(D[86], 19)
    team("run")
    assert holdings(store) == ["NA"]


def test_an_approval_needs_a_buy_that_is_decided(
    team: Callable[..., str], clock: Clock, store: TeamStore
) -> None:
    clock.set(TODAY, 18, 30)  # the evening has begun, the run has not
    team("mode", "approve")
    assert "nothing recorded" in team("approve")
    clock.set(TODAY, 19)
    team("run")
    clock.set(D[86], 9, 30)  # too late for this open, too early for the next
    assert "nothing recorded" in team("approve")
    assert len(store.owner_path.read_text().splitlines()) == 1
    clock.set(D[86], 19)
    team("run")
    assert holdings(store) == []


def test_a_pause_stops_buys_until_resume(
    team: Callable[..., str], clock: Clock, store: TeamStore
) -> None:
    team("run")
    clock.set(D[86], 9, 29)
    team("pause")
    clock.set(D[86], 19)
    team("run")  # NA is still a fresh breakout and is chosen again
    assert holdings(store) == []
    assert "你已暂停买入，不会成交：NA" in team("report")
    clock.set(D[87], 9, 29)
    team("resume")
    clock.set(D[87], 19)
    team("run")
    # Only the buy of the evening before; the paused one has lapsed.
    assert [h["entry_session"] for h in store.last_state()["holdings"]] == [str(D[87])]


def test_the_owners_sale_goes_through_a_pause(
    team: Callable[..., str], clock: Clock, store: TeamStore
) -> None:
    team("run")
    clock.set(D[86], 19)
    team("run")
    assert holdings(store) == ["NA"]
    clock.set(D[86], 20)
    team("pause")
    team("close", "NA")
    clock.set(D[87], 19)
    team("run")
    assert holdings(store) == []


def test_a_wrong_mode_or_name_writes_nothing(team: Callable[..., str], store: TeamStore) -> None:
    team("run")
    assert "auto or approve" in team("mode", "manual", code=2)
    assert "not known" in team("approve", "ZZZZ", code=2)
    assert "not held" in team("close", "NB", code=2)
    assert not store.owner_path.exists()


def test_the_records_do_not_depend_on_the_directory_of_the_shell(
    config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runbook puts a copy of the example settings in ~/.config, and with it
    `data_root: data/team`. The timer runs in the repository, the owner's shell
    does not: it answers "recorded: pause", and the team goes on buying."""
    config.write_text(config.read_text().replace(str(tmp_path / "team"), "data/team"))
    roots = set()
    for name in ("repo", "home"):
        (tmp_path / name).mkdir()
        monkeypatch.chdir(tmp_path / name)
        settings, _ = team_cli.open_team(config)
        roots.add(Path(settings.team.data_root).resolve())
    # The folder the timer's service has always used: it starts in the repository.
    assert roots == {REPO / "data" / "team"}


def test_every_command_names_the_folder_it_uses(team: Callable[..., str], store: TeamStore) -> None:
    assert f"records: {store.root}" in team("pause")


@pytest.mark.parametrize("command", ["pause", "install-timer"])
def test_a_missing_config_is_refused(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pause goes to the default folder; a timer is installed that fails
    every evening."""
    monkeypatch.setattr(subprocess, "run", lambda *_, **__: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.chdir(tmp_path)
    out = CliRunner().invoke(app, ["team", command, "--config", str(tmp_path / "nope.yml")])
    assert out.exit_code != 0
    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------- team run (§5, §9)
def test_the_model_connection_is_closed_even_after_a_crash(
    config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[bool] = []

    async def close() -> None:
        closed.append(True)

    async def crash(*_: object) -> None:
        raise AttributeError("bug")

    monkeypatch.setattr(live, "build_client", lambda settings: (Brain(), close))
    monkeypatch.setattr(pipeline, "collect", crash)
    out = CliRunner().invoke(app, ["team", "run", "--config", str(config)])
    assert out.exit_code == 1
    assert closed == [True]


def refuse_key(settings: Settings) -> None:
    from squeeze_hunter.agents.stack import AgentStackConfigError

    raise AgentStackConfigError("OPENAI_API_KEY is not set")


@pytest.fixture
def no_key(config: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(live, "build_client", refuse_key)
    return config


def test_a_missing_key_is_named_and_ends_with_an_error(no_key: Path) -> None:
    out = CliRunner().invoke(app, ["team", "run", "--config", str(no_key)])
    assert out.exit_code == 2
    assert "OPENAI_API_KEY" in out.output


def test_a_run_that_cannot_start_is_recorded_and_told(
    no_key: Path, store: TeamStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§9: a run always ends with exactly one stored result, including failures,
    and a message if an alert channel is set."""
    said: list[str] = []

    class Phone:
        async def send(self, text: str, severity: object) -> None:
            said.append(text)

    monkeypatch.setattr(live, "alert_sender", Phone)
    CliRunner().invoke(app, ["team", "run", "--config", str(no_key)])
    assert len(store.runs()) == 1
    assert len(said) == 1
    assert store.runs().status.tolist() == ["no_client"]
    assert "缺密钥" in said[0]
    # The next try with the key still decides the evening, and a later one
    # without it does not touch the finished record.
    monkeypatch.setattr(live, "build_client", lambda settings: (Brain(), None))
    CliRunner().invoke(app, ["team", "run", "--config", str(no_key)])
    assert store.runs().status.tolist() == ["ok"]
    monkeypatch.setattr(live, "build_client", refuse_key)
    out = CliRunner().invoke(app, ["team", "run", "--config", str(no_key)])
    assert (out.exit_code, store.runs().status.tolist(), len(said)) == (2, ["ok"], 2)


# ------------------------------------------------------------- looking in
def test_report_shows_the_newest_page_or_the_one_asked_for(
    team: Callable[..., str], store: TeamStore
) -> None:
    assert "no report yet" in team("report", code=2)
    store.write_report(TODAY, "the older page")
    store.write_report(D[86], "the newest page")
    assert "the newest page" in team("report")
    assert "the older page" in team("report", "--session", TODAY.isoformat())
    team("report", "--session", "2026-11-02", code=2)


def test_the_study_never_shows_a_rate_without_the_money(
    team: Callable[..., str], monkeypatch: pytest.MonkeyPatch
) -> None:
    bars = {"NA": breakout_bars()}
    asked: dict[str, Any] = {}

    def study(*args: object, **kwargs: object) -> StudyResult:
        asked.update(kwargs)
        years = pd.DataFrame({"n": [8], "x2": [0.125]}, index=[2020])
        return StudyResult(pd.DataFrame(), 8, 0.125, 0.05, 0.02, 0.081, -0.31, years)

    monkeypatch.setattr(team_cli, "study_inputs", lambda cache: (bars, pd.DataFrame()))
    monkeypatch.setattr(team_cli, "run_study", study)
    text = team("study")
    assert "cases 8" in text
    assert "2x 12.5%" in text
    assert "mean +8.1%, median -31.0%" in text
    # A name counts as gone only after 20 days without a bar.
    assert asked["still_trading"] == D[89] - timedelta(days=20)


def test_fit_replaces_the_shipped_score_and_the_evening_uses_it(
    team: Callable[..., str], store: TeamStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "team backfill" in team("fit", code=2)
    assert load_model(store.root).cases == 630
    monkeypatch.setattr(library_module, "build_library", lambda cache, cfg: library(400))
    assert "400 cases up to" in team("fit")
    assert load_model(store.root).cases == 400
    assert load_model(store.root).probability(GOOD) is not None


def test_backfill_writes_what_the_study_reads(team: Callable[..., str], store: TeamStore) -> None:
    team("backfill", "--first", "2026-09-01")
    assert store.cache.list_partitions("bars") == ["NA", "NB"]
    assert store.cache.list_partitions("short_interest") == ["2026-11-13"]
    assert store.runs().empty  # history is not an evening


def test_collect_for_an_old_session_does_not_store_todays_counts_under_it(
    team: Callable[..., str], clock: Clock, store: TeamStore
) -> None:
    # Discussion counts and borrow fees show the present only.
    clock.set(D[87], 19)
    team("collect", "--session", TODAY.isoformat())
    assert mentions_on(store.cache, TODAY) == {}
    assert store.cache.list_partitions("borrow") == []
    clock.set(TODAY, 19)
    team("collect")
    assert mentions_on(store.cache, TODAY) == {"NA": 50}


def test_looking_at_the_radar_does_not_change_the_record(
    team: Callable[..., str], clock: Clock, store: TeamStore
) -> None:
    team("run")
    clock.set(D[86], 19)
    team("run")

    def kept() -> dict[str, str]:
        rows = store.radar(since=D[86])
        return dict(zip(rows["ticker"], rows["reason"], strict=True))

    assert kept() == {"NA": "held", "NB": "breakout"}
    team("collect")
    assert kept() == {"NA": "held", "NB": "breakout"}


def test_the_holdout_is_for_one_model(team: Callable[..., str]) -> None:
    two = "gpt-6.1-sol:medium,gpt-6.2-sol:medium"
    assert "one chosen model" in team("bakeoff", "--holdout", "--models", two, code=2)


# ------------------------------------------------------------------- timer
def test_install_and_uninstall_from_the_command_line(
    config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[list[str], bool]] = []

    def run(command: list[str], *, check: bool) -> None:
        calls.append((command, check))

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.chdir(config.parent)
    out = CliRunner().invoke(app, ["team", "install-timer", "--config", config.name])
    assert out.exit_code == 0, out.output
    folder = tmp_path / "xdg" / "systemd" / "user"
    service = (folder / "squeeze-team.service").read_text()
    # The service starts in the repository, so a relative path would be lost.
    assert f"team run --config {config}\n" in service
    assert f"WorkingDirectory={REPO}\n" in service
    assert all(check for _, check in calls)  # a refusal by systemd is not a success
    assert calls[-1][0][-3:] == ["enable", "--now", "squeeze-team.timer"]
    assert CliRunner().invoke(app, ["team", "uninstall-timer"]).exit_code == 0
    assert list(folder.iterdir()) == []


def test_the_run_ends_itself_before_systemd_does_and_the_last_try_may_still_buy() -> None:
    limit = re.search(r"TimeoutStartSec=(\d+)", service_text(Path("/r"), Path("/c")))
    assert limit is not None
    assert int(limit[1]) > pipeline.MAX_RUN_S  # or no record would be left
    text = timer_text()
    delay = re.search(r"RandomizedDelaySec=(\d+)min", text)
    assert delay is not None
    last = max(re.findall(r"OnCalendar=Tue\.\.Sat (\d\d:\d\d)", text))
    start = datetime.combine(TODAY, time.fromisoformat(last)) + timedelta(minutes=int(delay[1]))
    assert start < datetime.combine(TODAY, LAST_CALL)


# ------------------------------------------------------- the real services
def test_optional_services_need_all_their_keys(
    config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def deps(**env: str) -> tuple[bool, bool]:
        with monkeypatch.context() as m:
            for k, v in env.items():
                m.setenv(k, v)
            d, _ = live.live_deps(Settings(), team_cli.live_sources(), agents=False)
            assert d.client is None
            return live.alert_sender() is not None, d.posts is not None

    assert deps() == (False, False)
    assert deps(TELEGRAM_BOT_TOKEN="t") == (False, False)
    assert deps(TELEGRAM_BOT_TOKEN="t", TELEGRAM_CHAT_ID="c") == (True, False)
    assert deps(SOCIAL_AUTHOR_SALT="s" * 15) == (False, False)
    assert deps(SOCIAL_AUTHOR_SALT="s" * 16) == (False, True)


class Calendar:
    """Yahoo's calendar for three stocks."""

    days: ClassVar[dict[str, date]] = {"NA": date(2026, 12, 9), "OLD": date(2026, 11, 5)}

    async def fetch_earnings(self, ticker: str) -> list[Any]:
        if ticker == "BAD":
            raise httpx.ConnectError("down")
        day = self.days.get(ticker)
        if day is None:
            return []
        event = type("Event", (), {"report_at": datetime.combine(day, time(), tzinfo=UTC)})
        return [event]


async def test_an_unknown_earnings_date_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live, "YahooProvider", Calendar)
    found = await live._next_earnings(["BAD", "NONE", "NA"])
    assert found == {"NA": date(2026, 12, 9)}


def test_a_past_report_is_not_the_next_one(
    team: Callable[..., str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Right after a report the calendar may still show it."""
    seen: list[dict[str, Any]] = []

    class Look(Brain):
        def answer(self, request: Any) -> dict[str, Any]:
            if request.stage == "portfolio":
                seen.append(request.messages[0]["content"])
            return super().answer(request)

    monkeypatch.setattr(Calendar, "days", {"NA": date(2026, 11, 5)})
    monkeypatch.setattr(live, "YahooProvider", Calendar)
    monkeypatch.setattr(live, "next_earnings", live._next_earnings)
    monkeypatch.setattr(live, "build_client", lambda settings: (Look(), None))
    team("run")
    assert '"NA.fact.next_earnings"' in str(seen[0])
    assert "2026-11-05" not in str(seen[0])
