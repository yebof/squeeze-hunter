"""Commands of the daily run (spec 2026-12-22 §5, §6)."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from squeeze_hunter.cli import app
from squeeze_hunter.team import cli as team_cli
from squeeze_hunter.team import live
from squeeze_hunter.team.owner import read_events
from squeeze_hunter.team.store import TeamStore
from squeeze_hunter.team.timer import install, service_text, timer_text, uninstall
from tests.team.agent_helpers import REPO
from tests.team.test_collect import world
from tests.team.test_pipeline import EVENING, TODAY, Brain, News


@pytest.fixture
def config(tmp_path: Path) -> Path:
    text = (REPO / "config" / "settings.example.yml").read_text()
    text = text.replace("team:\n  enabled: false", "team:\n  enabled: true")
    text = text.replace("data_root: data/team ", f"data_root: {tmp_path / 'team'} ")
    path = tmp_path / "team.yml"
    path.write_text(text)
    return path


@pytest.fixture(autouse=True)
def evening(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(team_cli, "_now", lambda: EVENING)
    monkeypatch.setattr(team_cli, "live_sources", world)
    monkeypatch.setattr(live, "build_client", lambda settings: (Brain(), None))
    for name in ("SOCIAL_AUTHOR_SALT", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(live, "next_earnings", None)
    monkeypatch.setattr(live, "YahooHeadlines", News)


def invoke(*args: str) -> tuple[int, str]:
    out = CliRunner().invoke(app, ["team", *args])
    return out.exit_code, out.output


def test_run_prints_the_result_and_report_shows_the_page(config: Path) -> None:
    code, text = invoke("run", "--config", str(config))
    assert code == 0, text
    assert f"{TODAY}: ok" in text
    code, text = invoke("report", "--config", str(config))
    assert code == 0
    assert "买入 NA" in text


def test_a_run_without_agents_spends_nothing(config: Path, tmp_path: Path) -> None:
    code, text = invoke("run", "--no-agents", "--config", str(config))
    assert (code, "$0.00" in text) == (0, True)
    assert TeamStore(tmp_path / "team").orders() == []


def test_a_disabled_team_does_not_run(tmp_path: Path) -> None:
    path = tmp_path / "off.yml"
    path.write_text(f"team:\n  data_root: {tmp_path / 'team'}\n")
    code, text = invoke("run", "--config", str(path))
    assert code == 2
    assert "team.enabled" in text


@pytest.mark.parametrize("text", ["team:\n  old_key: 1\n", "team: [\n", "team enabled true", "- a"])
def test_an_unusable_config_is_told_on_the_phone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    # Audit 2026-12-23: after an update that renames a key every run died in silence.
    told: list[str] = []

    class Phone:
        async def send(self, text: str, severity: object) -> None:
            told.append(text)

    monkeypatch.setattr(live, "alert_sender", Phone)
    path = tmp_path / "old.yml"
    path.write_text(text)
    code, out = invoke("run", "--config", str(path))
    assert (code, told) == (2, ["逼空猎手因为配置文件有错没有运行"])
    assert "old_key" in out or "old.yml" in out


def test_commands_find_the_config_from_any_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Audit 2026-12-23: `team veto X` typed at home ended with "file does not exist".
    page = tmp_path / "data" / "team" / "reports" / f"{TODAY}.md"
    page.parent.mkdir(parents=True)
    page.write_text("the page")
    monkeypatch.setattr(team_cli, "REPO", tmp_path)
    monkeypatch.chdir(tmp_path)
    code, text = invoke("report")
    assert code == 0, text
    assert "the page" in text


def test_owner_commands_write_events(config: Path, tmp_path: Path) -> None:
    invoke("run", "--config", str(config))  # an approval needs a buy that is decided
    for args in (("pause",), ("resume",), ("mode", "approve"), ("approve",), ("mode", "auto")):
        assert invoke(*args, "--config", str(config))[0] == 0
    events = read_events(tmp_path / "team" / "owner.jsonl")
    assert [e.command for e in events] == [
        "pause",
        "resume",
        "mode_approve",
        "approve",
        "mode_auto",
    ]
    assert events[3].ticker == "NA"  # the buys by name, not "whatever comes"


def test_unknown_ticker_is_refused_without_an_event(config: Path, tmp_path: Path) -> None:
    invoke("run", "--config", str(config))
    assert invoke("veto", "ZZZZ", "--config", str(config))[0] == 2
    assert not (tmp_path / "team" / "owner.jsonl").exists()
    assert invoke("veto", "na", "--config", str(config))[0] == 0  # any case
    assert read_events(tmp_path / "team" / "owner.jsonl")[0].ticker == "NA"


def test_closing_needs_a_holding(config: Path) -> None:
    invoke("run", "--config", str(config))
    code, text = invoke("close", "NA", "--config", str(config))
    assert code == 2  # bought tomorrow, not held yet
    assert "not held" in text


async def test_a_dead_phone_channel_does_not_fail_the_run() -> None:
    class Dead:
        async def send(self, text: str, severity: object) -> None:
            raise httpx.ConnectError("x")

    await live.notifier(Dead())("hello")  # type: ignore[arg-type]
    await live.notifier(None)("hello")


# --------------------------------------------------------------------- timer
def test_timer_fires_every_weekday_evening_in_new_york() -> None:
    t = timer_text()
    for line in (
        "Mon..Fri 19:00",
        "Mon..Fri 21:00",  # a finished evening answers at once, so these only retry
        "Mon..Fri 23:00",
        "Tue..Sat 06:30",
    ):
        assert f"OnCalendar={line} America/New_York" in t
    assert "Persistent=true" in t


def test_service_runs_once_from_the_repository() -> None:
    s = service_text(Path("/repo"), Path("/cfg/team.yml"))
    assert "Type=oneshot" in s
    assert "WorkingDirectory=/repo" in s
    assert "ExecStart=/repo/.venv/bin/squeeze-hunter team run --config /cfg/team.yml" in s
    assert "TimeoutStartSec=7200" in s


def test_install_and_uninstall_use_the_users_systemd(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    install(tmp_path, Path("/repo"), Path("/cfg/team.yml"), run=calls.append)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "squeeze-team.service",
        "squeeze-team.timer",
    ]
    assert calls == [
        ["systemctl", "--user", "daemon-reload"],
        ["systemctl", "--user", "enable", "--now", "squeeze-team.timer"],
    ]
    calls.clear()
    uninstall(tmp_path, run=calls.append)
    assert list(tmp_path.iterdir()) == []
    assert calls[0] == ["systemctl", "--user", "disable", "--now", "squeeze-team.timer"]
