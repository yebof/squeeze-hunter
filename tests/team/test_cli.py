"""`squeeze-hunter team ...` (spec 2026-12-22 §5)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from squeeze_hunter.cli import app
from squeeze_hunter.config import TeamCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.team import cli as team_cli
from squeeze_hunter.team.backfill import backfill, study_inputs
from squeeze_hunter.team.clock import last_completed_session
from tests.team.test_collect import SETTLED, TODAY, Finra, finra, world


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        ("2026-12-21T23:00", date(2026, 12, 21)),  # 18:00 New York, Monday
        ("2026-12-21T22:59", date(2026, 12, 18)),
        ("2026-12-26T15:00", date(2026, 12, 24)),  # Saturday after a holiday
        ("2026-07-06T21:59", date(2026, 7, 2)),  # summer time; July 3 is a holiday
    ],
)
def test_a_session_is_complete_from_six_in_the_evening_new_york(now: str, expected: date) -> None:
    assert last_completed_session(datetime.fromisoformat(now).replace(tzinfo=UTC)) == expected


async def test_backfill_fetches_every_name_that_was_ever_in_the_pool(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    w = world(finra=Finra(finra(NA=0.2, NB=0.11, NC=0.05)))
    lines: list[str] = []
    r = await backfill(cache, w, TeamCfg(), TODAY, first=date(2026, 9, 1), say=lines.append)
    assert sorted(r.updated) == ["NA", "NB"]
    assert any("short interest" in x for x in lines)
    bars, si = study_inputs(cache)
    assert sorted(bars) == ["NA", "NB"]
    assert set(si.settlement) == {SETTLED}


async def test_an_interrupted_backfill_continues(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    w = world()
    await backfill(cache, w, TeamCfg(), TODAY, first=date(2026, 9, 1), say=lambda _: None)
    w.bars.asked.clear()
    await backfill(cache, w, TeamCfg(), TODAY, first=date(2026, 9, 1), say=lambda _: None)
    assert w.bars.asked == []


@pytest.fixture
def config(tmp_path: Path) -> Path:
    path = tmp_path / "team.yml"
    path.write_text(f"team:\n  data_root: {tmp_path / 'team'}\n")
    return path


def test_collect_command_prints_the_radar(
    config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(team_cli, "live_sources", world)
    out = CliRunner().invoke(
        app, ["team", "collect", "--session", TODAY.isoformat(), "--config", str(config)]
    )
    assert out.exit_code == 0, out.output
    assert "NA" in out.output
    assert "breakout" in out.output
    stored = ParquetCache(root=tmp_path / "team").list_partitions("team_radar")
    assert stored == []  # looking is not an evening: it does not know the holdings


def test_study_command_says_when_there_is_no_history(config: Path) -> None:
    out = CliRunner().invoke(app, ["team", "study", "--config", str(config)])
    assert out.exit_code == 2
    assert "team backfill" in out.output


def test_collect_refuses_a_day_without_trading(config: Path) -> None:
    out = CliRunner().invoke(
        app, ["team", "collect", "--session", "2026-12-25", "--config", str(config)]
    )
    assert out.exit_code == 2


def test_study_inputs_of_an_empty_cache(tmp_path: Path) -> None:
    bars, si = study_inputs(ParquetCache(root=tmp_path))
    assert bars == {}
    assert isinstance(si, pd.DataFrame)
    assert si.empty
