"""Radar versions and the trial ledger (spec 2026-12-22 §5.6)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from squeeze_hunter.team.radar import RadarCfg, load_radar
from squeeze_hunter.team.versions import Versions, VersionStateError
from tests.team.agent_helpers import REPO

START = REPO / "config" / "radar.yml"
NOW = datetime(2026, 12, 22, tzinfo=UTC)


@pytest.fixture
def v(tmp_path: Path) -> Versions:
    return Versions(tmp_path, START)


def changed(v: Versions, weight: float = 2) -> RadarCfg:
    now = v.active()
    return now.model_copy(update={"weights": {**now.weights, "momentum_20": weight}})


def test_the_first_version_is_the_owners(v: Versions) -> None:
    assert v.active() == load_radar(START)
    assert v.previous() is None


def test_a_proposal_is_on_disk_before_its_test(v: Versions, tmp_path: Path) -> None:
    n = v.propose(changed(v), "momentum helps", NOW)
    assert n == 2
    assert (tmp_path / "radar" / "v2.yml").exists()
    assert v.load(2).weights["momentum_20"] == 2
    assert v.active().version == 1
    assert [e["event"] for e in v.events()] == ["proposed"]
    assert v.queued() == []


def test_a_passed_change_waits_in_the_queue_until_adopted(v: Versions) -> None:
    n = v.propose(changed(v), "h", NOW)
    v.record("tested", n, NOW, passed=True)
    assert v.queued() == [2]
    v.record("adopted", n, NOW)
    assert (v.active().version, v.on_trial()) == (2, True)
    previous = v.previous()
    assert previous is not None
    assert previous.version == 1
    assert v.queued() == []


def test_a_failed_change_is_never_queued(v: Versions) -> None:
    v.record("tested", v.propose(changed(v), "h", NOW), NOW, passed=False)
    assert v.queued() == []


def test_only_one_version_is_on_trial(v: Versions) -> None:
    for _ in range(2):
        v.record("tested", v.propose(changed(v), "h", NOW), NOW, passed=True)
    v.record("adopted", 2, NOW)
    with pytest.raises(VersionStateError):
        v.record("adopted", 3, NOW)
    v.record("confirmed", 2, NOW)
    v.record("adopted", 3, NOW)
    assert v.active().version == 3


@pytest.mark.parametrize("event", ["rolled_back", "owner_reverted"])
def test_undoing_returns_to_the_last_confirmed_version(v: Versions, event: str) -> None:
    for n in (2, 3):
        v.record("tested", v.propose(changed(v, n), "h", NOW), NOW, passed=True)
    v.record("adopted", 2, NOW)
    v.record("confirmed", 2, NOW)
    v.record("adopted", 3, NOW)
    v.record(event, 3, NOW)
    assert (v.active().version, v.on_trial()) == (2, False)
    assert v.queued() == []  # an undone version does not come back by itself


def test_nothing_to_revert_at_the_start(v: Versions) -> None:
    with pytest.raises(VersionStateError):
        v.record("owner_reverted", 1, NOW)


def test_an_owner_may_revert_a_confirmed_version_too(v: Versions) -> None:
    v.record("tested", v.propose(changed(v), "h", NOW), NOW, passed=True)
    v.record("adopted", 2, NOW)
    v.record("confirmed", 2, NOW)
    v.record("owner_reverted", 2, NOW)
    assert v.active().version == 1


def test_a_version_file_is_never_rewritten(v: Versions, tmp_path: Path) -> None:
    v.propose(changed(v), "h", NOW)
    (tmp_path / "trials.jsonl").unlink()  # the ledger is lost, the file is not
    with pytest.raises(FileExistsError):
        v.propose(changed(v), "h", NOW)


def test_a_repeated_proposal_still_counts_as_a_trial(v: Versions) -> None:
    for _ in range(3):
        v.propose(changed(v), "h", NOW)
    assert v.trials_since(NOW - timedelta(days=365)) == 3
    assert v.trials_since(NOW + timedelta(days=1)) == 0
