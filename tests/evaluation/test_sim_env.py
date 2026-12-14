"""P6 Task 7: isolated, point-in-time sim environment with raising stubs."""

from __future__ import annotations

import os
import socket
import subprocess
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pandas as pd
import pydantic
import pytest

from squeeze_hunter.budget.ledger import BudgetLedger
from squeeze_hunter.config import Settings, load_settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.evaluation.sim_env import (
    SEED_DOMAINS,
    RaisingSocialSource,
    RaisingXSource,
    SimIsolationError,
    SimNetworkError,
    create_sim_environment,
    new_run_id,
    partition_date,
)
from squeeze_hunter.llm.openai_client import is_transient_error
from squeeze_hunter.social.archive import SocialArchive
from tests.fakes.fake_social import make_post

REPO = Path(__file__).resolve().parents[2]
BARS = pd.DataFrame({"ts": [pd.Timestamp("2026-08-03", tz="UTC")], "close": [10.0]})
PLAN = pd.DataFrame({"status": ["ok"]})
RUN = "20261212T000000-abc123"


def test_create_sim_environment_copies_seed_domains_and_never_links(tmp_path):
    shared = tmp_path / "shared"
    c = ParquetCache(shared)
    c.write_partition("bars", "AAA", BARS)
    c.write_partition("agent_plans", "live__2026-08-03", PLAN)
    env = create_sim_environment(shared, tmp_path / "sim", RUN)
    copied = env.root / "bars/AAA.parquet"
    assert copied.is_file()
    assert not copied.is_symlink()
    assert copied.stat().st_ino != (shared / "bars/AAA.parquet").stat().st_ino
    assert not (env.root / "agent_plans").exists()
    assert env.namespace == f"sim-{RUN}"
    assert env.root == tmp_path / "sim" / RUN / "parquet"
    assert env.shared_root == shared
    assert env.cache.seeded_domains == frozenset(SEED_DOMAINS)


def test_create_sim_environment_refuses_an_existing_root(tmp_path):
    (tmp_path / "sim" / RUN / "parquet").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        create_sim_environment(tmp_path / "shared", tmp_path / "sim", RUN)


def test_point_in_time_cache_hides_partitions_dated_after_the_session(tmp_path):
    shared = ParquetCache(tmp_path / "shared")
    shared.write_partition("options", "AAA__2026-08-04", BARS)
    shared.write_partition("reference", "market_cap__2026-08-03", BARS)
    shared.write_partition("bars", "AAA", BARS)
    env = create_sim_environment(tmp_path / "shared", tmp_path / "sim", RUN)
    env.cache.as_of_session = date(2026, 8, 3)
    assert env.cache.read_partition("options", "AAA__2026-08-04").empty
    assert not env.cache.read_partition("reference", "market_cap__2026-08-03").empty
    assert not env.cache.read_partition("bars", "AAA").empty
    assert "AAA__2026-08-04" not in env.cache.list_partitions("options")


def test_point_in_time_cache_refuses_writes_to_seeded_domains(tmp_path):
    env = create_sim_environment(tmp_path / "shared", tmp_path / "sim", RUN)
    with pytest.raises(SimIsolationError):
        env.cache.write_partition("bars", "AAA", BARS)
    with pytest.raises(SimIsolationError):
        env.cache.append_partition("bars", "AAA", BARS)
    with pytest.raises(SimIsolationError):
        SocialArchive(env.cache).append(date(2026, 8, 3), [make_post()])
    env.cache.write_partition("agent_plans", f"{env.namespace}__2026-08-03", PLAN)


def test_partition_date_and_run_id():
    assert partition_date("AAA__2026-08-04") == date(2026, 8, 4)
    assert partition_date("2026-08-03") == date(2026, 8, 3)
    assert partition_date("AAA") is None
    assert partition_date("market_cap__2026-13-40") is None
    rid = new_run_id(datetime(2026, 12, 12, 9, 5, 7, tzinfo=UTC))
    assert rid.startswith("20261212T090507-")
    assert len(rid) == len("20261212T090507-") + 6


async def test_raising_stubs_raise_sim_network_error(tmp_path):
    with pytest.raises(SimNetworkError):
        await RaisingSocialSource("reddit").fetch_posts(
            datetime(2026, 8, 3, tzinfo=UTC), datetime(2026, 8, 4, tzinfo=UTC)
        )
    ledger = BudgetLedger(tmp_path, Settings().budget, clock=lambda: datetime.now(UTC))
    x = RaisingXSource("", ledger, "sim-t", price_per_read=0.0, author_salt="")
    with pytest.raises(SimNetworkError):
        await x.search("$AAA", date(2026, 8, 3), 10, "ingest")
    assert ledger.session_spent(date(2026, 8, 3), "x", "sim-t") == 0.0


def test_sim_network_error_is_not_a_transient_error():
    caught = (OSError, ConnectionError, TimeoutError, httpx.HTTPError, pydantic.ValidationError)
    assert issubclass(SimNetworkError, RuntimeError)
    assert not issubclass(SimNetworkError, caught)
    assert not is_transient_error(SimNetworkError("x"))
    assert not issubclass(SimIsolationError, caught)


def test_sim_root_social_archive_is_gitignored():
    path = f"data/sim/{RUN}/parquet/social_posts/2026-08-03.parquet"
    assert subprocess.run(["git", "check-ignore", "-q", path], cwd=REPO).returncode == 0


def test_example_yaml_simulation_section():
    s = load_settings(REPO / "config/settings.example.yml").agents.simulation
    assert s.training_cutoff == {"gpt-6.1-sol": date(2026, 4, 30), "gpt-6-luna": date(2026, 5, 18)}
    assert s.factor_top_n == 10
    assert s.root == "data/sim"


def test_agent_dirs_have_no_network_and_no_openai_env():
    assert "OPENAI_API_KEY" not in os.environ
    with pytest.raises(AssertionError, match="network access attempted"):
        socket.create_connection(("127.0.0.1", 9))


def test_point_in_time_cache_hides_splits_dated_after_the_session(tmp_path):
    """P6 review minor (sim research saw future splits): reference/splits is
    one undated partition, so the sim filters its rows by split date."""
    from squeeze_hunter.agents.reference import known_splits, record_splits
    from squeeze_hunter.data.cache import ParquetCache
    from squeeze_hunter.evaluation.sim_env import PointInTimeCache

    record_splits(
        ParquetCache(root=tmp_path),
        "XYZ",
        [(date(2026, 8, 3), 2.0), (date(2026, 8, 18), 0.1)],
        detected=date(2026, 8, 18),
    )
    pit = PointInTimeCache(
        root=tmp_path, seeded_domains=frozenset({"reference"}), as_of_session=date(2026, 8, 17)
    )
    assert known_splits(pit, "XYZ") == [(date(2026, 8, 3), 2.0)]
    pit.as_of_session = date(2026, 8, 18)
    assert known_splits(pit, "XYZ") == [(date(2026, 8, 3), 2.0), (date(2026, 8, 18), 0.1)]
