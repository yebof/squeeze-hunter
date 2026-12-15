"""The isolated, point-in-time environment a simulation runs in (spec
2026-12-12 §10.3): a private copy of the seed domains under
`{agents.simulation.root}/{run_id}/parquet`, a cache that hides partitions
dated after the simulated session and refuses writes to seeded data, and
raising stubs for every live client. Nothing is fetched; a missing snapshot
rejects the ticker."""

from __future__ import annotations

import re
import secrets
import shutil
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.social.protocol import SocialPost
from squeeze_hunter.social.x_posts import XPostsSource

log = get_logger("evaluation.sim_env")

SEED_DOMAINS: tuple[str, ...] = (
    "bars",
    "short_interest",
    "earnings",
    "options",
    "reference",
    "social_posts",
)
_DATED = re.compile(r"(?:^|__)(\d{4}-\d{2}-\d{2})$")


class SimIsolationError(RuntimeError):
    """A sim tried to write seeded data or build a live data client. Not a
    transient error: agent stages must never swallow it."""


class SimNetworkError(RuntimeError):
    """A sim reached a live network client. Not a transient error."""


def new_run_id(now: datetime) -> str:
    return f"{now:%Y%m%dT%H%M%S}-{secrets.token_hex(3)}"


def partition_date(partition_key: str) -> date | None:
    m = _DATED.search(partition_key)
    if m is None:
        return None
    try:
        return date.fromisoformat(m.group(1))
    except ValueError:
        return None


# Undated partitions whose rows carry their own date: (domain, key) -> column.
# reference/earnings stays visible whole (report dates are scheduled ahead; a
# stated sim caveat).
_ROW_DATED: dict[tuple[str, str], str] = {("reference", "splits"): "split_date"}


@dataclass
class PointInTimeCache(ParquetCache):
    seeded_domains: frozenset[str] = frozenset()
    as_of_session: date | None = None

    def _future(self, partition_key: str) -> bool:
        if self.as_of_session is None:
            return False
        d = partition_date(partition_key)
        return d is not None and d > self.as_of_session

    def _guard(self, domain: str) -> None:
        if domain in self.seeded_domains:
            raise SimIsolationError(f"sim never writes seeded domain {domain!r}")

    def read_partition(self, domain: str, partition_key: str) -> pd.DataFrame:
        if self._future(partition_key):
            log.info(
                "sim_future_partition_hidden",
                domain=domain,
                partition=partition_key,
                as_of=None if self.as_of_session is None else self.as_of_session.isoformat(),
            )
            return pd.DataFrame()
        df = super().read_partition(domain, partition_key)
        column = _ROW_DATED.get((domain, partition_key))
        if column is None or self.as_of_session is None or df.empty:
            return df
        # One undated partition holding dated rows: keep the rows on or before
        # the session (a split recorded after it is not known yet).
        dates = pd.to_datetime(df[column]).dt.date
        return df[dates <= self.as_of_session].reset_index(drop=True)

    def list_partitions(self, domain: str) -> list[str]:
        return [k for k in super().list_partitions(domain) if not self._future(k)]

    def write_partition(
        self,
        domain: str,
        partition_key: str,
        df: pd.DataFrame,
        *,
        dedup_keys: list[str] | None = None,
    ) -> None:
        self._guard(domain)
        super().write_partition(domain, partition_key, df, dedup_keys=dedup_keys)

    def path_for(self, domain: str, partition_key: str) -> Path:
        # Only writers use path_for (SocialArchive.append, terminal plans).
        self._guard(domain)
        return super().path_for(domain, partition_key)


@dataclass(frozen=True)
class SimEnvironment:
    run_id: str
    namespace: str
    shared_root: Path
    root: Path
    cache: PointInTimeCache


def create_sim_environment(shared_root: Path, sim_base: Path, run_id: str) -> SimEnvironment:
    """Copy each existing seed domain (never a link: ParquetCache replaces
    files, and a link would rewrite the shared file)."""
    root = Path(sim_base) / run_id / "parquet"
    if root.exists():
        raise FileExistsError(f"sim root already exists: {root}")
    root.mkdir(parents=True)
    for domain in SEED_DOMAINS:
        src = Path(shared_root) / domain
        if src.is_dir():
            shutil.copytree(src, root / domain, symlinks=False)
    cache = PointInTimeCache(root=root, seeded_domains=frozenset(SEED_DOMAINS))
    return SimEnvironment(
        run_id=run_id,
        namespace=f"sim-{run_id}",
        shared_root=Path(shared_root),
        root=root,
        cache=cache,
    )


@dataclass
class RaisingSocialSource:
    name: str

    async def fetch_posts(self, since: datetime, until: datetime) -> list[SocialPost]:
        raise SimNetworkError(f"sim never fetches {self.name} posts")


class RaisingXSource(XPostsSource):
    """Keeps P3's signature so it type-checks as an XPostsSource; raises
    before any reservation."""

    async def search(
        self,
        query: str,
        session: date,
        max_reads: int,
        fetched_by: str,
        *,
        since: datetime | None = None,
        stage: str = "x_search",
    ) -> list[SocialPost]:
        raise SimNetworkError("sim never searches X")
