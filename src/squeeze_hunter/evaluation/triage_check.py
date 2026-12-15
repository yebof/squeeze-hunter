"""`agents triage-check` (spec 2026-12-12 §10.6): label one deterministic
sample of a session's ingested posts with the triage model and with the
research model, and report how often they agree. Runs on a private copy of
the data in sim namespaces."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path

from squeeze_hunter.agents.schemas import PostLabel
from squeeze_hunter.agents.sim import sim_social_cutoff
from squeeze_hunter.agents.triage import triage_posts
from squeeze_hunter.budget.evaluation import RunCappedLedger
from squeeze_hunter.config import Settings
from squeeze_hunter.evaluation.sim_env import create_sim_environment
from squeeze_hunter.llm.client import LLMClient
from squeeze_hunter.records import RecordStore
from squeeze_hunter.social.archive import SocialArchive
from squeeze_hunter.social.schema import SocialPost
from squeeze_hunter.social.symbols import SymbolDirectory
from squeeze_hunter.trading_calendar import previous_session


class NoSymbolSnapshotError(ValueError):
    """No symbol snapshot on or before the session: every ticker would be
    dropped and ticker agreement would read a trivial 1.0."""


@dataclass(frozen=True)
class TriageAgreement:
    n_sampled: int
    n_compared: int
    squeeze_related: float  # NaN if n_compared == 0
    stance: float
    tickers_exact: float
    tickers_jaccard: float


def sample_posts(posts: Sequence[SocialPost], n: int, seed: int) -> list[SocialPost]:
    ordered = sorted(posts, key=lambda p: (p.platform, p.post_id))
    return random.Random(seed).sample(ordered, k=min(n, len(ordered)))


def _jaccard(a: set[str], b: set[str]) -> float:
    union = a | b
    return 1.0 if not union else len(a & b) / len(union)


def agreement(a: Mapping[str, PostLabel], b: Mapping[str, PostLabel]) -> TriageAgreement:
    both = [k for k in a if k in b]
    n = len(both)

    def rate(values: list[float]) -> float:
        return sum(values) / n if n else math.nan

    return TriageAgreement(
        n_sampled=len(set(a) | set(b)),
        n_compared=n,
        squeeze_related=rate([float(a[k].squeeze_related == b[k].squeeze_related) for k in both]),
        stance=rate([float(a[k].stance == b[k].stance) for k in both]),
        tickers_exact=rate([float(set(a[k].tickers) == set(b[k].tickers)) for k in both]),
        tickers_jaccard=rate([_jaccard(set(a[k].tickers), set(b[k].tickers)) for k in both]),
    )


def _research_model_settings(settings: Settings) -> Settings:
    """Only the triage model changes; the triage effort stays."""
    models = settings.agents.models.model_copy(update={"triage": settings.agents.models.research})
    agents = settings.agents.model_copy(update={"models": models})
    return settings.model_copy(update={"agents": agents})


def _pct(v: float) -> str:
    return "n/a" if math.isnan(v) else f"{v:.1%}"


def format_triage_agreement(session: date, models: tuple[str, str], rep: TriageAgreement) -> str:
    return (
        "\n".join(
            [
                f"=== Triage check {session.isoformat()}: {models[0]} vs {models[1]} ===",
                f"Compared: {rep.n_compared} of {rep.n_sampled} sampled posts",
                f"Squeeze-related: {_pct(rep.squeeze_related)}",
                f"Stance: {_pct(rep.stance)}",
                f"Tickers exact: {_pct(rep.tickers_exact)}",
                f"Tickers Jaccard: {_pct(rep.tickers_jaccard)}",
            ]
        )
        + "\n"
    )


async def run_triage_check(
    *,
    shared_root: Path,
    settings: Settings,
    session: date,
    sample: int,
    client: LLMClient,
    max_usd: float,
    run_id: str,
    clock: Callable[[], datetime],
) -> TriageAgreement:
    env = create_sim_environment(
        shared_root, Path(settings.agents.simulation.root), f"triagecheck-{run_id}"
    )
    env.cache.as_of_session = session
    listed = SymbolDirectory(env.cache).as_of(session)
    if not listed:
        raise NoSymbolSnapshotError(f"no symbol snapshot on or before {session}")
    posts = SocialArchive(env.cache).read(
        previous_session(session) + timedelta(days=1),
        session,
        cutoff=sim_social_cutoff(session),
        fetched_by=frozenset({"ingest"}),
    )
    picked = sample_posts(posts, sample, int(session.strftime("%Y%m%d")))
    ledger = RunCappedLedger(shared_root, settings.budget, clock=clock, max_usd=max_usd)
    passes: list[dict[str, PostLabel]] = []
    for suffix, cfg in (("triage", settings), ("research", _research_model_settings(settings))):
        ns = f"{env.namespace}-{suffix}"
        result = await triage_posts(
            client,
            ledger,
            RecordStore(env.cache, ns),
            posts=picked,
            session=session,
            run_id=f"{run_id}-{suffix}",
            namespace=ns,
            settings=cfg,
            listed=listed,
        )
        passes.append({lab.post_id: lab for lab in result.labels})
    rep = replace(agreement(passes[0], passes[1]), n_sampled=len(picked))
    models = (settings.agents.models.triage, settings.agents.models.research)
    (env.root.parent / "report.txt").write_text(format_triage_agreement(session, models, rep))
    return rep
