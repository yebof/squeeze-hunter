"""The finished past breakouts with what was known about each, for the start
score, for "cases like this" and for testing a changed limit (`team fit`)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.team.agents.technical.facts import technical_facts
from squeeze_hunter.team.backfill import study_inputs
from squeeze_hunter.team.features import later_splits
from squeeze_hunter.team.sources.finra import stored_settlements
from squeeze_hunter.team.start import fit, save_model
from squeeze_hunter.team.study import PRODUCTION, run_study

log = get_logger("team.library")

DOMAIN = "case_library"
_MAX_AGE_DAYS = 92
_MIN_SETTLEMENTS = 100  # about four years


def build_library(cache: ParquetCache, cfg: TeamCfg) -> pd.DataFrame:
    """One row per breakout; empty, and not stored, without any. Slow."""
    bars, si = study_inputs(cache)
    if not bars:
        return pd.DataFrame()
    newest = max(b["session"].iloc[-1] for b in bars.values())
    cases = run_study(bars, si, cfg, PRODUCTION, still_trading=newest - timedelta(days=20)).cases
    rows = []
    for c in cases.to_dict("records"):
        b = bars[c["ticker"]]
        at = b.index[b["session"] == c["session"]][0]
        facts = technical_facts(b, c["session"], c["session"])
        rows.append(
            {
                "ticker": c["ticker"],
                "session": c["session"],
                "si_pct": c["si_pct"],
                "as_traded_close": float(b["close"][at] * later_splits(b)[at]),
                "multiple": c["multiple"],
                "doubled": c["multiple"] >= 2,
                "scripted": c["scripted"],
                **{k: v for k, v in facts.items() if k != "sessions_since_breakout"},
            }
        )
    library = pd.DataFrame(rows)
    if rows:
        cache.write_partition(DOMAIN, "all", library)
    return library


def refresh_library(cache: ParquetCache, cfg: TeamCfg, root: Path, session: date) -> bool:
    """Build the library when it is missing or a quarter old, and fit the start
    score on it. Without the history of `team backfill` there is nothing to do."""
    path = cache.path_for(DOMAIN, "all")
    if path.exists():
        built = datetime.fromtimestamp(path.stat().st_mtime, UTC).date()
        if (session - built).days < _MAX_AGE_DAYS:
            return False
    if len(stored_settlements(cache)) < _MIN_SETTLEMENTS:
        return False
    library = build_library(cache, cfg)
    if library.empty:
        return False
    try:
        save_model(fit(library), root / "start_model.json")
    except ValueError as e:  # too few cases for a score
        log.warning("team_library_too_small", err=str(e))
        return False
    log.info("team_library_built", session=session.isoformat())
    return True


def read_library(cache: ParquetCache) -> pd.DataFrame:
    return cache.read_partition(DOMAIN, "all")
