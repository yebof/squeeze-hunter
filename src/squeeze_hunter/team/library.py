"""The finished past breakouts with what was known about each, for the start
score, for "cases like this" and for testing a changed limit (`team fit`)."""

from __future__ import annotations

from datetime import timedelta

import pandas as pd

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.team.agents.technical.facts import technical_facts
from squeeze_hunter.team.backfill import study_inputs
from squeeze_hunter.team.features import later_splits
from squeeze_hunter.team.study import PRODUCTION, run_study

DOMAIN = "case_library"


def build_library(cache: ParquetCache, cfg: TeamCfg) -> pd.DataFrame:
    """One row per breakout; empty without history on disk. Slow."""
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
    cache.write_partition(DOMAIN, "all", library)
    return library


def read_library(cache: ParquetCache) -> pd.DataFrame:
    return cache.read_partition(DOMAIN, "all")
