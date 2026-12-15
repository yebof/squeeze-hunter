"""Phase 2 golden: the factor path's decision log, pinned before any agent change.
Regenerate only for an intentional factor-path change:
    UPDATE_GOLDEN=1 uv run pytest tests/backtest/test_golden_decisions.py"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from tests.backtest.test_golden import _run

GOLDEN = Path(__file__).parent / "golden" / "decisions.json"
LEGACY = ["date", "ticker", "score", "setup_type", "accepted", "reason", "size_usd", "source"]


def _digest(frame: pd.DataFrame) -> dict:
    f = frame[LEGACY].copy()
    f["score"] = f["score"].astype(float).round(8)
    f["size_usd"] = f["size_usd"].astype(float).round(4)
    recs = f.sort_values(["date", "ticker", "reason"], kind="mergesort").to_dict("records")
    blob = json.dumps(recs, sort_keys=True, default=str).encode()
    return {
        "n_rows": len(recs),
        "reasons": dict(sorted(Counter(str(r["reason"]) for r in recs).items())),
        "accepted": json.loads(json.dumps([r for r in recs if r["accepted"]], default=str)),
        "sha256": hashlib.sha256(blob).hexdigest(),
    }


@pytest.mark.slow
async def test_golden_decision_log_unchanged(tmp_path: Path) -> None:
    result, _ = await _run(tmp_path)
    got = _digest(result.decisions)
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.write_text(json.dumps(got, indent=2, sort_keys=True) + "\n")
        pytest.skip(f"golden file regenerated at {GOLDEN}")
    assert GOLDEN.is_file(), "no golden file; run with UPDATE_GOLDEN=1 once and commit it"
    want = json.loads(GOLDEN.read_text())
    assert got["n_rows"] == want["n_rows"]
    assert got["reasons"] == want["reasons"]
    assert got["accepted"] == want["accepted"]
    assert got["sha256"] == want["sha256"]
