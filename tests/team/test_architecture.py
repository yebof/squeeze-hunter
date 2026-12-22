"""The team package stays apart from the code it replaces, and small
(spec 2026-12-22 §8)."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "src" / "squeeze_hunter" / "team"
FORBIDDEN = {"runtime", "scheduler", "broker", "score", "signals", "backtest", "risk"}


def _imports(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
        elif isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
    return found


def test_team_does_not_import_the_old_trading_path() -> None:
    bad = {
        (p.name, m)
        for p in ROOT.rglob("*.py")
        for m in _imports(p)
        if m.startswith("squeeze_hunter.") and m.split(".")[1] in FORBIDDEN
    }
    assert bad == set()


def test_files_stay_readable_in_one_sitting() -> None:
    assert [p.name for p in ROOT.rglob("*.py") if len(p.read_text().splitlines()) > 420] == []
