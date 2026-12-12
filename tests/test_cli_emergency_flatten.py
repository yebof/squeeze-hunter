"""R7.C8: emergency-flatten command must validate --mode before any broker work."""

import math
from datetime import UTC, datetime

import pytest
from typer.testing import CliRunner

from squeeze_hunter.broker.base import BrokerOrder
from squeeze_hunter.cli import app
from squeeze_hunter.execution.book import new_position_meta
from squeeze_hunter.execution.exit_log import flatten_exit_rows

runner = CliRunner()


def test_emergency_flatten_rejects_invalid_mode() -> None:
    """R7.C8 regression: --mode must be 'paper' or 'live'. Other values
    (including 'sim' or typos) used to fall silently into the live IBKR
    branch — dangerous on a real account.
    """
    result = runner.invoke(app, ["emergency-flatten", "--mode", "sim", "--confirm"])
    assert result.exit_code == 2
    assert "paper" in result.output
    assert "live" in result.output


def test_emergency_flatten_requires_confirm() -> None:
    """A separate guard: without --confirm the command must refuse even if
    --mode is valid. R7.C8 keeps this behavior.
    """
    result = runner.invoke(app, ["emergency-flatten", "--mode", "paper"])
    assert result.exit_code == 2


def test_flatten_exit_rows_record_manual_flatten() -> None:
    now = datetime(2026, 6, 10, 15, tzinfo=UTC)
    book = {
        "GME": new_position_meta(
            ticker="GME", qty=100, entry_price=100.0, score=0.8, setup_type="CAR"
        )
        | {"source": "agent", "run_id": "run-1"}
    }
    orders = [
        BrokerOrder("o1", "GME", "sell", 100, None, "filled", 100, 90.0),
        BrokerOrder("o2", "XYZ", "sell", 5, None, "pending"),
    ]
    rows = flatten_exit_rows(book, orders, now)
    assert [(r["ticker"], r["reason"], r["source"]) for r in rows] == [
        ("GME", "manual_flatten", "agent"),
        ("XYZ", "manual_flatten", "adopted"),
    ]
    assert rows[0]["realized"] == pytest.approx(-1000.0)
    assert rows[0]["run_id"] == "run-1"
    assert math.isnan(rows[1]["price"])
    assert math.isnan(rows[1]["realized"])


def test_flatten_book_never_blocks_on_bad_config_or_state(tmp_path) -> None:
    """Review I1: the flatten's book read is best effort. An invalid config or
    a corrupt state file yields an empty book, and the daemon's state file is
    not renamed out of the way."""
    from squeeze_hunter.cli import _flatten_book

    bad_cfg = tmp_path / "bad.yml"
    bad_cfg.write_text("decision:\n  source: agent\nstray_key: 1\n", encoding="utf-8")
    assert _flatten_book(bad_cfg) == {}
    assert _flatten_book(tmp_path / "missing.yml") == {}

    state = tmp_path / "state.json"
    state.write_text("{not json", encoding="utf-8")
    cfg = tmp_path / "ok.yml"
    cfg.write_text(f"data:\n  state_path: {state}\n", encoding="utf-8")
    assert _flatten_book(cfg) == {}
    assert state.read_text(encoding="utf-8") == "{not json"

    state.write_text('{"positions": {"GME": {"qty": 5, "source": "agent"}, "X": 3}}')
    assert _flatten_book(cfg) == {"GME": {"qty": 5, "source": "agent"}}
