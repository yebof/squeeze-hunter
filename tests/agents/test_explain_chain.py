"""`explain` chain from discovery to fills and exits (P5 Task 15)."""

from __future__ import annotations

from datetime import UTC, date, datetime

from typer.testing import CliRunner

from squeeze_hunter.agents.explain import explain_chain
from squeeze_hunter.cli import app
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.execution.decision_log import DecisionLog
from squeeze_hunter.execution.decisions import EntryDecision
from squeeze_hunter.execution.exit_log import ExitLog
from squeeze_hunter.records import RecordStore
from tests.fakes.fake_source import D, agent_slot


def _invoke(tmp_path, ticker):
    return CliRunner().invoke(
        app, ["explain", "--ticker", ticker, "--date", "2026-12-14", "--source", str(tmp_path)]
    )


def test_explain_chain_shows_discovery_to_exit(tmp_path):
    cache = ParquetCache(root=tmp_path)
    rs = RecordStore(cache, "live")
    t1 = date(2026, 12, 15)
    rs.write(
        "social_features",
        D,
        [{"ticker": "ABC", "mentions_t1": 12, "unique_authors": 9}],
        dedup_keys=["ticker"],
    )
    rs.write(
        "agent_reports",
        D,
        [
            {
                "report_id": "r1",
                "run_id": "run1",
                "loop_id": "l1",
                "ticker": "ABC",
                "status": "accepted",
                "reason": "",
                "report_json": "{}",
            }
        ],
        dedup_keys=["report_id"],
    )
    rs.write(
        "agent_tool_calls",
        D,
        [
            {"run_id": "run1", "loop_id": "l1", "call_id": i, "name": "get_technicals"}
            for i in range(3)
        ],
        dedup_keys=["loop_id", "call_id"],
    )
    rs.write_terminal_plan(D, agent_slot("ABC", session=D))
    rs.write(
        "agent_rechecks",
        t1,
        [
            {
                "run_id": "recheck-1",
                "ticker": "ABC",
                "plan_session": "2026-12-14",
                "trade_session": "2026-12-15",
                "status": "ok",
                "decision": "shrink",
                "new_weight": 0.02,
                "reason": "dilution",
                "ref_price": 10.3,
            }
        ],
        dedup_keys=["ticker", "run_id"],
    )
    log = DecisionLog()
    log.record(
        datetime(2026, 12, 15, 13, 0, tzinfo=UTC),
        [EntryDecision("ABC", 0.72, "CAR", True, None, 2000.0)],
        source="premarket:paper",
    )
    cache.append_partition(
        "decisions", "live", log.to_frame(), dedup_keys=["date", "ticker", "source"]
    )
    ExitLog(cache, "live").record(
        {
            "ts": datetime(2026, 12, 18, 15, 0, tzinfo=UTC),
            "ticker": "ABC",
            "side": "sell",
            "qty": 190,
            "price": 11.2,
            "reason": "agent_exit",
            "score": 0.72,
            "setup_type": "CAR",
            "realized": 220.0,
            "pct_return": 0.11,
            "partial": False,
            "source": "agent",
            "run_id": "run1",
        }
    )
    out = _invoke(tmp_path, "ABC")
    assert out.exit_code == 0, out.output
    idx = [
        out.output.index(x)
        for x in (
            "discovery input",
            "research",
            "review",
            "plan",
            "recheck",
            "premarket",
            "fills/exits",
        )
    ]
    assert idx == sorted(idx)
    for frag in (
        "unique_authors=9",
        "status=accepted",
        "tool_calls=3",
        "decision=shrink",
        "reason=agent_exit",
    ):
        assert frag in out.output
    assert "report_json" not in out.output


def test_explain_chain_names_the_stage_that_dropped_the_ticker(tmp_path):
    rs = RecordStore(ParquetCache(root=tmp_path), "live")
    rs.write(
        "social_features",
        D,
        [{"ticker": "ABC", "unique_authors": 3}, {"ticker": "DEF", "unique_authors": 5}],
        dedup_keys=["ticker"],
    )
    rs.write(
        "agent_reports",
        D,
        [
            {
                "report_id": "r2",
                "run_id": "run1",
                "loop_id": "l2",
                "ticker": "DEF",
                "status": "rejected",
                "reason": "evidence_mismatch:value:c1.close",
            }
        ],
        dedup_keys=["report_id"],
    )
    rs.write_terminal_plan(D, agent_slot(session=D))
    assert "not shortlisted by discovery" in _invoke(tmp_path, "ABC").output
    out = _invoke(tmp_path, "DEF").output
    assert "status=rejected" in out
    assert "not in plan" in out


def test_explain_chain_is_none_without_agent_records(tmp_path):
    assert explain_chain(ParquetCache(root=tmp_path), ticker="ABC", session=D) is None


def test_explain_rejects_a_bad_namespace(tmp_path):
    out = CliRunner().invoke(
        app,
        [
            "explain",
            "--ticker",
            "ABC",
            "--date",
            "2026-12-14",
            "--source",
            str(tmp_path),
            "--namespace",
            "../etc",
        ],
    )
    assert out.exit_code == 2
