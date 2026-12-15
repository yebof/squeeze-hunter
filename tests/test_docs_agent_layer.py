"""Docs record the agent decision layer (spec 2026-12-12 §12; P5 Task 17)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_docs_record_the_agent_decision_layer():
    for name in ("CLAUDE.md", "AGENTS.md"):
        text = (ROOT / name).read_text()
        assert "Agents decide, scripts constrain" in text
        assert "Reddit and X for discovery" in text
        assert "**Agent decision layer**" in text
        assert "Conservative bias" in text
    spec = (ROOT / "docs/superpowers/specs/2026-05-10-squeeze-hunter-design.md").read_text()
    assert "### Verdict on the style question" in spec
    assert "### December 2026 decision" in spec
    assert "2026-12-12-agent-decision-layer-design.md" in spec
    readme = (ROOT / "README.md").read_text()
    for token in (
        "agent_run",
        "agent_recheck",
        "social_ingest",
        "social_premarket",
        "squeeze-hunter agents",
        "`agents/`",
        "OPENAI_API_KEY",
    ):
        assert token in readme
