"""Phase 3 Task 2: ticker normalisation and the blocklist (index RF4)."""

from __future__ import annotations

from pathlib import Path

from squeeze_hunter.config import Settings, load_settings
from squeeze_hunter.social.tickers import (
    TICKER_RE,
    extract_candidates,
    make_blocklist,
    normalise_ticker,
)

ROOT = Path(__file__).resolve().parents[2]
BL = frozenset({"YOLO", "CEO"})


def test_ticker_normalisation_edge_cases():
    assert normalise_ticker("$gme", cashtag=True, blocklist=BL) == "GME"
    assert normalise_ticker("gme", cashtag=False, blocklist=BL) == "GME"
    assert normalise_ticker("BRK.B", cashtag=False, blocklist=BL) == "BRK.B"
    assert normalise_ticker("$brk.b", cashtag=True, blocklist=BL) == "BRK.B"
    assert normalise_ticker("YOLO", cashtag=False, blocklist=BL) is None
    assert normalise_ticker("CEO", cashtag=False, blocklist=BL) is None
    assert normalise_ticker("$YOLO", cashtag=False, blocklist=BL) == "YOLO"  # "$" is a cashtag
    assert normalise_ticker("$AMC!", cashtag=True, blocklist=BL) == "AMC"
    assert normalise_ticker("GME.", cashtag=False, blocklist=BL) == "GME"
    for bad in [
        "../etc",
        "GM E",
        "ABCDEF",
        "BRK.BB",
        "BRK/B",
        "BRK-B",
        "",
        "$",
        "A1",
        "GM\nE",
        "ÄBC",
        "G\x00",
    ]:
        assert normalise_ticker(bad, cashtag=True, blocklist=BL) is None, bad
    found = extract_candidates(
        "$gme and BRK.B, YOLO $YOLO $AMC! CEO said ../etc $5 $TSLA1", blocklist=BL
    )
    assert found == {"GME": True, "BRK.B": False, "YOLO": True, "AMC": True}
    assert all(TICKER_RE.fullmatch(t) for t in found)


def test_blocklist_config_defaults_match_yaml():
    yaml_cfg = load_settings(ROOT / "config" / "settings.example.yml").social.reddit
    assert yaml_cfg.ticker_blocklist == Settings().social.reddit.ticker_blocklist
    assert {"YOLO", "CEO", "DD", "ON"} <= make_blocklist(yaml_cfg.ticker_blocklist)
