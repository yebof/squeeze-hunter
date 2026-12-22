"""The base-rate study, reproduced with the team's own code (spec §2, §10)."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.team import library
from squeeze_hunter.team.library import build_library, read_library, refresh_library
from squeeze_hunter.team.start import FACTS
from squeeze_hunter.team.study import COMPAT, PRODUCTION, load_study_files, run_study
from tests.team.synthetic import synthetic_market
from tests.team.test_start import library as made_up_library

CFG = TeamCfg()
EXPECTED = Path(__file__).parent / "fixtures" / "study_expected.json"
FILES = Path("/home/yebo/squeeze-study")


def test_synthetic_market_matches_the_study_code() -> None:
    bars, si = synthetic_market()
    got = run_study(bars, si, CFG, COMPAT, still_trading=date(2023, 10, 1)).cases
    want = pd.DataFrame(json.loads(EXPECTED.read_text()))
    assert len(want) == 16
    assert got.ticker.tolist() == want.ticker.tolist()
    assert [d.isoformat() for d in got.session] == want.session.tolist()
    for mine, theirs in (("multiple", "m126"), ("scripted", "WIDE")):
        shift = 1 if mine == "multiple" else 0
        assert (got[mine] - shift).tolist() == pytest.approx(want[theirs].tolist(), abs=1e-4)


def test_summary_numbers_come_from_the_cases() -> None:
    bars, si = synthetic_market()
    r = run_study(bars, si, CFG, COMPAT, still_trading=date(2023, 10, 1))
    assert (r.n, r.x2, r.x5) == (16, pytest.approx(12 / 16), pytest.approx(5 / 16))
    assert r.by_year.loc[2021, "n"] == 9
    assert r.median == pytest.approx(r.cases.scripted.median())


def test_production_counts_a_double_only_before_the_stop() -> None:
    bars, si = synthetic_market()
    loose = run_study(bars, si, CFG, COMPAT, still_trading=date(2023, 10, 1)).cases
    strict = run_study(
        bars, si, CFG, replace(COMPAT, stop_first=True), still_trading=date(2023, 10, 1)
    ).cases
    assert PRODUCTION.stop_first
    assert (strict.multiple <= loose.multiple + 1e-12).all()
    stopped = strict[(loose.multiple >= 2) & (strict.multiple < 2)]
    assert len(stopped) > 0
    assert (stopped.scripted < 0).all()


def test_production_waits_for_publication_in_business_days() -> None:
    bars, si = synthetic_market()
    a = run_study(bars, si, CFG, PRODUCTION, still_trading=date(2023, 10, 1)).cases
    for c in a.itertuples():
        mine = si[(si.ticker == c.ticker) & (si.si_pct == c.si_pct)]
        lag = min(c.session - s for s in mine.settlement if s < c.session)
        assert timedelta(days=10) <= lag <= timedelta(days=50)


def test_a_reused_ticker_is_left_out_in_production_only() -> None:
    bars, si = synthetic_market()
    odd = si.assign(adv=1.0)  # nothing like the traded volume
    assert run_study(bars, odd, CFG, PRODUCTION, still_trading=date(2023, 10, 1)).n == 0
    assert run_study(bars, odd, CFG, COMPAT, still_trading=date(2023, 10, 1)).n == 16


def test_the_library_holds_what_was_known_and_how_it_ended(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    assert build_library(cache, CFG).empty
    bars, si = synthetic_market()
    for t, b in bars.items():
        cache.write_partition("bars", t, b)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(library, "study_inputs", lambda _: (bars, si))
        lib = build_library(cache, CFG)
    newest = max(b.session.iloc[-1] for b in bars.values()) - timedelta(days=20)
    cases = run_study(bars, si, CFG, PRODUCTION, still_trading=newest).cases
    assert len(lib) == len(cases) > 5
    assert (lib.doubled == (cases.multiple >= 2)).all()
    assert set(FACTS) | {"above_average_20", "scripted"} <= set(lib.columns)
    split = lib[lib.ticker.isin(["S03", "S07"])]
    assert (split.as_traded_close > 0).all()
    pd.testing.assert_frame_equal(read_library(cache), lib)


def test_the_library_is_built_once_a_quarter_and_only_with_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[int] = []

    def build(cache: ParquetCache, _: TeamCfg) -> pd.DataFrame:
        built.append(1)
        lib = made_up_library()
        cache.write_partition("case_library", "all", lib)
        return lib

    monkeypatch.setattr(library, "build_library", build)
    cache = ParquetCache(root=tmp_path)
    today = datetime.now(UTC).date()
    assert not refresh_library(cache, CFG, tmp_path, today)
    for i in range(100):
        row = pd.DataFrame({"ticker": ["A"]})
        cache.write_partition("short_interest", (today - timedelta(days=15 * i)).isoformat(), row)
    assert refresh_library(cache, CFG, tmp_path, today)
    assert (tmp_path / "start_model.json").exists()
    assert not refresh_library(cache, CFG, tmp_path, today + timedelta(days=90))
    assert refresh_library(cache, CFG, tmp_path, today + timedelta(days=95))
    assert len(built) == 2


@pytest.mark.slow
@pytest.mark.skipif(not (FILES / "bars.pkl").exists(), reason="study data is not in the repository")
def test_compat_mode_reproduces_all_386_cases() -> None:
    bars, si = load_study_files(FILES)
    r = run_study(bars, si, CFG, COMPAT, still_trading=date(2026, 12, 1))
    assert (r.n, round(r.x2, 3), round(r.x3, 3), round(r.x5, 3)) == (386, 0.189, 0.060, 0.026)
    assert round(r.mean, 3) == 0.146
    assert r.median == pytest.approx(-0.183, abs=0.001)
