"""What the team may spend, and that nothing spent is ever forgotten
(team design §5.1, §9; `budget/` is the only truth). Amounts are sums of
halves and quarters, so that a cap is reached exactly."""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

import pytest

from squeeze_hunter.budget.evaluation import RunCappedLedger
from squeeze_hunter.budget.ledger import BudgetLedger, LedgerCorruptError, Reservation
from squeeze_hunter.config import BudgetCfg, EvaluationBudgetCfg
from squeeze_hunter.team.pipeline import run_team
from tests.team.test_pipeline import EVENING, TODAY, World

MON, TUE, WED = date(2026, 12, 14), date(2026, 12, 15), date(2026, 12, 16)
NOW = datetime(2026, 12, 15, 0, 10, tzinfo=UTC)  # Monday, 19:10 New York


def ledger(
    root: Path, *, session: float = 3, month: float = 60, grant: float = 0, now: datetime = NOW
) -> BudgetLedger:
    return BudgetLedger(root, budget(session, month, grant), clock=lambda: now)


def budget(session: float = 3, month: float = 60, grant: float = 0) -> BudgetCfg:
    return BudgetCfg(
        llm_usd_per_trading_session=session,
        x_usd_per_trading_session=1,
        monthly_usd=month,
        evaluation=EvaluationBudgetCfg(initial_grant_usd=grant),
    )


async def ask(
    x: BudgetLedger,
    usd: float,
    day: date = MON,
    *,
    ns: str = "team",
    kind: Literal["llm", "x"] = "llm",
) -> Reservation | None:
    return await x.reserve(kind=kind, namespace=ns, session=day, stage="s", usd=usd)


async def booked(x: BudgetLedger, usd: float, day: date = MON, *, ns: str = "team") -> Reservation:
    got = await ask(x, usd, day, ns=ns)
    assert got is not None
    return got


# ----------------------------------------------------------------------- caps
async def test_the_session_cap_can_be_reached_but_not_passed(tmp_path: Path) -> None:
    x = ledger(tmp_path)
    await booked(x, 2.0)
    assert await ask(x, 1.25) is None
    await booked(x, 1.0)  # exactly $3
    assert await ask(x, 0.001) is None
    assert x.session_spent(MON, "llm", "team") == 3.0  # a refusal leaves no trace
    await booked(x, 3.0, TUE)  # the next session starts afresh


async def test_the_month_cap_can_be_reached_but_not_passed(tmp_path: Path) -> None:
    x = ledger(tmp_path, month=7)
    await booked(x, 3.0, MON)
    await booked(x, 3.0, TUE)
    assert await ask(x, 1.25, WED) is None
    await booked(x, 1.0, WED)
    assert await ask(x, 0.001, WED) is None
    assert x.month_spent(2026, 12) == 7.0


async def test_money_not_used_can_be_spent_and_an_overshoot_counts_in_full(tmp_path: Path) -> None:
    x = ledger(tmp_path, month=4)
    first = await booked(x, 3.0)
    assert await ask(x, 0.5) is None
    await x.settle(first, actual_usd=0.5, detail={})
    second = await booked(x, 2.0)
    await x.settle(second, actual_usd=3.25, detail={})  # the relay ignores the output limit
    assert (x.session_spent(MON, "llm", "team"), x.month_spent(2026, 12)) == (3.75, 3.75)
    assert await ask(x, 0.25) is None  # the session is over its cap
    assert await ask(x, 0.5, TUE) is None  # and the month has a quarter left
    await booked(x, 0.25, TUE)


async def test_posts_and_models_have_their_own_session_cap_and_share_the_month(
    tmp_path: Path,
) -> None:
    x = ledger(tmp_path, month=3.5)
    await booked(x, 3.0)
    assert await ask(x, 1.0, kind="x") is None  # 4.0 in the month
    assert await ask(x, 0.5, kind="x") is not None
    assert (x.session_spent(MON, "llm", "team"), x.session_spent(MON, "x", "team")) == (3.0, 0.5)


async def test_many_askers_cannot_pass_the_month_together(tmp_path: Path) -> None:
    a, b = ledger(tmp_path, month=5), ledger(tmp_path, month=5)
    days = [date(2026, 12, d) for d in (7, 8, 9, 10, 11, 14, 15, 16)]
    got = await asyncio.gather(*[ask((a, b)[i % 2], 1.0, d) for i, d in enumerate(days)])
    assert sum(r is not None for r in got) == 5
    assert a.month_spent(2026, 12) == b.month_spent(2026, 12) == 5.0


# --------------------------------------------------------------------- months
async def test_a_call_belongs_to_the_new_york_month_it_was_started_in(tmp_path: Path) -> None:
    last = date(2026, 11, 30)
    before = ledger(tmp_path, month=2, now=datetime(2026, 12, 1, 4, 59, tzinfo=UTC))  # 23:59
    after = ledger(tmp_path, month=2, now=datetime(2026, 12, 1, 5, 0, tzinfo=UTC))  # 00:00
    call = await booked(before, 2.0, last)
    # November is used up; the retry after midnight pays for the same session from December.
    assert await ask(before, 0.5, last) is None
    await booked(after, 0.5, last)
    await after.settle(call, actual_usd=1.5, detail={})
    assert (after.month_spent(2026, 11), after.month_spent(2026, 12)) == (1.5, 0.5)
    assert after.session_spent(last, "llm", "team") == 2.0  # one session, one cap


# ------------------------------------------------------------- crash recovery
async def test_a_killed_run_leaves_its_reservation_as_spend(tmp_path: Path) -> None:
    await booked(ledger(tmp_path), 2.5)  # and nobody ever settles it
    fresh = ledger(tmp_path)
    assert fresh.session_spent(MON, "llm", "team") == 2.5
    assert fresh.month_spent(2026, 12) == 2.5
    assert await ask(fresh, 0.75) is None
    await booked(fresh, 0.5)


async def test_a_reservation_is_closed_once_by_whoever_holds_it(tmp_path: Path) -> None:
    x, other = ledger(tmp_path), ledger(tmp_path)
    r = await booked(x, 1.0)
    await other.keep_reserved(r, reason="timeout")
    with pytest.raises(ValueError, match="already"):
        await x.settle(r, actual_usd=0.0, detail={})
    assert x.session_spent(MON, "llm", "team") == 1.0


@pytest.mark.parametrize("actual", [float("nan"), float("inf"), -0.5])
async def test_a_cost_that_is_no_number_leaves_the_reservation_booked(
    tmp_path: Path, actual: float
) -> None:
    x = ledger(tmp_path)
    r = await booked(x, 1.0)
    with pytest.raises(ValueError, match="finite"):
        await x.settle(r, actual_usd=actual, detail={})
    assert x.session_spent(MON, "llm", "team") == 1.0


async def test_an_unknown_reservation_cannot_free_money(tmp_path: Path) -> None:
    x = ledger(tmp_path)
    await booked(x, 1.0)
    with pytest.raises(ValueError, match="not found"):
        await x.settle(
            Reservation("nobody", "llm", "team", MON, "s", 1.0), actual_usd=0.0, detail={}
        )
    assert x.session_spent(MON, "llm", "team") == 1.0


async def test_a_half_written_file_is_ignored_and_a_broken_one_stops_all_spending(
    tmp_path: Path,
) -> None:
    x = ledger(tmp_path)
    await booked(x, 1.0)
    folder = tmp_path / "budget"
    (folder / f"team__{TUE}.parquet.tmp").write_bytes(b"cut off")
    await booked(x, 1.0, TUE)
    assert x.month_spent(2026, 12) == 2.0
    # The month's total is unknown now, so no session may spend.
    (folder / f"team__{MON}.parquet").write_bytes(b"cut off")
    with pytest.raises(LedgerCorruptError):
        await ask(x, 0.25, WED)
    assert not (folder / f"team__{WED}.parquet").exists()


# ----------------------------------------------------------------- namespaces
async def test_a_trial_run_uses_the_grant_and_leaves_the_evening_its_money(tmp_path: Path) -> None:
    x = ledger(tmp_path, month=4, grant=5)
    trial = await booked(x, 5.0, ns="sim-bakeoff-1")  # above the session cap of $3
    assert (x.grant_remaining(), x.month_spent(2026, 12)) == (0.0, 0.0)
    assert x.session_spent(MON, "llm", "team") == 0.0
    await booked(x, 3.0)  # the evening has its whole session
    # The grant is used up: from here on a trial eats into the same month.
    assert await ask(x, 1.25, ns="sim-bakeoff-2") is None
    await booked(x, 1.0, ns="sim-bakeoff-2")
    assert await ask(x, 0.25, TUE) is None
    # What the first trial did not need goes back to the grant, not to the month.
    await x.settle(trial, actual_usd=4.0, detail={})
    assert (x.grant_remaining(), x.month_spent(2026, 12)) == (1.0, 4.0)
    # A call the rest of the grant cannot pay in full belongs to the month, which is used up.
    assert await ask(x, 1.25, ns="sim-bakeoff-3") is None
    await booked(x, 1.0, ns="sim-bakeoff-3")
    assert (x.grant_remaining(), x.month_spent(2026, 12)) == (0.0, 4.0)


@pytest.mark.parametrize("name", ["", "Team", "sim", "sim-", "sim-a/b", "team-2", "paper"])
async def test_money_is_booked_only_under_a_known_name(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="namespace"):
        await ask(ledger(tmp_path, grant=300), 0.5, ns=name)
    assert not list(tmp_path.rglob("*.parquet"))


# ----------------------------------------------------------------- trial runs
def capped(root: Path, max_usd: float, **caps: float) -> RunCappedLedger:
    return RunCappedLedger(root, budget(**caps), clock=lambda: NOW, max_usd=max_usd)


async def test_parallel_calls_of_a_trial_stay_under_its_own_cap(tmp_path: Path) -> None:
    x = capped(tmp_path, 1.0, grant=300)
    got = await asyncio.gather(*[ask(x, 0.25, ns="sim-a") for _ in range(8)])
    assert sum(r is not None for r in got) == 4
    assert x.run_usd == 1.0


async def test_an_expensive_answer_ends_a_trial(tmp_path: Path) -> None:
    x = capped(tmp_path, 1.0, grant=300)
    r = await booked(x, 0.5, ns="sim-a")
    await x.settle(r, actual_usd=1.25, detail={})
    assert x.run_usd == 1.25
    assert await ask(x, 0.25, ns="sim-a") is None
    # The next run has its own cap over the same grant.
    y = capped(tmp_path, 1.0, grant=300)
    await booked(y, 1.0, ns="sim-b")
    assert y.grant_remaining() == 297.75


async def test_a_refusal_by_the_month_or_an_error_frees_the_trials_cap(tmp_path: Path) -> None:
    x = capped(tmp_path, 1.0, month=0.5)
    assert await ask(x, 0.75, ns="sim-a") is None
    with pytest.raises(ValueError, match="namespace"):
        await ask(x, 0.75, ns="sim-a/b")
    assert x.run_usd == 0.0
    await booked(x, 0.5, ns="sim-a")


# ----------------------------------------------------------------- an evening
async def test_the_managers_share_is_set_aside_and_then_given_back(tmp_path: Path) -> None:
    w = World(tmp_path)
    r = await run_team(EVENING, w.deps())
    x = BudgetLedger(w.store.root, w.settings.team_budget(), clock=lambda: EVENING)
    calls = w.store.records.read("agent_calls", TODAY)
    # What the page and the run row show is what the calls cost, no hold left over.
    assert x.session_spent(TODAY, "llm", "team") == pytest.approx(calls.cost_usd.sum())
    assert r.usd == pytest.approx(calls.cost_usd.sum())
    assert w.store.runs().usd.iloc[0] == r.usd
