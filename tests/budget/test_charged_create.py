"""Phase 2 Task 7: charged_create and the cancelled-call rule (spec 2026-12-12 §8)."""

from __future__ import annotations

import asyncio
import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from squeeze_hunter.budget.ledger import (
    charged_create,
    estimate_input_tokens,
    llm_cost_usd,
    llm_worst_case_usd,
    settle_cost_usd,
)
from squeeze_hunter.llm.client import LLMRequest, Usage
from tests.budget.test_costs import PRICES
from tests.budget.test_ledger import SESSION, _led
from tests.fakes.fake_llm import FakeLLMClient, text_response

REQ = LLMRequest(
    stage="research",
    model="gpt-6.1-sol",
    system="s",
    messages=[{"role": "user", "content": "q"}],
    max_tokens=1_000,
    effort="medium",
)
WORST = llm_worst_case_usd(REQ.model, estimate_input_tokens(REQ), REQ.max_tokens, PRICES)


def read_ledger_rows(root: Path, session: date) -> pd.DataFrame:
    return pd.read_parquet(root / "budget" / f"live__{session.isoformat()}.parquet")


async def test_cancelled_call_keeps_worst_case_reservation(tmp_path) -> None:
    led = _led(tmp_path)
    started = asyncio.Event()

    class _Hang:
        async def create(self, request):
            started.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(
        charged_create(_Hang(), led, REQ, namespace="live", session=SESSION, prices=PRICES)
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert led.session_spent(SESSION, "llm") == pytest.approx(WORST)
    with pytest.raises(TimeoutError):
        await charged_create(
            FakeLLMClient([TimeoutError("t")]),
            led,
            REQ,
            namespace="live",
            session=SESSION,
            prices=PRICES,
        )
    assert led.session_spent(SESSION, "llm") == pytest.approx(2 * WORST)


async def test_charged_create_settles_at_the_dearer_of_requested_and_served_price(tmp_path) -> None:
    led = _led(tmp_path)
    resp = text_response("ok", model="gpt-6-luna", usage=Usage(1_000, 500))  # served cheaper
    out = await charged_create(
        FakeLLMClient([resp]), led, REQ, namespace="live", session=SESSION, prices=PRICES
    )
    assert out is resp
    assert led.session_spent(SESSION, "llm") == pytest.approx((1_000 * 2 + 500 * 10) / 1e6)


async def test_charged_create_books_actual_cost_above_the_estimate(tmp_path) -> None:
    led = _led(tmp_path)
    resp = text_response("ok", usage=Usage(1_000, 50_000))  # relay ignored the 1_000-token ceiling
    await charged_create(
        FakeLLMClient([resp]), led, REQ, namespace="live", session=SESSION, prices=PRICES
    )
    actual = (1_000 * 2 + 50_000 * 10) / 1e6
    assert actual > WORST
    assert led.session_spent(SESSION, "llm") == pytest.approx(actual)
    settle = read_ledger_rows(tmp_path, SESSION).query("event == 'settle'").iloc[0]
    assert json.loads(settle["detail"])["over_reservation_usd"] == pytest.approx(actual - WORST)


async def test_charged_create_returns_none_without_calling_when_refused(tmp_path) -> None:
    fake = FakeLLMClient([])
    out = await charged_create(
        fake,
        _led(tmp_path, llm_usd_per_trading_session=0.0001),
        REQ,
        namespace="live",
        session=SESSION,
        prices=PRICES,
    )
    assert out is None
    assert fake.requests == []


def test_settle_cost_charges_worst_case_for_unpriced_served_model() -> None:
    resp = text_response("ok", model="gpt-unknown-9", usage=Usage(10, 10))
    assert settle_cost_usd(REQ.model, resp, PRICES, reserved_usd=WORST) == WORST


def test_settle_cost_charges_the_reservation_when_usage_is_missing() -> None:
    resp = text_response("ok", usage=Usage(0, 0, reported=False))
    assert settle_cost_usd(REQ.model, resp, PRICES, reserved_usd=WORST) == WORST


def test_settle_cost_books_reported_usage_above_reservation_for_unpriced_served_model() -> None:
    """Review I4: the relay ignores max_output_tokens, so a served model the
    price table does not know (e.g. a dated id) must book its reported usage
    at the table's maximum rates when that exceeds the reservation."""
    usage = Usage(1_000_000, 2_000_000)
    resp = text_response("ok", model="gpt-unknown-9", usage=usage)
    booked = settle_cost_usd(REQ.model, resp, PRICES, reserved_usd=WORST)
    assert booked == pytest.approx(llm_cost_usd("gpt-unknown-9", usage, PRICES))
    assert booked > WORST


def test_dated_snapshot_of_a_priced_model_books_its_actual_cost() -> None:
    """Review F1: the official API reports the dated snapshot it served; that
    is the requested model, not an unknown one, so it must not book the
    whole reservation on every call."""
    usage = Usage(1_000, 100)
    resp = text_response("ok", model="gpt-6.1-sol-2026-11-01", usage=usage)
    booked = settle_cost_usd("gpt-6.1-sol", resp, PRICES, reserved_usd=WORST)
    assert booked == pytest.approx(llm_cost_usd("gpt-6.1-sol", usage, PRICES))
    assert booked < WORST


def test_dated_snapshot_uses_its_own_rows_rates() -> None:
    usage = Usage(1_000_000, 0)
    assert llm_cost_usd("gpt-6-luna-2026-10-15", usage, PRICES) == pytest.approx(0.1)
    # Anything else stays unknown and is priced at the table maximum.
    assert llm_cost_usd("gpt-6-luna-mini", usage, PRICES) == pytest.approx(2.0)
    assert llm_cost_usd("gpt-6-luna-2026-13-99x", usage, PRICES) == pytest.approx(2.0)
