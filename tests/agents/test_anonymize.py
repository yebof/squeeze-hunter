"""P6 Task 9: the anonymizing LLM client (tickers, company names, dates)."""

from __future__ import annotations

import json
import re
from datetime import date

from squeeze_hunter.agents.anonymize import (
    ALIAS_RE,
    ANONYMIZE_NOTE,
    AliasMap,
    AnonymizingLLMClient,
    core_name,
    session_token,
    token_date,
)
from squeeze_hunter.llm.client import LLMRequest, LLMResponse, Usage
from squeeze_hunter.social.tickers import TICKER_RE
from tests.fakes.fake_llm import FakeLLMClient

S = date(2026, 8, 4)
UNIVERSE = frozenset({"GME", "AMC"})
NAMES = {"GME": "GameStop Corporation - Class A Common Stock"}


def _resp(content):
    return LLMResponse(
        content=content, stop_reason="end_turn", usage=Usage(10, 5), model="m", request_id=None
    )


def _req(messages, *, system="Research GME.", output_schema=None, tools=None):
    return LLMRequest(
        stage="research",
        model="m",
        system=system,
        messages=messages,
        max_tokens=100,
        effort="low",
        tools=list(tools or []),
        output_schema=output_schema,
    )


def _client(inner, universe=UNIVERSE, names=None):
    c = AnonymizingLLMClient(
        inner, AliasMap("run1", frozenset(universe) | {"YOLO"}), frozenset({"YOLO"})
    )
    c.begin_session(S, frozenset(universe), NAMES if names is None else names)
    return c


async def test_anonymizer_hides_tickers_names_and_dates_from_the_model():
    inner = FakeLLMClient([_resp([{"type": "text", "text": "{}"}])])
    c = _client(inner)
    await c.create(
        _req(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "$gme to the moon, GameStop beat on 2026-08-03. YOLO",
                        }
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "c1", "name": "t", "input": {"ticker": "GME"}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "c1",
                            "content": '{"ticker": "GME", "asof": "2026-08-04"}',
                            "is_error": False,
                        }
                    ],
                },
            ]
        )
    )
    sent = inner.requests[0]
    seen = json.dumps([sent.system, sent.messages])
    assert not re.search(r"\bGME\b|GameStop|\d{4}-\d{2}-\d{2}", seen, re.I)
    assert "[S-1]" in seen
    assert "[S+0]" in seen
    assert "YOLO" in seen
    assert sent.system.endswith(ANONYMIZE_NOTE)
    assert f"Company {c.aliases.alias('GME')}" in seen


async def test_anonymizer_maps_model_output_back_to_real_tickers_and_dates():
    alias = AliasMap("run1", UNIVERSE | {"YOLO"}).alias("GME")
    inner = FakeLLMClient(
        [
            _resp(
                [
                    {"type": "tool_use", "id": "c1", "name": "t", "input": {"ticker": alias}},
                    {"type": "text", "text": json.dumps({"ticker": alias, "session": "[S+0]"})},
                ]
            )
        ]
    )
    resp = await _client(inner).create(_req([{"role": "user", "content": "go"}]))
    assert resp.content[0]["input"] == {"ticker": "GME"}
    assert json.loads(resp.content[1]["text"]) == {"ticker": "GME", "session": "2026-08-04"}


async def test_anonymizer_round_trips_assistant_history_byte_identical():
    alias = AliasMap("run1", UNIVERSE | {"YOLO"}).alias("GME")
    reasoning = {
        "type": "reasoning",
        "raw": {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [],
            "content": [],
            "encrypted_content": "enc",
        },
    }
    first = [
        {"type": "commentary", "text": f"Checking {alias}, not AMC"},
        reasoning,
        {
            "type": "tool_use",
            "id": "c1",
            "name": "t",
            "input": {"ticker": alias},
            "raw": {
                "type": "function_call",
                "call_id": "c1",
                "name": "t",
                "arguments": json.dumps({"ticker": alias}),
            },
        },
    ]
    inner = FakeLLMClient([_resp(first), _resp([{"type": "text", "text": "{}"}])])
    c = _client(inner)
    msgs = [{"role": "user", "content": "go"}]
    resp = await c.create(_req(msgs))
    assert resp.content[0]["text"] == "Checking GME, not AMC"
    assert resp.content[2]["input"] == {"ticker": "GME"}
    msgs2 = [
        *msgs,
        {"role": "assistant", "content": resp.content},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "c1", "content": "{}", "is_error": False}
            ],
        },
    ]
    await c.create(_req(msgs2))
    assert inner.requests[1].messages[-2]["content"] == first
    assert json.dumps(inner.requests[1].messages[-2]["content"][1]) == json.dumps(reasoning)


def test_alias_is_letters_only_stable_and_never_a_real_symbol():
    m = AliasMap("run1", frozenset({"GME", "AMC"}))
    a = m.alias("GME")
    assert ALIAS_RE.match(a)
    assert TICKER_RE.match(a)
    assert a not in {"GME", "AMC", "SETUP"}
    assert a == AliasMap("run1", frozenset({"GME", "AMC"})).alias("GME")
    assert m.ticker(a) == "GME"
    assert m.ticker("ZZZZZ") is None
    assert m.alias("AMC") != a


async def test_anonymizer_keeps_setup_labels_distinct_from_tickers():
    universe = frozenset({"GME", "CAR"})
    car = AliasMap("run1", universe | {"YOLO"}).alias("CAR")
    inner = FakeLLMClient(
        [_resp([{"type": "text", "text": json.dumps({"ticker": car, "setup_type": "SETUP_A"})}])]
    )
    c = _client(inner, universe=universe, names={})
    schema = {
        "type": "object",
        "properties": {"setup_type": {"type": "string", "enum": ["CAR", "GME", "Mixed"]}},
    }
    resp = await c.create(
        _req(
            [
                {"role": "user", "content": "Rank CAR and GME."},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "c1",
                            "content": '{"ticker": "CAR", "setup_type": "GME"}',
                            "is_error": False,
                        }
                    ],
                },
            ],
            system="setup: CAR — catalyst.\nsetup: GME — retail.\nsetup: Mixed — both.",
            output_schema=schema,
        )
    )
    sent = inner.requests[0]
    assert sent.output_schema["properties"]["setup_type"]["enum"] == [
        "SETUP_A",
        "SETUP_B",
        "SETUP_C",
    ]
    assert json.loads(sent.messages[-1]["content"][0]["content"])["setup_type"] == "SETUP_B"
    assert not re.search(r"\b(CAR|GME)\b", json.dumps(sent.messages))
    assert "setup: SETUP_A" in sent.system
    assert "setup: SETUP_C" in sent.system
    assert not re.search(r"\b(CAR|GME)\b", sent.system)
    assert schema["properties"]["setup_type"]["enum"] == ["CAR", "GME", "Mixed"]  # not mutated
    assert json.loads(resp.content[0]["text"]) == {"ticker": "CAR", "setup_type": "CAR"}


def test_session_tokens_count_nyse_sessions():
    s2 = date(2026, 11, 30)  # Thanksgiving 2026-11-26 closed
    assert session_token(date(2026, 11, 27), s2) == "[S-1]"
    assert session_token(date(2026, 11, 28), s2) == "[S-1]"
    assert session_token(date(2026, 11, 25), s2) == "[S-2]"
    assert session_token(date(2026, 12, 1), s2) == "[S+1]"
    assert session_token(s2, s2) == "[S+0]"
    assert token_date(-2, s2) == date(2026, 11, 25)
    assert token_date(1, s2) == date(2026, 12, 1)
    assert token_date(0, s2) == s2


async def test_anonymizer_keeps_json_keys_and_lowercase_words():
    universe = frozenset({"LOW", "OPEN", "GME"})
    inner = FakeLLMClient([_resp([{"type": "text", "text": "{}"}])])
    c = _client(inner, universe=universe, names={})
    await c.create(
        _req(
            [
                {"role": "user", "content": "the market is open; LOW looks weak"},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "c1",
                            "content": json.dumps({"open": 1.0, "low": 0.9, "ticker": "OPEN"}),
                            "is_error": False,
                        }
                    ],
                },
            ]
        )
    )
    sent = inner.requests[0].messages
    assert sent[0]["content"].startswith("the market is open; ")
    assert "LOW" not in sent[0]["content"]
    result = json.loads(sent[1]["content"][0]["content"])
    assert set(result) == {"open", "low", "ticker"}
    assert result["ticker"] == c.aliases.alias("OPEN")


async def test_anonymizer_round_trips_report_ids_across_underscores():
    inner = FakeLLMClient([])
    c = _client(inner)
    alias = c.aliases.alias("GME")
    inner.script.append(
        _resp([{"type": "text", "text": json.dumps({"report_id": f"[S+0]_{alias}_r1"})}])
    )
    resp = await c.create(
        _req([{"role": "user", "content": json.dumps({"report_id": "2026-08-04_GME_r1"})}])
    )
    seen = json.dumps([inner.requests[0].system, inner.requests[0].messages])
    assert not re.search(r"(?<![A-Za-z])GME(?![A-Za-z])", seen)
    assert f"[S+0]_{alias}_r1" in seen
    assert json.loads(resp.content[0]["text"]) == {"report_id": "2026-08-04_GME_r1"}


async def test_anonymizer_leaves_invalid_dates_and_session_tokens_alone():
    universe = frozenset({"GME", "S", "A"})
    inner = FakeLLMClient([_resp([{"type": "text", "text": "{}"}])])
    c = _client(inner, universe=universe, names={})
    await c.create(_req([{"role": "user", "content": "id 1234-56-78 on 2026-08-03"}]))
    text = inner.requests[0].messages[0]["content"]
    assert text == "id 1234-56-78 on [S-1]"


def test_core_name_strips_share_class_and_corporate_suffixes():
    assert core_name("GameStop Corporation - Class A Common Stock") == "GameStop"
    assert core_name("GameStop Corporation Common Stock") == "GameStop"
    assert core_name("Berkshire Hathaway Inc. Class B") == "Berkshire Hathaway"
    assert core_name("Imperial Oil Limited Common Stock") == "Imperial Oil"
    assert core_name("Apple Inc. - Common Stock") == "Apple"


async def test_anonymizer_maps_nyse_style_names():
    inner = FakeLLMClient([_resp([{"type": "text", "text": "{}"}])])
    c = _client(inner, names={"GME": "GameStop Corporation Common Stock"})
    await c.create(_req([{"role": "user", "content": "gamestop and GameStop's run"}]))
    text = inner.requests[0].messages[0]["content"]
    assert "gamestop" not in text.lower()


async def test_anonymizer_aliases_quoted_ticker_values_even_when_blocklisted():
    """Final review B: research sends data_block({"ticker": "AI"}) as text; a
    blocklisted bare word must still be aliased when it is a JSON value."""
    universe = frozenset({"AI", "GME"})
    inner = FakeLLMClient([_resp([{"type": "text", "text": "{}"}])])
    c = AnonymizingLLMClient(inner, AliasMap("run1", universe), frozenset({"AI"}))
    c.begin_session(S, universe, {})
    await c.create(_req([{"role": "user", "content": 'Data: {"ticker": "AI", "n": 1}\nAI is hot'}]))
    text = inner.requests[0].messages[0]["content"]
    assert f'"ticker": "{c.aliases.alias("AI")}"' in text
    assert text.endswith("\nAI is hot")


async def test_anonymizer_keeps_single_letters_and_technical_words():
    """Final review C: listed acronyms and single letters are prose, not
    tickers, unless written as a cashtag."""
    universe = frozenset({"S", "OI", "T", "GME"})
    inner = FakeLLMClient([_resp([{"type": "text", "text": "{}"}])])
    c = AnonymizingLLMClient(
        inner, AliasMap("run1", universe), frozenset(), keep_words=frozenset({"OI", "RSI"})
    )
    c.begin_session(S, universe, {})
    tools = [{"name": "get_options", "description": "near-money call OI and RSI(14)"}]
    await c.create(
        _req(
            [{"role": "user", "content": "S&P weak, call OI up, AT&T flat, $S and GME"}],
            system="Use OI.",
            tools=tools,
        )
    )
    sent = inner.requests[0]
    text = sent.messages[0]["content"]
    assert text.startswith("S&P weak, call OI up, AT&T flat, $")
    assert f"${c.aliases.alias('S')} and {c.aliases.alias('GME')}" in text
    assert sent.tools[0]["description"] == "near-money call OI and RSI(14)"
    assert sent.system.startswith("Use OI.")


async def test_anonymizer_forwards_post_id_enums_like_the_tool_results_that_returned_them():
    """The research schema now lists returned post ids as an enum; an id holding
    a ticker token must reach the model in the same aliased form as in the tool
    result, or the model could not pick it and the schema would leak the ticker."""
    schema = {
        "type": "object",
        "properties": {"post_id": {"type": "string", "enum": ["GME_77", "t3_x"]}},
    }
    inner = FakeLLMClient([_resp([{"type": "text", "text": "{}"}])])
    tool_result = json.dumps({"posts": [{"post_id": "GME_77"}, {"post_id": "t3_x"}]})
    messages = [
        {"role": "user", "content": "go"},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "u1", "content": tool_result}],
        },
    ]
    await _client(inner).create(_req(messages, output_schema=schema))
    (sent,) = inner.requests
    sent_ids = [
        p["post_id"] for p in json.loads(sent.messages[1]["content"][0]["content"])["posts"]
    ]
    assert sent.output_schema["properties"]["post_id"]["enum"] == sent_ids
    assert "GME" not in json.dumps(sent.output_schema)


async def test_anonymizer_keeps_schema_literals_that_read_like_company_names():
    """Review of f0f916a: forwarding every enum string through the name rewrite
    turned the evidence kind "post" into "Company <ALIAS>" once Post Holdings
    (core name "Post") was in the session universe, and every report citing a
    post failed validation. Only returned post ids are forwarded."""
    universe = UNIVERSE | {"POST", "TGT"}
    names = {
        **NAMES,
        "POST": "Post Holdings, Inc. Common Stock",
        "TGT": "Target Corporation Common Stock",
    }
    schema = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["post"]},
            "claim": {"type": "string", "enum": ["price_target", "other"]},
            "post_id": {"type": "string", "enum": ["GME_77"]},
        },
    }
    inner = FakeLLMClient([_resp([{"type": "text", "text": "{}"}])])
    await _client(inner, universe=universe, names=names).create(
        _req([{"role": "user", "content": "go"}], output_schema=schema)
    )
    (sent,) = inner.requests
    props = sent.output_schema["properties"]
    assert props["kind"]["enum"] == ["post"]
    assert props["claim"]["enum"] == ["price_target", "other"]
    assert props["post_id"]["enum"] != ["GME_77"]
    assert "GME" not in json.dumps(props["post_id"])
