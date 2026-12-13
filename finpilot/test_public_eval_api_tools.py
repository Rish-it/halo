"""CPU tests for N03 peer API routes, OpenAI calculate tool calling, USD caps and retries."""

import json
import os
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from finpilot import public_eval, public_eval_api
from finpilot.fincalc import REPORT_TOOLS, calculate
from finpilot.public_eval import _evaluate
from finpilot.public_eval_api import (
    API_ROUTES,
    BASETEN,
    BASETEN_CONCURRENCY,
    DEFAULT_CONCURRENCY,
    NEBIUS,
    OPENROUTER,
    ROUTE_PRICES,
    ApiGenerator,
)
from finpilot.public_eval_calculate import score_calculate
from finpilot.public_eval_data import Item
from finpilot.public_eval_finance import load_finance_scorers


class _FakeFinQAScorer:
    """Minimal FinQA/ConvFinQA scorer double backed by finpilot.fincalc."""

    @staticmethod
    def program_tokenization(program):
        steps = [step.strip() for step in program.split("), ")]
        tokens = []
        for index, step in enumerate(steps):
            if "(" not in step:
                tokens.append(step)
            else:
                if index < len(steps) - 1 and not step.endswith(")"):
                    step += ")"
                op, rest = step.split("(", 1)
                args = [part.strip() for part in rest.rstrip(")").split(",")]
                tokens.extend([f"{op}(", *args, ")"])
        tokens.append("EOF")
        return tokens

    @staticmethod
    def eval_program(tokens, _table):
        steps = tokens[:-1]
        if len(steps) == 1:
            return 0, float(steps[0])
        parts = []
        for index in range(0, len(steps), 4):
            op, arg1, arg2, _ = steps[index : index + 4]
            parts.append(f"{op}{arg1}, {arg2})")
        return 0, calculate(", ".join(parts))["result"]


class _FakeTatQAScorer:
    """Minimal TaTQAEmAndF1 double matching official return shape."""

    def __init__(self):
        self._rows = []

    def __call__(self, *, ground_truth, prediction, pred_scale):
        expected = ground_truth["answer"]
        expected_list = [str(x).lower() for x in (expected if isinstance(expected, list) else [expected])]
        actual_list = [str(x).lower() for x in prediction]
        if ground_truth["answer_type"] == "arithmetic" and len(actual_list) == 1:
            try:
                match = round(float(actual_list[0]), 2) == round(float(expected_list[0]), 2)
            except ValueError:
                match = False
            exact = match and pred_scale == ground_truth["scale"]
        else:
            exact = actual_list == expected_list and pred_scale == ground_truth["scale"]
        score = 1.0 if exact else 0.0
        self._rows.append({"em": score, "f1": score})

    def get_raw(self):
        return self._rows


def _fake_scorers():
    return {"finqa": _FakeFinQAScorer(), "convfinqa": _FakeFinQAScorer(), "tatqa": _FakeTatQAScorer}


def _completion_payload(content=None, *, finish_reason="stop", tool_calls=None, usage=None, model="test-model"):
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    payload = {"model": model, "choices": [{"message": message, "finish_reason": finish_reason}]}
    if usage is not None:
        payload["usage"] = usage
    return payload


def _install_mock_http(monkeypatch, responses):
    requests = []
    queue = iter(responses)

    def open_request(request, timeout=None):
        body = json.loads(request.data.decode("utf-8"))
        requests.append({"url": request.full_url, "headers": dict(request.header_items()), "body": body})
        item = next(queue)
        if isinstance(item, Exception):
            raise item
        return BytesIO(json.dumps(item).encode("utf-8"))

    monkeypatch.setattr(public_eval_api, "build_opener", lambda *_: SimpleNamespace(open=open_request))
    return requests


def _api_generate(api):
    def generate(prompts, items, _turn):
        schemas = REPORT_TOOLS if items[0].benchmark != "bfcl" else None
        return api(prompts, tools=schemas)

    return generate


def test_n03_routes_prices_pinning_and_concurrency_defaults(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("NEBIUS_API_KEY", "nb-key")
    monkeypatch.setenv("BASETEN_API_KEY", "bt-key")

    assert BASETEN == "https://inference.baseten.co/v1"
    # L2: unpinned OpenRouter routes are removed; every OpenRouter route pins a provider.
    assert "openai/gpt-4o-2024-11-20" not in API_ROUTES
    assert "openai/gpt-5" not in API_ROUTES
    assert "openai/gpt-4o-2024-11-20" not in ROUTE_PRICES
    assert "openai/gpt-5" not in ROUTE_PRICES
    for model, (base_url, _key_env, provider, _effort, _max_tokens) in API_ROUTES.items():
        assert model in ROUTE_PRICES
        if base_url == OPENROUTER:
            assert provider is not None

    # Existing routes stay unchanged.
    assert API_ROUTES["qwen/qwen3.5-35b-a3b"] == (OPENROUTER, "OPENROUTER_API_KEY", "darkbloom", "none", 256)
    assert API_ROUTES["openai/gpt-oss-20b"] == (OPENROUTER, "OPENROUTER_API_KEY", "darkbloom", "low", 512)
    assert API_ROUTES["google/gemma-4-31b-it"] == (OPENROUTER, "OPENROUTER_API_KEY", "kt", "none", 256)
    assert API_ROUTES["thinkingmachines/Inkling-2-Small"] == (NEBIUS, "NEBIUS_API_KEY", None, "none", 256)

    # New N03 peer routes and prices.
    expected = {
        "Qwen/Qwen3-30B-A3B-Instruct-2507": (
            NEBIUS,
            "NEBIUS_API_KEY",
            None,
            "none",
            256,
            (0.10, 0.30),
            DEFAULT_CONCURRENCY,
        ),
        "Qwen/Qwen3.8-27B": (NEBIUS, "NEBIUS_API_KEY", None, "none", 256, (0.45, 3.00), DEFAULT_CONCURRENCY),
        "zai-org/GLM-5.3-Flash": (BASETEN, "BASETEN_API_KEY", None, "none", 256, (0.15, 0.50), BASETEN_CONCURRENCY),
        "openai/gpt-oss-120b": (BASETEN, "BASETEN_API_KEY", None, "low", 512, (0.10, 0.50), BASETEN_CONCURRENCY),
    }
    for model, (base_url, key_env, provider, effort, route_tokens, price, default_conc) in expected.items():
        assert API_ROUTES[model] == (base_url, key_env, provider, effort, route_tokens)
        assert ROUTE_PRICES[model] == price
        client = ApiGenerator(model, None, None, 256, max_usd=1.0)
        assert client.endpoint == base_url + "/chat/completions"
        assert client.options["model"] == model
        assert client.options["temperature"] == 0
        assert client.options["max_tokens"] == route_tokens
        assert client.options["reasoning_effort"] == effort
        assert "provider" not in client.options
        assert client.concurrency == default_conc
        assert client.settings["concurrency"] == default_conc

        # Finance rerun raises max_tokens to 512 on 256-token routes.
        rerun_client = ApiGenerator(model, None, None, 512, max_usd=1.0, concurrency=4)
        assert rerun_client.options["max_tokens"] == 512
        assert rerun_client.concurrency == 4

    for bad in (0, -2, True, 1.5):
        with pytest.raises(ValueError, match="concurrency"):
            ApiGenerator("zai-org/GLM-5.3-Flash", None, None, 256, max_usd=1.0, concurrency=bad)


def test_finqa_api_calculate_round_trip_and_message_serialization(monkeypatch):
    monkeypatch.setenv("BASETEN_API_KEY", "bt-key")
    requests = _install_mock_http(
        monkeypatch,
        [
            _completion_payload(
                None,
                finish_reason="tool_calls",
                tool_calls=[
                    {
                        "id": "call_baseten_1",
                        "type": "function",
                        "function": {"name": "calculate", "arguments": '{"program": "add(4, 1)"}'},
                    }
                ],
                usage={"prompt_tokens": 120, "completion_tokens": 18},
                model="zai-org/GLM-5.3-Flash",
            ),
            _completion_payload(
                "The answer is 5.",
                finish_reason="stop",
                usage={"prompt_tokens": 180, "completion_tokens": 8},
                model="zai-org/GLM-5.3-Flash",
            ),
        ],
    )
    api = ApiGenerator("zai-org/GLM-5.3-Flash", None, None, 512, max_usd=0.50)
    item = Item(
        "finqa",
        "sample_api",
        {
            "pre_text": ["Two figures are 4 and 1."],
            "post_text": [],
            "table": [["x", "4", "1"]],
            "qa": {"question": "What is their sum?", "program": "add(4, 1)", "exe_ans": 5},
        },
    )

    (record,) = _evaluate("finqa", [item], _api_generate(api), _fake_scorers(), None, tools="calculate")
    assert record["correct"]
    (turn,) = record["turns"]
    assert turn["calculation"]["output"]["result"] == 5
    assert turn["call_usage"] == {"prompt_tokens": 120, "completion_tokens": 18}
    assert turn["usage"] == {"prompt_tokens": 180, "completion_tokens": 8}

    assert len(requests) == 2
    # L3: parallel_tool_calls is explicitly false whenever tools are passed.
    assert requests[0]["body"]["tools"] == REPORT_TOOLS
    assert requests[0]["body"]["parallel_tool_calls"] is False
    assert requests[1]["body"]["tools"] == REPORT_TOOLS
    assert requests[1]["body"]["parallel_tool_calls"] is False

    # Round 2 OpenAI Chat Completions serialization checks (via untouched calculate_batch).
    round2_messages = requests[1]["body"]["messages"]
    assert [m["role"] for m in round2_messages] == ["system", "user", "assistant", "tool"]
    assistant_msg = round2_messages[2]
    assert assistant_msg["content"] is None
    assert len(assistant_msg["tool_calls"]) == 1
    assert assistant_msg["tool_calls"][0]["id"] == "call_0"
    args_wire = assistant_msg["tool_calls"][0]["function"]["arguments"]
    assert isinstance(args_wire, str)
    assert json.loads(args_wire) == {"program": "add(4, 1)"}

    tool_msg = round2_messages[3]
    assert set(tool_msg) == {"role", "tool_call_id", "content"}
    assert tool_msg["tool_call_id"] == "call_0"
    assert json.loads(tool_msg["content"])["result"] == 5


def test_convfinqa_two_turn_api_calculate_round_trip(monkeypatch):
    monkeypatch.setenv("NEBIUS_API_KEY", "nb-key")
    requests = _install_mock_http(
        monkeypatch,
        [
            # Turn 0, round 1: tool call.
            _completion_payload(
                None,
                finish_reason="tool_calls",
                tool_calls=[
                    {
                        "id": "call_t0",
                        "type": "function",
                        "function": {"name": "calculate", "arguments": '{"program": "add(4, 1)"}'},
                    }
                ],
                usage={"prompt_tokens": 100, "completion_tokens": 12},
                model="Qwen/Qwen3-30B-A3B-Instruct-2507",
            ),
            # Turn 0, round 2: final answer.
            _completion_payload(
                "The answer is 5.",
                finish_reason="stop",
                usage={"prompt_tokens": 150, "completion_tokens": 6},
                model="Qwen/Qwen3-30B-A3B-Instruct-2507",
            ),
            # Turn 1, round 1: direct lookup (no tool call).
            _completion_payload(
                "The report gives 4.",
                finish_reason="stop",
                usage={"prompt_tokens": 170, "completion_tokens": 6},
                model="Qwen/Qwen3-30B-A3B-Instruct-2507",
            ),
        ],
    )
    api = ApiGenerator("Qwen/Qwen3-30B-A3B-Instruct-2507", None, None, 512, max_usd=0.50)
    item = Item(
        "convfinqa",
        "conv_api",
        {
            "pre_text": [],
            "post_text": [],
            "table": [["x", "4", "1"]],
            "annotation": {
                "dialogue_break": ["What is their sum?", "What was the first figure?"],
                "turn_program": ["add(4, 1)", "4"],
                "exe_ans_list": [5, 4],
            },
        },
    )

    (record,) = _evaluate("convfinqa", [item], _api_generate(api), _fake_scorers(), None, tools="calculate")
    assert record["correct"]
    assert len(record["turns"]) == 2
    assert all(turn["correct"] for turn in record["turns"])
    assert len(requests) == 3

    turn1_messages = requests[2]["body"]["messages"]
    assert [m["role"] for m in turn1_messages] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert isinstance(turn1_messages[2]["tool_calls"][0]["function"]["arguments"], str)
    assert set(turn1_messages[3]) == {"role", "tool_call_id", "content"}
    assert turn1_messages[4] == {"role": "assistant", "content": "The answer is 5."}


def test_tatqa_arithmetic_and_direct_span_api_calculate(monkeypatch):
    monkeypatch.setenv("NEBIUS_API_KEY", "nb-key")

    def open_request(request, timeout=None):
        body = json.loads(request.data.decode("utf-8"))
        messages = body["messages"]
        if "0.25" in messages[1]["content"]:
            if len(messages) == 2:
                payload = _completion_payload(
                    None,
                    finish_reason="tool_calls",
                    tool_calls=[
                        {
                            "id": "call_tat_1",
                            "type": "function",
                            "function": {"name": "calculate", "arguments": '{"program": "multiply(.25, 100)"}'},
                        }
                    ],
                    model="Qwen/Qwen3-30B-A3B-Instruct-2507",
                )
            else:
                payload = _completion_payload(
                    "The answer is 25%.",
                    finish_reason="stop",
                    model="Qwen/Qwen3-30B-A3B-Instruct-2507",
                )
        else:
            payload = _completion_payload(
                "common stock; cash",
                finish_reason="stop",
                model="Qwen/Qwen3-30B-A3B-Instruct-2507",
            )
        return BytesIO(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(public_eval_api, "build_opener", lambda *_: SimpleNamespace(open=open_request))
    api = ApiGenerator("Qwen/Qwen3-30B-A3B-Instruct-2507", None, None, 512, max_usd=0.50)
    arithmetic = Item(
        "tatqa",
        "tat_arith",
        {
            "table": {"table": [["metric", "value"], ["share", "0.25"]]},
            "paragraphs": [],
            "qa": {"question": "What percent is 0.25?", "answer_type": "arithmetic", "answer": 25, "scale": "percent"},
        },
    )
    span = Item(
        "tatqa",
        "tat_span",
        {
            "table": {"table": [["item"], ["common stock"], ["cash"]]},
            "paragraphs": [],
            "qa": {
                "question": "List the items.",
                "answer_type": "multi-span",
                "answer": ["common stock", "cash"],
                "scale": "",
            },
        },
    )

    records = _evaluate(
        "tatqa",
        [arithmetic, span],
        _api_generate(api),
        _fake_scorers(),
        None,
        batch_size=2,
        tools="calculate",
    )
    assert records[0]["correct"] and records[0]["turns"][0]["em"] == 1.0
    assert records[1]["correct"] and records[1]["turns"][0]["f1"] == 1.0


@pytest.mark.parametrize(
    "bad_tool_calls",
    [
        # Wrong tool name.
        [{"id": "c1", "type": "function", "function": {"name": "python", "arguments": '{"program": "add(4, 1)"}'}}],
        # Multiple tool calls.
        [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "calculate", "arguments": '{"program": "add(4, 1)"}'},
            },
            {
                "id": "c2",
                "type": "function",
                "function": {"name": "calculate", "arguments": '{"program": "add(1, 1)"}'},
            },
        ],
        # Malformed JSON arguments.
        [{"id": "c1", "type": "function", "function": {"name": "calculate", "arguments": "{not-json"}}],
        # Invalid rows type (bool).
        [
            {
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "calculate",
                    "arguments": '{"program": "table_sum(x, none)", "rows": {"x": [true]}}',
                },
            }
        ],
        # Non-function call type.
        [{"id": "c1", "type": "custom", "function": {"name": "calculate", "arguments": '{"program": "add(4, 1)"}'}}],
    ],
)
def test_invalid_api_tool_calls_rejected_without_continuation(monkeypatch, bad_tool_calls):
    monkeypatch.setenv("NEBIUS_API_KEY", "nb-key")
    requests = _install_mock_http(
        monkeypatch,
        [_completion_payload(None, finish_reason="tool_calls", tool_calls=bad_tool_calls, model="Qwen/Qwen3.8-27B")],
    )
    api = ApiGenerator("Qwen/Qwen3.8-27B", None, None, 512, max_usd=0.50)
    item = Item(
        "finqa",
        "bad_call",
        {
            "pre_text": [],
            "post_text": [],
            "table": [["x", "4", "1"]],
            "qa": {"question": "Sum?", "program": "add(4, 1)", "exe_ans": 5},
        },
    )

    (record,) = _evaluate("finqa", [item], _api_generate(api), _fake_scorers(), None, tools="calculate")
    assert len(requests) == 1
    assert not record["correct"]
    assert "error" in record["turns"][0]["calculation"]


@pytest.mark.parametrize("round2_finish", ["tool_calls", "stop"])
def test_unexecuted_second_tool_call_marked_not_finished(monkeypatch, round2_finish):
    monkeypatch.setenv("BASETEN_API_KEY", "bt-key")
    _install_mock_http(
        monkeypatch,
        [
            _completion_payload(
                None,
                finish_reason="tool_calls",
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "calculate", "arguments": '{"program": "add(4, 1)"}'},
                    }
                ],
                model="openai/gpt-oss-120b",
            ),
            # Round 2 emits a second tool call (even if text says "5." and finish_reason is "stop").
            _completion_payload(
                "The answer is 5.",
                finish_reason=round2_finish,
                tool_calls=[
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "calculate", "arguments": '{"program": "add(5, 0)"}'},
                    }
                ],
                model="openai/gpt-oss-120b",
            ),
        ],
    )
    api = ApiGenerator("openai/gpt-oss-120b", None, None, 512, max_usd=0.50)
    item = Item(
        "finqa",
        "second_call",
        {
            "pre_text": [],
            "post_text": [],
            "table": [["x", "4", "1"]],
            "qa": {"question": "Sum?", "program": "add(4, 1)", "exe_ans": 5},
        },
    )

    (record,) = _evaluate("finqa", [item], _api_generate(api), _fake_scorers(), None, tools="calculate")
    assert not record["correct"]
    assert record["turns"][0]["value"] is None


def test_truncated_tool_call_keeps_length_finish_reason(monkeypatch):
    monkeypatch.setenv("BASETEN_API_KEY", "bt-key")
    requests = _install_mock_http(
        monkeypatch,
        [
            _completion_payload(
                None,
                finish_reason="length",
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "calculate", "arguments": '{"program": "add(4, 1)"}'},
                    }
                ],
                model="zai-org/GLM-5.3-Flash",
            )
        ],
    )
    api = ApiGenerator("zai-org/GLM-5.3-Flash", None, None, 512, max_usd=0.50)
    item = Item(
        "finqa",
        "trunc_call",
        {
            "pre_text": [],
            "post_text": [],
            "table": [["x", "4", "1"]],
            "qa": {"question": "Sum?", "program": "add(4, 1)", "exe_ans": 5},
        },
    )
    (record,) = _evaluate("finqa", [item], _api_generate(api), _fake_scorers(), None, tools="calculate")
    assert len(requests) == 1
    assert not record["correct"]
    assert record["turns"][0]["finish_reason"] == "length"


def test_tool_calls_finish_reason_rejected_when_no_tools_or_missing_calls(monkeypatch):
    monkeypatch.setenv("BASETEN_API_KEY", "bt-key")
    _install_mock_http(
        monkeypatch,
        [
            # tools=None must reject finish_reason="tool_calls".
            _completion_payload(
                None,
                finish_reason="tool_calls",
                tool_calls=[{"id": "c1", "type": "function", "function": {"name": "calculate", "arguments": "{}"}}],
                model="zai-org/GLM-5.3-Flash",
            ),
            # tools provided, finish_reason="tool_calls", but empty tool_calls list -> transport error.
            _completion_payload(None, finish_reason="tool_calls", tool_calls=[], model="zai-org/GLM-5.3-Flash"),
        ],
    )
    api = ApiGenerator("zai-org/GLM-5.3-Flash", None, None, 256, max_usd=0.50)
    prompt = [{"role": "user", "content": "hi"}]
    assert api([prompt])[0]["finish_reason"] == "transport_error"
    assert api([prompt], tools=REPORT_TOOLS)[0]["finish_reason"] == "transport_error"


def test_max_usd_budget_guard_reconciles_metered_usage_and_stops(monkeypatch):
    monkeypatch.setenv("NEBIUS_API_KEY", "nb-key")
    # Qwen/Qwen3.8-27B: prompt=$0.45/M, completion=$3.00/M, max_tokens=256.
    # For prompt [{"role": "user", "content": "x"}]:
    # input_reserve = 1024 + 128 + 1 = 1153 tokens -> 1153*0.45/1e6 = 0.00051885
    # output_reserve = 256*3.00/1e6 = 0.000768
    # total worst-case reserve = 0.00128685 USD.
    requests = _install_mock_http(
        monkeypatch,
        [
            _completion_payload(
                "ok 1",
                finish_reason="stop",
                usage={"prompt_tokens": 100, "completion_tokens": 10},
                model="Qwen/Qwen3.8-27B",
            ),
            _completion_payload(
                "ok 2",
                finish_reason="stop",
                usage={"prompt_tokens": 1000, "completion_tokens": 200},
                model="Qwen/Qwen3.8-27B",
            ),
        ],
    )
    # Metered request 1 = (100*0.45 + 10*3.00)/1e6 = 0.000075
    # Metered request 2 = (1000*0.45 + 200*3.00)/1e6 = 0.001050
    # Cap of $0.0020 allows call 1 (reserve 0.00128685 <= 0.0020) and call 2 (reserve <= 0.001925),
    # then remaining = 0.000875 < reserve 0.00128685 -> call 3 refused BEFORE HTTP!
    api = ApiGenerator("Qwen/Qwen3.8-27B", None, None, 256, max_usd=0.0020)
    prompt = [{"role": "user", "content": "x"}]

    r1 = api([prompt])[0]
    assert r1["finish_reason"] == "stop"
    assert api.spent_usd == pytest.approx(0.000075)
    assert api.settings["spent_usd"] == pytest.approx(0.000075)
    assert api.remaining_usd == pytest.approx(0.0020 - 0.000075)

    r2 = api([prompt])[0]
    assert r2["finish_reason"] == "stop"
    assert api.spent_usd == pytest.approx(0.001125)
    assert api.settings["spent_usd"] == pytest.approx(0.001125)
    assert api.remaining_usd == pytest.approx(0.0020 - 0.001125)

    r3 = api([prompt])[0]
    assert r3["finish_reason"] == "transport_error"
    assert r3["error"] == "budget cap exhausted"
    assert len(requests) == 2


def test_max_usd_missing_usage_charges_worst_case_reserve(monkeypatch):
    monkeypatch.setenv("NEBIUS_API_KEY", "nb-key")
    requests = _install_mock_http(
        monkeypatch,
        [
            # Missing usage entirely -> must charge full worst-case reserve (0.00128685).
            _completion_payload("ok", finish_reason="stop", usage=None, model="Qwen/Qwen3.8-27B"),
        ],
    )
    api = ApiGenerator("Qwen/Qwen3.8-27B", None, None, 256, max_usd=0.0020)
    prompt = [{"role": "user", "content": "x"}]

    r1 = api([prompt])[0]
    assert r1["finish_reason"] == "stop"
    expected_reserve = (1153 * 0.45 + 256 * 3.00) / 1_000_000
    assert api.spent_usd == pytest.approx(expected_reserve)
    assert api.remaining_usd == pytest.approx(0.0020 - expected_reserve)

    r2 = api([prompt])[0]
    assert r2["finish_reason"] == "transport_error"
    assert r2["error"] == "budget cap exhausted"
    assert len(requests) == 1


def test_h1_max_usd_refuses_unpriced_model_and_bad_values(monkeypatch):
    monkeypatch.setenv("NEBIUS_API_KEY", "nb-key")
    monkeypatch.setenv("TEST_API_KEY", "test-key")
    for bad in (-0.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="max-usd"):
            ApiGenerator("Qwen/Qwen3.8-27B", None, None, 256, max_usd=bad)

    zero_cap = ApiGenerator("Qwen/Qwen3.8-27B", None, None, 256, max_usd=0.0)
    assert zero_cap([[{"role": "user", "content": "x"}]])[0]["error"] == "budget cap exhausted"

    # H1: refuse to start when --max-usd is given and the model has no price in ROUTE_PRICES.
    for cap in (0.0, 0.30, 1.0):
        with pytest.raises(ValueError, match="ROUTE_PRICES"):
            ApiGenerator("acme/unpriced", "https://example.com/v1", "TEST_API_KEY", 256, max_usd=cap)


def test_m3_retry_on_429_counts_against_cap(monkeypatch):
    monkeypatch.setenv("BASETEN_API_KEY", "bt-key")
    prompt = [{"role": "user", "content": "x"}]
    # GLM-5.3-Flash: $0.15/M in, $0.50/M out, max_tokens=256.
    # reserve = (1153*0.15 + 256*0.50)/1e6 = 0.00030095.
    reserve = (1153 * 0.15 + 256 * 0.50) / 1_000_000

    # Case 1: two 429s then HTTP 200 -> succeeds and counts both retries against spent_usd & remaining_usd.
    requests = _install_mock_http(
        monkeypatch,
        [
            HTTPError("https://inference.baseten.co/v1/chat/completions", 429, "rate limit", None, None),
            HTTPError("https://inference.baseten.co/v1/chat/completions", 429, "rate limit", None, None),
            _completion_payload(
                "recovered",
                finish_reason="stop",
                usage={"prompt_tokens": 100, "completion_tokens": 10},
                model="zai-org/GLM-5.3-Flash",
            ),
        ],
    )
    api = ApiGenerator("zai-org/GLM-5.3-Flash", None, None, 256, max_usd=0.0020, retry_backoff_seconds=0.0)
    reply = api([prompt])[0]
    assert reply["finish_reason"] == "stop"
    assert reply["reply"] == "recovered"
    assert len(requests) == 3
    assert api.retry_429_count == 2
    assert api.settings["retry_429_count"] == 2
    metered = (100 * 0.15 + 10 * 0.50) / 1_000_000
    assert api.spent_usd == pytest.approx(2 * reserve + metered)
    assert api.remaining_usd == pytest.approx(0.0020 - api.spent_usd)

    # Case 2: 4 consecutive 429s (initial + 3 retries max) -> fails with HTTP 429, charges 4 reserves.
    requests2 = _install_mock_http(
        monkeypatch,
        [HTTPError("https://inference.baseten.co/v1/chat/completions", 429, "rate limit", None, None)] * 5,
    )
    api2 = ApiGenerator("zai-org/GLM-5.3-Flash", None, None, 256, max_usd=0.0050, retry_backoff_seconds=0.0)
    reply2 = api2([prompt])[0]
    assert reply2["finish_reason"] == "transport_error"
    assert reply2["error"] == "HTTP 429"
    assert len(requests2) == 4
    assert api2.retry_429_count == 3
    assert api2.spent_usd == pytest.approx(4 * reserve)
    assert api2.remaining_usd == pytest.approx(0.0050 - 4 * reserve)

    # Case 3: 429 with insufficient remaining headroom for retry -> refuses retry with budget cap exhausted.
    requests3 = _install_mock_http(
        monkeypatch,
        [HTTPError("https://inference.baseten.co/v1/chat/completions", 429, "rate limit", None, None)],
    )
    api3 = ApiGenerator("zai-org/GLM-5.3-Flash", None, None, 256, max_usd=reserve * 1.5, retry_backoff_seconds=0.0)
    reply3 = api3([prompt])[0]
    assert reply3["finish_reason"] == "transport_error"
    assert reply3["error"] == "budget cap exhausted"
    assert len(requests3) == 1
    assert api3.retry_429_count == 0
    assert api3.spent_usd == pytest.approx(reserve)


def test_l1_completion_tokens_overshoot_marks_transport_error_and_stops_next_batch(monkeypatch):
    monkeypatch.setenv("NEBIUS_API_KEY", "nb-key")
    # Qwen/Qwen3.8-27B: $0.45/M in, $3.00/M out, max_tokens=256.
    # Overshoot: 1000 prompt + 5000 completion = 0.01545 USD > max_usd=0.0050.
    requests = _install_mock_http(
        monkeypatch,
        [
            _completion_payload(
                "overshoot",
                finish_reason="stop",
                usage={"prompt_tokens": 1000, "completion_tokens": 5000},
                model="Qwen/Qwen3.8-27B",
            )
        ],
    )
    api = ApiGenerator("Qwen/Qwen3.8-27B", None, None, 256, max_usd=0.0050)
    prompt = [{"role": "user", "content": "x"}]
    r1 = api([prompt])[0]
    assert r1["finish_reason"] == "transport_error"
    assert r1["error"] == "completion_tokens exceeded max_tokens"
    assert api.spent_usd == pytest.approx(0.01545)
    assert api.remaining_usd < 0

    # Subsequent batch is stopped immediately before HTTP.
    r2 = api([prompt])[0]
    assert r2["finish_reason"] == "transport_error"
    assert r2["error"] == "budget cap exhausted"
    assert len(requests) == 1


def test_m2_cli_and_run_require_max_usd_for_api(monkeypatch, tmp_path):
    # CLI --api without --max-usd fails.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "public_eval",
            "--cache",
            str(tmp_path),
            "run",
            "--api",
            "--model",
            "Qwen/Qwen3-30B-A3B-Instruct-2507",
            "--out",
            str(tmp_path / "out.json"),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        public_eval.main()
    assert exc.value.code == 2

    # CLI --api-base without --max-usd fails.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "public_eval",
            "--cache",
            str(tmp_path),
            "run",
            "--api-base",
            "https://example.com/v1",
            "--api-key-env",
            "TEST_KEY",
            "--model",
            "Qwen/Qwen3-30B-A3B-Instruct-2507",
            "--out",
            str(tmp_path / "out2.json"),
        ],
    )
    with pytest.raises(SystemExit) as exc2:
        public_eval.main()
    assert exc2.value.code == 2

    # CLI rejects --finance-rerun combined with --benchmarks bfcl.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "public_eval",
            "--cache",
            str(tmp_path),
            "run",
            "--scope",
            "full",
            "--finance-rerun",
            "--benchmarks",
            "bfcl",
            "--api",
            "--model",
            "Qwen/Qwen3-30B-A3B-Instruct-2507",
            "--max-usd",
            "1.0",
            "--out",
            str(tmp_path / "out3.json"),
        ],
    )
    with pytest.raises(SystemExit) as exc3:
        public_eval.main()
    assert exc3.value.code == 2

    # Direct public_eval.run() without max_usd also raises ValueError.
    manifest = {
        "protocol": public_eval.PROTOCOL,
        "seed": public_eval.SEED,
        "source_revisions": {},
        "sample": {"bfcl": ["b1"]},
        "full": {"bfcl": ["b1"]},
        "holdout": {"bfcl": ["b1"]},
    }
    ids_path = tmp_path / "ids.json"
    ids_path.write_text(json.dumps(manifest))
    bfcl_item = Item(
        "bfcl", "b1", {"category": "irrelevance", "question": [[{"role": "user", "content": "Hi"}]], "function": []}
    )
    monkeypatch.setattr(public_eval, "load_sample", lambda *_a, **_kw: ({"bfcl": [bfcl_item]}, manifest))
    args = SimpleNamespace(
        cache=tmp_path,
        bfcl_python="python",
        ids=ids_path,
        out=tmp_path / "run_no_cap.json",
        scope="frozen",
        benchmarks=["bfcl"],
        tools="none",
        mock=None,
        api=True,
        api_base=None,
        api_key_env=None,
        model="Qwen/Qwen3-30B-A3B-Instruct-2507",
        max_usd=None,
    )
    with pytest.raises(ValueError, match="max-usd"):
        public_eval.run(args)


def test_h2_public_eval_api_finance_rerun_and_benchmarks_bfcl_write_spent_usd(monkeypatch, tmp_path):
    monkeypatch.setenv("NEBIUS_API_KEY", "nb-key")
    finqa_items = [
        Item(
            "finqa",
            f"f{i}",
            {
                "pre_text": ["4 and 1"],
                "post_text": [],
                "table": [["x", "4", "1"]],
                "qa": {"question": "Sum?", "program": "add(4, 1)", "exe_ans": 5},
            },
        )
        for i in range(2)
    ]
    tatqa_items = [
        Item(
            "tatqa",
            f"t{i}",
            {
                "table": {"table": [["item"], ["cash"]]},
                "paragraphs": [],
                "qa": {"question": "Item?", "answer_type": "span", "answer": ["cash"], "scale": ""},
            },
        )
        for i in range(2)
    ]
    conv_items = [
        Item(
            "convfinqa",
            "c0",
            {
                "pre_text": [],
                "post_text": [],
                "table": [["x", "4", "1"]],
                "annotation": {
                    "dialogue_break": ["Sum?", "First?"],
                    "turn_program": ["add(4, 1)", "4"],
                    "exe_ans_list": [5, 4],
                },
            },
        )
    ]
    bfcl_items = [
        Item(
            "bfcl",
            f"b{i}",
            {"category": "irrelevance", "question": [[{"role": "user", "content": "Hi"}]], "function": []},
        )
        for i in range(2)
    ]
    manifest = {
        "protocol": public_eval.PROTOCOL,
        "seed": public_eval.SEED,
        "source_revisions": {},
        "sample": {"finqa": ["f0"], "tatqa": ["t0"], "convfinqa": ["c0"], "bfcl": ["b0"]},
        "full": {"finqa": ["f0", "f1"], "tatqa": ["t0", "t1"], "convfinqa": ["c0"], "bfcl": ["b0", "b1"]},
        "holdout": {"finqa": ["f0", "f1"], "tatqa": ["t0", "t1"], "convfinqa": ["c0"], "bfcl": ["b0", "b1"]},
    }
    ids_path = tmp_path / "ids.json"
    ids_path.write_text(json.dumps(manifest))

    init_records = []
    tool_calls_seen = []

    class FakeApi:
        def __init__(self, model, base_url, key_env, max_tokens, *, full=False, max_usd=None, concurrency=None):
            init_records.append((model, max_tokens, full, max_usd, concurrency))
            self.concurrency = concurrency or DEFAULT_CONCURRENCY
            self.spent_usd = 0.0
            self.retry_429_count = 1
            self.settings = {
                "endpoint": NEBIUS,
                "thinking": "none",
                "max_new_tokens": max_tokens,
                "max_usd": max_usd,
                "spent_usd": 0.0,
                "concurrency": self.concurrency,
                "retry_429_count": 0,
            }

        def __call__(self, batch, *, tools=None):
            tool_calls_seen.append((len(batch), tools is not None))
            self.spent_usd += 0.012345
            if tools is None:
                return [{"reply": "[]", "finish_reason": "stop"} for _ in batch]
            outputs = []
            for messages in batch:
                if "Item?" in messages[1]["content"]:
                    outputs.append({"reply": "cash", "raw": "cash", "finish_reason": "stop"})
                elif len(messages) == 2:
                    raw = '<|message_model|>calculate<|content_invoke_tool_json|>{"name": "calculate", "args": {"program": "add(4, 1)"}}<|end_message|>'
                    outputs.append({"reply": "", "raw": raw, "finish_reason": "stop"})
                elif len(messages) == 6:
                    outputs.append(
                        {"reply": "The report gives 4.", "raw": "The report gives 4.", "finish_reason": "stop"}
                    )
                else:
                    outputs.append({"reply": "The answer is 5.", "raw": "The answer is 5.", "finish_reason": "stop"})
            return outputs

    monkeypatch.setattr(
        public_eval,
        "load_sample",
        lambda *_a, **_kw: (
            {"finqa": finqa_items, "tatqa": tatqa_items, "convfinqa": conv_items, "bfcl": bfcl_items},
            manifest,
        ),
    )
    monkeypatch.setattr(
        public_eval,
        "finance_rerun_ids",
        lambda _m: {"finqa": ["f0"], "tatqa": ["t0"], "convfinqa": ["c0"]},
    )
    monkeypatch.setattr(public_eval, "load_finance_scorers", lambda *_a: _fake_scorers())
    monkeypatch.setattr(public_eval, "verify_program_gold", lambda *_a: None)
    monkeypatch.setattr(
        public_eval,
        "_score_bfcl",
        lambda _py, cases, _replies: [{"correct": True, "strict_empty": True} for _ in cases],
    )
    monkeypatch.setattr(public_eval, "ApiGenerator", FakeApi)

    # 1. API finance rerun (512 tokens, calculate tool, 3 finance benchmarks only).
    fin_out = tmp_path / "fin-rerun.json"
    fin_args = SimpleNamespace(
        cache=tmp_path,
        bfcl_python="python",
        ids=ids_path,
        out=fin_out,
        scope="full",
        finance_rerun=True,
        benchmarks=None,
        tools="calculate",
        mock=None,
        api=True,
        api_base=None,
        api_key_env=None,
        model="Qwen/Qwen3-30B-A3B-Instruct-2507",
        max_usd=1.25,
        concurrency=4,
    )
    fin_report = public_eval.run(fin_args)
    assert fin_report["complete"]
    assert fin_report["finance_rerun"] is True
    assert fin_report["tools"] == "calculate"
    assert set(fin_report["summary"]) == {"finqa", "tatqa", "convfinqa"}
    assert all(row["passed"] == 1 for row in fin_report["summary"].values())
    assert init_records[0] == ("Qwen/Qwen3-30B-A3B-Instruct-2507", 512, True, 1.25, 4)
    # M2: spent_usd & retry_429_count written to saved report settings.
    saved_fin = json.loads(fin_out.read_text())
    assert saved_fin["settings"]["spent_usd"] == pytest.approx(6 * 0.012345, abs=1e-6)
    assert saved_fin["settings"]["retry_429_count"] == 1

    # 2. API BFCL-only full run (--scope full --benchmarks bfcl).
    bfcl_out = tmp_path / "bfcl-full.json"
    bfcl_args = SimpleNamespace(
        cache=tmp_path,
        bfcl_python="python",
        ids=ids_path,
        out=bfcl_out,
        scope="full",
        finance_rerun=False,
        benchmarks=["bfcl"],
        tools="none",
        mock=None,
        api=True,
        api_base=None,
        api_key_env=None,
        model="Qwen/Qwen3-30B-A3B-Instruct-2507",
        max_usd=0.75,
        concurrency=None,
    )
    bfcl_report = public_eval.run(bfcl_args)
    assert bfcl_report["complete"]
    assert bfcl_report["finance_rerun"] is False
    assert set(bfcl_report["summary"]) == {"bfcl"}
    assert bfcl_report["summary"]["bfcl"]["n"] == 2
    assert bfcl_report["summary"]["bfcl"]["passed"] == 2
    assert init_records[1] == ("Qwen/Qwen3-30B-A3B-Instruct-2507", 256, True, 0.75, None)
    saved_bfcl = json.loads(bfcl_out.read_text())
    assert saved_bfcl["settings"]["spent_usd"] == pytest.approx(0.012345, abs=1e-6)


def test_api_calculate_with_official_scorers_when_cache_present(monkeypatch):
    if not (cache := os.environ.get("FINPILOT_PUBLIC_EVAL_CACHE")):
        pytest.skip("Set FINPILOT_PUBLIC_EVAL_CACHE for official scorer integration check")
    scorers = load_finance_scorers(Path(cache))
    monkeypatch.setenv("BASETEN_API_KEY", "bt-key")
    _install_mock_http(
        monkeypatch,
        [
            _completion_payload(
                None,
                finish_reason="tool_calls",
                tool_calls=[
                    {
                        "id": "call_official",
                        "type": "function",
                        "function": {"name": "calculate", "arguments": '{"program": "add(4, 1)"}'},
                    }
                ],
                model="zai-org/GLM-5.3-Flash",
            ),
            _completion_payload("The answer is 5.", finish_reason="stop", model="zai-org/GLM-5.3-Flash"),
        ],
    )
    api = ApiGenerator("zai-org/GLM-5.3-Flash", None, None, 512, max_usd=0.50)
    item = Item(
        "finqa",
        "official_api",
        {
            "pre_text": ["4 and 1."],
            "post_text": [],
            "table": [["x", "4", "1"]],
            "qa": {"question": "Sum?", "program": "add(4, 1)", "exe_ans": 5},
        },
    )
    (record,) = _evaluate("finqa", [item], _api_generate(api), scorers, None, tools="calculate")
    assert record["correct"]
    # Untouched score_calculate rejects a reply whose raw contains an unexecuted native tool call.
    assert not score_calculate(
        item,
        0,
        {
            **record["turns"][0],
            "raw": '<|message_model|>calculate<|content_invoke_tool_json|>{"name":"calculate","args":{"program":"add(1,1)"}}<|end_message|>',
        },
        scorers["finqa"],
    )["correct"]
