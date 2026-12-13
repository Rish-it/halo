"""BFCL decoder regression tests for saved and current reply formats."""

import pytest

from finpilot.public_eval import _bfcl_prediction


def native(name, payload):
    return f"<|message_model|>{name}<|content_invoke_tool_json|>{payload}"


@pytest.mark.parametrize(
    "reply",
    [
        '[{"calc.area":{"x":3}}]',
        '[{"function_name":"calc.area","arguments":{"x":3}}]',
        '[{"function_name":"calc.area","args":{"x":3}}]',
        native("calc.area", '{"name":"calc.area","args":{"x":3}}'),
    ],
)
def test_existing_formats_normalize(reply):
    assert _bfcl_prediction({"reply": reply, "finish_reason": "stop"}) == [{"calc.area": {"x": 3}}]


def test_native_parallel_preserves_raw_and_order():
    raw = native("calc.area", '{"name":"calc.area","args":{"x":3}}') + "<|end_message|>"
    raw += native("calc.area", '{"name":"calc.area","args":{"x":4}}')
    assert _bfcl_prediction({"raw": raw, "reply": "[]", "finish_reason": "stop"}) == [
        {"calc.area": {"x": 3}},
        {"calc.area": {"x": 4}},
    ]


@pytest.mark.parametrize(
    "reply,reason,expected",
    [
        (native("calc.area", '{"name":"other","args":{"x":3}}'), "stop", None),
        (native("calc.area", '{"name":"calc.area","args":{'), "stop", None),
        (native("calc.area", '{"name":"calc.area","args":{"x":3}}'), "length", None),
        ('[{"function_name":"calc.area","x":3}]', "stop", None),
        ("I decline to call a function.", "stop", None),
        ("[]", "stop", []),
    ],
)
def test_rejects_bad_calls_and_preserves_explicit_irrelevance(reply, reason, expected):
    assert _bfcl_prediction({"reply": reply, "finish_reason": reason}) == expected
