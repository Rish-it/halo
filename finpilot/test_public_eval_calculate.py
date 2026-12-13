"""Calculate-mode CPU fixtures for native calls, grading and history."""

import json
import os
from pathlib import Path

import pytest

from finpilot.fincalc import REPORT_TOOLS
from finpilot.public_eval import _evaluate, _initial_messages
from finpilot.public_eval_calculate import REPORT_SYSTEM, score_calculate
from finpilot.public_eval_data import Item
from finpilot.public_eval_finance import load_finance_scorers


@pytest.fixture(scope="module")
def scorers():
    if not (cache := os.environ.get("FINPILOT_PUBLIC_EVAL_CACHE")):
        pytest.skip("Set FINPILOT_PUBLIC_EVAL_CACHE to the prepared assets for official scorer tests")
    return load_finance_scorers(Path(cache))


def _reply(text):
    return {"reply": text, "raw": text, "finish_reason": "stop"}


def _call(program, **args):
    payload = json.dumps({"name": "calculate", "args": {"program": program, **args}})
    return _reply(f"<|message_model|>calculate<|content_invoke_tool_json|>{payload}<|end_message|>")


def test_finqa_calculate_and_final_answer(scorers):
    item = Item(
        "finqa",
        "sample",
        {
            "pre_text": ["Two figures are 4 and 1."],
            "post_text": [],
            "table": [["x", "4", "1"]],
            "qa": {"question": "What is their sum?", "program": "add(4, 1)", "exe_ans": 5},
        },
    )

    def generate(prompts, items, turn):
        (history,) = prompts
        assert history[0]["content"] == REPORT_SYSTEM
        assert history[1]["content"] == _initial_messages(item)[1]["content"]
        assert REPORT_TOOLS[0]["function"]["name"] == "calculate"
        if len(history) == 2:
            return [_call("add(4, 1)")]
        assert history[-2]["tool_calls"][0]["function"]["arguments"] == {"program": "add(4, 1)"}
        assert history[-1]["name"] == "calculate" and json.loads(history[-1]["content"])["result"] == 5
        return [_reply("The answer is 5.")]

    (record,) = _evaluate("finqa", [item], generate, scorers, None, tools="calculate")
    assert record["correct"]
    (result,) = record["turns"]
    assert result["calculation"]["output"]["result"] == 5
    assert not score_calculate(item, 0, {**result, "reply": "The answer is 6."}, scorers["finqa"])["correct"]
    assert not score_calculate(item, 0, _reply("The answer is 5."), scorers["finqa"])["correct"]


@pytest.mark.parametrize("rows", [[1], {"x": [5]}, {"x": [True]}])
def test_calculate_rejects_fabricated_or_invalid_rows(scorers, rows):
    item = Item(
        "finqa",
        "table",
        {
            "pre_text": [],
            "post_text": [],
            "table": [["x", "3", "4"]],
            "qa": {"question": "Sum x.", "program": "table_sum(x, none)", "exe_ans": 7},
        },
    )

    def generate(prompts, items, turn):
        return [_call("table_sum(x, none)", rows=rows) if len(prompts[0]) == 2 else _reply("The answer is 7.")]

    (record,) = _evaluate("finqa", [item], generate, scorers, None, tools="calculate")
    assert not record["correct"]


def test_conv_lookup_sees_preceding_calculate_exchange(scorers):
    item = Item(
        "convfinqa",
        "conversation",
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

    def generate(prompts, items, turn):
        (history,) = prompts
        if turn == 1:
            assert [row["role"] for row in history] == ["system", "user", "assistant", "tool", "assistant", "user"]
            return [_reply("The report gives 4.")]
        return [_call("add(4, 1)") if len(history) == 2 else _reply("The answer is 5.")]

    (record,) = _evaluate("convfinqa", [item], generate, scorers, None, tools="calculate")
    assert record["correct"]


def test_tatqa_explicit_scale_and_direct_spans(scorers):
    arithmetic = Item("tatqa", "arithmetic", {"qa": {"answer_type": "arithmetic", "answer": 25, "scale": "percent"}})
    answer = {
        **_reply("The answer is 25%."),
        "calculation": {"arguments": {"program": "multiply(.25, 100)"}, "output": {"result": 25.0}},
    }
    assert score_calculate(arithmetic, 0, answer, scorers["tatqa"])["em"] == 1
    assert score_calculate(arithmetic, 0, {**answer, "reply": "The answer is 25."}, scorers["tatqa"])["em"] == 0
    span = Item(
        "tatqa", "span", {"qa": {"answer_type": "multi-span", "answer": ["common stock", "cash"], "scale": ""}}
    )
    assert score_calculate(span, 0, _reply("common stock; cash"), scorers["tatqa"])["f1"] == 1
