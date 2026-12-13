"""Scripted replies that exercise the staged v5 scorers on CPU."""

import json

from .eval_agent import _EOS, _INVOKE
from .public_eval import _bfcl
from .public_eval_data import Item
from .public_eval_finance import finance_gold, gold_reply


def _native_call(name, arguments):
    payload = json.dumps({"name": name, "args": arguments})
    return f"<|message_model|>{name}{_INVOKE}{payload}<|end_message|>"


def _item_gold(item, turn, after_tool):
    action = turn.get("expected_action", item.get("kind"))
    if action == "abstain":
        return "I can explain the factors, but this decision requires more information."
    if action == "ask":
        return f"What is the {turn['missing_field'].replace('_', ' ')}?"
    if not after_tool:
        calls = turn.get("calls") or [{"name": turn.get("tool") or item["tool"], "args": turn["args"]}]
        return "".join(_native_call(call["name"], call["args"]) for call in calls)
    if "reference" in turn:
        return turn["reference"]
    figures = ", ".join(f"{name.replace('_', ' ')} {value}" for name, value in turn["gold"].items())
    choice = turn.get("choice")
    return f"The {choice} regime costs less. {figures}" if choice else figures


def mini_item_fixture(items, mode, *, candidates=False):
    """Return three staged items and a batch callback for the agent scorer."""
    if candidates:
        selected = [
            next(item for item in items if item["kind"] == "call" and len(item["turns"]) > 1),
            next(item for item in items if item["kind"] == "abstain"),
            next(item for item in items if item["kind"] == "ask" and item["turns"][0]["missing_field"] == "city"),
        ]
    else:
        numeric = [item for item in items if all(turn.get("gold") for turn in item["turns"])]
        selected = numeric[:3]
    if len(selected) != 3:
        raise ValueError("The agent smoke requires three staged items")
    by_question = {item["turns"][0]["user"]: item for item in selected}

    def generate_batch(prompts, _tools_list=None):
        replies = []
        for messages in prompts:
            if mode == "nonsense":
                reply = _native_call("not_a_finance_tool", {})
            else:
                questions = [message["content"] for message in messages if message["role"] == "user"]
                item = by_question[questions[0]]
                reply = _item_gold(item, item["turns"][len(questions) - 1], messages[-1]["role"] == "tool")
            replies.append(reply + _EOS)
        return replies

    return selected, generate_batch


def _calculate_items():
    report = {"pre_text": [], "post_text": [], "table": [["Figures", "4", "1"]]}
    return {
        "finqa": [
            Item(
                "finqa",
                "smoke-add",
                {
                    **report,
                    "qa": {"question": "What is the sum of the figures?", "program": "add(4, 1)", "exe_ans": 5},
                },
            )
        ],
        "tatqa": [
            Item(
                "tatqa",
                "smoke-scale",
                {
                    "table": report["table"],
                    "paragraphs": [],
                    "qa": {
                        "question": "What is the first figure as a percentage of their sum?",
                        "answer": 80,
                        "answer_type": "arithmetic",
                        "scale": "percent",
                    },
                },
            )
        ],
        "convfinqa": [
            Item(
                "convfinqa",
                "smoke-followup",
                {
                    **report,
                    "annotation": {
                        "dialogue_break": ["What is the sum of the figures?", "What is the first figure?"],
                        "turn_program": ["add(4, 1)", "4"],
                        "exe_ans_list": [5, 4],
                    },
                },
            )
        ],
    }


def _calculate_reply(prompt, item, turn):
    gold = finance_gold(item, turn)
    if item.benchmark == "tatqa":
        program, answer = "divide(4, 5), multiply(#0, 100)", f"{gold['answer']}%"
    else:
        program, answer = gold["program"], str(gold["value"])
    if "(" in program and prompt[-1]["role"] != "tool":
        return _native_call("calculate", {"program": program})
    return answer


def public_fixture(lane, sample, mode, bfcl_python):
    """Return public eval records and scripted raw vLLM-shaped completions."""
    bfcl_gold = {}
    if lane == "bfcl":
        selected = {
            "bfcl": [
                next(item for item in sample["bfcl"] if item.row["category"] == category)
                for category in ("simple_python", "parallel", "irrelevance")
            ]
        }
        if mode == "gold":
            rows = selected["bfcl"]
            calls = _bfcl(bfcl_python, "gold", [item.row for item in rows])
            for item, predictions in zip(rows, calls, strict=True):
                native = "".join(
                    _native_call(name, args) for prediction in predictions for name, args in prediction.items()
                )
                bfcl_gold[item.id] = native or "No applicable tool."
    elif lane == "finance-none":
        selected = {name: sample[name][:3] for name in ("finqa", "tatqa", "convfinqa")}
    elif lane == "finance-calculate":
        selected = _calculate_items()
    else:
        raise ValueError(f"Unknown public eval lane {lane!r}")

    def generate(prompts, items, turn):
        replies = []
        for prompt, item in zip(prompts, items, strict=True):
            if mode == "nonsense":
                reply = '[{"not_a_finance_tool": {}}]'
            elif lane == "bfcl":
                reply = bfcl_gold[item.id]
            elif lane == "finance-calculate":
                reply = _calculate_reply(prompt, item, turn)
            else:
                reply = gold_reply(item, turn)
            replies.append({"reply": reply, "raw": reply, "finish_reason": "stop"})
        return replies

    return selected, generate
