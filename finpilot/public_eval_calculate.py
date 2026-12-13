"""B34 report prompts, native calculate continuations and their grading."""

import json
import math
import re

from .eval_agent import _INVOKE, parse_tool_calls
from .fincalc import call_calculate
from .public_eval_finance import _execute, _same_value, finance_gold, score_finance

# Keep the system message identical to B34's report_row training format.
REPORT_SYSTEM = (
    "You are FinPilot, a financial analyst assistant. Answer questions about the report excerpts and tables the user "
    "gives you. For any arithmetic, call calculate with a program over the report's figures and answer from its "
    "result; never work out figures yourself. When the answer is a value or text stated in the report, answer "
    "directly. Keep answers short."
)
ANSWER_PREFIX = re.compile(r"^(?:As a decimal ratio, the answer is|The answer is|The report gives)\s+", re.I)
NUMBER = re.compile(r"(?P<number>[-+]?\$?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:e[-+]?\d+)?)(?P<percent>\s*%)?", re.I)
SCALE_SUFFIX = re.compile(r"\s*(%|percent|thousand|million|billion)$", re.I)


def _finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _valid_arguments(args):
    program = args.get("program")
    rows = args.get("rows", {})
    return (
        set(args) <= {"program", "rows"}
        and isinstance(program, str)
        and 0 < len(program) <= 8192
        and isinstance(rows, dict)
        and all(
            isinstance(label, str) and isinstance(values, list) and all(_finite_number(value) for value in values)
            for label, values in rows.items()
        )
    )


def _call(reply):
    if reply["finish_reason"] != "stop":
        return None
    raw = reply["raw"]
    if _INVOKE not in raw:
        return None
    calls = parse_tool_calls(raw, {"calculate"})
    if len(calls) != 1 or raw.count(_INVOKE) != 1 or not _valid_arguments(calls[0][1]):
        return {"error": "Expected one valid calculate call"}
    _, args = calls[0]
    output = call_calculate(args)
    return {"arguments": args, "output": json.loads(output)}


def calculate_batch(prompts, items, replies, turn, generate):
    """Feed a single native tool response back to the model for each valid call."""
    continuations = []
    for index, (history, reply) in enumerate(zip(prompts, replies, strict=True)):
        calculation = _call(reply)
        if calculation is None:
            continue
        reply["calculation"] = calculation
        if "result" not in calculation.get("output", {}):
            continue
        call_id = f"call_{turn}"
        call = {
            "id": call_id,
            "type": "function",
            "function": {"name": "calculate", "arguments": calculation["arguments"]},
        }
        history.extend(
            [
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {
                    "role": "tool",
                    "name": "calculate",
                    "tool_call_id": call_id,
                    "content": json.dumps(calculation["output"]),
                },
            ]
        )
        continuations.append(index)
    if continuations:
        answers = generate([prompts[i] for i in continuations], [items[i] for i in continuations], turn)
        for index, answer in zip(continuations, answers, strict=True):
            replies[index] = {
                **answer,
                "calculation": replies[index]["calculation"],
                "call_usage": replies[index].get("usage"),
            }
    return replies


def _answer_text(text):
    return ANSWER_PREFIX.sub("", text.strip()).strip().removesuffix(".")


def _numeric_answer(text):
    if text.lower() in ("yes", "no"):
        return text.lower(), False
    match = NUMBER.fullmatch(text)
    if match is None:
        return None, False
    value = float(match["number"].replace("$", "").replace(",", ""))
    return (value, bool(match["percent"])) if math.isfinite(value) else (None, False)


def _tatqa_answer(text):
    scale = ""
    if match := SCALE_SUFFIX.search(text):
        unscaled = text[: match.start()]
        if all(_numeric_answer(span.strip())[0] is not None for span in unscaled.split(";")):
            scale = "percent" if match[1] == "%" else match[1].lower()
            text = unscaled
    spans = [span.strip() for span in text.split(";")]
    return {"answer": spans, "scale": scale}


def score_calculate(item, turn, reply, scorer):
    """Score the model's final answer and require a valid tool computation on arithmetic rows."""
    text = _answer_text(reply["reply"])
    call = reply.get("calculation")
    finished = reply["finish_reason"] == "stop" and _INVOKE not in reply.get("raw", "")
    if item.benchmark == "tatqa":
        needs_call = item.row["qa"]["answer_type"] == "arithmetic"
        answer = _tatqa_answer(text) if finished else None
        if needs_call:
            result = call.get("output", {}).get("result") if call else None
            value, _ = _numeric_answer(answer["answer"][0]) if answer and len(answer["answer"]) == 1 else (None, False)
            if not _finite_number(result) or not _finite_number(value) or round(result, 2) != round(value, 2):
                answer = None
        elif call is not None:
            answer = None
        return score_finance(item, turn, answer, scorer)

    gold = finance_gold(item, turn)
    needs_call = item.benchmark == "finqa" or "(" in gold["program"]
    value, percent = _numeric_answer(text) if finished else (None, False)
    if needs_call:
        actual = call.get("output", {}).get("result") if call else None
        program = call.get("arguments", {}).get("program") if call else None
        verified = _execute(scorer, program, item.row["table"])
        if actual is None or not _same_value(actual, verified):
            return {"correct": False, "value": actual}
    else:
        actual = gold["value"] if call is None else None
    matches = _same_value(value, actual) or (percent and _same_value(value / 100, actual))
    return {"correct": actual is not None and matches and _same_value(actual, gold["value"]), "value": value}
