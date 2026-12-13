"""Prompt formats and upstream scoring for the three finance benchmarks."""

import json
import math
import sys
from types import ModuleType

from .public_eval_data import read_scorer

REL_TOL = 0.0
ABS_TOL = 1e-5
SCALES = ("", "thousand", "million", "billion", "percent")
PROGRAM_INSTRUCTIONS = (
    'Return one JSON object {"program":"..."} with a FinQA program and no prose. '
    "Write two-argument operations with a comma and space, e.g. add(2, 3), multiply(#0, 10). "
    "Use #0 for the first step result, #1 for the second, and so on within this program. "
    "Operations: add, subtract, multiply, divide, exp, greater, table_max, table_min, table_sum, table_average. "
    "For table operations pass the exact row label followed by none. Use const_m1 for -1 if needed. "
    "Use decimal ratios for percentage changes."
)


def finance_prompt(item, turn):
    row = item.row
    if item.benchmark == "tatqa":
        instruction = (
            'Return one JSON object {"answer":"...", "scale":""} and no prose. '
            'Use a list of strings for a multi-span answer. Set scale to "", "thousand", '
            '"million", "billion", or "percent". For percent, return the displayed percentage number.'
        )
        context = [p["text"] for p in sorted(row["paragraphs"], key=lambda p: p["order"])]
        question = row["qa"]["question"]
    else:
        instruction = PROGRAM_INSTRUCTIONS
        context = [*row["pre_text"], *row["post_text"]]
        if item.benchmark == "convfinqa":
            instruction += " A single number is allowed for a lookup. Each program must run on its own."
            question = row["annotation"]["dialogue_break"][turn]
        else:
            question = row["qa"]["question"]
    if turn == 0:
        table = "\n".join(" | ".join(cells) for cells in row["table"])
        question = f"Report excerpts:\n{'\n'.join(context)}\n\nTable:\n{table}\n\nQuestion: {question}"
    return instruction, question


def _module(cache, filename):
    source = read_scorer(cache, filename)
    module = ModuleType(filename.removesuffix(".py"))
    module.__file__ = str(cache / filename)
    exec(compile(source, module.__file__, "exec"), module.__dict__)  # noqa: S102 - hash-pinned upstream Python
    return module


def load_finance_scorers(cache):
    # The official metric uses an absolute import for its companion module.
    previous = sys.modules.get("tatqa_utils")
    sys.modules["tatqa_utils"] = _module(cache, "tatqa_utils.py")
    try:
        tatqa = _module(cache, "tatqa_metric.py").TaTQAEmAndF1
    finally:
        if previous is None:
            del sys.modules["tatqa_utils"]
        else:
            sys.modules["tatqa_utils"] = previous
    return {
        "finqa": _module(cache, "finqa_scorer.py"),
        "tatqa": tatqa,
        "convfinqa": _module(cache, "convfinqa_scorer.py"),
    }


def _same_value(prediction, gold):
    if isinstance(prediction, (int, float)) and isinstance(gold, (int, float)):
        return math.isclose(prediction, gold, rel_tol=REL_TOL, abs_tol=ABS_TOL)
    return prediction == gold


def _execute(scorer, program, table):
    if not isinstance(program, str) or not program or len(program) > 8192:
        return None
    tokens = scorer.program_tokenization(program.strip())
    steps = tokens[:-1]
    # The upstream executor otherwise accepts a valid prefix with trailing garbage.
    if len(steps) != 1 and (len(steps) % 4 or any(token != ")" for token in steps[3::4])):
        return None
    try:
        invalid, result = scorer.eval_program(tokens, table)
    except (TypeError, ValueError, ArithmeticError, LookupError, RecursionError):
        return None
    if invalid or (isinstance(result, (int, float)) and not math.isfinite(result)):
        return None
    return result


def finance_gold(item, turn):
    row = item.row
    if item.benchmark == "tatqa":
        gold = row["qa"]
        answer = gold["answer"]
        return {"answer": answer if isinstance(answer, list) else str(answer), "scale": gold["scale"]}
    if item.benchmark == "finqa":
        return {"program": row["qa"]["program"], "value": row["qa"]["exe_ans"]}
    return {
        "program": row["annotation"]["turn_program"][turn],
        "value": row["annotation"]["exe_ans_list"][turn],
    }


def verify_program_gold(items, scorers):
    for item in items:
        if item.benchmark == "tatqa":
            continue
        for turn in range(2 if item.benchmark == "convfinqa" else 1):
            gold = finance_gold(item, turn)
            actual = _execute(scorers[item.benchmark], gold["program"], item.row["table"])
            if not _same_value(actual, gold["value"]):
                raise ValueError(
                    f"Gold execution does not match released answer for {item.benchmark}/{item.id}/{turn}"
                )


def score_finance(item, turn, prediction, scorer):
    prediction = prediction if isinstance(prediction, dict) else {}
    if item.benchmark == "tatqa":
        answer, scale = prediction.get("answer"), prediction.get("scale")
        values = answer if isinstance(answer, list) else [answer]
        if (
            set(prediction) != {"answer", "scale"}
            or scale not in SCALES
            or not values
            or not all(type(value) in (str, int, float) and str(value).strip() for value in values)
        ):
            return {"correct": False, "em": 0.0, "f1": 0.0}
        metric = scorer()
        metric(ground_truth=item.row["qa"], prediction=[str(value) for value in values], pred_scale=scale)
        result = metric.get_raw()[-1]
        return {"correct": bool(result["em"]), "em": float(result["em"]), "f1": float(result["f1"])}
    gold = finance_gold(item, turn)
    actual = _execute(scorer, prediction.get("program"), item.row["table"]) if set(prediction) == {"program"} else None
    return {"correct": actual is not None and _same_value(actual, gold["value"]), "value": actual}


def gold_reply(item, turn):
    prediction = finance_gold(item, turn)
    prediction.pop("value", None)
    return json.dumps(prediction)
