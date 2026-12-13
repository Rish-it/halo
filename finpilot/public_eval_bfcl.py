"""Bridge FinPilot JSON predictions to the pinned BFCL AST checker."""

from __future__ import annotations

import json
import sys
from importlib.metadata import distribution
from pathlib import Path

from .public_eval_data import BFCL_STRATA, BFCL_VERSION, Item, select_items


def load_cases():
    package = distribution("bfcl-eval")
    if package.version != BFCL_VERSION:
        raise RuntimeError(f"Install bfcl-eval=={BFCL_VERSION} in the scorer Python environment")
    data = Path(package.locate_file("bfcl_eval/data"))
    sample = []
    pool = []
    for category, count in BFCL_STRATA.items():
        filename = f"BFCL_v4_{category}.json"
        cases = [json.loads(line) for line in (data / filename).read_text().splitlines()]
        if category != "irrelevance":
            gold = {
                row["id"]: row["ground_truth"]
                for row in map(json.loads, (data / "possible_answer" / filename).read_text().splitlines())
            }
            if gold.keys() != {case["id"] for case in cases}:
                raise ValueError(f"BFCL question and gold IDs differ in {category}")
            for case in cases:
                case["ground_truth"] = gold[case["id"]]
        for case in cases:
            case["category"] = category
        items = [Item("bfcl", case["id"], case) for case in cases]
        sample.extend(item.id for item in select_items(items, category, count))
        pool.extend(cases)
    return {"sample": sample, "full": pool}


def _values(params, required=()):
    values = {}
    for name, alternatives in params.items():
        if "" in alternatives and name not in required:
            continue
        value = next((value for value in alternatives if value != ""), "")
        if isinstance(value, dict):
            value = _values(value)
        elif isinstance(value, list):
            value = [_values(entry) if isinstance(entry, dict) else entry for entry in value]
        values[name] = value
    return values


def _gold_calls(case):
    schemas = {function["name"]: function["parameters"] for function in case["function"]}
    calls = []
    for expected in case.get("ground_truth", []):
        ((name, params),) = expected.items()
        args = _values(params, schemas[name]["required"])
        if case["category"] in {"simple_java", "simple_javascript"}:
            args = {key: value if isinstance(value, str) else json.dumps(value) for key, value in args.items()}
        calls.append({name: args})
    return calls


def _is_call_list(value):
    return isinstance(value, list) and all(
        isinstance(call, dict) and len(call) == 1 and isinstance(next(iter(call.values())), dict) for call in value
    )


def score_cases(cases, predictions):
    from bfcl_eval.constants.enums import Language  # noqa: PLC0415 - isolated optional scorer
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker  # noqa: PLC0415
    from bfcl_eval.utils import is_empty_output  # noqa: PLC0415

    verdicts = []
    for case, prediction in zip(cases, predictions, strict=True):
        category = case["category"]
        if category == "irrelevance":
            verdicts.append({"correct": is_empty_output(prediction), "strict_empty": prediction == []})
            continue
        if not _is_call_list(prediction):
            verdicts.append({"correct": False, "error_type": "invalid_call_json"})
            continue
        language = {"simple_java": Language.JAVA, "simple_javascript": Language.JAVASCRIPT}.get(
            category, Language.PYTHON
        )
        try:
            result = ast_checker(
                case["function"], prediction, case["ground_truth"], language, category, "gorilla-openfunctions-v2"
            )
        except (
            TypeError,
            ValueError,
            OverflowError,
            LookupError,
            RecursionError,
            AttributeError,
            AssertionError,
            NotImplementedError,
        ):
            verdicts.append({"correct": False, "error_type": "invalid_argument_literal"})
        else:
            verdicts.append(
                {"correct": result["valid"], "error_type": None if result["valid"] else result["error_type"]}
            )
    return verdicts


def main():
    (action,) = sys.argv[1:]
    if action == "load":
        result = load_cases()
    elif action == "gold":
        result = [_gold_calls(case) for case in json.load(sys.stdin)]
    elif action == "score":
        result = score_cases(*json.load(sys.stdin))
    else:
        raise ValueError(f"Unknown BFCL worker action {action!r}")
    print(json.dumps(result, allow_nan=False))  # noqa: T201


if __name__ == "__main__":
    main()
