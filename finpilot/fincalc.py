"""The `calculate` tool: run a FinQA-style arithmetic program and return every step's result.

Semantics follow the FinQA release executor (czyssrs/FinQA `code/evaluate/evaluate.py`): numbers may carry commas or a
trailing `%`, `const_<n>` and `const_m1` are constants, `#k` is step k's result, the final value is rounded to five
decimals. A table operation reads the numbers of one labelled row that the call passes in `rows`, since the tool never
sees the report.
"""

from __future__ import annotations

import json
import math
import re

ARITHMETIC = {
    "add": lambda a, b: a + b,
    "subtract": lambda a, b: a - b,
    "multiply": lambda a, b: a * b,
    "divide": lambda a, b: a / b,
    "exp": lambda a, b: a**b,
    "greater": lambda a, b: "yes" if a > b else "no",
}
TABLE = {
    "table_sum": sum,
    "table_average": lambda row: sum(row) / len(row),
    "table_max": max,
    "table_min": min,
}
STEP = re.compile(r"([a-z_]+)\(([^()]*)\)(?:, |$)")  # the executor splits steps on ", "

CALCULATE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": (
            "Run a FinQA arithmetic program and return each step's result and the final result (rounded to 5 "
            "decimals). Steps are comma-separated two-argument operations: add, subtract, multiply, divide, exp, "
            "greater (returns yes or no), and table_sum, table_average, table_max, table_min, which take a row label "
            "and none. Use #0 for the first step's result, #1 for the second, const_100 for 100, const_m1 for -1. "
            "Example: subtract(5829, 5735), divide(#0, 5735)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "program": {"type": "string", "description": "The program, e.g. add(2, 3), multiply(#0, 10)"},
                "rows": {
                    "type": "object",
                    "description": "For table operations only: each row label the program uses, mapped to that "
                    "row's numbers in column order",
                    "additionalProperties": {"type": "array", "items": {"type": "number"}},
                },
            },
            "required": ["program"],
            "additionalProperties": False,
        },
    },
}
# One registry for the report-reading rows: lesson 2 asserts this count wherever the rows are built.
REPORT_TOOLS = [CALCULATE_SCHEMA]


def parse_number(text: str) -> float:
    """A program literal as the FinQA executor reads it: commas dropped, `x%` is x/100, `const_m1` is -1. Raises
    ValueError on anything but a finite number."""
    text = text.replace(",", "").strip()
    if text.startswith("const_"):
        number = -1.0 if text == "const_m1" else float(text.removeprefix("const_"))
    elif text.endswith("%"):
        number = float(text[:-1]) / 100
    else:
        number = float(text)
    if not math.isfinite(number):
        raise ValueError(f"{text!r} is not a finite number")
    return number


def _finite(x) -> bool:
    try:
        return math.isfinite(x)
    except OverflowError:  # an int too large for a float
        return False


def calculate(program: str, rows: dict | None = None) -> dict:
    """Execute `program`; raise ValueError on a malformed program, an unknown or empty row, or a result that is not
    a finite number or yes/no."""
    if not isinstance(program, str):
        raise ValueError("program must be a string")
    if rows is not None and not (
        isinstance(rows, dict)
        and all(
            isinstance(numbers, list)
            and all(isinstance(x, int | float) and not isinstance(x, bool) and _finite(x) for x in numbers)
            for numbers in rows.values()
        )
    ):
        raise ValueError("rows must map each row label to a list of finite numbers")
    program = program.strip()
    steps, results, position = [], [], 0
    while position < len(program):
        match = STEP.match(program, position)
        if not match:
            raise ValueError(f"Cannot parse the program at {program[position:]!r}")
        position = match.end()
        op, args = match[1], [arg.strip() for arg in match[2].split(", ")]  # the executor splits on ", "
        if len(args) != 2:
            raise ValueError(f"{op} takes two arguments, got {len(args)}")

        def value(arg):
            if arg.startswith("#"):
                index = int(arg[1:])
                if not 0 <= index < len(results) or isinstance(results[index], str):
                    raise ValueError(f"{arg} does not name an earlier numeric step")
                return results[index]
            return parse_number(arg)

        try:
            if op in ARITHMETIC:
                result = ARITHMETIC[op](value(args[0]), value(args[1]))
            elif op in TABLE:
                if args[1] != "none":
                    raise ValueError(f"{op} takes none as its second argument, got {args[1]!r}")
                if not (rows or {}).get(args[0]):
                    raise ValueError(f"{op} needs the numbers of row {args[0]!r} in rows")
                result = TABLE[op]([float(x) for x in rows[args[0]]])
            else:
                raise ValueError(f"Unknown operation {op!r}")
        except (ArithmeticError, TypeError) as exc:
            raise ValueError(f"{op} failed: {exc}") from exc
        if not isinstance(result, str) and not (isinstance(result, float | int) and math.isfinite(result)):
            raise ValueError(f"{op} gave {result!r}, not a finite number")
        results.append(result)
        steps.append(f"{match[0].removesuffix(', ')} = {result if isinstance(result, str) else round(result, 5)}")
    if not results:
        raise ValueError("Empty program")
    final = results[-1]
    return {"steps": steps, "result": final if isinstance(final, str) else round(final, 5)}


def call_calculate(arguments) -> str:
    """Run a model-issued call and return the JSON text the model reads back."""
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
        return json.dumps(calculate(**args))
    except (TypeError, ValueError) as exc:  # a bad call or argument is the model's mistake to read back
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"})
