"""Vendored re-verification for the B28 shard assembly gate.

Copied from ``gen_distill.py`` in the B28 sampling inputs (verify_sample and its
helpers, lines for _NUMBER through verify_sample) so the assembly gate does not
depend on the inputs folder at runtime. One deliberate fix: ``_same`` matches a
boolean expectation by identity before the numeric branch, because
``type(False) is bool`` never satisfies ``type(actual) in (int, float)`` and the
B36b ``income_tax(include_surcharge: bool = False)`` default therefore failed
every income_tax call.
"""

from __future__ import annotations

import inspect
import json
import math
import re
from decimal import Decimal

from fintools import ALL_TOOLS
from gen_data import validate_tool_arguments
from jurisdiction import validate_jurisdiction

MAX_ANSWER_WORDS = {"call": 160, "chain": 200, "abstain": 140, "ask": 70}
HELPER_TOOLS = frozenset({"parse_money", "format_money", "round_money"})
SYSTEM = (
    "You are FinPilot, an educational finance assistant for personal tax, corporate finance, accounting, banking "
    "and credit, investments and fixed income. Use the declared tools for every calculation and answer from their "
    "results. Copy amounts into tool calls exactly. If a required number is missing, ask one short question. If no "
    "declared tool fits, answer briefly without calling one. You give general education, not financial advice."
)

_NUMBER = re.compile(
    r"(?<![\w.,])(?P<neg>[-−])?\s?(?P<cur>₹|Rs\.?\s?|INR\s|USD\s|GBP\s|EUR\s|[$£€])?(?P<neg2>[-−])?"
    r"(?P<num>\d(?:[\d,.]*\d)?)(?P<scale>\s?(?:lakhs?|crores?|Cr|cr|L|k|K|M|mn|million|billion|bn)(?![A-Za-z]))?"
    r"(?P<pct>\s?%)?(?P<times>x|×)?(?![A-Za-z\d]|[.,]\d)"
)
_SCALE = {
    "lakh": 5,
    "lakhs": 5,
    "l": 5,
    "crore": 7,
    "crores": 7,
    "cr": 7,
    "k": 3,
    "m": 6,
    "mn": 6,
    "million": 6,
    "billion": 9,
    "bn": 9,
}
_LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s")
_NEGATIVE_CONTEXT = re.compile(
    r"negative|loss|shortfall|deficit|outflow|minus|below|declin|decreas|drop|fall|fell|repay|withdraw|pay", re.I
)


def _value(match: re.Match, currency: str) -> tuple[Decimal, Decimal]:
    """The number a matched token means, and half a unit of its last written digit at that scale."""
    raw = match["num"]
    dots, commas = raw.count("."), raw.count(",")
    if dots and commas:
        point = "." if raw.rfind(".") > raw.rfind(",") else ","
    elif commas == 1 and currency == "EUR" and len(raw.split(",")[1]) != 3:
        point = ","
    elif dots == 1:
        point = "."
    else:
        point = None
    separator = {".": ",", ",": "."}.get(point, "," if commas else ".")
    whole, _, fraction = raw.partition(point) if point else (raw, "", "")
    groups = whole.split(separator)
    if len(groups) > 1 and not _valid_grouping(groups, currency):
        raise ValueError(f"{raw!r} is grouped wrongly for {currency}")
    scale = _SCALE.get((match["scale"] or "").strip().lower(), 0)
    number = Decimal("".join(groups) + (f".{fraction}" if fraction else "")).scaleb(scale)
    if match["neg"] or match["neg2"]:
        number = -number
    return number, Decimal(5).scaleb(scale - len(fraction) - 1)


def _valid_grouping(groups: list[str], currency: str) -> bool:
    if not 1 <= len(groups[0]) <= 3 or len(groups[-1]) != 3:
        return False
    middle = {len(group) for group in groups[1:-1]}
    if currency == "INR":
        return middle <= {2} and len(groups[0]) <= 2
    return middle <= {3}


def numbers_in(text: str, currency: str, strict: bool = True) -> list[tuple[Decimal, Decimal, int]]:
    """Each number written in text: value, display tolerance and start offset. List markers are skipped. A number
    grouped wrongly for the currency raises when strict and is skipped otherwise."""
    text = _LIST_MARKER.sub(lambda m: " " * len(m[0]), text)
    out = []
    for match in _NUMBER.finditer(text):
        try:
            out.append((*_value(match, currency), match.start()))
        except ValueError:
            if strict:
                raise
    return out


def _leaves(value, text: bool = True) -> list[Decimal]:
    """Every number in a tool's arguments or result; with text, also the numbers its strings write."""
    if isinstance(value, bool):
        return []
    if isinstance(value, int | float):
        return [Decimal(str(value))] if math.isfinite(value) else []
    if isinstance(value, dict):
        return [leaf for item in value.values() for leaf in _leaves(item, text)]
    if isinstance(value, list):
        return [leaf for item in value for leaf in _leaves(item, text)]
    if isinstance(value, str) and text:
        return [number for number, _, _ in numbers_in(value, "USD", strict=False)]
    return []


def _bound(name: str, args: dict) -> dict:
    """Arguments with the calculator's defaults filled in; a missing required argument stays missing."""
    bound = inspect.signature(ALL_TOOLS[name]).bind_partial(**args)
    bound.apply_defaults()
    return dict(bound.arguments)


def _same(actual, expected, outputs) -> bool:
    if isinstance(expected, bool):
        return actual is expected
    if isinstance(expected, dict) and "$ref" in expected:
        call, key = expected["$ref"]
        target = outputs[call][key]
        # A chained value may be rounded to two or more decimal places on the way into the next call.
        return type(actual) in (int, float) and abs(actual - target) <= 0.005 + 1e-9 * abs(target)
    if expected is None:
        return actual is None
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_same(a, e, outputs) for a, e in zip(actual, expected, strict=True))
        )
    if isinstance(expected, str):
        return isinstance(actual, str) and actual.strip().casefold() == expected.casefold()
    return type(actual) in (int, float) and Decimal(str(actual)) == Decimal(str(expected))


def _match_calls(made: list[tuple[str, dict, dict]], expected: list[dict], outputs: list[dict]) -> str | None:
    """Pair every expected call with one made call; refs read the outputs of calls already paired."""
    pending = list(made)
    for spec in expected:
        literal = {k: v for k, v in spec["args"].items() if not (isinstance(v, dict) and "$ref" in v)}
        wanted = {**_bound(spec["name"], literal), **spec["args"]}
        found = next(
            (
                i
                for i, (name, args, _) in enumerate(pending)
                if name == spec["name"]
                and _bound(name, args).keys() == wanted.keys()
                and all(_same(_bound(name, args)[k], v, outputs) for k, v in wanted.items())
            ),
            None,
        )
        if found is None:
            return f"missing_or_wrong_call:{spec['name']}"
        outputs.append(pending.pop(found)[2])
    if pending:
        return f"extra_call:{pending[0][0]}"
    return None


def _check_answer(
    text: str, kind: str, currency: str, allowed: list[Decimal], results: list[Decimal], missing: str | None = None
) -> str | None:
    if not text:
        return "empty_answer"
    if len(text.split()) > MAX_ANSWER_WORDS[kind]:
        return "answer_too_long"
    try:
        found = numbers_in(text, currency)
    except ValueError:
        return "wrong_digit_grouping"
    for number, tolerance, start in found:
        if any(abs(number - value) <= tolerance for value in allowed):
            continue
        negative_match = any(value < 0 and abs(number + value) <= tolerance for value in allowed)
        if negative_match and _NEGATIVE_CONTEXT.search(text[max(0, start - 40) : start]):
            continue
        return f"unsupported_number:{number}"
    if (
        kind in ("call", "chain")
        and results
        and not any(abs(abs(number) - abs(value)) <= tolerance for number, tolerance, _ in found for value in results)
    ):
        return "answer_omits_result"
    # A clarification counts by intent: it requests or states the missing field, in at most one question.
    if kind == "ask" and (text.count("?") > 1 or not re.search(missing, text, re.IGNORECASE)):
        return "clarification_misses_field"
    return None


def verify_sample(prompt: dict, sample: dict) -> tuple[dict | None, str | None]:
    """Return the training row for a passing sample, or the first reason it fails."""
    if sample["failure"]:
        return None, sample["failure"]
    messages = sample["messages"]
    currency = prompt["currency"]
    described = [n for schema in prompt["tools"] for n in _leaves(schema["function"]["description"])]
    user_numbers = [n for turn in prompt["turns"] for n, _, _ in numbers_in(turn["user"], currency)]
    turn_ends = [i for i, m in enumerate(messages) if m["role"] == "user"][1:] + [len(messages)]
    start, outputs, allowed = 0, [], [*described, *user_numbers]
    for turn, end in zip(prompt["turns"], turn_ends, strict=True):
        span = messages[start:end]
        start = end
        if not span or span[0]["role"] != "user" or span[-1]["role"] != "assistant" or span[-1].get("tool_calls"):
            return None, "incomplete_turn"
        made = []
        for message in span:
            for call in message.get("tool_calls") or []:
                name, args = call["function"]["name"], call["function"]["arguments"]
                try:
                    validate_tool_arguments(name, args)
                except (KeyError, ValueError):
                    return None, f"invalid_schema:{name}"
                result = next(
                    json.loads(m["content"]) for m in span if m["role"] == "tool" and m["tool_call_id"] == call["id"]
                )
                if "error" in result or result != ALL_TOOLS[name](**args):
                    return None, f"tool_error:{name}"
                made.append((name, args, result))
        if turn["reply"] != "answer" and made:
            return None, f"called_tool_on_{turn['reply']}"
        expected_names = {call["name"] for call in turn["calls"]}
        core = [m for m in made if m[0] not in HELPER_TOOLS - expected_names]
        if failure := _match_calls(core, turn["calls"], outputs):
            return None, failure
        for _, args, result in made:
            allowed += _leaves(args) + _leaves(result)
        results = [leaf for _, _, result in core for leaf in _leaves(result, text=False)]
        kind = turn["reply"] if turn["reply"] != "answer" else prompt["kind"]
        if failure := _check_answer(span[-1]["content"], kind, currency, allowed, results, turn.get("missing")):
            return None, failure
    row = {
        "messages": ([{"role": "system", "content": SYSTEM}] if prompt["system"] else []) + messages,
        "tools": prompt["tools"],
        "reasoning_effort": "none",
    }
    try:
        validate_jurisdiction(row)
    except ValueError:
        return None, "jurisdiction"
    return row, None
