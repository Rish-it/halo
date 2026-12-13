"""Regression tests for the v10 error classes and replay gates."""

import json
import random
import re
from collections import Counter
from itertools import product

import pytest

from finpilot import build_v10 as v10
from finpilot.fincalc import calculate
from finpilot.public_eval_calculate import REPORT_SYSTEM, _tatqa_answer


@pytest.fixture(scope="module")
def bfcl():
    return list(v10.bfcl_entries(random.Random(v10.SEED)))


def test_typed_literals():
    observed = set()
    for fn, request, args, gold in v10.typed_calls(random.Random(v10.SEED)):
        assert "Java" not in request
        assert set(args) == set(gold) == set(fn["parameters"]["required"])
        for name, value in gold.items():
            literal = args[name]
            prop = fn["parameters"]["properties"][name]
            kind = prop["type"]
            observed.add(kind)
            assert isinstance(literal, str)
            if kind == "long":
                assert literal == f"{value}L"
            elif kind == "float":
                assert literal == f"{value}f"
            elif kind == "ArrayList":
                suffix = "L" if prop["items"]["type"] == "long" else ""
                assert re.fullmatch(r"new ArrayList<>\(Arrays.asList\(.+\)\)", literal)
                assert re.findall(r"\d+L?", literal) == [str(n) + suffix for n in value]
            elif kind == "HashMap":
                assert literal.startswith("new HashMap<String, String>() {{")
                assert dict(re.findall(r'put\("(\w+)", "(\w+)"\);', literal)) == value
            elif kind == "Array":
                assert literal == "new String[]{" + ", ".join(value) + "}"
            elif kind == "String":
                assert literal == value
            else:
                assert json.loads(literal) == value
    assert observed >= {"long", "ArrayList", "HashMap", "Array", "boolean", "array", "Boolean"}


def test_protocol_and_choice_pairs(bfcl):
    negatives = {}
    for entry in bfcl:
        system, user, assistant = entry.row["messages"]
        names = {f["name"] for f in json.loads(system["content"].split("Tool declarations:\n")[1])}
        calls = json.loads(assistant["content"])
        assert entry.row["tools"] == [] and "<|" not in assistant["content"]
        assert all(set(call) <= names for call in calls)
        if entry.slice == "irrelevance":
            assert assistant["content"] == "[]"
            negatives[user["content"]] = names
        else:
            assert calls
            if entry.slice == "false_empty":
                assert len(calls) == 1 and not negatives[user["content"]].intersection(calls[0])
            if entry.slice == "calculate_name":
                assert next(iter(calls[0])).startswith("calculate_")
            if entry.slice == "cartesian":
                left, right = re.findall(r"in ([\w, ]+?)(?:, get|\.)", user["content"])
                expected = set(product(left.split(", "), right.split(", ")))
                actual = [tuple(next(iter(call.values())).values()) for call in calls]
                assert len(expected) == len(actual) >= 4 and set(actual) == expected


def test_system_declaration_collision(bfcl):
    row = bfcl[0].row
    with pytest.raises(ValueError, match="function name"):
        v10.check_names([row], {"ProofDesk.release"})


def test_gates(bfcl):
    rows = [e.row for e in bfcl]
    floors = v10.shares(rows)
    assert v10.validate_mix(rows, floors, 48, 770, 8191) == floors
    for count, packed, longest in [(49, 770, 8191), (48, 769, 8191), (48, 770, 8192)]:
        with pytest.raises(ValueError):
            v10.validate_mix(rows, floors, count, packed, longest)
    for group in floors:
        for metric in floors[group]:
            bad = v10.shares(rows)
            bad[group][metric] += 1e-9
            with pytest.raises(ValueError, match="below v7"):
                v10.validate_mix(rows, bad, 48, 770, 8191)
    with pytest.raises(ValueError, match="Banned"):
        v10.validate_mix([*rows, {"prompt": "BETTER FOR YOU"}], floors, 48, 770, 8191)


def test_report_answers(monkeypatch, bfcl):
    # Isolate render checks from the offline scorer assets. The CLI requires the real pinned scorers.
    monkeypatch.setattr(v10, "score_finance", lambda *args: {"correct": True})
    monkeypatch.setattr(v10, "score_calculate", lambda *args: {"correct": True})
    monkeypatch.setattr(v10.v9, "validate_program_row", lambda *args: None)
    p = v10.v9._load_pipeline()
    entries = list(v10.finance_entries(random.Random(100), p, {"tatqa": None, "finqa": None}))
    assert Counter(e.slice for e in bfcl + entries) == v10.TARGETS
    scales = set()
    for e in entries:
        system, user, *middle, answer = e.row["messages"]
        text = answer["content"]
        assert "The report gives" not in text and "The answer is" not in text
        if system["content"] != REPORT_SYSTEM:
            assert not e.row["tools"] and not middle
            data = json.loads(text)
            if e.slice == "scale":
                assert set(data) == {"answer", "scale"} and data["scale"] in ("thousand", "million", "percent")
            else:
                assert e.slice == "finqa" and calculate(data["program"])["result"] is not None
            continue
        if e.slice == "span":
            assert text in user["content"].split("Question:")[0]
        if e.slice == "scale":
            scale = _tatqa_answer(text)["scale"]
            assert scale in ("thousand", "million", "percent")
            scales.add(scale)
        if middle:
            call, tool = middle
            result = calculate(**call["tool_calls"][0]["function"]["arguments"])["result"]
            assert result == json.loads(tool["content"])["result"]
            assert float(_tatqa_answer(text)["answer"][0]) == result
            if e.slice == "finqa":
                assert float(text) == result
                if "percentage" in user["content"]:
                    x, y = map(int, user["content"].split("\n\nQuestion:")[0].split(" | ")[-2:])
                    assert result == round((y - x) / x, 5)
    assert scales == {"thousand", "million", "percent"}
