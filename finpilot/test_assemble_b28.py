"""Tests for the B28 shard assembly gate and selection (synthetic rows only)."""

import json

import fintools
from assemble_b28 import Corpus, gen_call_key, replay_row, row_passes_replay, select
from verify_distill import _match_calls, _same


def tool_row(content, name="emi", args=None, final="Your EMI is 100."):
    args = args or {"principal": 120000, "annual_rate_pct": 12, "tenure_months": 12}
    return {
        "messages": [
            {"role": "user", "content": "EMI on 120000 for 12 months at 12 percent?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_0", "type": "function", "function": {"name": name, "arguments": args}}]},
            {"role": "tool", "tool_call_id": "call_0", "name": name, "content": content},
            {"role": "assistant", "content": final},
        ],
        "tools": [{"type": "function", "function": {"name": name, "description": "x", "parameters": {"type": "object"}}}],
        "reasoning_effort": "none",
    }


def recorded_row():
    args = {"principal": 120000, "annual_rate_pct": 12, "tenure_months": 12}
    return tool_row(fintools.call_tool("emi", args, tools=fintools.ALL_TOOLS))


def test_same_bool_argument_matches_by_identity():
    assert _same(False, False, [])
    assert _same(True, True, [])
    assert not _same(False, True, [])
    assert not _same(True, False, [])
    assert not _same(0, False, [])
    assert not _same(1, True, [])


def test_match_calls_income_tax_bool_default_passes_and_mismatch_fails():
    made = [("income_tax", {"gross_salary": 1000000}, {})]
    expected = [{"name": "income_tax", "args": {"gross_salary": 1000000}}]
    assert _match_calls(list(made), expected, []) is None
    wrong = [{"name": "income_tax", "args": {"gross_salary": 1000000, "include_surcharge": True}}]
    assert _match_calls(list(made), wrong, []) == "missing_or_wrong_call:income_tax"
    explicit = [("income_tax", {"gross_salary": 1000000, "include_surcharge": True}, {})]
    assert _match_calls(list(explicit), wrong, []) is None


def test_replay_accepts_exact_and_rejects_tampered():
    row = recorded_row()
    assert row_passes_replay(row)
    tampered = json.loads(json.dumps(row))
    tampered["messages"][2]["content"] = tampered["messages"][2]["content"]+ "x"
    assert not row_passes_replay(tampered)
    assert replay_row(row)["bytes_exact"] == 1


def test_replay_rejects_undeclared_tool():
    row = recorded_row()
    row["tools"] = []
    assert not row_passes_replay(row)


def test_call_key_binds_defaults():
    a = gen_call_key("emi", {"principal": 1, "annual_rate_pct": 2, "tenure_months": 3})
    b = gen_call_key("emi", {"principal": 1, "annual_rate_pct": 2, "tenure_months": 3, "currency": "INR"})
    assert a == b
    assert a != gen_call_key("emi", {"principal": 2, "annual_rate_pct": 2, "tenure_months": 3})


def test_corpus_hits_masked_text_call_and_jaccard():
    c = Corpus("t")
    c.add_item({"id": "h1", "turns": [{"user": "Tax on salary 500000 in Delhi please compute now",
                                      "calls": [{"name": "income_tax", "args": {"gross_salary": 500000}}]}]})
    same_masked = ["Tax on salary 999999 in Delhi please compute now"]
    assert c.hit(same_masked, set()) == "masked_text"
    key = gen_call_key("income_tax", {"gross_salary": 500000})
    assert c.hit(["totally different words here now friend"], {key}) == "exact_call"
    near = ["Tax on salary 999999 in Delhi please compute it today friend"]
    assert c.hit(near, set()) in (None, "jaccard>=0.3")
    assert c.hit(["far away unrelated question about cooking pasta tonight"], set()) is None
    assert c.hit(["x y z w q"], set(), item_id="h1") == "shared_id"


def test_select_prefers_pro_then_qwen_and_second_from_other_teacher():
    def cand(prompt, teacher, sample):
        return {"prompt_id": prompt, "teacher": teacher, "sample": sample, "row": {}}

    pool = [
        cand("p1", "deepseek", 0), cand("p1", "qwen", 1), cand("p1", "deepseek_pro", 0),
        cand("p1", "qwen", 0), cand("p2", "deepseek", 1), cand("p2", "deepseek", 0),
    ]
    kept = select(pool)
    got = [(c["prompt_id"], c["teacher"], c["sample"]) for c in kept]
    assert got == [("p1", "deepseek_pro", 0), ("p1", "qwen", 0),
                   ("p2", "deepseek", 0), ("p2", "deepseek", 1)]
