"""Regression tests for v6 response formats and finance scorer compatibility."""

import json
import unittest

import build_v6 as b
import gen_nocall

from finpilot.public_eval import _bfcl_prediction, _json_reply
from finpilot.public_eval_calculate import _answer_text, _numeric_answer, _tatqa_answer


def bfcl_row(content, *, system="json_list", calls=None):
    messages = [{"role": "user", "content": "What is the bond yield?"}]
    if system_text := gen_nocall.SYSTEMS[system]:
        messages.insert(0, {"role": "system", "content": system_text})
    if calls:
        messages.append({"role": "assistant", "content": "", "tool_calls": calls})
        messages.append({"role": "tool", "tool_call_id": "call_0", "name": "bond_yield", "content": "{}"})
    messages.append({"role": "assistant", "content": content})
    return {
        "messages": messages,
        "tools": [{"type": "function", "function": {"name": "bond_yield", "parameters": {}}}],
        "reasoning_effort": "none",
    }


def call(name="bond_yield", arguments=None):
    return {"id": "call_0", "type": "function", "function": {"name": name, "arguments": arguments or {"price": 9}}}


class BfclRenderTests(unittest.TestCase):
    def test_json_list_no_call_prose_becomes_empty_json_array(self):
        row = bfcl_row("No declared tool can work out a bond's yield, so a bond yield calculator is needed.")
        self.assertEqual(b.fix_bfcl_row(row), 1)
        self.assertEqual(row["messages"][-1]["content"], "[]")
        self.assertEqual(b.fix_bfcl_row(row), 0)

    def test_native_call_and_prose_keep_their_original_bytes(self):
        for system in ("generic", "none", "common_inr"):
            for calls in (None, [call()]):
                with self.subTest(system=system, has_call=bool(calls)):
                    row = bfcl_row(
                        "The result is 5." if calls else "No declared tool fits.", system=system, calls=calls
                    )
                    original = json.dumps(row, ensure_ascii=False)
                    self.assertEqual(b.fix_bfcl_row(row), 0)
                    self.assertEqual(json.dumps(row, ensure_ascii=False), original)

    def test_json_list_native_call_becomes_json_list(self):
        row = bfcl_row("The result is 5.", calls=[call()])
        self.assertEqual(b.fix_bfcl_row(row), 1)
        self.assertEqual(
            row["messages"],
            [
                row["messages"][0],
                row["messages"][1],
                {"role": "assistant", "content": '[{"name": "bond_yield", "arguments": {"price": 9}}]'},
            ],
        )
        reply = {"finish_reason": "stop", "reply": row["messages"][-1]["content"]}
        self.assertEqual(_bfcl_prediction(reply), [{"bond_yield": {"price": 9}}])
        self.assertEqual(b.fix_bfcl_row(row), 0)

    def test_json_list_forms_pass_unchanged(self):
        self.assertEqual(b.fix_bfcl_row(bfcl_row("[]")), 0)
        row = bfcl_row('[{"name": "bond_yield", "arguments": {"price": 9}}]')
        self.assertEqual(b.fix_bfcl_row(row), 0)


class TatqaRenderTests(unittest.TestCase):
    def arithmetic_row(self, content):
        return {
            "messages": [
                {"role": "system", "content": "report"},
                {"role": "user", "content": "Question: total?"},
                {"role": "assistant", "content": "", "tool_calls": [call("calculate", {"program": "add(1, 2)"})]},
                {"role": "tool", "tool_call_id": "call_0", "name": "calculate", "content": '{"result": 3.0}'},
                {"role": "assistant", "content": content},
            ],
            "tools": [],
            "reasoning_effort": "none",
        }

    def test_arithmetic_rewrites_round_trip_to_gold(self):
        for scale, suffix in (
            ("thousand", " thousand"),
            ("million", " million"),
            ("billion", " billion"),
            ("percent", "%"),
        ):
            with self.subTest(scale=scale):
                question = {"answer_type": "arithmetic", "scale": scale, "answer": 3}
                row = self.arithmetic_row("The answer is 3.")
                self.assertEqual(b.fix_tatqa_row(row, question), 1)
                content = row["messages"][-1]["content"]
                self.assertEqual(content, f"The answer is 3{suffix}.")
                self.assertEqual(_tatqa_answer(_answer_text(content)), {"answer": ["3"], "scale": scale})
                self.assertEqual(b.fix_tatqa_row(row, question), 0)

    def test_direct_span_is_unchanged(self):
        question = {"answer_type": "span", "scale": "thousand", "answer": ["$ 339,096"]}
        row = {"messages": [{"role": "assistant", "content": "$ 339,096"}], "tools": [], "reasoning_effort": "none"}
        original = json.dumps(row)
        self.assertEqual(b.fix_tatqa_row(row, question), 0)
        self.assertEqual(json.dumps(row), original)

    def test_arithmetic_rewrite_rejects_tool_result_that_disagrees_with_gold(self):
        question = {"answer_type": "arithmetic", "scale": "percent", "answer": 1}
        row = self.arithmetic_row("The answer is 3.")
        with self.assertRaisesRegex(ValueError, "does not round-trip to gold"):
            b.fix_tatqa_row(row, question)
        self.assertEqual(row["messages"][-1]["content"], "The answer is 3.")

    def test_scaled_answer_json(self):
        question = {"answer_type": "span", "scale": "million", "answer": ["24.6"]}
        row = {
            "messages": [{"role": "assistant", "content": '{"answer": "24.6", "scale": ""}'}],
            "tools": [],
            "reasoning_effort": "none",
        }
        self.assertEqual(b.fix_scaled_row(row, question), 1)
        self.assertEqual(_json_reply(row["messages"][-1]["content"]), {"answer": ["24.6"], "scale": "million"})
        self.assertEqual(b.fix_scaled_row(row, question), 0)


class CalculateRenderTests(unittest.TestCase):
    def test_wrong_final_is_rewritten_to_scorer_form(self):
        row = {
            "messages": [
                {"role": "system", "content": "report"},
                {"role": "user", "content": "Report excerpts:\nTable:\nx\n\nQuestion: what is the change?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [call("calculate", {"program": "subtract(5, 3)"})],
                },
                {"role": "tool", "tool_call_id": "call_0", "name": "calculate", "content": '{"result": 2.0}'},
                {"role": "assistant", "content": "It went up by two."},
            ],
            "tools": [],
            "reasoning_effort": "none",
        }
        self.assertEqual(b.fix_calculate_row(row), 1)
        content = row["messages"][-1]["content"]
        self.assertEqual(content, "The answer is 2.")
        self.assertEqual(_numeric_answer(_answer_text(content)), (2, False))
        self.assertEqual(b.fix_calculate_row(row), 0)


if __name__ == "__main__":
    unittest.main()
