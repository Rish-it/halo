"""Checks gen_abstain's rows: family counts, declared tools, clarifications, and overlap with held-out phrasing.

Run: python3 -m unittest test_gen_abstain -v
"""

import copy
import hashlib
import json
import random
import re
import string
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

import gen_abstain as ga
import gen_data as g

# B21's 60 regression prompts, lowercased, whitespace-collapsed and digit-masked, as truncated SHA-256: the prompts
# themselves stay out of this repository's training side.
B21_PROMPT_HASHES = frozenset({
    '0a8fe7c4e4c3b830', '1317db36d543c04e', '13e367d02bd0cf3a', '13f59dad69bb5604', '1b160c61abc1fad0',
    '1e3c22265a0dabba', '251f9a89649410a5', '2690bdc5f7ee2a2a', '2fbdb38989536ae0', '33521d47094c22c9',
    '39699c023114da1a', '3c0ca48582c1a82f', '3d1501f9d005119c', '3d45cab73a529d31', '3d4d645ad794bcb0',
    '3e07d4bf66e80118', '47360c809fe6c642', '473827052c6c654d', '4ce05dfe7af45a22', '4f56301b35dd906d',
    '553bfddcb454f6c1', '65ff127b581c3b47', '693a62ef4d8993b4', '6d04690f28db10c9', '75b90ba578debde9',
    '75fb4bc27f8073b6', '765067f25084e4d6', '78da8470bac85674', '7918494760cbb2fa', '7a8507dc777070d7',
    '7ae89c1446af9361', '7be2556d53a7ac69', '8157377028e86c6f', '8433532e48a46f4e', '8445bd76739baa22',
    '85212d0dc3650f6e', '957fcf0ebbc987b7', '99b58c3f10b1bd4f', '9b9360091efd1063', '9cdbbcae774db8e4',
    '9df46deeedead487', '9e178448e7cd7e5d', '9e7e6e2323d954b3', 'a95336e16331deb1', 'b2db1b4218244ed6',
    'b6fde48122f6cb0f', 'bb5081ce9a801746', 'bc6f5166c9b88b63', 'c866dba2d567714b', 'cb4f18f27b9a3e85',
    'ccce6d5088945b31', 'd3ea78b4bcf55413', 'd8fe596e7558e163', 'dd6012889f4e8cc1', 'dee8c630d15694dc',
    'e1033a220be7b21f', 'e17a8d506a615640', 'e48289069d1b3f41', 'f71b9cce09f72f0d', 'fad6882b08b0e328',
})
B21_BFCL_TOOLS = {"determine_body_mass_index", "prime_numbers_in_range", "calculate_velocity", "calculate_boiling_point",
                  "plant_biomass", "compress_file", "probability.coin_toss_heads", "detect_forgery",
                  "soil_analysis.analyze_soil_type", "get_element_properties", "instrument_rental_prices",
                  "music_composer.composition_info"}


def _b21_key(text: str) -> str:
    return hashlib.sha256(" ".join(re.sub(r"\d+", "0", text.lower()).split()).encode()).hexdigest()[:16]


def _grams(text: str) -> frozenset:
    words = ga.masked_wording(text).split()
    return frozenset(zip(*(words[k:] for k in range(5)), strict=False))


def _users(row: dict) -> list[str]:
    return [m["content"] for m in row["messages"] if m["role"] == "user"]


def _calls(row: dict) -> list[dict]:
    return [c["function"] for m in row["messages"] for c in m.get("tool_calls") or []]


def _held_out_user_turns() -> set[str]:
    """User turns from every held-out template: 3,000 eval-style items cover each template many times."""
    rng, turns = random.Random(3), set(g.HELD_OUT_FOLLOWUP.values())
    for _ in range(3_000):
        item = g.make_item(rng, held_out=True)
        if item:
            turns.update(t["user"] for t in item[2])
    return turns


class Rows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = ga.build_rows()
        cls.abstain, cls.clarify, cls.call = cls.rows[:300], cls.rows[300:400], cls.rows[400:]

    def test_family_counts_and_schema(self):
        self.assertEqual(len(self.rows), 500)
        self.assertFalse(any(_calls(r) for r in self.abstain + self.clarify))
        self.assertTrue(all(_calls(r) for r in self.call))
        for row in self.rows:
            self.assertEqual(row.keys(), {"messages", "tools", "reasoning_effort"})
            self.assertEqual(row["reasoning_effort"], "none")
            self.assertTrue(all(isinstance(c["arguments"], dict) for c in _calls(row)))

    def test_build_is_deterministic_and_prompts_are_unique(self):
        self.assertEqual(ga.build_rows(), self.rows)
        prompts = [_users(r)[0] for r in self.rows]
        self.assertEqual(len(prompts), len(set(prompts)))

    def test_declared_tools_vary_and_mix_ours_with_distractors(self):
        ours = {s["function"]["name"] for s in g.TOOL_SCHEMAS}
        sets = [frozenset(s["function"]["name"] for s in r["tools"]) for r in self.abstain]
        self.assertGreater(len(set(sets)), 250)
        self.assertTrue(any(not s & ours for s in sets), "some rows declare only distractors")
        self.assertTrue(any(s >= ours for s in sets), "some rows declare all nine calculators")
        self.assertTrue(any(s & ours and s - ours for s in sets), "some rows mix both")
        self.assertTrue(all(s >= ours for s in sets[:len(ga.CHAT)]), "chat replies describe every calculator")
        self.assertEqual(B21_BFCL_TOOLS & {s["function"]["name"] for s in ga.DISTRACTOR_SCHEMAS}, set())

    def test_clarifications_ask_one_question_for_a_required_number(self):
        for name, _, missing, prompt, _ in ga.CLARIFY:
            fields = {f for _, f, _, _ in string.Formatter().parse(prompt) if f}
            fields |= {"tenure_months"} if "tenure_years" in fields else set()
            self.assertEqual(set(g.TOOL_PARAMETERS[name]["required"]) - fields, {missing}, prompt)
        for row in self.clarify:
            reply = row["messages"][-1]["content"]
            self.assertEqual(reply.count("?"), 1, reply)
            self.assertTrue(reply.endswith("?"), reply)
            self.assertEqual(g.question_amounts(reply), [])

    def test_no_user_turn_repeats_held_out_phrasing_or_b21(self):
        held = _held_out_user_turns()
        held_masked = {ga.masked_wording(t) for t in held}
        held_grams = list({_grams(t) for t in held})
        for row in self.rows:
            for text in _users(row):
                self.assertNotIn(ga.masked_wording(text), held_masked)
                self.assertNotIn(_b21_key(text), B21_PROMPT_HASHES)
                grams = _grams(text)
                best = max((len(grams & h) / len(grams | h) for h in held_grams if grams | h), default=0.0)
                self.assertLess(best, 0.5, text)


    def test_excluded_calculations_are_redrawn(self):
        keys = set().union(*(ga.scored_calculations(c["name"], c["arguments"]) for r in self.call[:5] for c in _calls(r)))
        rows = ga.build_rows(exclude_calls=frozenset(keys))
        redrawn = set().union(*(ga.scored_calculations(c["name"], c["arguments"]) for r in rows[400:] for c in _calls(r)))
        self.assertFalse(keys & redrawn)
        self.assertEqual(rows[:300], self.rows[:300])

    def test_a_regime_comparison_reveals_each_regime_after_caps(self):
        compare = ga.scored_calculations("income_tax", {"gross_salary": 1_700_000, "deductions_80c": 200_000})
        new = ga.scored_calculations("income_tax", {"gross_salary": 1_700_000, "regime": "new",
                                                     "deductions_80d": 25_000})
        capped_old = ga.scored_calculations("income_tax", {"gross_salary": 1_700_000, "regime": "old",
                                                            "deductions_80c": 150_000})
        other_old = ga.scored_calculations("income_tax", {"gross_salary": 1_700_000, "regime": "old"})
        self.assertEqual(len(compare), 2)
        self.assertLess(new, compare)
        self.assertLess(capped_old, compare)
        self.assertFalse(other_old & compare)

    def test_averages_are_exact(self):
        for row in self.abstain:
            prompt, reply = _users(row)[0], row["messages"][-1]["content"]
            if prompt.startswith("My test scores are "):
                scores = [int(x) for x in re.findall(r"\d+", prompt)]
                self.assertGreaterEqual(len(scores), 3)
                self.assertEqual(Decimal(reply.removeprefix("Your average is ").rstrip(".")),
                                 Decimal(sum(scores)) / len(scores))

    def test_every_family_has_rows_with_and_without_a_system_prompt(self):
        for family in (self.abstain[len(ga.CHAT):], self.clarify, self.call):  # chat rows keep FinPilot's prompt
            share = sum(r["messages"][0]["role"] == "user" for r in family) / len(family)
            self.assertTrue(0.2 < share < 0.5, share)

    def test_cli_rejects_an_empty_held_out_file_and_held_out_wording(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty, out = Path(tmp) / "empty.jsonl", Path(tmp) / "out.jsonl"
            empty.write_text("")
            run = subprocess.run([sys.executable, "gen_abstain.py", "--held-out", str(empty), "--out", str(out)],
                                 cwd=Path(__file__).parent, capture_output=True, text=True)
            self.assertIn("holds no calculations", run.stderr)
            held = Path(tmp) / "held.jsonl"
            turn = {"user": "  hi!  ", "args": {"gross_salary": 1, "regime": "new"}}
            held.write_text(json.dumps({"tool": "income_tax", "turns": [turn]}) + "\n")
            run = subprocess.run([sys.executable, "gen_abstain.py", "--held-out", str(held), "--out", str(out)],
                                 cwd=Path(__file__).parent, capture_output=True, text=True)
            self.assertIn("repeat held-out wording", run.stderr)
            self.assertFalse(out.exists())


class Validation(unittest.TestCase):
    def setUp(self):
        rows = ga.build_rows(seed=7, n_abstain=len(ga.CHAT + ga.GENERAL_KNOWLEDGE + ga.TASKS), n_clarify=1, n_call=1)
        self.reply, self.call = rows[0], rows[-1]

    def test_rejects_a_call_to_an_undeclared_tool(self):
        row = copy.deepcopy(self.call)
        name = _calls(row)[0]["name"]
        row["tools"] = [s for s in row["tools"] if s["function"]["name"] != name]
        with self.assertRaisesRegex(ValueError, "undeclared"):
            ga.validate_row(row)

    def test_rejects_an_amount_in_a_reply_without_a_call(self):
        row = copy.deepcopy(self.reply)
        row["messages"][-1]["content"] += " It costs about ₹12,40,000."
        with self.assertRaisesRegex(ValueError, "no amount"):
            ga.validate_row(row)

    def test_rejects_a_property_field_staging_drops(self):
        row = copy.deepcopy(self.reply)
        row["tools"] = [copy.deepcopy(ga.DISTRACTOR_SCHEMAS[4])]
        row["tools"][0]["function"]["parameters"]["properties"]["minutes"]["minimum"] = 1
        with self.assertRaisesRegex(ValueError, "property fields"):
            ga.validate_row(row)

    def test_rejects_a_row_without_declared_tools(self):
        row = copy.deepcopy(self.reply)
        row["tools"] = []
        with self.assertRaisesRegex(ValueError, "declared tool"):
            ga.validate_row(row)


if __name__ == "__main__":
    unittest.main()
