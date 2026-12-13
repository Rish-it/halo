"""Unit tests for department golden candidate generation, overlap guards, and jurisdiction checks."""

import json
import re
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .eval_agent import _arguments_valid
    from .fintools import ALL_TOOLS, call_tool
    from .gen_dept_eval import (
        DEPARTMENTS,
        SEC_EDGAR_FACTS,
        build_department_items,
        build_stratified_slice,
        compute_overlap_report,
        generate_all,
    )
else:
    from eval_agent import _arguments_valid
    from fintools import ALL_TOOLS, call_tool
    from gen_dept_eval import (
        DEPARTMENTS,
        SEC_EDGAR_FACTS,
        build_department_items,
        build_stratified_slice,
        compute_overlap_report,
        generate_all,
    )


class DeptCandidateGenTests(unittest.TestCase):
    def test_six_departments_counts_tools_and_gold_recompute(self):
        by_dept = {}
        for dept in DEPARTMENTS:
            items = build_department_items(dept)
            by_dept[dept] = items
            self.assertEqual(len(items), 40, dept)
            calls = [x for x in items if x["kind"] == "call"]
            abstains = [x for x in items if x["kind"] == "abstain"]
            asks = [x for x in items if x["kind"] == "ask"]
            self.assertEqual((len(calls), len(abstains), len(asks)), (28, 8, 4), dept)
            self.assertGreaterEqual(sum(len(x["turns"]) > 1 for x in calls), 6, dept)
            self.assertGreaterEqual(sum(bool(x["near_miss"]) for x in calls), 5, dept)

            for item in items:
                declared = {s["function"]["name"] for s in item["tools"]}
                self.assertGreaterEqual(len(declared), 3)
                for turn in item["turns"]:
                    if turn["expected_action"] == "call":
                        t_name = turn["tool"]
                        self.assertIn(t_name, declared)
                        self.assertTrue(_arguments_valid(t_name, turn["args"], schemas=item["tools"]))
                        out = json.loads(call_tool(t_name, turn["args"], tools=ALL_TOOLS))
                        self.assertNotIn("error", out)

        strat = build_stratified_slice(by_dept)
        self.assertEqual(len(strat), 60)

    def test_fixed_income_quotes_the_same_dirty_price_it_grades(self):
        for item in build_department_items("fixed_income"):
            for turn in item["turns"]:
                if turn.get("tool") == "bond_yield":
                    quote = re.search(r"dirty price (?:of|falls to) [\$£€₹]([\d,]+(?:\.\d+)?)", turn["user"])
                    self.assertIsNotNone(quote)
                    self.assertEqual(float(quote[1].replace(",", "")), turn["args"]["price"])

    def test_accounting_includes_ten_cited_edgar_facts(self):
        acct = build_department_items("accounting")
        edgar_items = [item for item in acct if "source_fact" in item]
        self.assertEqual(len(edgar_items), 10)
        self.assertEqual(len(SEC_EDGAR_FACTS), 10)
        for item in edgar_items:
            sf = item["source_fact"]
            self.assertTrue(sf["cik"].isdigit())
            self.assertIn("-", sf["accession"])
            self.assertEqual(sf["unit"], "USD")
            self.assertIn(sf["cik"], item["turns"][0]["user"])
            self.assertIn(sf["accession"], item["turns"][0]["user"])
            self.assertIn(sf["period"], item["turns"][0]["user"])

    def test_overlap_gate_catches_copied_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "train.jsonl"
            ev = root / "eval.jsonl"
            fresh = root / "fresh.jsonl"
            b21 = root / "b21.json"
            sample_item = build_department_items("fixed_income")[0]
            copied_prompt = sample_item["turns"][0]["user"]
            train.write_text(json.dumps({"messages": [{"role": "user", "content": copied_prompt}]}) + "\n")
            ev.write_text(json.dumps({"id": "e0", "tool": "emi", "turns": [{"user": "Unrelated prompt?", "args": {"principal": 1000, "annual_rate_pct": 5, "tenure_months": 12}}]}) + "\n")
            fresh.write_text(json.dumps({"id": "f0", "tool": "emi", "turns": [{"user": "Another prompt?", "args": {"principal": 2000, "annual_rate_pct": 5, "tenure_months": 12}}]}) + "\n")
            b21.write_text(json.dumps({"items": [{"prompt": "Hello?"}]}))
            rep = compute_overlap_report([sample_item], train_path=train, eval_path=ev, fresh_path=fresh, b21_path=b21)
            self.assertEqual(rep["comparisons"]["b26_train"]["exact"], 1)
            with self.assertRaisesRegex(ValueError, "Overlap gate failed"):
                generate_all(root / "out", train_path=train, eval_path=ev, fresh_path=fresh, b21_path=b21)


if __name__ == "__main__":
    unittest.main()
