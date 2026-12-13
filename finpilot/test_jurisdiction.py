"""Checks that every generated train row keeps to one jurisdiction's money conventions.

Run: python3 -m unittest test_jurisdiction -v
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import gen_abstain as ga
import gen_data as g
from gen_us_uk import build_rows as build_country_rows
from jurisdiction import validate_jurisdiction


def _row(*turns: str, system: str = g.SYSTEM) -> dict:
    roles = ["user", "assistant"] * len(turns)
    return {"messages": [{"role": "system", "content": system}] + [
        {"role": role, "content": text} for role, text in zip(roles, turns, strict=False)]}


class TrainRows(unittest.TestCase):
    def test_every_generated_train_row_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            for split, n, seed in (("train", 2400, 1), ("test", 120, 2)):
                out = Path(tmp) / f"{split}.jsonl"
                subprocess.run([sys.executable, "gen_data.py", "--split", split, "--n", str(n), "--seed", str(seed),
                                "--out", str(out)], cwd=Path(__file__).parent, check=True, capture_output=True)
                rows = [json.loads(line) for line in out.read_text().splitlines()]
                self.assertEqual(len(rows), n)
                for row in rows:
                    validate_jurisdiction(row)
        for row in ga.build_rows():
            validate_jurisdiction(row)
        for family, count in (("common-core", 1000), ("money-copy", 200)):
            for row in g.common_sft_rows(family, count, seed=23):
                validate_jurisdiction(row)
        for country in ("us", "uk"):
            for row in build_country_rows(country):
                validate_jurisdiction(row)


class Corruptions(unittest.TestCase):
    def test_rupee_row_rejects_us_and_uk_terms(self):
        answer = "You need a corpus of about ₹4,12,50,000 at retirement, and no other income such as {}."
        validate_jurisdiction(_row("Retire on ₹80,000 a month?", answer.format("a pension")))
        for term in ("Social Security", "a 401(k)", "an IRA", "a Roth account", "the IRS", "HMRC", "an ISA",
                     "National Insurance", "a CD"):
            with self.subTest(term=term), self.assertRaisesRegex(ValueError, "US or UK terms"):
                validate_jurisdiction(_row("Retire on ₹80,000 a month?", answer.format(term)))

    def test_indian_number_forms_mark_a_rupee_row(self):
        for text in ("Tax on 2 lakh after my 401(k) withdrawal?", "Rs500 plus Social Security.",
                     "U.S. mortgage on 4.5 lakh.", "I put 5,00,000 into a 401k.", "My UK ISA holds 3 crore.",
                     "A U.K. pension on 3 lakh."):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "US or UK terms"):
                validate_jurisdiction(_row(text, "Noted."))
        with self.assertRaisesRegex(ValueError, "Indian number forms"):
            validate_jurisdiction(_row("The balance is 1,50,000 pounds.", "Noted."))

    def test_india_only_tool_marks_a_rupee_row(self):
        row = _row("Tax on my salary?", "Your Social Security is not affected.")
        row["messages"].insert(2, {"role": "assistant", "content": "", "tool_calls": [{"function": {
            "name": "income_tax", "arguments": {"gross_salary": 900_000}}}]})
        with self.assertRaisesRegex(ValueError, "US or UK terms"):
            validate_jurisdiction(row)

    def test_foreign_row_rejects_indian_number_forms(self):
        validate_jurisdiction(_row("Monthly payment on a $450,000 mortgage?", "Your monthly payment is $2,995."))
        for wrong in ("$4.5 lakh", "$1,50,000", "1 crore dollars", "£12,34,567"):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "Indian number forms"):
                validate_jurisdiction(_row(f"Monthly payment on a {wrong} loan?", "Here it is."))

    def test_foreign_currency_argument_marks_a_row(self):
        row = _row("Loan of 4.5 lakh at 9% for 5 years?", "Done.")
        row["messages"].insert(2, {"role": "assistant", "content": "", "tool_calls": [{"function": {
            "name": "emi", "arguments": json.dumps({"principal": 450_000, "annual_rate_pct": 9, "tenure_months": 60,
                                                    "currency": "USD"})}}]})
        with self.assertRaisesRegex(ValueError, "mixes rupees|Indian number forms"):
            validate_jurisdiction(row)

    def test_rows_may_not_mix_rupees_with_another_currency(self):
        with self.assertRaisesRegex(ValueError, "mixes rupees"):
            validate_jurisdiction(_row("Convert ₹50,000 to dollars.", "About $600."))

    def test_neutral_text_and_system_prompts_pass(self):
        validate_jurisdiction(_row("Mrs Iyer paid ₹500: cd into the folder, then what?", "Ask Lisa, she knows."))
        validate_jurisdiction(_row("₹20 to run echo $PATH?", "Nothing; the shell is free."))
        validate_jurisdiction(_row("I paid ₹1401k for the flat.", "Noted."))
        validate_jurisdiction(_row("What is 12 times 14?", "168.", system="Rupees or US dollars, Social Security."))


if __name__ == "__main__":
    unittest.main()
