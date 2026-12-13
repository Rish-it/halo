"""Check the country SFT row contract and replay every published-seed trace."""

import json
import re
import unittest
from collections import Counter
from decimal import Decimal

import fintools_uk
import fintools_us
from gen_us_uk import build_rows

MONEY = re.compile(r"(?:USD\s|GBP\s|[$£])(\d+(?:,\d{3})*(?:\.\d+)?)")
INDIA = re.compile(r"₹|\b(?:INR|lakhs?|crores?|rupees?)\b|(?<![\d,])\d{1,3},\d{2},", re.I)
RATE_BAND = re.compile(MONEY.pattern + r" at (\d+)%")


def amounts(text: str) -> list[Decimal]:
    return [Decimal(number.replace(",", "")) for number in MONEY.findall(text)]


class TestCountryRows(unittest.TestCase):
    def test_corpus_shape_locale_and_tool_replay(self):
        for country, module, counts, foreign in (
            (
                "us",
                fintools_us,
                {"us_income_tax": 540, "us_standard_deduction": 12, "us_retirement_limit": 48},
                r"£|\b(?:GBP|isa|wales|england|northern ireland)\b",
            ),
            (
                "uk",
                fintools_uk,
                {"uk_income_tax": 192, "uk_capital_gains_tax": 190, "uk_allowance": 18},
                r"\$|\b(?:USD|IRS|401k|mfj|mfs|hoh)\b",
            ),
        ):
            rows = build_rows(country)
            self.assertEqual(rows, build_rows(country))
            self.assertNotEqual(rows, build_rows(country, seed=271))
            calls = Counter()
            prompts = set()
            for row in rows:
                with self.subTest(country=country, prompt=row["messages"][1]["content"]):
                    self.assertEqual(set(row), {"messages", "tools", "reasoning_effort"})
                    self.assertEqual(row["reasoning_effort"], "none")
                    self.assertEqual(row["tools"], module.TOOL_SCHEMAS)
                    self.assertEqual({s["function"]["name"] for s in row["tools"]}, set(module.TOOLS))
                    self.assertNotRegex(json.dumps(row, ensure_ascii=False), INDIA)
                    self.assertNotRegex(json.dumps(row, ensure_ascii=False).lower(), foreign.lower())
                    self.assertEqual(
                        [m["role"] for m in row["messages"]], ["system", "user", "assistant", "tool", "assistant"]
                    )
                    _, user, assistant, tool, final = row["messages"]
                    self.assertNotIn(user["content"], prompts)
                    prompts.add(user["content"])
                    (call,) = assistant["tool_calls"]
                    self.assertEqual(call["id"], tool["tool_call_id"])
                    name = call["function"]["name"]
                    args = call["function"]["arguments"]
                    self.assertEqual(tool["name"], name)
                    calls[name] += 1
                    actual = json.loads(tool["content"])
                    self.assertEqual(actual, module.TOOLS[name](**args))
                    money_fields = (
                        "ordinary_income",
                        "long_term_capital_gain",
                        "qualified_dividends",
                        "gross_income",
                        "taxable_income",
                        "net_gains",
                    )
                    self.assertCountEqual(amounts(user["content"]), [args[k] for k in money_fields if k in args])
                    answer_amounts = amounts(final["content"])
                    self.assertTrue(answer_amounts)
                    allowed = {Decimal(str(value)) for value in actual.values() if type(value) in (int, float)}
                    self.assertTrue(set(answer_amounts) <= allowed)
                    for amount, rate in RATE_BAND.findall(final["content"]):
                        prefix = "preferential" if country == "us" else "gains"
                        self.assertEqual(
                            Decimal(amount.replace(",", "")), Decimal(str(actual[f"{prefix}_at_{rate}_pct"]))
                        )
            self.assertEqual(dict(calls), counts)
