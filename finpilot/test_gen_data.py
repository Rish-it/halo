"""Checks gen_data's items and answers: tool scope, wording cues, renderer edge cases.

Run: python3 -m unittest test_gen_data -v
"""

import json
import random
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import gen_data as g
from eval_agent import choice_ok
from fintools import equity_capital_gains, goal_plan, income_tax, retirement_corpus


class _Equity(random.Random):
    def choices(self, population, weights=None, **kwargs):
        return ["equity_capital_gains"]


class TaxAnswerWording(unittest.TestCase):
    def test_compare_answer_is_factual_and_carries_both_tool_totals(self):
        out = income_tax(650000, regime="compare")
        answer = g.a_tax(out)
        self.assertNotIn("better for you", answer)
        self.assertIn("Total tax is lower under the new regime", answer)
        self.assertIn(g.inr(out["new_regime"]["total_tax"]), answer)
        self.assertIn(g.inr(out["old_regime"]["total_tax"]), answer)

    def test_compare_answer_choice_ok_matches_only_winning_regime(self):
        cases = (
            ("new", income_tax(650_000, regime="compare")),
            (
                "old",
                income_tax(
                    1_350_000,
                    regime="compare",
                    deductions_80c=150_000,
                    deductions_80d=50_000,
                    hra_exemption=240_000,
                    home_loan_interest=200_000,
                ),
            ),
            ("tie", income_tax(500_000, regime="compare")),
        )
        for expected_better, out in cases:
            with self.subTest(better=expected_better):
                self.assertEqual(out["better_regime"], expected_better)
                answer = g.a_tax(out)
                _, gold_choice = g.gold("income_tax", out)
                self.assertTrue(choice_ok(gold_choice, answer))
                if expected_better == "tie":
                    self.assertIsNone(gold_choice)
                    self.assertFalse(choice_ok("new", answer))
                    self.assertFalse(choice_ok("old", answer))
                else:
                    other = "old" if expected_better == "new" else "new"
                    self.assertEqual(gold_choice, expected_better)
                    self.assertFalse(choice_ok(other, answer))
                    lines = answer.splitlines()
                    self.assertEqual(
                        lines[0],
                        f"Total tax is lower under the {expected_better} regime: "
                        f"{g.inr(out[f'{expected_better}_regime']['total_tax'])}.",
                    )
                    self.assertIn(g.inr(out[f"{other}_regime"]["total_tax"]), lines[1])

    def test_no_rendered_answer_contains_better_for_you(self):
        rng = random.Random(0)
        for _ in range(200):
            item = g.make_item(rng, held_out=False)
            if item is None:
                continue
            for message in item[1]:
                if message["role"] == "assistant":
                    self.assertNotIn("better for you", message.get("content") or "")


class Items(unittest.TestCase):
    def test_out_of_scope_draw_gives_no_item(self):
        eval_3_192 = {"buy_value": 2_705_000, "sell_value": 8_115_000, "holding_months": 24,
                      "other_ltcg_this_year": 50_000}  # surcharge applies, so the tool has no gold to give
        with mock.patch.object(g, "s_cg", return_value=eval_3_192):
            self.assertIsNone(g.make_item(_Equity(0), held_out=True))
        with mock.patch.object(g, "s_cg", return_value={**eval_3_192, "sell_value": 3_705_000}):
            gold = g.make_item(_Equity(0), held_out=True)[2][0]["gold"]
        self.assertEqual(gold, {"total_tax": 120_250})  # (10L gain - 75k exemption left) at 12.5% + cess

    def test_usd_amounts_carry_a_currency_cue(self):
        rng = random.Random(0)
        for x in (1_000, 2_000, 150_000):
            for _ in range(50):
                said = g.say_amount(rng, x, "USD")
                self.assertTrue("$" in said or "dollars" in said or "USD" in said, said)

    def test_indian_amount_spellings_keep_exact_digits(self):
        spellings = {"₹17,04,000": 1_704_000, "Rs 17,04,000": 1_704_000, "Rs 1,704,000": 1_704_000,
                     "17.04 lakh": 1_704_000, "₹17.04L": 1_704_000, "1.7 crore": 17_000_000,
                     "₹48,04,77,410": 480_477_410}
        for text, value in spellings.items():
            with self.subTest(text=text):
                self.assertEqual(g.question_amounts(f"The amount is {text}, right?"), [("INR", value)])
        for seed in range(100):
            worded = g.say_sft_amount(random.Random(seed), 12_345_678_000)
            self.assertEqual(g.question_amounts(worded), [("INR", 12_345_678_000)])

    def test_sft_augmentation_keeps_sampling_and_followup_draws(self):
        base, v2 = random.Random(16), random.Random(16)
        augment = random.Random("16:sft")
        followups = set()
        for _ in range(500):
            before = g.make_item(base, held_out=False)
            after = g.make_item(v2, held_out=False, sft_rng=augment)
            self.assertEqual(base.getstate(), v2.getstate())
            if before and after and before[0] == "sip_future_value" and len(before[2]) == 2:
                followups.add(before[2][0]["args"] == after[2][0]["args"])
        self.assertEqual(followups, {False, True})

    def test_large_amount_followup_errors_stop_generation(self):
        name = "sip_future_value"
        calculate = g.ALL_TOOLS[name]

        def limited_sip(**args):
            if args["monthly_amount"] > 400_000:
                return {"error": "out of range"}
            return calculate(**args)

        with (mock.patch.dict(g.ALL_TOOLS, {name: limited_sip}),
              self.assertRaisesRegex(ValueError, "Large-amount follow-up for sip_future_value")):
            g.make_item(random.Random(16), held_out=False, sft_rng=random.Random(1))

    def test_80c_follow_up_to_a_new_regime_question_asks_to_compare(self):
        seen = set()
        for seed in range(3_000):
            for held_out in (False, True):
                name, _, turns = g.make_item(random.Random(seed), held_out) or (None, None, None)
                if name == "income_tax" and len(turns) == 2 and turns[0]["args"]["regime"] == "new":
                    seen.add(held_out)
                    self.assertEqual(turns[1]["args"]["regime"], "compare")
                    self.assertRegex(turns[1]["user"], r"old regime next to the new|Compare old and new regimes")
        self.assertEqual(seen, {False, True})


class HeldOut(unittest.TestCase):
    def _generate(self, folder: Path, split: str, n: int, seed: int) -> list[dict]:
        out = folder / f"{split}.jsonl"
        subprocess.run([sys.executable, "gen_data.py", "--split", split, "--n", str(n), "--seed", str(seed),
                        "--out", str(out)], cwd=Path(__file__).parent, check=True, capture_output=True)
        with out.open() as source:
            return [json.loads(line) for line in source]

    def test_eval_repeats_no_train_calculation_and_keeps_the_other_items(self):
        with tempfile.TemporaryDirectory() as tmp:
            free, real = Path(tmp, "free"), Path(tmp, "real")
            free.mkdir()
            (free / "train.jsonl").write_text("")
            unfiltered = self._generate(free, "eval", 200, 3)
            train = self._generate(real, "train", 2_400, 1)
            filtered = self._generate(real, "eval", 200, 3)
        seen = {json.dumps([c["function"]["name"], c["function"]["arguments"]], sort_keys=True)
                for row in train for m in row["messages"] for c in m.get("tool_calls", [])}
        repeats = [any(json.dumps([it["tool"], t["args"]], sort_keys=True) in seen for t in it["turns"])
                   for it in unfiltered]
        self.assertGreater(sum(repeats), 0)  # seed 3 does draw train calculations, so the filter has work to do
        self.assertFalse(any(json.dumps([it["tool"], t["args"]], sort_keys=True) in seen
                             for it in filtered for t in it["turns"]))
        for before, after, repeated in zip(unfiltered, filtered, repeats, strict=True):
            self.assertEqual(before == after, not repeated, before["id"])
        self.assertFalse(any("reasoning_effort" in it for it in filtered))
        self.assertTrue(all(row["reasoning_effort"] == "none" for row in train))

    def test_sft_rows_carry_the_eval_thinking_level(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self._generate(Path(tmp), "test", 120, 2)
        self.assertTrue(any(len(row["messages"]) == 3 for row in rows))  # clarify rows are covered too
        self.assertEqual({row["reasoning_effort"] for row in rows}, {"none"})

    def test_held_out_split_needs_train(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(subprocess.CalledProcessError):
            self._generate(Path(tmp), "fresh", 5, 7)


class Answers(unittest.TestCase):
    def test_equity_surcharge_assumption_uses_canonical_rupees(self):
        output = equity_capital_gains(100_000, 500_000, 24)
        self.assertIn("is at most ₹50,00,000, so no surcharge applies", g.a_cg(output))

    def test_sub_rupee_results_are_not_called_break_even(self):
        for sale, says in ((99.9, "long-term capital loss"), (100.1, "This is **LTCG**"),
                           (100, "No gain and no loss")):
            with self.subTest(sale=sale):
                text = g.a_cg(equity_capital_gains(100, sale, 13))
                self.assertIn(says, text)
                self.assertEqual("No gain and no loss" in text, sale == 100)

    def test_due_now_goal_and_retirement_render_the_shortfall(self):
        goal = g.a_goal(goal_plan(1_000, 0, 7))
        self.assertTrue(goal.startswith("Set aside **₹1,000** now. Due now"), goal)
        retire = retirement_corpus(100, 0, 20, 7, 3)
        text = g.a_ret(retire)
        self.assertIn(f"so **{g.inr(retire['shortfall'])}** is short now. Due now", text)
        self.assertNotIn("a month**", goal + text)


class SftValidation(unittest.TestCase):
    def test_tools_reject_an_extra_argument_and_enforce_declared_types(self):
        args = {"basic_annual": 1_000_000, "hra_received_annual": 400_000, "rent_paid_annual": 300_000,
                "city": "Mumbai"}
        g.validate_tool_arguments("hra_exemption", args)
        with self.assertRaisesRegex(ValueError, r"extra \['hra_exemption'\]"):
            g.validate_tool_arguments("hra_exemption", {**args, "hra_exemption": 0})
        with self.assertRaisesRegex(ValueError, "missing"):
            g.validate_tool_arguments("hra_exemption", {"city": "Mumbai"})
        with self.assertRaisesRegex(ValueError, r"hra_exemption.basic_annual"):
            g.validate_tool_arguments("hra_exemption", {**args, "basic_annual": True})
        for years in (3.5, 3.0):
            with self.subTest(years=years), self.assertRaisesRegex(ValueError, r"sip_future_value.years"):
                g.validate_tool_arguments("sip_future_value", {"monthly_amount": 1_000, "annual_return_pct": 7, "years": years})
        with self.assertRaisesRegex(ValueError, r"emi.currency"):
            g.validate_tool_arguments(
                "emi", {"principal": 1_000, "annual_rate_pct": 7, "tenure_months": 12, "currency": "EUR"}
            )

    def test_amount_validation_catches_swapped_hra_arguments(self):
        args = {"basic_annual": 1_000_000, "hra_received_annual": 400_000, "rent_paid_annual": 300_000,
                "city": "Mumbai"}
        pair, output = g.tool_round("hra_exemption", args, 0)
        text = "I live in Mumbai, pay ₹3,00,000 rent per year. Basic ₹10,00,000, HRA ₹4,00,000. Taxable HRA?"
        user = {"role": "user", "content": text}
        row = {"messages": [{"role": "system", "content": g.SYSTEM}, user, *pair,
                            {"role": "assistant", "content": g.a_hra(output)}]}
        g.validate_sft_row(row)
        user["content"] = text.replace("₹3,00,000", "₹4,00,000", 1).replace("HRA ₹4,00,000", "HRA ₹3,00,000")
        with self.assertRaisesRegex(ValueError, "question amounts"):
            g.validate_sft_row(row)

    def test_replay_rejects_written_amount_argument_and_result_mismatches(self):
        args = {"amount": 1_704_000, "years": 20, "inflation_pct": 10}
        pair, result = g.tool_round("inflation_adjust", args, 0)
        user = {"role": "user", "content": "inflation-adjust 17.04 lakh over 20 years at 10%"}
        answer = {"role": "assistant", "content": g.a_infl(result)}
        messages = [{"role": "system", "content": g.SYSTEM}, user, *pair, answer]
        row = {"messages": messages}
        g.validate_sft_row(row)
        self.assertIn("₹1,14,63,660", answer["content"])
        call_args = pair[0]["tool_calls"][0]["function"]["arguments"]
        with mock.patch.dict(call_args, amount=17_040_000), self.assertRaisesRegex(ValueError, "question amounts"):
            g.validate_sft_row(row)
        with mock.patch.dict(pair[1], content="{}"), self.assertRaisesRegex(ValueError, "recompute"):
            g.validate_sft_row(row)
        for wrong in ("₹11,463,660", "₹11,46,36,600", "Rs 1,14,63,660", "1,14,63,660", "1.15 crore", "₹20"):
            corrupted = answer["content"].replace("₹1,14,63,660", wrong)
            with mock.patch.dict(answer, content=corrupted), self.assertRaisesRegex(ValueError, "answer"):
                g.validate_sft_row(row)


class CommonSftRows(unittest.TestCase):
    def test_common_families_cover_all_currencies_and_declared_tools(self):
        rows = list(g.common_sft_rows("common-core", 100, 23))
        seen = Counter()
        currencies = Counter()
        tvm_targets = set()
        locale_formats = set()
        for row in rows:
            self.assertEqual(set(row), {"messages", "tools", "reasoning_effort"})
            self.assertEqual(row["reasoning_effort"], "none")
            self.assertEqual(row["tools"], g.COMMON_TOOL_SCHEMAS)
            messages = row["messages"]
            (currency,) = (
                code for code in g.MONEY_LOCALES if messages[0]["content"] == g.COMMON_SYSTEM.format(currency=code)
            )
            currencies[currency] += 1
            primary = messages[2]["tool_calls"][0]["function"]["name"]
            seen[currency, primary] += 1
            self.assertEqual(sum(msg["role"] == "user" for msg in messages), 2)
            for pos in (2, 6):
                function = messages[pos]["tool_calls"][0]["function"]
                if function["name"] == "tvm":
                    tvm_targets.add(function["arguments"]["solve_for"])
                if function["name"] == "format_money":
                    locale_formats.add(function["arguments"]["locale"])
            g.validate_sft_row(row)
        self.assertEqual(currencies, dict.fromkeys(g.MONEY_LOCALES, 25))
        self.assertEqual(len(seen), 20)
        self.assertEqual(set(seen.values()), {5})
        self.assertEqual(locale_formats, {"en-US", "en-GB", "en-IN", "de-DE", "fr-FR"})
        self.assertEqual(tvm_targets, {"pv", "fv", "pmt", "rate_pct", "n"})

    def test_number_copy_uses_exact_numeric_arguments_and_replay_checks_the_prompt(self):
        rows = list(g.common_sft_rows("money-copy", 32, 23))
        self.assertEqual(rows, list(g.common_sft_rows("money-copy", 32, 23)))
        changes = [
            (item["messages"][6]["tool_calls"][0]["function"]["arguments"]["amount"],
             json.loads(item["messages"][7]["content"])["amount"]) for item in rows
        ]
        self.assertTrue(any(type(amount) is float and amount != rounded for amount, rounded in changes))
        row = next(row for row in rows if row["messages"][2]["tool_calls"][0]["function"]["arguments"]["amount"] > 0)
        messages = row["messages"]
        request = messages[2]["tool_calls"][0]["function"]
        args = request["arguments"]
        self.assertIs(type(args["amount"]), int)
        self.assertEqual(messages[6]["tool_calls"][0]["function"]["name"], "round_money")
        with mock.patch.dict(args, amount=args["amount"] * 10):
            currency = args["currency"]
            result = g.ALL_TOOLS[request["name"]](**args)
            answer = g._common_answer(request["name"], args, result, currency)
            with (
                mock.patch.dict(messages[3], content=json.dumps(result)),
                mock.patch.dict(messages[4], content=answer),
                self.assertRaisesRegex(ValueError, "exact amount in context"),
            ):
                g.validate_sft_row(row)
        with mock.patch.dict(messages[3], content="{}"), self.assertRaisesRegex(ValueError, "recompute"):
            g.validate_sft_row(row)
        with mock.patch.dict(messages[4], content="Invented amount"), self.assertRaisesRegex(ValueError, "answer"):
            g.validate_sft_row(row)

    def test_common_prompt_checks_inputs_even_when_wrong_arguments_recompute(self):
        rows = list(g.common_sft_rows("common-core", 100, 23))
        cases = (
            ("percent_change", 0, "old", "amounts do not match"),
            ("percent_change", 1, "old", "follow-up retained"),
            ("tvm", 0, "n", "periods do not match"),
            ("tvm", 0, "rate_pct", "rates do not match"),
            ("real_return", 0, "inflation_pct", "rates do not match"),
            ("real_return", 1, "amount", "follow-up retained"),
            ("npv_irr", 0, "cash_flows", "amounts do not match"),
            ("npv_irr", 1, "cash_flows", "follow-up retained"),
        )
        for name, turn, key, message in cases:
            pos = 2 + 4 * turn
            with self.subTest(name=name, turn=turn, key=key):
                for row in rows:
                    request = row["messages"][pos]["tool_calls"][0]["function"]
                    if request["name"] == name and key in request["arguments"]:
                        break
                else:
                    self.fail(f"No requested case for {name}.{key}")
                messages = row["messages"]
                currency, = (code for code in g.MONEY_LOCALES
                             if messages[0]["content"] == g.COMMON_SYSTEM.format(currency=code))
                args = request["arguments"]
                wrong = args[key] + 1 if key != "cash_flows" else [args[key][0] - 1, *args[key][1:]]
                with mock.patch.dict(args, {key: wrong}):
                    result = g.ALL_TOOLS[name](**args)
                    answer = g._common_answer(name, args, result, currency)
                    with (mock.patch.dict(messages[pos + 1], content=json.dumps(result)),
                          mock.patch.dict(messages[pos + 2], content=answer),
                          self.assertRaisesRegex(ValueError, message)):
                        g.validate_sft_row(row)

    def test_legacy_declarations_reject_common_calls(self):
        row = next(g.common_sft_rows("common-core", 1, 23))
        with mock.patch.dict(row, tools=g.TOOL_SCHEMAS), self.assertRaisesRegex(ValueError, "tool declarations"):
            g.validate_sft_row(row)

    def test_new_families_require_training_split_and_new_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "existing.jsonl"
            path.write_text("existing\n")
            cli = [
                sys.executable,
                "gen_data.py",
                "--family",
                "common-core",
                "--n",
                "1",
                "--seed",
                "23",
                "--out",
                str(path),
                "--split",
            ]
            cwd = Path.cwd() if Path("gen_data.py").is_file() else Path("finpilot")
            for split in ("test", "eval", "fresh", "train"):
                with self.subTest(split=split):
                    completed = subprocess.run([*cli, split], cwd=cwd, capture_output=True, text=True, check=False)
                    self.assertNotEqual(completed.returncode, 0)
                    self.assertEqual(path.read_text(), "existing\n")

    def test_cash_flow_items_are_checked(self):
        for bad in (["100", 200], [True, 200], [float("inf"), 200], "100, 200"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "cash_flows"):
                g.validate_tool_arguments("npv_irr", {"cash_flows": bad, "rate_pct": 5})


if __name__ == "__main__":
    unittest.main()
