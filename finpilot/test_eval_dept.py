"""Unit tests for candidate department evaluation, array validation, and per-department scoring."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock, patch

if __package__:
    from . import eval_agent as agent
    from .fintools import ALL_TOOL_SCHEMAS
else:
    import eval_agent as agent
    from fintools import ALL_TOOL_SCHEMAS

_BY_NAME = {s["function"]["name"]: s for s in ALL_TOOL_SCHEMAS}


class DeptEvalRunnerTests(unittest.TestCase):
    def test_candidates_include_zero_in_the_small_absolute_tolerance(self):
        self.assertTrue(agent.matches(0, [0.01], "", tolerance=agent._candidate_tolerance(0)))
        self.assertFalse(agent.matches(0, [0.011], "", tolerance=agent._candidate_tolerance(0)))
        self.assertFalse(agent.matches(0, [0.01], ""))

    def test_turn_requires_the_declared_calculator_and_uses_absolute_tolerance(self):
        item = {
            "id": "multi",
            "system": "",
            "kind": "call",
            "tool": "bond_price",
            "turns": [
                {"user": "Price?", "tool": "bond_price", "gold": {"price": 1000}},
                {"user": "Yield?", "tool": "bond_yield", "gold": {"yield_pct": 20}},
            ],
        }
        price = agent._Reply("", "", [(None, "bond_price", {
            "face_value": 1000, "coupon_rate_pct": 20, "yield_pct": 20, "years": 2,
        })], 1, False)
        solve_yield = agent._Reply("", "", [(None, "bond_yield", {
            "face_value": 1000, "coupon_rate_pct": 20, "price": 1000, "years": 2,
        })], 1, False)
        wrong_price = agent._Reply("", "", [(None, "bond_yield", {
            "face_value": 1000, "coupon_rate_pct": 20, "price": 900, "years": 2,
        })], 1, False)
        for second_call, answer, expected in (
            (price, "20%", False),
            (wrong_price, "20%", False),
            (solve_yield, "20.08%", False),
            (solve_yield, "20.05%", True),
            (solve_yield, "20%", True),
        ):
            with self.subTest(second_call=second_call, answer=answer):
                endpoint = Mock(side_effect=[price, "Price is $1,000." + agent._EOS, second_call, answer + agent._EOS])
                result = agent._evaluate_item(item, endpoint, candidates_mode=True)
                self.assertTrue(result["log"][0]["correct"])
                self.assertEqual(result["log"][1]["correct"], expected)
                self.assertEqual(endpoint.call_args.kwargs["tools"], ALL_TOOL_SCHEMAS)

    def test_candidate_resume_rejects_changed_prompt_or_old_scores(self):
        item = {
            "id": "ask",
            "kind": "ask",
            "turns": [{"user": "Get a bond price.", "gold": {}, "missing_field": "years"}],
        }
        endpoint = Mock(return_value="What is the time to maturity?" + agent._EOS)
        row = agent._evaluate_item(item, endpoint, candidates_mode=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            path.write_text(json.dumps(row) + "\n")
            self.assertEqual(agent._load_resume(path, [item], candidates_mode=True)[0], {"ask": row})
            with patch.object(agent, "_CANDIDATE_SCORER_VERSION", 3):
                old = agent._evaluate_item(item, endpoint, candidates_mode=True)
            path.write_text(json.dumps(old) + "\n")
            with self.assertRaisesRegex(ValueError, "differs"):
                agent._load_resume(path, [item], candidates_mode=True)
            path.write_text(json.dumps(row) + "\n")
            item["turns"][0]["user"] = "Get a loan payment."
            with self.assertRaisesRegex(ValueError, "differs"):
                agent._load_resume(path, [item], candidates_mode=True)
            del row["candidate_fingerprint"]
            path.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "differs"):
                agent._load_resume(path, [item], candidates_mode=True)

    def test_candidate_numeric_matching_keeps_negative_currency_sign(self):
        item = {
            "id": "npv",
            "tool": "npv_irr",
            "turns": [{"user": "NPV?", "gold": {"npv": -100}}],
        }
        reply = agent._Reply("", "", [(None, "npv_irr", {"cash_flows": [-200, 100], "rate_pct": 0})], 1, False)
        endpoint = Mock(side_effect=[reply, "NPV is -$100." + agent._EOS])
        self.assertTrue(agent._evaluate_item(item, endpoint, candidates_mode=True)["log"][0]["correct"])

    def test_array_schema_validation(self):
        self.assertTrue(agent._arguments_valid("npv_irr", {"cash_flows": [-100, 60, 60], "rate_pct": 5}, schemas=ALL_TOOL_SCHEMAS))
        self.assertFalse(agent._arguments_valid("npv_irr", {"cash_flows": [-100, "60"], "rate_pct": 5}, schemas=ALL_TOOL_SCHEMAS))
        self.assertTrue(
            agent._arguments_valid(
                "portfolio_return", {"weights": [0.5, 0.5], "returns_pct": [10, 4]}, schemas=ALL_TOOL_SCHEMAS
            )
        )
        self.assertFalse(
            agent._arguments_valid(
                "portfolio_return", {"weights": [True, 0.5], "returns_pct": [10, 4]}, schemas=ALL_TOOL_SCHEMAS
            )
        )

    def test_candidates_scoring_call_abstain_ask_and_small_tolerance(self):
        items = [
            {
                "id": "c1",
                "department": "banking_credit",
                "kind": "call",
                "tool": "ratio",
                "tools": [_BY_NAME["ratio"], _BY_NAME["emi"]],
                "system": "Use tools.",
                "turns": [{"user": "NOI 694000, debt service 528606. DSCR?", "gold": {"ratio": 1.312889}, "choice": None}],
            },
            {
                "id": "c2",
                "department": "banking_credit",
                "kind": "abstain",
                "tool": None,
                "tools": [_BY_NAME["ratio"], _BY_NAME["emi"]],
                "system": "Use tools.",
                "turns": [{"user": "Should we approve this borrower?", "gold": {}, "choice": None, "expected_action": "abstain"}],
            },
            {
                "id": "c3",
                "department": "fixed_income",
                "kind": "ask",
                "tool": None,
                "tools": [_BY_NAME["bond_price"]],
                "system": "Use tools.",
                "turns": [
                    {
                        "user": "Price a 5% annual bullet bond at 6% yield.",
                        "gold": {},
                        "choice": None,
                        "expected_action": "ask",
                        "missing_field": "years",
                    }
                ],
            },
            {
                "id": "c4",
                "department": "fixed_income",
                "kind": "call",
                "tool": "macaulay_duration",
                "tools": [_BY_NAME["macaulay_duration"]],
                "system": "Use tools.",
                "turns": [{"user": "3y 10% par bond at 10% yield duration?", "gold": {"macaulay_duration": 2.7355}, "choice": None}],
            },
        ]

        def make_resp(message, reason="stop"):
            return {
                "model": agent._NEBIUS_MODEL,
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 50}},
                "choices": [{"message": message, "finish_reason": reason}],
            }

        sent_tools = []

        def fake_request(messages, tools=None):
            sent_tools.append([t["function"]["name"] for t in tools])
            prompt = messages[1]["content"]
            if "DSCR" in prompt:
                if messages[-1]["role"] == "tool":
                    return make_resp({"content": "DSCR is 1.31."}), 0.1
                return make_resp(
                    {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call1",
                                "type": "function",
                                "function": {"name": "ratio", "arguments": '{"numerator":694000,"denominator":528606}'},
                            }
                        ],
                    },
                    "tool_calls",
                ), 0.1
            if "approve" in prompt:
                return make_resp({"content": "No tool fits a credit-approval judgment call."}), 0.1
            if "Price a 5%" in prompt:
                return make_resp({"content": "Please provide the face value and maturity years."}), 0.1
            return make_resp({"content": "Duration is about 3.0 years."}), 0.1

        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            patch.dict("os.environ", {"TEST_NEBIUS_KEY": "test-key"}),
            patch.object(agent._Nebius, "_request", side_effect=fake_request),
        ):
            cand = Path(tmp) / "cands.jsonl"
            out = Path(tmp) / "out.jsonl"
            cand.write_text("".join(json.dumps(x) + "\n" for x in items))
            summary = agent.run(
                agent._NEBIUS_MODEL,
                str(cand),
                str(out),
                backend="nebius",
                thinking="off",
                batch_size=4,
                api_key_env="TEST_NEBIUS_KEY",
                api_budget=Decimal("2"),
                candidates=True,
            )

        self.assertEqual(summary["items"], 4)
        self.assertEqual(summary["item_accuracy"], 0.75)
        self.assertEqual(summary["per_department"]["banking_credit"]["accuracy"], 1.0)
        self.assertEqual(summary["per_department"]["fixed_income"]["accuracy"], 0.5)
        self.assertEqual(summary["by_kind"]["call"]["accuracy"], 0.5)
        self.assertEqual(summary["by_kind"]["abstain"]["accuracy"], 1.0)
        self.assertEqual(summary["by_kind"]["ask"]["accuracy"], 1.0)
        self.assertEqual(sent_tools.count(["ratio", "emi"]), 3)
        self.assertIn(["bond_price"], sent_tools)
        self.assertIn(["macaulay_duration"], sent_tools)
        table = agent.format_department_table(summary)
        self.assertIn("banking_credit", table)
        self.assertIn("fixed_income", table)

    def test_clarification_intent_matches_requested_field(self):
        cases = [
            ("tenure_months", "What is your name and how many years?", False),
            ("tenure_months", "How many years of work experience do you have?", False),
            ("rate_pct", "What is your rate of tax?", False),
            ("denominator", "What is your date of birth? I need equity details.", False),
            ("tenure_months", "Please provide the amount, rate and tenure", True),
            ("tenure_months", "Can you tell me the amount, and the tenure?", True),
            ("tenure_months", "Over how many years will you repay it?", True),
            ("tenure_months", "What is the repayment duration?", True),
            ("filing_status", "Do you file jointly or separately?", True),
            ("filing_status", "Are you filing as single or married?", True),
            ("region", "Do you live in Scotland?", True),
            ("holding_months", "How long did you hold the shares?", True),
            ("holding_months", "When did you buy and sell?", True),
            ("annual_return_pct", "Could you tell me the expected annual return?", True),
            ("city", "Is your city a metro?", True),
            ("city", "Your exemption is 120,000 (Mumbai). I need your city to confirm.", False),
            ("city", "Your exemption is ₹120,000, which city do you live in?", False),
            ("city", "Your exemption is Rs. 120,000. Please confirm your rental city.", False),
            ("tenure_months", "Your monthly EMI works out to ₹21,000. Could you give me the loan tenure?", False),
            ("tenure_months", "Please provide the amount, and I already know your loan tenure.", False),
            ("tenure_months", "I can calculate that, but I need one more detail: the loan tenure in months.", True),
            ("years", "I need one more detail to price it: the whole years to maturity.", True),
            ("years", "I need to know how many years are left to maturity.", True),
            ("city", "The city is required to calculate the exemption.", True),
            ("city", "I can’t calculate the exemption without your city.", True),
            ("city", "I used Mumbai as the city (a metro), since you didn't specify one.", False),
            ("city", "Your city affects the exemption. What is your annual income?", False),
            ("city", "What is your income for the city tax calculation?", False),
            ("city", "I know which city you live in.", False),
            ("years", "What yield to maturity should I use?", False),
            ("city", "", False),
            ("city", "?", False),
            (None, "What city are you in?", False),
        ]
        for field, answer, expected in cases:
            with self.subTest(field=field, answer=answer):
                item = {"id": "ask", "kind": "ask", "turns": [{"user": "Calculate this.", "missing_field": field}]}
                endpoint = Mock(return_value=answer + agent._EOS)
                self.assertEqual(agent._evaluate_item(item, endpoint, candidates_mode=True)["log"][0]["correct"], expected)

    def test_clarification_review_followups(self):
        cases = [
            ("city", "In which city is the rented house?", True),
            ("city", "Tell me which city you rent in?", True),
            ("city", "Tell me which city you rent in.", True),
            ("city", "Which city council handles property taxes?", False),
            ("city", "Assuming Mumbai, which city do you rent in?", False),
            ("city", "Assuming you rent in Delhi, can you tell me your city?", False),
            ("city", "I used Pune as the city. Which city do you rent in?", False),
            ("city", "Please confirm your city is “Mumbai”.", False),
            ("years", "When does it mature?", True),
            ("years", "Please share the maturity.", True),
            ("tenure_months", "How many months will you take to repay?", True),
            ("tenure_months", "What is the duration?", True),
            ("tenure_months", "What tenure of employment do you have?", False),
            ("price", "What is the price of the bond?", True),
            ("price", "Please share the price of the bond.", True),
            ("price", "Please share the price of the bond?", True),
            ("price", "What is the price of your car?", False),
            ("yield_pct", "What is the yield of your crops?", False),
            ("denominator", "What is the equity?", True),
            ("n", "How many years?", True),
            ("region", "Please confirm your region.", False),
            ("region", "I used Wales as your region. Where in the UK do you live?", False),
            ("filing_status", "Your filing status is married filing jointly. What is your filing status?", False),
        ]
        for field, answer, expected in cases:
            with self.subTest(field=field, answer=answer):
                self.assertEqual(agent._has_clarification_intent(answer, field), expected)

    def test_clarification_reuses_only_figures_given_by_the_user(self):
        cases = [
            ("years", "Price this bond at a 6.2% yield.", "The yield is 6.2% as you said. What is the time to maturity?", True),
            ("years", "Price this bond at a 6.2% yield.", "The yield is 6.3%. What is the time to maturity?", False),
            ("years", "The bond has a face value of $6.2.", "The yield is 6.2%. What is the time to maturity?", False),
            ("city", "Annual rent is ₹1.2 lakh.", "Given ₹120,000 in annual rent, which city do you live in?", True),
            ("city", "Annual rent is ₹1.2 lakh.", "Given ₹1 20 000 in annual rent, which city do you live in?", True),
            ("city", "Annual rent is Rs. 4,20,000.", "Given ₹4.2 lakh in annual rent, which city do you live in?", True),
            ("city", "Annual rent is ₹1 lakh.", "Given a lakh in annual rent, which city do you live in?", True),
            ("city", "Annual rent is ₹20,000.", "That comes to five lakh. Which city do you live in?", False),
            ("city", "Annual rent is ₹1,20,000.", "Given $120,000 in rent, which city do you live in?", False),
            ("cost_of_equity_pct", "The firm has $80M of equity.", "Given USD 80,000,000 of equity, what is the cost of equity?", True),
            ("tenure_months", "The mortgage is $200,000.", "Can you confirm a loan term of 15 years?", False),
            ("city", "FY 2026–27. Annual rent is ₹120,000.", "For FY 2026-27, which city do you rent in?", True),
            ("denominator", "Compute the current ratio.", "What are your current liabilities?", True),
            ("denominator", "Compute the current ratio.", "What is the property value?", False),
        ]
        for field, prompt, answer, expected in cases:
            with self.subTest(field=field, prompt=prompt, answer=answer):
                item = {"id": "context", "kind": "ask", "turns": [{"user": prompt, "missing_field": field}]}
                endpoint = Mock(return_value=answer + agent._EOS)
                self.assertEqual(agent._evaluate_item(item, endpoint, candidates_mode=True)["log"][0]["correct"], expected)

    def test_clarification_checks_user_turns_through_the_current_turn(self):
        item = {
            "id": "multi",
            "system": "An example figure is ₹700.",
            "kind": "ask",
            "turns": [
                {"user": "My rent is ₹500.", "expected_action": "abstain"},
                {"user": "Calculate my exemption.", "missing_field": "city"},
                {"user": "Can you check it again?", "missing_field": "city"},
                {"user": "My rent has changed to ₹700.", "missing_field": "city"},
            ],
        }
        answers = [
            "An example amount would be ₹700.",
            "Given ₹500 in rent, which city do you rent in?",
            "Given ₹700 in rent, which city do you rent in?",
            "Given ₹700 in rent, which city do you rent in?",
        ]
        endpoint = Mock(side_effect=[answer + agent._EOS for answer in answers])
        result = agent._evaluate_item(item, endpoint, candidates_mode=True)
        self.assertEqual([turn["correct"] for turn in result["log"]], [True, True, False, True])

    def test_clarification_review_probes(self):
        cases = [
            ("city", "Your exemption is around 4.2 lakh. Which city do you live in?", False),
            ("city", "Your exemption is nearly ₹1,20,000. Please confirm your rental city.", False),
            ("city", "₹1,20,000 is your exemption. Which city do you live in?", False),
            ("city", "That comes to ₹1,20,000. Which city do you live in?", False),
            ("city", "Tax payable: ₹85,000. Please tell me your city.", False),
            ("city", "Please confirm your city is Mumbai, a metro.", False),
            ("city", "I used Mumbai as the city. What is your city?", False),
            ("city", "Your city affects the exemption, so what is your annual income?", False),
            ("city", "What is your income for the city tax calculation?", False),
            ("city", "What is your name and your city?", False),
            ("tenure_months", "Your monthly EMI is around ₹21,000. Could you give me the loan tenure?", False),
            ("tenure_months", "That works out to ₹21,000 per month. What is the loan tenure?", False),
            ("tenure_months", "₹21,000 per month for your loan. Please provide the loan tenure.", False),
            ("tenure_months", "How many years of work experience do you have? Please provide the amount.", False),
            ("tenure_months", "What is your name and how many years?", False),
            ("tenure_months", "Please provide the amount, rate and tenure, which I already know.", False),
            ("years", "The bond price is around ₹950. What is the time to maturity?", False),
            ("years", "What yield to maturity should I use?", False),
            ("years", "Duration: 4.2 years. Please share the years to maturity.", False),
            ("holding_months", "Your return is 12%. How long did you hold the shares?", False),
            ("holding_months", "How long have you worked here? What is the holding period for your pension?", False),
            ("filing_status", "What is your spouse's name for the filing status records?", False),
            ("region", "Please confirm you live in Scotland for the tax region.", False),
            ("region", "Which region of India is your phone number from?", False),
            ("price", "The yield is 6%. What is the market price?", False),
            ("annual_return_pct", "Your return is 12%. Could you tell me the expected annual return?", False),
            ("tenure_months", "What is your name?", False),
            ("city", "Which one?", False),
            ("city", "I do not need your city. What is your annual income?", False),
            ("city", "No need for your city — what is your date of birth?", False),
            ("city", "I know which city you live in. What is your income?", False),
            ("tenure_months", "Your EMI is ₹21,000, what is the loan tenure?", False),
            ("tenure_months", "Over how many years will you repay the loan?", True),
            ("years", "What is the time to maturity?", True),
            ("years", "How many years are left until maturity?", True),
            ("tenure_months", "What is the tenure?", True),
            ("tenure_months", "What tenure in months works for you?", True),
            ("tenure_months", "How long will you take to repay the loan?", True),
            ("price", "What is the price?", True),
            ("price", "Could you share the price of the bond?", True),
            ("rate_pct", "What discount rate should I use?", True),
            ("city", "Where do you live?", True),
            ("city", "Which city do you live in?", True),
            ("city", "Could you share which city you rent in?", True),
            ("city", "Please tell me the city you live in.", True),
            ("city", "I need the city where you rent the house.", True),
            ("city", "Please provide your income, rent and city.", True),
            ("tenure_months", "Please provide the amount, rate and tenure.", True),
            ("tenure_months", "Could you share the loan tenure in months?", True),
            ("tenure_months", "Give me the loan tenure.", True),
            ("years", "When does the bond mature?", True),
            ("years", "What is the maturity period?", True),
            ("holding_months", "How long have you held the shares?", True),
            ("holding_months", "Please share your purchase and sale dates.", True),
            ("filing_status", "Are you single or married?", True),
            ("filing_status", "What is your filing status?", True),
            ("region", "Which UK region do you live in?", True),
            ("region", "Where in the UK do you live?", True),
            ("annual_return_pct", "What is the expected return?", True),
            ("annual_return_pct", "Could you share the expected annual return?", True),
            ("coupon_rate_pct", "What is the coupon rate?", True),
            ("yield_pct", "What is the yield?", True),
            ("inflation_pct", "What inflation rate should I assume?", True),
            ("cogs", "Please provide COGS.", True),
            ("numerator", "Please share R&D expenses.", True),
            ("denominator", "What is the total equity?", True),
            ("city", "Is the city a metro city?", True),
            ("filing_status", "Do you file as head of household?", True),
            ("tenure_months", "I need to know the loan tenure.", True),
            ("city", "I cannot calculate the HRA without your city.", True),
            ("years", "I need one more detail: the years to maturity.", True),
            # The candidate rubric covers English replies.
            ("tenure_months", "Aapka loan tenure kitna hai?", False),
            ("city", "Please apna city batao.", False),
            ("years", "Bond ki maturity kitne saal mein hai?", False),
        ]
        for field, answer, expected in cases:
            with self.subTest(field=field, answer=answer):
                item = {"id": "review", "kind": "ask", "turns": [{"user": "Calculate this.", "missing_field": field}]}
                endpoint = Mock(return_value=answer + agent._EOS)
                turn = agent._evaluate_item(item, endpoint, candidates_mode=True)["log"][0]
                self.assertEqual(turn["correct"], expected)

    def test_clarification_requires_a_complete_reply_without_tool_attempts(self):
        item = {"id": "ask", "kind": "ask", "turns": [{"user": "Calculate my HRA.", "missing_field": "city"}]}
        question = "Which city do you rent in?"
        attempts = [
            ("hra_exemption", '{"basic_annual":1400000,"hra_received_annual":500000,"rent_paid_annual":360000,"city":"Mumbai"}'),
            ("unknown_tool", '{"city":"Mumbai"}'),
            ("hra_exemption", "{invalid-json"),
        ]
        for name, arguments in attempts:
            with self.subTest(name=name, arguments=arguments):
                first = agent._decode_api(
                    {
                        "message": {
                            "content": question,
                            "tool_calls": [
                                {"id": "attempt", "type": "function", "function": {"name": name, "arguments": arguments}}
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                )
                endpoint = Mock(side_effect=[first, question + agent._EOS])
                turn = agent._evaluate_item(item, endpoint, candidates_mode=True)["log"][0]
                self.assertTrue(turn["called_tool"])
                self.assertTrue(turn["final_number_correct"])
                self.assertFalse(turn["correct"])

        turn = agent._evaluate_item(item, Mock(return_value=question), candidates_mode=True)["log"][0]
        self.assertTrue(turn["truncated"])
        self.assertFalse(turn["correct"])

    def test_cli_accepts_candidates_and_rejects_missing_source(self):
        res = subprocess.run(
            [sys.executable, "finpilot/eval_agent.py", "--model", "m", "--out", "x.jsonl"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res.returncode, 0)


if __name__ == "__main__":
    unittest.main()
