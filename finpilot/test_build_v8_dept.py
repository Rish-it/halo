"""Unit tests for finpilot/sources/nemotron_finance.py and finpilot/build_v8_dept.py."""

from __future__ import annotations

import json
import unittest
from collections import Counter

from finpilot import assemble_b28
from finpilot import build_v5 as v5
from finpilot import build_v6 as b6
from finpilot import build_v8_dept as v8
from finpilot.public_eval_calculate import _answer_text, _numeric_answer
from finpilot.sources import nemotron_finance as nem


class NemotronLoaderTests(unittest.TestCase):
    def _sample_candidate(self):
        doc = (
            "ITEM 1. Financial Statements\n"
            "Consolidated Statements of Earnings (in millions)\n"
            "| | | | |\n"
            "| --- | --- | --- | --- |\n"
            "| Metric | | 2020 | 2019 |\n"
            "| Net earnings | | $3,343 | $2,910 |\n"
            "| Stockholders equity | | $3,751 | $3,127 |\n\n"
            "Unrelated legal disclosures spanning many paragraphs about trademarks and litigation.\n"
        )
        return {
            "uuid": "9334ff91-c9b8-5379-a3c8-4e79e3f9bc24",
            "license": "cc-by-4.0",
            "dataset": nem.DATASET_ID,
            "department_hint": "corporate_finance",
            "question": "What was the company's Return on Equity for the half-year ending June 2020?",
            "answer": (
                "Net earnings were $3,343 million. Average equity was ($3,127 + $3,751) / 2 = $3,439 million. "
                "Return on Equity = $3,343 ÷ $3,439 ≈ 0.972 (97.2%)."
            ),
            "blocks": nem.split_blocks(nem.clean_sec_document(doc)),
        }

    def test_clean_sec_document_strips_empty_columns(self):
        raw = "|  | Metric |  | 2020 |\n| --- | --- | --- | --- |\n|  | Revenue |  | $1,200 |\n"
        cleaned = nem.clean_sec_document(raw)
        self.assertIn("Metric | 2020", cleaned)
        self.assertIn("Revenue | $1,200", cleaned)
        self.assertNotIn("|  |", cleaned)

    def test_numeric_filter_rejects_qualitative_and_unanswerable(self):
        self.assertFalse(nem.is_numeric_candidate("What risks face the company?", "FX volatility may hurt margins."))
        self.assertFalse(nem.is_numeric_candidate("What was ROE in 2020?", "I cannot answer this from the text."))
        self.assertTrue(
            nem.is_numeric_candidate(
                "What was EBITDA margin in 2020?", "EBITDA = 14,219 + 1,897 = 16,116; 16,116 ÷ 51,904 = 31.05%."
            )
        )

    def test_verify_and_build_row_passes_and_matches_v6_render(self):
        cand = self._sample_candidate()
        ext = {
            "is_single_numeric": True,
            "department": "corporate_finance",
            "program": "add(3127, 3751), divide(#0, 2), divide(3343, #1)",
            "dataset_answer": 0.972,
            "answer_is_percent": True,
            "keywords": ["Net earnings", "Stockholders equity"],
        }
        row, err, meta = nem.verify_and_build_row(cand, ext)
        self.assertIsNone(err)
        self.assertIsNotNone(row)
        self.assertEqual(set(row), {"messages", "tools", "reasoning_effort"})
        self.assertEqual(row["reasoning_effort"], "none")
        self.assertEqual(row["tools"], nem.REPORT_TOOLS)
        self.assertEqual(b6.fix_calculate_row(row), 0)
        self.assertTrue(assemble_b28.row_passes_replay(row))
        self.assertEqual(v5.unsourced_numbers(row), set())
        self.assertEqual(meta["source_id"], f"nemotron:{cand['uuid']}")
        self.assertEqual(meta["license"], "cc-by-4.0")
        val, is_pct = _numeric_answer(_answer_text(row["messages"][-1]["content"]))
        self.assertIsNotNone(val)
        self.assertAlmostEqual(val / 100 if is_pct else val, 0.97208, places=4)

    def test_verify_rejects_wrong_recompute_missing_operand_or_bad_license(self):
        cand = self._sample_candidate()
        # Wrong recompute vs dataset answer
        bad_ext = {
            "is_single_numeric": True,
            "department": "corporate_finance",
            "program": "divide(3343, 3751)",
            "dataset_answer": 0.972,
            "answer_is_percent": True,
        }
        row, err, _ = nem.verify_and_build_row(cand, bad_ext)
        self.assertIsNone(row)
        self.assertEqual(err, "recompute_mismatch")

        # Missing operand not in SEC filing
        ungrounded_ext = {
            "is_single_numeric": True,
            "department": "corporate_finance",
            "program": "divide(99999, 102870)",
            "dataset_answer": 0.972,
            "answer_is_percent": True,
        }
        row, err, _ = nem.verify_and_build_row(cand, ungrounded_ext)
        self.assertIsNone(row)
        self.assertEqual(err, "operands_not_grounded_or_too_long")

        # Bad license rejected
        bad_lic = {**cand, "license": "cc-by-nc-4.0"}
        good_ext = {
            "is_single_numeric": True,
            "department": "corporate_finance",
            "program": "add(3127, 3751), divide(#0, 2), divide(3343, #1)",
            "dataset_answer": 0.972,
            "answer_is_percent": True,
        }
        row, err, _ = nem.verify_and_build_row(bad_lic, good_ext)
        self.assertIsNone(row)
        self.assertEqual(err, "bad_license")

    def test_rejects_explain_questions_and_ratio_given_as_percent(self):
        ext = {
            "is_single_numeric": True,
            "department": "corporate_finance",
            "program": "add(3127, 3751), divide(#0, 2), divide(3343, #1)",
            "dataset_answer": 0.972,
            "answer_is_percent": True,
            "keywords": ["Net earnings", "Stockholders equity"],
        }
        explain = {
            **self._sample_candidate(),
            "question": "Explain the significance of the company's Return on Equity.",
        }
        self.assertEqual(nem.verify_and_build_row(explain, ext)[1], "explain_question")
        ratio = {
            **self._sample_candidate(),
            "question": "What was the company's debt-to-equity ratio for the half-year ending June 2020?",
        }
        pct_ext = {
            **ext,
            "program": "add(3127, 3751), divide(#0, 2), divide(3343, #1), multiply(#2, const_100)",
        }
        self.assertEqual(nem.verify_and_build_row(ratio, pct_ext)[1], "ratio_as_percent")

    def test_normalize_program_fixes_missing_comma_spaces(self):
        cand = self._sample_candidate()
        ext = {
            "is_single_numeric": True,
            "department": "corporate_finance",
            "program": "add(3127,3751), divide(#0,2), divide(3343,#1)",
            "dataset_answer": 0.972,
            "answer_is_percent": True,
            "keywords": ["Net earnings", "Stockholders equity"],
        }
        row, err, _ = nem.verify_and_build_row(cand, ext)
        self.assertIsNone(err)
        self.assertEqual(
            row["messages"][2]["tool_calls"][0]["function"]["arguments"]["program"],
            "add(3127, 3751), divide(#0, 2), divide(3343, #1)",
        )


class TeacherVerificationTests(unittest.TestCase):
    def test_all_departments_and_core_tools_verify_and_replay(self):
        samples = [
            # corporate_finance
            {
                "id": "cf_1",
                "department": "corporate_finance",
                "kind": "call",
                "currency": "USD",
                "user": "Our firm has $600,000,000 in equity at 11% cost of equity and $400,000,000 in debt at 6% pre-tax cost with a 21% tax rate. What is our WACC?",
                "tool_name": "wacc",
                "arguments": {
                    "equity_value": 600000000,
                    "debt_value": 400000000,
                    "cost_of_equity_pct": 11,
                    "cost_of_debt_pct": 6,
                    "tax_rate_pct": 21,
                },
            },
            {
                "id": "cf_2",
                "department": "corporate_finance",
                "kind": "call",
                "currency": "EUR",
                "user": "A European line costs €500,000 upfront and brings €180,000, €210,000, and €240,000 over the next 3 years at a 9% discount rate. Find NPV and IRR.",
                "tool_name": "npv_irr",
                "arguments": {"cash_flows": [-500000, 180000, 210000, 240000], "rate_pct": 9},
            },
            {
                "id": "cf_3",
                "department": "corporate_finance",
                "kind": "call",
                "currency": "USD",
                "user": "Find the future value of $25,000 compounded at 7.5% for 6 years.",
                "tool_name": "tvm",
                "arguments": {"solve_for": "fv", "pv": 25000, "rate_pct": 7.5, "n": 6},
            },
            {
                "id": "cf_4",
                "department": "corporate_finance",
                "kind": "call",
                "currency": "USD",
                "user": "Revenue moved from $12,000,000 to $14,760,000. What is the percentage change?",
                "tool_name": "percent_change",
                "arguments": {"old": 12000000, "new": 14760000},
            },
            {
                "id": "cf_5",
                "department": "corporate_finance",
                "kind": "call",
                "currency": "USD",
                "user": "With a 9.5% nominal return and 3.2% inflation, what is the real return on $50,000?",
                "tool_name": "real_return",
                "arguments": {"nominal_pct": 9.5, "inflation_pct": 3.2, "amount": 50000},
            },
            # accounting
            {
                "id": "acc_1",
                "department": "accounting",
                "kind": "call",
                "currency": "USD",
                "user": "Quarterly revenue was $4,800,000 and COGS totaled $2,950,000. Compute gross profit and gross margin.",
                "tool_name": "gross_margin",
                "arguments": {"revenue": 4800000, "cogs": 2950000},
            },
            {
                "id": "acc_2",
                "department": "accounting",
                "kind": "call",
                "currency": "USD",
                "user": "Current assets are $3,600,000 and current liabilities are $2,400,000. Compute the current ratio.",
                "tool_name": "ratio",
                "arguments": {"numerator": 3600000, "denominator": 2400000},
            },
            # banking_credit
            {
                "id": "bk_1",
                "department": "banking_credit",
                "kind": "call",
                "currency": "USD",
                "user": "What is the monthly payment on a $320,000 commercial mortgage at 6.75% annual interest over 240 months?",
                "tool_name": "emi",
                "arguments": {"principal": 320000, "annual_rate_pct": 6.75, "tenure_months": 240, "currency": "USD"},
            },
            {
                "id": "bk_2",
                "department": "banking_credit",
                "kind": "call",
                "currency": "INR",
                "user": "Calculate the maturity value of a ₹5,00,000 fixed deposit at 7.25% annual interest for 5 years.",
                "tool_name": "fd_maturity",
                "arguments": {"principal": 500000, "annual_rate_pct": 7.25, "years": 5, "currency": "INR"},
            },
            # investments (fixed income + portfolio)
            {
                "id": "inv_1",
                "department": "investments",
                "kind": "call",
                "currency": "USD",
                "user": "Price a $1,000 par annual-pay bullet bond with a 5.5% coupon, 6.2% YTM, and 7 years to maturity.",
                "tool_name": "bond_price",
                "arguments": {"face_value": 1000, "coupon_rate_pct": 5.5, "yield_pct": 6.2, "years": 7},
            },
            {
                "id": "inv_1b",
                "department": "investments",
                "kind": "call",
                "currency": "USD",
                "user": "Find the YTM of a $1,000 par bullet bond with a 5% annual coupon trading at $960 with 6 years left.",
                "tool_name": "bond_yield",
                "arguments": {"face_value": 1000, "coupon_rate_pct": 5, "price": 960, "years": 6},
            },
            {
                "id": "inv_2",
                "department": "investments",
                "kind": "call",
                "currency": "USD",
                "user": "Compute weighted return for a portfolio with 60% equities returning 9.5% and 40% bonds returning 4.2%.",
                "tool_name": "portfolio_return",
                "arguments": {"weights": [0.6, 0.4], "returns_pct": [9.5, 4.2]},
            },
            {
                "id": "inv_3",
                "department": "investments",
                "kind": "call",
                "currency": "USD",
                "user": "How much will $40,000 in annual expenses cost in 12 years at 3.5% annual inflation?",
                "tool_name": "inflation_adjust",
                "arguments": {"amount": 40000, "inflation_pct": 3.5, "years": 12, "currency": "USD"},
            },
            {
                "id": "inv_4",
                "department": "investments",
                "kind": "call",
                "currency": "USD",
                "user": "Estimate the retirement corpus for $4,500 monthly expenses today, retiring in 20 years for 25 years of retirement at 7% return and 3% inflation.",
                "tool_name": "retirement_corpus",
                "arguments": {
                    "monthly_expense_today": 4500,
                    "years_to_retirement": 20,
                    "years_in_retirement": 25,
                    "annual_return_pct": 7,
                    "inflation_pct": 3,
                    "currency": "USD",
                },
            },
            # personal_finance_us_eu
            {
                "id": "pf_us_1",
                "department": "personal_finance_us_eu",
                "kind": "call",
                "currency": "USD",
                "user": "Estimate 2026 US federal income tax for a single filer with $115,000 in ordinary income and $18,000 in long-term capital gains.",
                "tool_name": "us_income_tax",
                "arguments": {
                    "ordinary_income": 115000,
                    "filing_status": "single",
                    "long_term_capital_gain": 18000,
                    "tax_year": 2026,
                },
            },
            {
                "id": "pf_us_2",
                "department": "personal_finance_us_eu",
                "kind": "call",
                "currency": "USD",
                "user": "What is the 2026 US federal standard deduction for married filing jointly?",
                "tool_name": "us_standard_deduction",
                "arguments": {"filing_status": "mfj", "tax_year": 2026},
            },
            {
                "id": "pf_us_3",
                "department": "personal_finance_us_eu",
                "kind": "call",
                "currency": "USD",
                "user": "What is the 2026 US 401(k) contribution limit for an employee aged 61?",
                "tool_name": "us_retirement_limit",
                "arguments": {"plan": "401k", "age": 61, "tax_year": 2026},
            },
            {
                "id": "pf_us_4",
                "department": "personal_finance_us_eu",
                "kind": "call",
                "currency": "USD",
                "user": "I want $150,000 in 8 years at 7% annual return with $20,000 already saved. What monthly contribution is needed?",
                "tool_name": "goal_plan",
                "arguments": {
                    "target_today": 150000,
                    "years": 8,
                    "annual_return_pct": 7,
                    "current_savings": 20000,
                    "currency": "USD",
                },
            },
            {
                "id": "pf_uk_1",
                "department": "personal_finance_us_eu",
                "kind": "call",
                "currency": "GBP",
                "user": "For 2026-27 in England, estimate UK income tax on a gross salary of £112,000.",
                "tool_name": "uk_income_tax",
                "arguments": {"gross_income": 112000, "region": "england", "tax_year": "2026-27"},
            },
            {
                "id": "pf_uk_2",
                "department": "personal_finance_us_eu",
                "kind": "call",
                "currency": "GBP",
                "user": "In Wales for 2026-27, calculate UK capital gains tax on £25,000 of net gains with £30,000 of taxable income.",
                "tool_name": "uk_capital_gains_tax",
                "arguments": {"net_gains": 25000, "taxable_income": 30000, "region": "wales", "tax_year": "2026-27"},
            },
            {
                "id": "pf_uk_3",
                "department": "personal_finance_us_eu",
                "kind": "call",
                "currency": "GBP",
                "user": "What is the 2026-27 adult ISA subscription limit in Northern Ireland?",
                "tool_name": "uk_allowance",
                "arguments": {"allowance": "isa", "region": "northern_ireland", "tax_year": "2026-27"},
            },
            # india_tax
            {
                "id": "in_1",
                "department": "india_tax",
                "kind": "call",
                "currency": "INR",
                "user": "Compare FY 2026-27 old and new tax regimes on a salaried gross income of ₹18,50,000 with ₹1,50,000 in 80C deductions.",
                "tool_name": "income_tax",
                "arguments": {"gross_salary": 1850000, "regime": "compare", "deductions_80c": 150000},
            },
            {
                "id": "in_2",
                "department": "india_tax",
                "kind": "call",
                "currency": "INR",
                "user": "If I invest ₹25,000 per month in an equity SIP for 12 years at 11.5% annual return, what will it grow to?",
                "tool_name": "sip_future_value",
                "arguments": {"monthly_amount": 25000, "annual_return_pct": 11.5, "years": 12, "currency": "INR"},
            },
            {
                "id": "in_3",
                "department": "india_tax",
                "kind": "call",
                "currency": "INR",
                "user": "I bought listed equity shares for ₹4,00,000 and sold them after 18 months for ₹7,50,000. Estimate capital gains tax.",
                "tool_name": "equity_capital_gains",
                "arguments": {"buy_value": 400000, "sell_value": 750000, "holding_months": 18},
            },
            {
                "id": "in_4",
                "department": "india_tax",
                "kind": "call",
                "currency": "INR",
                "user": "Calculate HRA exemption in Bengaluru for ₹9,00,000 annual basic salary, ₹3,60,000 HRA received, and ₹3,00,000 rent paid.",
                "tool_name": "hra_exemption",
                "arguments": {
                    "basic_annual": 900000,
                    "hra_received_annual": 360000,
                    "rent_paid_annual": 300000,
                    "city": "Bengaluru",
                },
            },
            # multi_turn
            {
                "id": "mt_1",
                "department": "investments",
                "kind": "multi_turn",
                "currency": "USD",
                "turns": [
                    {
                        "user": "What is the Macaulay duration of a $1,000 bond paying 5% annual coupon at 6% yield for 8 years?",
                        "tool_name": "macaulay_duration",
                        "arguments": {"face_value": 1000, "coupon_rate_pct": 5, "yield_pct": 6, "years": 8},
                    },
                    {
                        "user": "Now recompute the duration if yield rises to 7.5%.",
                        "tool_name": "macaulay_duration",
                        "arguments": {"face_value": 1000, "coupon_rate_pct": 5, "yield_pct": 7.5, "years": 8},
                    },
                ],
            },
            # abstain
            {
                "id": "abs_1",
                "department": "investments",
                "kind": "abstain",
                "currency": "USD",
                "target_tool": "bond_price",
                "user": "Should I move my entire retirement portfolio into long-term Treasury bonds next month?",
                "assistant_reply": "I cannot give personalized investment advice or predict market timing; no calculator tool applies here.",
            },
        ]
        for sample in samples:
            with self.subTest(id=sample["id"]):
                row, err, meta = v8.verify_and_build_teacher_row(sample)
                self.assertIsNone(err, f"{sample['id']} failed: {err}")
                self.assertIsNotNone(row)
                self.assertEqual(set(row), {"messages", "tools", "reasoning_effort"})
                self.assertEqual(row["reasoning_effort"], "none")
                self.assertTrue(assemble_b28.row_passes_replay(row))
                self.assertEqual(v5.unsourced_numbers(row), set())
                self.assertEqual(meta["department"], sample["department"])
                if sample["kind"] == "abstain":
                    self.assertNotIn(
                        "FY 2026-27", row["messages"][0]["content"] if row["messages"][0]["role"] == "system" else ""
                    )

    def test_rejects_ungrounded_args_and_jurisdiction_mix(self):
        # Invented argument 999 not in prompt
        bad_args = {
            "id": "bad_1",
            "department": "accounting",
            "kind": "call",
            "currency": "USD",
            "user": "Revenue is $1,000,000 and COGS is $600,000. Gross margin?",
            "tool_name": "gross_margin",
            "arguments": {"revenue": 1000000, "cogs": 999000},
        }
        row, err, _ = v8.verify_and_build_teacher_row(bad_args)
        self.assertIsNone(row)
        self.assertTrue(err.startswith("ungrounded_args:"))

        # Jurisdiction mismatch: US term in INR row
        bad_jur = {
            "id": "bad_2",
            "department": "india_tax",
            "kind": "call",
            "currency": "INR",
            "user": "Compute my IRS 401k tax on ₹15,00,000 under the new regime.",
            "tool_name": "income_tax",
            "arguments": {"gross_salary": 1500000, "regime": "new"},
        }
        row, err, _ = v8.verify_and_build_teacher_row(bad_jur)
        self.assertIsNone(row)
        self.assertEqual(err, "jurisdiction_fail")

        # Numeral inside abstain reply
        bad_abs = {
            "id": "bad_3",
            "department": "investments",
            "kind": "abstain",
            "currency": "USD",
            "user": "Will tech stocks rise this year?",
            "assistant_reply": "Stocks average 10% historically, so I cannot predict this year.",
        }
        row, err, _ = v8.verify_and_build_teacher_row(bad_abs)
        self.assertIsNone(row)
        self.assertEqual(err, "nocall_contains_numeral")


class ReviewFilterTests(unittest.TestCase):
    def test_drops_ask_and_locale_rows(self):
        ask = {
            "id": "ask_1",
            "department": "corporate_finance",
            "kind": "ask",
            "currency": "USD",
            "user": "Find our WACC with $400M equity at 10% and $200M debt at 5%.",
            "assistant_reply": "What corporate tax rate should I use to compute the after-tax cost of debt?",
        }
        self.assertEqual(v8.verify_and_build_teacher_row(ask)[1], "ask_dropped")
        for name, args in (
            ("format_money", {"amount": 442326.89, "currency": "USD"}),
            ("round_money", {"amount": 442326.89, "places": 0}),
            ("parse_money", {"text": "$7,500"}),
        ):
            item = {
                "id": f"loc_{name}",
                "department": "personal_finance_us_eu",
                "kind": "call",
                "currency": "USD",
                "user": "$7,500 at 6.3% for 30 years: what does it grow to?",
                "tool_name": name,
                "arguments": args,
            }
            with self.subTest(tool=name):
                self.assertEqual(v8.verify_and_build_teacher_row(item)[1], f"locale_tool_dropped:{name}")

    def test_ratio_answer_has_no_percent(self):
        item = {
            "id": "acc_2",
            "department": "accounting",
            "kind": "call",
            "currency": "USD",
            "user": "Current assets are $3,600,000 and current liabilities are $2,400,000. Compute the current ratio.",
            "tool_name": "ratio",
            "arguments": {"numerator": 3600000, "denominator": 2400000},
        }
        row, err, _ = v8.verify_and_build_teacher_row(item)
        self.assertIsNone(err)
        self.assertIn("1.5", row["messages"][-1]["content"])
        self.assertNotIn("%", row["messages"][-1]["content"])

    def test_fresh_99_call_gate_catches_same_call(self):
        args = {"monthly_amount": 20000, "annual_return_pct": 8, "years": 10, "currency": "INR"}
        fresh_item = {
            "id": "fresh-x",
            "tool": "sip_future_value",
            "turns": [{"user": "Ten-year SIP of ₹20,000 at 8%: final corpus?", "args": args}],
        }
        corpus = v8.fresh_99_corpus(json.dumps(fresh_item) + "\n")
        item = {
            "id": "t_india_tax_01085_4",
            "department": "india_tax",
            "kind": "call",
            "currency": "INR",
            "user": "What will be the value after 10 years if I start a SIP of ₹20,000 per month with an expected 8% return annually?",
            "tool_name": "sip_future_value",
            "arguments": args,
        }
        row, err, _ = v8.verify_and_build_teacher_row(item)
        self.assertIsNone(err)
        texts = [m["content"] for m in row["messages"] if m["role"] == "user"]
        self.assertEqual(corpus.hit(texts, assemble_b28.row_call_keys(row)), "exact_call")

    def test_identical_call_cap(self):
        row = {
            "messages": [
                {"role": "assistant", "tool_calls": [{"function": {"name": "uk_allowance", "arguments": {}}}]}
            ]
        }
        counts = Counter()
        kept = 0
        for _ in range(6):
            keys = v8.under_call_cap(row, counts)
            if keys is not None:
                counts.update(keys)
                kept += 1
        self.assertEqual(kept, v8.MAX_CALL_REPEATS)

    def test_replay_reject_drops_locale_calls_and_advice_phrase(self):
        call = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "format_money", "arguments": {}}}],
        }
        advice = {"role": "assistant", "content": "The SIP is Better for you here."}
        ok = {"role": "assistant", "content": "Total interest is $1,200.00."}
        user = {"role": "user", "content": "which is better for you?"}
        self.assertEqual(v8.replay_reject({"messages": [user, call]}), "locale_tool")
        self.assertEqual(v8.replay_reject({"messages": [user, advice]}), "advice_phrase")
        self.assertIsNone(v8.replay_reject({"messages": [user, ok]}))

    def test_quota_is_exact_and_proportional(self):
        q = v8._quota(400, {"india_tax": 213, "investments": 343, "accounting": 0})
        self.assertEqual(sum(q.values()), 400)
        self.assertEqual(q["accounting"], 0)
        self.assertLessEqual(q["india_tax"], 213)
        self.assertEqual(v8._quota(4400, v8.MIX_DEPT_ROWS), v8.MIX_DEPT_ROWS)


class BudgetAndPlanTests(unittest.TestCase):
    def test_budget_tracker_enforces_hard_caps(self):
        with self.assertRaises(ValueError):
            v8.BudgetTracker(nebius_cap=25.0, baseten_cap=10.0)
        bt = v8.BudgetTracker(nebius_cap=0.50, baseten_cap=0.50, total_cap=0.75)
        bt.reserve("nebius", 0.40)
        with self.assertRaises(v8.BudgetExceededError):
            bt.reserve("nebius", 0.15)
        bt.settle("nebius", "deepseek-ai/DeepSeek-V4.1-Flash-1017", 0.40, 100_000, 100_000)
        self.assertAlmostEqual(bt.spent["nebius"], 0.15, places=6)

    def test_plan_teacher_tasks_is_deterministic_and_covers_all_departments(self):
        targets = dict.fromkeys(v8.DEPARTMENTS, 30)
        t1 = v8.plan_teacher_tasks(targets, seed=42)
        t2 = v8.plan_teacher_tasks(targets, seed=42)
        self.assertEqual(json.dumps(t1, sort_keys=True), json.dumps(t2, sort_keys=True))
        self.assertEqual({t["department"] for t in t1}, set(v8.DEPARTMENTS))


if __name__ == "__main__":
    unittest.main()
