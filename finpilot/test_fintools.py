"""Checks fintools against published examples and hand formulas. Run: python3 -m unittest test_fintools -v"""

import hashlib
import json
import unittest
from decimal import Decimal
from unittest.mock import Mock, patch

from fintools import (
    ALL_TOOL_SCHEMAS,
    ALL_TOOLS,
    COMMON_TOOL_SCHEMAS,
    TOOL_SCHEMAS,
    TOOLS,
    call_tool,
    emi,
    equity_capital_gains,
    fd_maturity,
    format_money,
    goal_plan,
    hra_exemption,
    income_tax,
    inflation_adjust,
    npv_irr,
    parse_money,
    percent_change,
    real_return,
    retirement_corpus,
    round_money,
    sip_future_value,
    tvm,
)


class IndiaTax(unittest.TestCase):
    def test_new_regime_15_lakh(self):  # taxable 14.25L: 93,750 + 4% cess
        self.assertEqual(income_tax(1_500_000, "new")["total_tax"], 97_500)

    def test_new_regime_12_75_lakh_is_nil(self):  # taxable 12L, rebate 60,000
        self.assertEqual(income_tax(1_275_000, "new")["total_tax"], 0)

    def test_marginal_relief_just_above_12_lakh(self):
        o = income_tax(1_285_000, "new")  # taxable 12.10L: slab tax 61,500, capped at the 10,000 excess
        self.assertEqual((o["tax_on_slabs"], o["rebate_or_relief"], o["total_tax"]), (61_500, 51_500, 10_400))

    def test_old_regime_rebate_at_5_lakh(self):
        self.assertEqual(income_tax(550_000, "old")["total_tax"], 0)  # taxable 5L: 12,500 fully rebated
        self.assertEqual(income_tax(560_000, "old")["total_tax"], 15_080)  # taxable 5.1L: 14,500 + cess, no relief

    def test_every_slab_boundary(self):
        # Section 202 and Finance Act 2026 First Schedule Part I-B, on taxable income.
        boundaries = (
            ("new", 75_000, 400_000, (0, 0, 5)),
            ("new", 75_000, 800_000, (19_995, 20_000, 20_010)),
            ("new", 75_000, 1_200_000, (59_990, 60_000, 60_015)),
            ("new", 75_000, 1_600_000, (119_985, 120_000, 120_020)),
            ("new", 75_000, 2_000_000, (199_980, 200_000, 200_025)),
            ("new", 75_000, 2_400_000, (299_975, 300_000, 300_030)),
            ("old", 50_000, 250_000, (0, 0, 5)),
            ("old", 50_000, 500_000, (12_495, 12_500, 12_520)),
            ("old", 50_000, 1_000_000, (112_480, 112_500, 112_530)),
        )
        for regime, deduction, threshold, expected in boundaries:
            for offset, base in zip((-100, 0, 100), expected, strict=True):
                with self.subTest(regime=regime, threshold=threshold, offset=offset):
                    result = income_tax(threshold + offset + deduction, regime)
                    self.assertEqual(result["taxable_income"], threshold + offset)
                    self.assertEqual(result["tax_on_slabs"], base)

    def test_every_rebate_threshold(self):
        for regime, gross, rebates, before_cess in (
            ("new", 1_275_000, (59_990, 60_000, 59_915), (0, 0, 100)),
            ("old", 550_000, (12_495, 12_500, 0), (0, 0, 12_520)),
        ):
            for offset, rebate, tax in zip((-100, 0, 100), rebates, before_cess, strict=True):
                with self.subTest(regime=regime, offset=offset):
                    result = income_tax(gross + offset, regime)
                    self.assertEqual(result["rebate_or_relief"], rebate)
                    self.assertEqual(result["tax_on_slabs"] - rebate, tax)

    def test_marginal_relief_cutoff(self):
        # Before statutory rounding, relief ends where 60,000 + .15*x = x.
        for excess, expected_relief in ((70_560, 24), (70_580, 7), (70_590, 0), (70_600, 0)):
            with self.subTest(excess=excess):
                result = income_tax(1_275_000 + excess, "new")
                self.assertEqual(result["rebate_or_relief"], expected_relief)

    def test_standard_deduction_cannot_exceed_salary(self):
        for regime, cap in (("new", 75_000), ("old", 50_000)):
            for salary in (0, cap - 10, cap, cap + 10):
                with self.subTest(regime=regime, salary=salary):
                    result = income_tax(salary, regime)
                    self.assertEqual(result["deductions"]["standard_deduction"], min(cap, salary))
                    self.assertEqual(result["taxable_income"], max(0, salary - cap))

    def test_total_income_and_tax_round_to_tens(self):
        result = income_tax(1_275_006, "new")
        self.assertEqual((result["taxable_income"], result["total_tax"]), (1_200_010, 10))

    def test_section_516_discards_paise_then_rounds_half_up(self):
        for salary, taxable, tax in ((1_275_004.99, 1_200_000, 0), (1_275_005, 1_200_010, 10)):
            with self.subTest(salary=salary):
                result = income_tax(salary, "new")
                self.assertEqual((result["taxable_income"], result["total_tax"]), (taxable, tax))

    def test_paise_inputs_reach_section_516_exactly(self):
        # 551005.07 - 50000 - 1000.07 is exactly 500005, which rounds to 500010 and loses the s.156(1) rebate;
        # binary floats give 500004.99999999994 and keep it.
        result = income_tax(551_005.07, "old", deductions_80c=1_000.07)
        self.assertEqual((result["taxable_income"], result["total_tax"]), (500_010, 13_000))

    def test_section_126_caps_already_eligible_health_deductions(self):
        result = income_tax(1_200_000, deductions_80d=110_000)
        self.assertEqual(result["old_regime"]["deductions"]["80d"], 100_000)
        self.assertEqual(result["old_regime"]["taxable_income"], 1_050_000)
        self.assertEqual(result["new_regime"]["taxable_income"], 1_125_000)

    def test_surcharge_limit_uses_taxable_income(self):
        self.assertEqual(income_tax(5_075_000, "new").get("total_tax"), 1_123_200)
        self.assertIn("error", income_tax(5_075_010, "new"))

    def test_surcharge_screen_applies_to_each_requested_regime_after_rounding(self):
        self.assertEqual(income_tax(5_075_004.99, "new")["taxable_income"], 5_000_000)
        self.assertIn("error", income_tax(5_075_005, "new"))
        self.assertIn("error", income_tax(5_075_000, "old"))
        self.assertIn("error", income_tax(5_075_000, "compare"))
        result = income_tax(5_075_000, "compare", deductions_80c=25_000)
        self.assertEqual(result["new_regime"]["taxable_income"], 5_000_000)
        self.assertEqual(result["old_regime"]["taxable_income"], 5_000_000)

    def test_equal_tax_is_a_tie(self):  # 5L: new regime nil, old regime taxable 4.5L fully rebated
        self.assertEqual({k: income_tax(500_000)[k] for k in ("better_regime", "saving")},
                         {"better_regime": "tie", "saving": 0})

    def test_loss_set_off_depends_on_loss_type(self):  # ss.108 and 111
        self.assertIn("short-term or long-term", equity_capital_gains(100_000, 90_000, 6)["note"])
        self.assertIn("only against long-term", equity_capital_gains(100_000, 90_000, 13)["note"])
        self.assertIn("No gain and no loss", equity_capital_gains(100_000, 100_000, 13)["note"])

    def test_unknown_regime_is_an_error(self):
        self.assertIn("regime must be", json.loads(call_tool("income_tax", {"gross_salary": 1, "regime": "x"}))["error"])

    def test_ltcg_exemption_edge(self):
        self.assertEqual(equity_capital_gains(100_000, 225_000, 13)["total_tax"], 0)  # gain = 1.25L exemption
        self.assertEqual(equity_capital_gains(100_000, 325_000, 13)["total_tax"], 13_000)  # 1L taxable at 12.5% + cess
        self.assertEqual(equity_capital_gains(100_000, 225_000, 13, other_ltcg_this_year=125_000)["total_tax"], 16_250)
        self.assertEqual(equity_capital_gains(100_000, 225_000, 12)["type"], "STCG")  # long term needs > 12 months

    def test_equity_holding_period_and_tax(self):
        for months, kind, rate, total in ((11, "STCG", 20, 28_080), (12, "STCG", 20, 28_080),
                                          (13, "LTCG", 12.5, 1_300)):
            with self.subTest(months=months):
                result = equity_capital_gains(100_000, 235_000, months)
                self.assertEqual((result["type"], result["rate_pct"], result["total_tax"]), (kind, rate, total))

    def test_equity_gains_stay_inside_the_no_surcharge_scope(self):
        # Total income = gain + earlier LTCG + at least the 2.5 lakh basic exemption, rounded under s.516.
        self.assertIn("error", equity_capital_gains(2_705_000, 8_115_000, 24, 50_000))  # eval-3-192 at f63f89ff
        for sale, other, in_scope in ((4_850_000, 0, True), (4_850_004.99, 0, True), (4_850_005, 0, False),
                                      (4_800_000, 50_000, True), (4_800_000, 50_005, False)):
            with self.subTest(sale=sale, other=other):
                result = equity_capital_gains(100_000, sale, 13, other)
                self.assertEqual("error" not in result, in_scope)
        edge = equity_capital_gains(100_000, 4_850_000, 13)
        self.assertIn("at most Rs 50 lakh, so no surcharge", edge["assumes"])
        self.assertEqual(edge["total_tax"], 601_250)  # 46.25L taxable at 12.5% + cess
        self.assertEqual(equity_capital_gains(10_000_000, 100_000, 13)["total_tax"], 0)  # a loss needs no screen

    def test_equity_annual_exemption_and_loss_boundaries(self):
        for gain, other, taxable in ((124_900, 0, 0), (125_100, 0, 100),
                                     (50_000, 74_900, 0), (50_000, 75_100, 100)):
            with self.subTest(gain=gain, other=other):
                result = equity_capital_gains(100_000, 100_000 + gain, 13, other)
                self.assertEqual(result["taxable_gain"], taxable)
        for sale in (90_000, 100_000):
            for months in (12, 13):
                with self.subTest(sale=sale, months=months):
                    result = equity_capital_gains(100_000, sale, months)
                    self.assertEqual((result["net_gain_after_tax"], result["total_tax"]), (sale - 100_000, 0))

    def test_hra_eight_metro_cities(self):
        for city in ("Mumbai", "Kolkata", "Delhi", "Chennai", "Hyderabad", "Pune", "Ahmedabad", "Bengaluru",
                     "Bangalore", " New Delhi ", "BOMBAY", "Calcutta", "Madras"):
            o = hra_exemption(600_000, 360_000, 480_000, city)
            self.assertTrue(o["metro"], city)
            self.assertEqual(o["exemption"], 300_000, city)  # least of 3.6L, 4.2L, 50% of 6L
        for city in ("Jaipur", "Noida", "Gurugram"):
            o = hra_exemption(600_000, 360_000, 480_000, city)
            self.assertFalse(o["metro"], city)
            self.assertEqual(o["exemption"], 240_000, city)  # 40% of 6L

    def test_hra_limiting_terms_and_regime(self):
        for rent, allowance, expected in ((0, 300_000, 0), (60_000, 300_000, 0), (60_010, 300_000, 10),
                                          (480_000, 100_000, 100_000)):
            with self.subTest(rent=rent, allowance=allowance):
                hra = hra_exemption(600_000, allowance, rent, "Pune")
                self.assertEqual(hra["exemption"], expected)
                self.assertEqual(hra["taxable_hra"], allowance - expected)
        result = income_tax(1_500_000, hra_exemption=100_000)
        self.assertEqual(result["new_regime"]["taxable_income"], 1_425_000)
        self.assertEqual(result["old_regime"]["taxable_income"], 1_350_000)


class Universal(unittest.TestCase):
    def test_emi_published(self):
        self.assertEqual(emi(1_000_000, 12, 12)["emi"], 88_849)

    def test_mortgage_usd(self):
        r, n = 6.5 / 1200, 360
        o = emi(300_000, 6.5, n, currency="USD")
        self.assertEqual(o["emi"], round(300_000 * r * (1 + r) ** n / ((1 + r) ** n - 1)))
        self.assertEqual(o["currency"], "USD")

    def test_sip(self):
        i, n = 0.01, 120
        self.assertEqual(sip_future_value(10_000, 12, 10)["future_value"], round(10_000 * (1 + i) * ((1 + i) ** n - 1) / i))

    def test_fd_and_cd(self):
        self.assertEqual(fd_maturity(100_000, 7, 5)["maturity_value"], round(100_000 * 1.0175 ** 20))
        o = fd_maturity(10_000, 4.5, 2, "daily", "USD")
        self.assertEqual((o["maturity_value"], o["currency"]), (round(10_000 * (1 + 0.045 / 365) ** 730), "USD"))

    def test_inflation(self):
        o = inflation_adjust(100_000, 10, 6)
        self.assertEqual((o["future_cost"], o["todays_value_of_amount_then"]), (round(1e5 * 1.06 ** 10), round(1e5 / 1.06 ** 10)))

    def test_goal_plan(self):
        future, i, n = 1_000_000 * 1.06 ** 10, 0.01, 120
        o = goal_plan(1_000_000, 10, 12, inflation_pct=6)
        self.assertEqual(o["future_target"], round(future))
        self.assertEqual(o["monthly_sip_needed"], round(future / ((1 + i) * ((1 + i) ** n - 1) / i)))
        self.assertEqual(o["lump_sum_needed_today"], round(future / (1 + i) ** n))
        # paying that SIP reaches the goal, within the rounding of the SIP amount
        self.assertAlmostEqual(sip_future_value(o["monthly_sip_needed"], 12, 10)["future_value"], future, delta=300)

    def test_retirement_corpus_by_summation(self):
        first = 12 * 50_000 * 1.06 ** 25
        corpus = sum(first * 1.06 ** k / 1.10 ** k for k in range(25))  # each year's expense paid at its start
        o = retirement_corpus(50_000, 25, 25, 10, 6)
        self.assertEqual((o["first_year_expense"], o["corpus_needed"]), (round(first), round(corpus)))
        # one effective annual rate in both phases: the monthly saving rate is its equivalent (1.10)^(1/12) - 1
        # (OpenStax, stated vs effective rates: https://openstax.org/books/principles-finance-2e/pages/8-4-stated-versus-effective-rates)
        i, n = 1.10 ** (1 / 12) - 1, 300
        self.assertEqual(o["monthly_sip_needed"], round(corpus / ((1 + i) * ((1 + i) ** n - 1) / i)))

    def test_retirement_return_equals_inflation(self):
        o = retirement_corpus(4_000, 20, 30, 3, 3, currency="USD")
        self.assertEqual(o["corpus_needed"], round(30 * 48_000 * 1.03 ** 20))

    def test_goal_horizon_is_whole_months(self):  # 1.04 years is 12 months for inflation and investing alike
        o = goal_plan(1_200, 1.04, 0, inflation_pct=10)
        self.assertEqual((o["horizon_months"], o["future_target"], o["monthly_sip_needed"]), (12, 1_320, 110))

    def test_savings_cover_goal(self):
        o = goal_plan(100_000, 5, 10, current_savings=1_000_000)
        self.assertEqual((o["shortfall"], o["monthly_sip_needed"]), (0, 0))

    def test_zero_rates_and_zero_duration_where_defined(self):
        self.assertEqual(emi(1_200, 0, 12)["emi"], 100)
        self.assertEqual(sip_future_value(100, 0, 2, annual_step_up_pct=25)["future_value"], 2_700)
        self.assertEqual(sip_future_value(100, 10, 0)["future_value"], 0)
        self.assertEqual(fd_maturity(1_200, 0, 2)["maturity_value"], 1_200)
        self.assertEqual(inflation_adjust(1_200, 0, 6)["future_cost"], 1_200)
        self.assertEqual(goal_plan(1_200, 1, 0, current_savings=600)["monthly_sip_needed"], 50)
        result = retirement_corpus(100, 1, 2, 0, 0, current_savings=1_200)
        self.assertEqual((result["corpus_needed"], result["monthly_sip_needed"]), (2_400, 100))

    def test_deflation_and_negative_investment_return(self):
        result = inflation_adjust(1_000, 2, -10)
        self.assertEqual((result["future_cost"], result["todays_value_of_amount_then"]), (810, 1_235))
        factor = sum(Decimal(".99") ** month for month in range(1, 13))
        self.assertEqual(sip_future_value(100, -12, 1)["future_value"], round(100 * factor))
        self.assertEqual(goal_plan(1_200, 1, -12)["monthly_sip_needed"], round(1_200 / factor))

    def test_retirement_near_equal_rates(self):
        for rate in ("5.999999999999", "6", "6.000000000001"):
            with self.subTest(rate=rate):
                growth = Decimal("1.06")
                earned = 1 + Decimal(rate) / 100
                first_year = 12 * 4_000 * growth**20
                expected = round(sum(first_year * (growth / earned) ** year for year in range(30)))
                self.assertEqual(retirement_corpus(4_000, 20, 30, float(rate), 6)["corpus_needed"], expected)

    def test_goal_due_now_has_immediate_shortfall(self):
        result = goal_plan(12_000, 0, 6, current_savings=2_000)
        self.assertEqual(result["lump_sum_needed_today"], 10_000)
        self.assertIsNone(result["monthly_sip_needed"])

    def test_retiring_now_has_immediate_shortfall(self):
        result = retirement_corpus(1_000, 0, 1, 6, 2, current_savings=2_000)
        self.assertEqual((result["corpus_needed"], result["lump_sum_needed_today"]), (12_000, 10_000))
        self.assertIsNone(result["monthly_sip_needed"])

    def test_emi_tiny_nonzero_rate(self):
        self.assertEqual(emi(1_200, 1e-14, 12)["emi"], 100)

    def test_emi_large_but_finite_payment(self):
        self.assertEqual(emi(1_000_000, 120, 10_000)["emi"], 100_000)


class CallTool(unittest.TestCase):
    def test_inr_sip_reply_supplies_grouped_amounts_alongside_numeric_amounts(self):
        args = {"monthly_amount": 123_456, "annual_return_pct": 0, "years": 100}
        for registry in (TOOLS, ALL_TOOLS):
            with self.subTest(registry_size=len(registry)):
                payload = call_tool("sip_future_value", args, tools=registry)
                self.assertIn("₹14,81,47,200", payload)
                result = json.loads(payload)
                self.assertEqual(result.pop("formatted"), {
                    "future_value": "₹14,81,47,200",
                    "invested": "₹14,81,47,200",
                    "gains": "₹0",
                    "final_monthly_amount": "₹1,23,456",
                })
                self.assertEqual(result, sip_future_value(**args))

    def test_inr_retirement_reply_distinguishes_zero_from_unavailable_payment(self):
        args = {"monthly_expense_today": 750_000, "years_to_retirement": 1, "years_in_retirement": 30,
                "annual_return_pct": 0, "inflation_pct": 0, "current_savings": 270_000_000}
        result = json.loads(call_tool("retirement_corpus", args))
        self.assertEqual(result.pop("formatted"), {
            "corpus_needed": "₹27,00,00,000",
            "monthly_sip_needed": "₹0",
            "lump_sum_needed_today": "₹0",
            "first_year_expense": "₹90,00,000",
            "savings_grow_to": "₹27,00,00,000",
            "shortfall": "₹0",
        })
        self.assertEqual(result, retirement_corpus(**args))

        result = json.loads(call_tool("retirement_corpus", {**args, "years_to_retirement": 0}))
        self.assertIsNone(result["monthly_sip_needed"])
        self.assertNotIn("monthly_sip_needed", result["formatted"])

    def test_inr_reply_preserves_negative_amount_sign(self):
        args = {"monthly_amount": 100_000, "annual_return_pct": -12, "years": 1}
        result = json.loads(call_tool("sip_future_value", args))
        gain = result["gains"]
        self.assertLess(gain, 0)
        self.assertEqual(parse_money(result["formatted"]["gains"], "en-IN"), {"amount": gain, "currency": "INR"})

    def test_usd_projections_keep_their_wire_format(self):
        for name, params in (
            ("sip_future_value", {"monthly_amount": 100_000, "years": 1}),
            ("retirement_corpus", {"monthly_expense_today": 1_000, "years_to_retirement": 1,
                                   "years_in_retirement": 30, "inflation_pct": 2}),
        ):
            with self.subTest(tool=name):
                args = {**params, "annual_return_pct": 8, "currency": "USD"}
                self.assertEqual(call_tool(name, args), json.dumps(TOOLS[name](**args)))

    def test_custom_tool_with_projection_name_keeps_its_wire_format(self):
        name = "sip_future_value"
        result = {"currency": "INR", "future_value": 1_234_567}

        def custom_projection():
            return result

        registry = {name: custom_projection}
        self.assertEqual(call_tool(name, {}, tools=registry), json.dumps(result))
        with patch("fintools.TOOLS", {}):
            self.assertEqual(call_tool(name, {}, tools=registry), json.dumps(result))

    def test_inr_reply_skips_missing_and_none_amounts(self):
        name = "retirement_corpus"
        result = {"currency": "INR", "corpus_needed": 1_234_567, "monthly_sip_needed": None}
        with patch.dict(TOOLS, {name: lambda: result}):
            reply = json.loads(call_tool(name, {}))
        self.assertEqual(reply.pop("formatted"), {"corpus_needed": "₹12,34,567"})
        self.assertEqual(reply, result)

    def test_projection_results_without_currency_keep_their_wire_format(self):
        name = "sip_future_value"
        for result in ({"future_value": 1_234_567}, [1_234_567]):
            with self.subTest(result=result), patch.dict(TOOLS, {name: Mock(return_value=result)}):
                self.assertEqual(call_tool(name, {}), json.dumps(result))

    def test_formatting_failure_returns_original_numeric_reply(self):
        name = "sip_future_value"
        args = {"monthly_amount": 123_456, "annual_return_pct": 0, "years": 2}
        expected = json.dumps(sip_future_value(**args))
        with patch("fintools.format_money", side_effect=[{"formatted": "₹29,62,944"}, ValueError("bad amount")]):
            self.assertEqual(call_tool(name, args), expected)

    def test_dict_and_json_arguments_agree(self):
        args = {"principal": 300_000, "annual_rate_pct": 6.5, "tenure_months": 360, "currency": "USD"}
        self.assertEqual(call_tool("emi", args), call_tool("emi", json.dumps(args)))

    def test_unknown_currency_is_an_error(self):
        self.assertIn("currency must be one of", json.loads(call_tool("inflation_adjust", {
            "amount": 1, "years": 1, "inflation_pct": 1, "currency": "EUR"}))["error"])

    def test_all_universal_tools_reject_currency(self):
        for name, args in (
            ("emi", {"principal": 100, "annual_rate_pct": 2, "tenure_months": 12}),
            ("sip_future_value", {"monthly_amount": 100, "annual_return_pct": 2, "years": 1}),
            ("fd_maturity", {"principal": 100, "annual_rate_pct": 2, "years": 1}),
            ("inflation_adjust", {"amount": 100, "years": 1, "inflation_pct": 2}),
            ("goal_plan", {"target_today": 100, "years": 1, "annual_return_pct": 2}),
            ("retirement_corpus", {"monthly_expense_today": 100, "years_to_retirement": 1,
                                   "years_in_retirement": 1, "annual_return_pct": 2, "inflation_pct": 1}),
        ):
            for currency in ("EUR", "usd", "", None):
                with self.subTest(tool=name, currency=currency):
                    result = json.loads(call_tool(name, {**args, "currency": currency}))
                    self.assertIn("currency must be one of", result.get("error", ""))

    def test_negative_amounts_or_periods_return_error(self):
        for name, args in (
            ("income_tax", {"gross_salary": -1, "regime": "old"}),
            ("emi", {"principal": 1_200, "annual_rate_pct": 0, "tenure_months": -12}),
            ("sip_future_value", {"monthly_amount": 100, "annual_return_pct": 0, "years": -1}),
            ("fd_maturity", {"principal": -100, "annual_rate_pct": 2, "years": 1}),
            ("inflation_adjust", {"amount": 100, "years": -1, "inflation_pct": 2}),
            ("goal_plan", {"target_today": 100, "years": 1, "annual_return_pct": 0, "current_savings": -1}),
            ("retirement_corpus", {"monthly_expense_today": 100, "years_to_retirement": 1,
                                   "years_in_retirement": -1, "annual_return_pct": 2, "inflation_pct": 1}),
            ("equity_capital_gains", {"buy_value": 100, "sell_value": 200, "holding_months": -1}),
            ("hra_exemption", {"basic_annual": 100, "hra_received_annual": -1, "rent_paid_annual": 50, "city": "Pune"}),
        ):
            with self.subTest(tool=name):
                self.assertIn("error", json.loads(call_tool(name, args)))

    def test_sip_years_are_bounded_before_the_monthly_loop(self):
        self.assertEqual(sip_future_value(100, 0, 100)["invested"], 120_000)
        for years in (101, 10**9, 1e300):
            with self.subTest(years=years):
                result = json.loads(call_tool("sip_future_value", {"monthly_amount": 100, "annual_return_pct": 8,
                                                                   "years": years}))
                self.assertIn("years must be at most 100", result["error"])

    def test_zero_loan_term_and_overflow_return_error(self):
        for name, args in (
            ("emi", {"principal": 100, "annual_rate_pct": 0, "tenure_months": 0}),
            ("fd_maturity", {"principal": 1e308, "annual_rate_pct": 20, "years": 10}),
        ):
            with self.subTest(tool=name):
                self.assertIn("error", json.loads(call_tool(name, args)))


class CommonMoney(unittest.TestCase):
    def test_money_spellings_normalize_exactly(self):
        examples = (
            ("17,04,000", 1_704_000, None),
            ("10.85L", 1_085_000, None),
            ("17.04 lakh", 1_704_000, None),
            ("4.8 Cr", 48_000_000, None),
            ("₹1.09 crore", 10_900_000, "INR"),
            ("₹12,34,56,789.50", 123_456_789.5, "INR"),
            ("$1,704,000.25", 1_704_000.25, "USD"),
            ("USD 1.5M", 1_500_000, "USD"),
            ("€2.3bn", 2_300_000_000, "EUR"),
            ("£.5k", 500, "GBP"),
            ("-£3.4k", -3_400, "GBP"),
            ("−1.25 GBP", -1.25, "GBP"),
            ("£9,007,199,254,740,993", 9_007_199_254_740_993, "GBP"),
        )
        for written, value, currency in examples:
            with self.subTest(written=written):
                parsed = parse_money(written)
                self.assertEqual(parsed, {"amount": value, "currency": currency})
                self.assertIs(type(parsed["amount"]), type(value))

    def test_locale_formats_match_cldr_and_round_trip(self):
        # UTS #35 Number Format Patterns uses 123456789 with #,##,##0 to give 12,34,56,789.
        expected = (
            ("INR", "en-IN", "₹12,34,56,789.25"),
            ("USD", "en-US", "$123,456,789.25"),
            ("GBP", "en-GB", "£123,456,789.25"),
            ("EUR", "de-DE", "123.456.789,25\u00a0€"),
            ("EUR", "fr-FR", "123\u202f456\u202f789,25\u00a0€"),
        )
        for currency, locale, written in expected:
            with self.subTest(locale=locale):
                self.assertEqual(format_money(123_456_789.25, currency, locale), {"formatted": written})
                self.assertEqual(parse_money(written, locale), {"amount": 123_456_789.25, "currency": currency})
        self.assertEqual(parse_money("1 234,50 EUR", "fr-FR")["amount"], 1_234.5)
        self.assertEqual(format_money(-1_235.5, "GBP", places=0)["formatted"], "-£1,236")
        self.assertEqual(format_money(-0.001, "USD")["formatted"], "$0.00")

    def test_money_rejects_ambiguous_or_malformed_input(self):
        for text, locale in (
            ("1,2,345", None),
            ("1,234,56", None),
            ("3.5.0", None),
            ("$5 EUR", None),
            ("--5", None),
            ("3.5mm", None),
            ("1,704,000", "en-IN"),
            ("17,04,000", "en-US"),
            ("1.234,50", ""),
            ("$0.1234567890123456789", None),
        ):
            with self.subTest(text=text, locale=locale), self.assertRaises(ValueError):
                parse_money(text, locale)

    def test_default_euro_format_needs_locale_if_grouping_is_ambiguous(self):
        written = format_money(1_234, "EUR", places=0)["formatted"]
        with self.assertRaisesRegex(ValueError, "Pass locale"):
            parse_money(written)
        self.assertEqual(parse_money(written, "de-DE"), {"amount": 1_234, "currency": "EUR"})
        self.assertEqual(parse_money("€1.234", "en-GB"), {"amount": 1.234, "currency": "EUR"})
        self.assertEqual(parse_money("€1.234M"), {"amount": 1_234_000, "currency": "EUR"})
        for currency in ("EUR", "GBP", "INR", "USD"):
            for amount in (12, 1_234, 12_345, 123_456, 1_234_567):
                for places in (0, 2):
                    written = format_money(amount, currency, places=places)["formatted"]
                    try:
                        parsed = parse_money(written)
                    except ValueError:
                        self.assertEqual(currency, "EUR")
                    else:
                        self.assertEqual(parsed, {"amount": amount, "currency": currency})

    def test_half_unit_and_cent_rounding(self):
        # IRS Form 1040 instructions, "Rounding Off to Whole Dollars": $1.39 -> $1 and $2.50 -> $3.
        for amount, places, expected in (
            (1.39, 0, 1),
            (2.50, 0, 3),
            (0.5, 0, 1),
            (-2.5, 0, -3),
            (1.005, 2, 1.01),
            (-1.005, 2, -1.01),
            (2.4999, 0, 2),
        ):
            with self.subTest(amount=amount, places=places):
                self.assertEqual(round_money(amount, places), {"amount": expected})

    def test_bls_percent_change(self):
        # BLS CPI Math Calculations, p. 1: 239.261 to 240.236, reported as a 0.4% increase.
        result = percent_change(239.261, 240.236)["change_pct"]
        self.assertAlmostEqual(result, 0.407505, places=6)
        self.assertEqual(round_money(result, 1)["amount"], 0.4)
        self.assertEqual(percent_change(120, 90), {"change_pct": -25})
        with self.assertRaises(ValueError):
            percent_change(0, 50)

    def test_hmrc_time_value_example_in_all_directions(self):
        # HMRC CFM21180 Example 1: £100,000 today, £121,000 after two years at 10%.
        values = {"pv": 100_000, "fv": 121_000, "pmt": 0, "rate_pct": 10, "n": 2}
        for target, expected in values.items():
            with self.subTest(target=target):
                answer = tvm(target, **{key: value for key, value in values.items() if key != target})
                self.assertAlmostEqual(answer[target], expected, places=8)
        self.assertEqual(tvm("fv", pv=12, pmt=4, rate_pct=0, n=3), {"fv": 24})
        self.assertEqual(tvm("n", pv=12, pmt=4, rate_pct=0, fv=24), {"n": 3})
        self.assertEqual(tvm("rate_pct", pv=12, pmt=4, fv=24, n=3), {"rate_pct": 0})
        self.assertAlmostEqual(tvm("rate_pct", pv=100, fv=81, n=2)["rate_pct"], -10)

    def test_nrcs_amortization_example(self):
        # USDA NRCS Compound Interest and Annuity Tables, p. 3: $149.03 on $1,000, 8%, ten payments.
        payment = tvm("pmt", pv=1_000, fv=0, rate_pct=8, n=10)["pmt"]
        self.assertEqual(round_money(-payment, 2)["amount"], 149.03)
        self.assertAlmostEqual(tvm("rate_pct", pv=1_000, fv=0, pmt=payment, n=10)["rate_pct"], 8)
        self.assertAlmostEqual(tvm("n", pv=1_000, fv=0, pmt=payment, rate_pct=8)["n"], 10)

    def test_tvm_rejects_underdetermined_or_inconsistent_parameters(self):
        for target, values in (
            ("fv", {"pv": 100, "fv": 200, "rate_pct": 5, "n": 2}),
            ("fv", {"pv": 100, "n": 2}),
            ("pmt", {"pv": 100, "fv": 100, "rate_pct": 5, "n": 0}),
            ("pmt", {"pv": 100, "fv": 120, "rate_pct": 5, "n": 1.5}),
            ("fv", {"pv": 100, "pmt": 10, "rate_pct": 5, "n": 1.5}),
            ("rate_pct", {"pv": 100, "fv": 100, "n": 0}),
            ("rate_pct", {"pv": 100, "pmt": -230, "fv": -362, "n": 2}),
            ("n", {"pv": 100, "fv": 90, "rate_pct": 5}),
        ):
            with self.subTest(target=target, values=values), self.assertRaises(ValueError):
                tvm(target, **values)

    def test_navfac_real_return(self):
        # NAVFAC P-442 p. 109, Eq. 10.2: nominal 3% and inflation 1.87933% give about 1.1% real.
        self.assertAlmostEqual(real_return(3, 1.87933)["real_return_pct"], 1.1, places=5)
        self.assertAlmostEqual(real_return(4.5, 2, 1_020)["real_amount"], 1_000)
        self.assertEqual(real_return(-100, -2)["real_return_pct"], -100)
        with self.assertRaises(ValueError):
            real_return(5, -100)

    def test_hmrc_discounted_cash_flow_examples(self):
        # HMRC CFM21180 Examples 1–2: the bond purchase price is rounded to whole units in Example 2.
        zero = npv_irr([-100_000, 0, 121_000], 10)
        self.assertAlmostEqual(zero["npv"], 0, places=8)
        self.assertAlmostEqual(zero["irr_pct"], 10, places=8)
        bond = npv_irr([-95_788, 5_000, 5_000, 5_000, 5_000, 105_000], 6)
        self.assertEqual(round_money(bond["irr_pct"], 2)["amount"], 6)
        self.assertAlmostEqual(bond["npv"], -0.363786, places=6)
        self.assertAlmostEqual(npv_irr([0, -100, 90], 0)["irr_pct"], -10)
        self.assertEqual(npv_irr([-100, 230, -132], 0), {"npv": -2, "irr_pct": None})
        self.assertEqual(npv_irr([0, 100, 200], 0), {"npv": 300, "irr_pct": None})

    def test_registry_matches_declared_schemas_and_executor(self):
        names = [schema["function"]["name"] for schema in ALL_TOOL_SCHEMAS]
        self.assertEqual((len(TOOL_SCHEMAS), len(COMMON_TOOL_SCHEMAS)), (9, 7))
        self.assertEqual(names, list(ALL_TOOLS))
        self.assertEqual(names[:9], list(TOOLS))
        # The frozen India prompt is byte-identical to the B17 contract (90be593b); extensions live in EXTENDED_TOOL_SCHEMAS.
        digest = hashlib.sha256(json.dumps(TOOL_SCHEMAS, sort_keys=True).encode()).hexdigest()
        self.assertEqual(digest, "1a3ff3137e5e49c4dd9d19e95b1dc2d89423d32e67fc36e9ecb5b4f707188d62")
        self.assertEqual(len(json.dumps(TOOL_SCHEMAS, sort_keys=True)), 8129)
        for schema in ALL_TOOL_SCHEMAS:
            parameters = schema["function"]["parameters"]
            if schema["function"]["name"] == "calculate":
                self.assertEqual(set(parameters), {"type", "properties", "required", "additionalProperties"})
                self.assertFalse(parameters["additionalProperties"])
            else:
                self.assertEqual(set(parameters), {"type", "properties", "required"})
        self.assertIn("error", json.loads(call_tool("parse_money", '{"text":"10.85L"}')))
        executed = call_tool("parse_money", '{"text":"10.85L"}', tools=ALL_TOOLS)
        self.assertEqual(json.loads(executed), {"amount": 1_085_000, "currency": None})
        for name, args in (
            ("parse_money", {"text": None}),
            ("format_money", {"amount": True, "currency": "USD"}),
            ("npv_irr", {"cash_flows": [False, 100], "rate_pct": 2}),
            ("round_money", {"amount": float("nan")}),
            ("percent_change", {"old": 3, "new": True}),
        ):
            with self.subTest(name=name):
                self.assertIn("error", json.loads(call_tool(name, args, tools=ALL_TOOLS)))


if __name__ == "__main__":
    unittest.main()
