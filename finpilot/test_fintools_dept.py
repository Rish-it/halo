"""Unit tests for department calculators against published worked examples and identities."""

import json
import math
import unittest

if __package__:
    from .fintools import ALL_TOOL_SCHEMAS, ALL_TOOLS, TOOL_SCHEMAS, TOOLS, call_tool
    from .fintools_dept import (
        bond_price,
        bond_yield,
        gross_margin,
        macaulay_duration,
        portfolio_return,
        ratio,
        wacc,
    )
else:
    from fintools import ALL_TOOL_SCHEMAS, ALL_TOOLS, TOOL_SCHEMAS, TOOLS, call_tool
    from fintools_dept import (
        bond_price,
        bond_yield,
        gross_margin,
        macaulay_duration,
        portfolio_return,
        ratio,
        wacc,
    )


class DeptToolsTests(unittest.TestCase):
    def test_hmrc_bond_price_and_yield_examples(self):
        # HMRC CFM21180 Example 2 (OGL v3.0): £100,000 par, 5% annual coupon, 5 years, 6% yield -> £95,788.
        # https://www.gov.uk/hmrc-internal-manuals/corporate-finance-manual/cfm21180#example-2
        px = bond_price(100_000, 5, 6, 5)
        self.assertEqual(round(px["price"]), 95_788)
        self.assertEqual(px["annual_coupon"], 5_000)
        ytm = bond_yield(100_000, 5, 95_788, 5)
        self.assertAlmostEqual(ytm["yield_pct"], 6.0, places=3)

        # HMRC CFM21700 (OGL v3.0): £2,000,000 par, 7.5% coupon, 3 years, £2,080,000 price -> 6.0035% yield.
        # https://www.gov.uk/hmrc-internal-manuals/corporate-finance-manual/cfm21700#impairment-of-afs-assets-example
        ytm2 = bond_yield(2_000_000, 7.5, 2_080_000, 3)
        self.assertAlmostEqual(ytm2["yield_pct"], 6.0035, places=3)
        px2 = bond_price(2_000_000, 7.5, 6.0035, 3)
        self.assertAlmostEqual(px2["price"], 2_080_000, delta=5.0)

        # Par bond identity: coupon rate == yield -> price == face value.
        self.assertAlmostEqual(bond_price(1_000, 8, 8, 10)["price"], 1_000.0, places=9)
        self.assertAlmostEqual(bond_yield(1_000, 8, 1_000, 10)["yield_pct"], 8.0, places=9)

    def test_macaulay_duration_identities(self):
        # UK DMO Glossary (Crown/OGL): present-value-weighted average time to cash flows.
        # https://www.dmo.gov.uk/glossary/
        # Zero-coupon bond duration equals maturity exactly.
        self.assertAlmostEqual(macaulay_duration(1_000, 0, 5.5, 7)["macaulay_duration"], 7.0, places=9)

        # Par-bond closed-form identity: D = ((1 + y) / y) * (1 - (1 + y)^(-n)).
        y, n = 0.10, 3
        expected_par_d = ((1 + y) / y) * (1 - (1 + y) ** (-n))
        res = macaulay_duration(1_000, 10, 10, 3)
        self.assertAlmostEqual(res["macaulay_duration"], expected_par_d, places=9)
        self.assertAlmostEqual(res["price"], 1_000.0, places=9)

        # First-order price-yield sensitivity identity: D = -((1 + y) / P) * dP/dy.
        face, c, y_pct, yrs = 100_000, 5.0, 6.0, 5
        eps = 1e-5
        p0 = bond_price(face, c, y_pct, yrs)["price"]
        dp_dy = (bond_price(face, c, y_pct + eps * 100, yrs)["price"] - bond_price(face, c, y_pct - eps * 100, yrs)["price"]) / (2 * eps)
        numeric_d = -((1 + y_pct / 100) / p0) * dp_dy
        self.assertAlmostEqual(macaulay_duration(face, c, y_pct, yrs)["macaulay_duration"], numeric_d, places=6)

    def test_wacc_examples(self):
        # Ofwat PR24 vanilla WACC structure (OGL v3.0): 45% equity at 5.10%, 55% debt at 3.15% -> 4.0275% (~4.03%).
        # https://www.ofwat.gov.uk/wp-content/uploads/2024/12/PR24-final-determinations-Aligning-risk-and-return-Allowed-return-appendix.pdf
        pr24 = wacc(45, 55, 5.10, 3.15, tax_rate_pct=0)
        self.assertAlmostEqual(pr24["wacc_pct"], 4.0275, places=6)
        self.assertAlmostEqual(pr24["equity_weight"], 0.45, places=9)
        self.assertAlmostEqual(pr24["debt_weight"], 0.55, places=9)

        # Corporate WACC with tax shield: 70M equity @ 10%, 30M debt @ 6%, 25% tax -> 8.35%.
        corp = wacc(70_000_000, 30_000_000, 10, 6, tax_rate_pct=25)
        self.assertAlmostEqual(corp["wacc_pct"], 8.35, places=9)
        self.assertAlmostEqual(corp["after_tax_cost_of_debt_pct"], 4.5, places=9)

    def test_portfolio_return_and_contributions(self):
        res = portfolio_return([0.5, 0.3, 0.2], [12.0, 6.0, -4.0])
        self.assertAlmostEqual(res["portfolio_return_pct"], 7.0, places=9)
        self.assertEqual([round(c, 6) for c in res["contributions_pct"]], [6.0, 1.8, -0.8])
        self.assertAlmostEqual(math.fsum(res["contributions_pct"]), res["portfolio_return_pct"], places=9)

    def test_ratios_and_gross_margin(self):
        # Standard accounting & banking ratios: current ratio, D/E, interest coverage, LTV, DSCR, common-size, gross margin.
        self.assertAlmostEqual(ratio(250_000, 125_000)["ratio"], 2.0)
        self.assertAlmostEqual(ratio(3_500_000, 5_000_000)["percent"], 70.0)
        self.assertAlmostEqual(ratio(694_000, 528_606)["ratio"], 694_000 / 528_606)
        gm = gross_margin(10_000_000, 4_000_000)
        self.assertEqual(gm["gross_profit"], 6_000_000.0)
        self.assertAlmostEqual(gm["gross_margin_pct"], 60.0)

    def test_validation_rejects_bad_inputs(self):
        for fn, args in (
            (bond_price, {"face_value": 0, "coupon_rate_pct": 5, "yield_pct": 5, "years": 3}),
            (bond_price, {"face_value": 1000, "coupon_rate_pct": 5, "yield_pct": -100, "years": 3}),
            (bond_price, {"face_value": 1000, "coupon_rate_pct": 5, "yield_pct": 5, "years": 2.5}),
            (bond_price, {"face_value": True, "coupon_rate_pct": 5, "yield_pct": 5, "years": 3}),
            (bond_yield, {"face_value": 1000, "coupon_rate_pct": 5, "price": 0, "years": 3}),
            (macaulay_duration, {"face_value": 1000, "coupon_rate_pct": 5, "yield_pct": 5, "years": 0}),
            (wacc, {"equity_value": 0, "debt_value": 0, "cost_of_equity_pct": 8, "cost_of_debt_pct": 4}),
            (wacc, {"equity_value": 50, "debt_value": 50, "cost_of_equity_pct": 8, "cost_of_debt_pct": 4, "tax_rate_pct": 105}),
            (portfolio_return, {"weights": [0.5, 0.4], "returns_pct": [10, 5]}),
            (portfolio_return, {"weights": [0.5, 0.5], "returns_pct": [10]}),
            (portfolio_return, {"weights": [True, 0.0], "returns_pct": [10, 5]}),
            (ratio, {"numerator": 10, "denominator": 0}),
            (gross_margin, {"revenue": 0, "cogs": 0}),
        ):
            with self.subTest(fn=fn.__name__, args=args), self.assertRaises(ValueError):
                fn(**args)

    def test_registered_in_all_tools_while_frozen_tools_unchanged(self):
        self.assertEqual(len(TOOLS), 9)
        self.assertEqual(len(TOOL_SCHEMAS), 9)
        self.assertIn("bond_price", ALL_TOOLS)
        self.assertIn("bond_yield", ALL_TOOLS)
        self.assertIn("macaulay_duration", ALL_TOOLS)
        self.assertIn("wacc", ALL_TOOLS)
        self.assertIn("portfolio_return", ALL_TOOLS)
        self.assertIn("ratio", ALL_TOOLS)
        self.assertIn("gross_margin", ALL_TOOLS)
        names = [s["function"]["name"] for s in ALL_TOOL_SCHEMAS]
        self.assertEqual(names, list(ALL_TOOLS))
        out = json.loads(call_tool("wacc", '{"equity_value":70,"debt_value":30,"cost_of_equity_pct":10,"cost_of_debt_pct":6,"tax_rate_pct":25}', tools=ALL_TOOLS))
        self.assertAlmostEqual(out["wacc_pct"], 8.35)
        self.assertIn("error", json.loads(call_tool("wacc", '{"equity_value":70,"debt_value":30,"cost_of_equity_pct":10,"cost_of_debt_pct":6}')))


if __name__ == "__main__":
    unittest.main()
