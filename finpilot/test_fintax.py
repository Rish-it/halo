"""Check the country tax calculators against IRS and HMRC reference figures."""

import unittest

from fintools_uk import uk_allowance, uk_capital_gains_tax, uk_income_tax
from fintools_us import us_income_tax, us_retirement_limit, us_standard_deduction


class TestUSFederalTax(unittest.TestCase):
    def test_rate_schedule_base_taxes(self):
        # Rev. Proc. 2025-32 §4.01, Tables 1–4, pp. 10–12, and §4.14(1), p. 18.
        rows = (
            (
                "single",
                16_100,
                (12_400, 50_400, 105_700, 201_775, 256_225, 640_600),
                (1_240, 5_800, 17_966, 41_024, 58_448, 192_979.25),
            ),
            (
                "mfj",
                32_200,
                (24_800, 100_800, 211_400, 403_550, 512_450, 768_700),
                (2_480, 11_600, 35_932, 82_048, 116_896, 206_583.50),
            ),
            (
                "mfs",
                16_100,
                (12_400, 50_400, 105_700, 201_775, 256_225, 384_350),
                (1_240, 5_800, 17_966, 41_024, 58_448, 103_291.75),
            ),
            (
                "hoh",
                24_150,
                (17_700, 67_450, 105_700, 201_750, 256_200, 640_600),
                (1_770, 7_740, 16_155, 39_207, 56_631, 191_171),
            ),
        )
        for status, deduction, taxable_amounts, base_taxes in rows:
            self.assertEqual(us_standard_deduction(status)["standard_deduction"], deduction)
            for taxable, base, next_rate in zip(taxable_amounts, base_taxes, (12, 22, 24, 32, 35, 37), strict=True):
                with self.subTest(status=status, taxable=taxable):
                    self.assertEqual(us_income_tax(taxable + deduction, status)["total_tax"], base)
                    self.assertEqual(us_income_tax(taxable + deduction + 100, status)["total_tax"], base + next_rate)

    def test_preferential_income_at_all_thresholds(self):
        # Rev. Proc. 2025-32 §4.03, p. 13, and Pub. 505 Worksheet 2-7, lines 9–27.
        cases = (
            ("single", 16_100, 49_450, 545_500),
            ("mfj", 32_200, 98_900, 613_700),
            ("mfs", 16_100, 49_450, 306_850),
            ("hoh", 24_150, 66_200, 579_600),
        )
        for status, deduction, zero_ceiling, fifteen_ceiling in cases:
            with self.subTest(status=status):
                ordinary = zero_ceiling - 250
                gains = fifteen_ceiling - zero_ceiling + 250
                result = us_income_tax(ordinary + deduction, status, gains, qualified_dividends=1_000)
                self.assertEqual(result["preferential_at_0_pct"], 250)
                self.assertEqual(result["preferential_at_15_pct"], fifteen_ceiling - zero_ceiling)
                self.assertEqual(result["preferential_at_20_pct"], 1_000)
                self.assertEqual(
                    result["total_tax"],
                    {
                        "single": 80_263.50,
                        "mfj": 88_762,
                        "mfs": 44_466,
                        "hoh": 84_770,
                    }[status],
                )

    def test_standard_deduction_can_shelter_preferential_income(self):
        exempt = us_income_tax(10_000, "single", 4_000, 2_000)
        self.assertEqual(exempt["taxable_income"], 0)
        result = us_income_tax(10_000, "single", 9_000, 1_000)
        self.assertEqual(result["taxable_income"], 3_900)
        self.assertEqual(result["ordinary_taxable_income"], 0)
        self.assertEqual(result["preferential_at_0_pct"], 3_900)

    def test_pay_the_lower_ordinary_rate_result(self):
        # Worksheet 2-7 line 40 selects the ordinary schedule at these published breakpoints.
        for status, ordinary, dividends, tax in (
            ("single", 65_550, 950, 5_800),
            ("mfj", 131_100, 1_900, 11_600),
            ("mfs", 65_550, 950, 5_800),
            ("hoh", 90_350, 1_250, 7_740),
        ):
            with self.subTest(status=status):
                result = us_income_tax(ordinary, status, qualified_dividends=dividends)
                self.assertTrue(result["used_ordinary_rate_cap"])
                self.assertEqual(result["total_tax"], tax)

    def test_retirement_limits_and_catch_up_boundaries(self):
        # IRS Notice 2025-67, §§402(g)(1), 414(v), and 219(b)(5), pp. 1–2 and 4.
        cases = (
            ("401k", 49, 24_500, 0),
            ("401k", 50, 24_500, 8_000),
            ("401k", 59, 24_500, 8_000),
            ("401k", 60, 24_500, 11_250),
            ("401k", 63, 24_500, 11_250),
            ("401k", 64, 24_500, 8_000),
            ("ira", 49, 7_500, 0),
            ("ira", 50, 7_500, 1_100),
            ("ira", 60, 7_500, 1_100),
        )
        for plan, age, base, catch_up in cases:
            with self.subTest(plan=plan, age=age):
                self.assertEqual(
                    us_retirement_limit(plan, age),
                    {
                        "currency": "USD",
                        "base_limit": base,
                        "catch_up": catch_up,
                        "total_limit": base + catch_up,
                    },
                )

    def test_refuses_unsupported_years(self):
        for tool, args in (
            (us_income_tax, (50_000, "single")),
            (us_standard_deduction, ("mfj",)),
            (us_retirement_limit, ("401k", 60)),
        ):
            for year in (2025, 2027, "2026"):
                with self.subTest(tool=tool.__name__, year=year), self.assertRaisesRegex(ValueError, "2026"):
                    tool(*args, tax_year=year)


class TestUKTax(unittest.TestCase):
    def test_hmrc_earnings_worked_example(self):
        # HMRC Income Tax liabilities bulletin, supporting documentation Table 2a (2026–27).
        # https://www.gov.uk/government/statistics/income-tax-liabilities-statistics-tax-year-2023-to-2024-to-tax-year-2026-to-2027/bulletin-supporting-documentation#income-tax-calculations
        for region in ("england", "wales", "northern_ireland"):
            with self.subTest(region=region):
                self.assertEqual(
                    uk_income_tax(60_000, region),
                    {
                        "currency": "GBP",
                        "personal_allowance": 12_570,
                        "taxable_income": 47_430,
                        "total_tax": 11_432,
                    },
                )

    def test_personal_allowance_taper_and_the_additional_rate(self):
        # Derived from Income Tax Act 2007 §35(2)–(3) and the 2026–27 main rates.
        for gross, allowance, tax in (
            (12_570, 12_570, 0),
            (50_270, 12_570, 7_540),
            (100_000, 12_570, 27_432),
            (100_001, 12_570, 27_432.40),
            (100_002, 12_569, 27_433.20),
            (110_000, 7_570, 33_432),
            (125_139, 1, 42_515.20),
            (125_140, 0, 42_516),
            (125_240, 0, 42_561),
        ):
            with self.subTest(gross=gross):
                result = uk_income_tax(gross, "wales")
                self.assertEqual(result["personal_allowance"], allowance)
                self.assertEqual(result["total_tax"], tax)
        self.assertEqual(uk_income_tax(12_571.03, "england")["total_tax"], 0.20)

    def test_gov_uk_cgt_worked_examples(self):
        # GOV.UK Capital Gains Tax rates, examples 1 and 2 (2026 to 2027).
        for gains, lower, upper, tax in ((12_600, 9_600, 0, 1_728), (52_600, 17_700, 31_900, 10_842)):
            with self.subTest(gains=gains):
                self.assertEqual(
                    uk_capital_gains_tax(gains, 20_000, "england"),
                    {
                        "currency": "GBP",
                        "annual_exempt_amount": 3_000,
                        "taxable_gains": gains - 3_000,
                        "gains_at_18_pct": lower,
                        "gains_at_24_pct": upper,
                        "total_tax": tax,
                    },
                )
        self.assertEqual(uk_capital_gains_tax(3_000, 37_700, "wales")["total_tax"], 0)
        self.assertEqual(uk_capital_gains_tax(3_100, 37_700, "wales")["total_tax"], 24)
        self.assertEqual(uk_capital_gains_tax(3_000.03, 0, "wales")["total_tax"], 0)
        self.assertEqual(uk_capital_gains_tax(3_000.08, 37_699.96, "wales")["total_tax"], 0)

    def test_gov_uk_dividend_and_isa_allowances(self):
        self.assertEqual(uk_allowance("dividend", "england")["amount"], 500)
        self.assertEqual(uk_allowance("isa", "wales")["amount"], 20_000)

    def test_refuses_unsupported_region_and_year(self):
        for tool, args in (
            (uk_income_tax, (60_000,)),
            (uk_capital_gains_tax, (5_000, 45_000)),
            (uk_allowance, ("isa",)),
        ):
            with self.subTest(tool=tool.__name__):
                with self.assertRaisesRegex(ValueError, "region"):
                    tool(*args, region="scotland")
                with self.assertRaisesRegex(ValueError, "tax_year"):
                    tool(*args, region="england", tax_year="2027-28")


class TestTaxInputs(unittest.TestCase):
    def test_rejects_bad_money(self):
        for bad in (True, -1, float("inf"), float("nan"), "50000", 1e30):
            with self.subTest(amount=bad):
                with self.assertRaisesRegex(ValueError, "ordinary_income"):
                    us_income_tax(bad, "single")
                with self.assertRaisesRegex(ValueError, "qualified_dividends"):
                    us_income_tax(50_000, "single", qualified_dividends=bad)
                with self.assertRaisesRegex(ValueError, "long_term_capital_gain"):
                    us_income_tax(50_000, "single", long_term_capital_gain=bad)
                with self.assertRaisesRegex(ValueError, "gross_income"):
                    uk_income_tax(bad, "england")
                with self.assertRaisesRegex(ValueError, "net_gains"):
                    uk_capital_gains_tax(bad, 20_000, "england")
                with self.assertRaisesRegex(ValueError, "taxable_income"):
                    uk_capital_gains_tax(10_000, bad, "england")
