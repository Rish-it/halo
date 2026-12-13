"""US federal individual income tax estimates and retirement limits for TY 2026."""

from decimal import Decimal

if __package__:
    from .fintax import ZERO, amount_schema, money_number, require_amount, split_bands, tool_schema
else:
    from fintax import ZERO, amount_schema, money_number, require_amount, split_bands, tool_schema

TAX_YEAR = 2026
# IRS Rev. Proc. 2025-32, public domain.
# https://www.irs.gov/pub/irs-drop/rp-25-32.pdf#page=10 (§4.01, pp. 10–12, Tables 1–4)
ORDINARY_RATES = (10, 12, 22, 24, 32, 35, 37)
ORDINARY_CEILINGS = {
    "single": (12_400, 50_400, 105_700, 201_775, 256_225, 640_600),
    "mfj": (24_800, 100_800, 211_400, 403_550, 512_450, 768_700),
    "mfs": (12_400, 50_400, 105_700, 201_775, 256_225, 384_350),
    "hoh": (17_700, 67_450, 105_700, 201_750, 256_200, 640_600),
}
# https://www.irs.gov/pub/irs-drop/rp-25-32.pdf#page=13 (§4.03, maximum zero and 15% rows)
PREFERENTIAL_CEILINGS = {
    "single": (49_450, 545_500),
    "mfj": (98_900, 613_700),
    "mfs": (49_450, 306_850),
    "hoh": (66_200, 579_600),
}
# https://www.irs.gov/pub/irs-drop/rp-25-32.pdf#page=18 (§4.14(1), filing status table)
STANDARD_DEDUCTIONS = {"single": 16_100, "mfj": 32_200, "mfs": 16_100, "hoh": 24_150}
# https://www.irs.gov/pub/irs-drop/n-25-67.pdf (pp. 1–2 and 4, §§402(g)(1), 414(v), 219)
RETIREMENT_LIMITS = {"401k": (24_500, 8_000), "ira": (7_500, 1_100)}
HIGHER_401K_CATCH_UP = 11_250


def _validate_tax_year(tax_year: int) -> None:
    if type(tax_year) is not int or tax_year != TAX_YEAR:
        raise ValueError("tax_year must be 2026 for US federal tax tools")


def _ordinary_tax(income: Decimal, filing_status: str) -> Decimal:
    amounts = split_bands(ZERO, income, ORDINARY_CEILINGS[filing_status])
    return sum(amount * rate / 100 for amount, rate in zip(amounts, ORDINARY_RATES, strict=True))


def us_standard_deduction(filing_status: str, tax_year: int = TAX_YEAR) -> dict:
    """Look up the basic deduction for a nondependent eligible to claim it."""
    _validate_tax_year(tax_year)
    if not isinstance(filing_status, str) or filing_status not in STANDARD_DEDUCTIONS:
        raise ValueError("filing_status must be single, mfj, mfs, or hoh")
    return {"currency": "USD", "standard_deduction": STANDARD_DEDUCTIONS[filing_status]}


def us_income_tax(
    ordinary_income: float,
    filing_status: str,
    long_term_capital_gain: float = 0,
    qualified_dividends: float = 0,
    tax_year: int = TAX_YEAR,
) -> dict:
    """Estimate regular federal tax using the basic standard deduction and the rate schedules."""
    standard = us_standard_deduction(filing_status, tax_year)["standard_deduction"]
    ordinary = require_amount(ordinary_income, "ordinary_income")
    gains = require_amount(long_term_capital_gain, "long_term_capital_gain")
    dividends = require_amount(qualified_dividends, "qualified_dividends")
    taxable = max(ZERO, ordinary + gains + dividends - standard)
    ordinary_taxable = max(ZERO, ordinary - standard)

    # IRS Pub. 505 (2026), Worksheet 2-7, lines 9–27 and 37–40.
    # https://www.irs.gov/publications/p505#en_US_2026_publink1000194747
    zero, fifteen, twenty = split_bands(ordinary_taxable, taxable, PREFERENTIAL_CEILINGS[filing_status])
    ordinary_tax = _ordinary_tax(ordinary_taxable, filing_status)
    stacked_tax = ordinary_tax + (fifteen * 15 + twenty * 20) / 100
    all_ordinary_tax = _ordinary_tax(taxable, filing_status)
    return {
        "currency": "USD",
        "standard_deduction": standard,
        "taxable_income": money_number(taxable),
        "ordinary_taxable_income": money_number(ordinary_taxable),
        "preferential_at_0_pct": money_number(zero),
        "preferential_at_15_pct": money_number(fifteen),
        "preferential_at_20_pct": money_number(twenty),
        "used_ordinary_rate_cap": all_ordinary_tax < stacked_tax,
        "total_tax": money_number(min(stacked_tax, all_ordinary_tax)),
    }


def us_retirement_limit(plan: str, age: int, tax_year: int = TAX_YEAR) -> dict:
    """Look up a contribution ceiling by plan and age at the end of the tax year."""
    _validate_tax_year(tax_year)
    if not isinstance(plan, str) or plan not in RETIREMENT_LIMITS:
        raise ValueError("plan must be 401k or ira")
    if type(age) is not int or age < 0:
        raise ValueError("age must be a nonnegative integer")
    base, catch_up = RETIREMENT_LIMITS[plan]
    if age < 50:
        catch_up = 0
    elif plan == "401k" and 60 <= age <= 63:
        catch_up = HIGHER_401K_CATCH_UP
    return {"currency": "USD", "base_limit": base, "catch_up": catch_up, "total_limit": base + catch_up}


_YEAR = {"type": "integer", "enum": [TAX_YEAR], "description": "US federal tax year, default 2026."}
_STATUS = {
    "type": "string",
    "enum": list(STANDARD_DEDUCTIONS),
    "description": "Single, married filing jointly (mfj), married filing separately (mfs), or head of household (hoh).",
}
TOOL_SCHEMAS = [
    tool_schema(
        us_income_tax,
        "Estimate regular US federal individual income tax using the basic standard deduction and rate schedules. "
        "Includes the preferential calculation for eligible gains and dividends. Assumes a nondependent eligible for "
        "the basic deduction. Excludes age/blindness additions, other deductions, credits, AMT, NIIT, and state tax.",
        {
            "ordinary_income": amount_schema(
                "Ordinary income in USD before the standard deduction. Exclude the "
                "preferential gains and qualified dividends passed separately."
            ),
            "filing_status": _STATUS,
            "long_term_capital_gain": amount_schema(
                "Eligible net long-term gains in USD after loss netting, default 0. "
                "Exclude gains subject to special rates such as collectibles or section 1250."
            ),
            "qualified_dividends": amount_schema("Qualified dividends in USD, default 0."),
            "tax_year": _YEAR,
        },
        ["ordinary_income", "filing_status"],
    ),
    tool_schema(
        us_standard_deduction,
        "Look up the US federal basic standard deduction for an eligible nondependent. A married taxpayer filing "
        "separately can use it only if their spouse does not itemize.",
        {"filing_status": _STATUS, "tax_year": _YEAR},
        ["filing_status"],
    ),
    tool_schema(
        us_retirement_limit,
        "Look up the US employee elective deferral limit for a regular 401(k), or the combined traditional and Roth "
        "IRA contribution ceiling. Includes age-based catch-ups. Assumes eligibility and sufficient compensation.",
        {
            "plan": {"type": "string", "enum": list(RETIREMENT_LIMITS)},
            "age": {"type": "integer", "minimum": 0, "description": "Age at the end of the tax year."},
            "tax_year": _YEAR,
        },
        ["plan", "age"],
    ),
]
TOOLS = {function.__name__: function for function in (us_income_tax, us_standard_deduction, us_retirement_limit)}
