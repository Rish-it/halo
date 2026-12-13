"""Tax estimates and allowance lookups for England, Wales and Northern Ireland."""

from decimal import ROUND_DOWN, Decimal

if __package__:
    from .fintax import CENT, ZERO, amount_schema, money_number, require_amount, split_bands, tool_schema
else:
    from fintax import CENT, ZERO, amount_schema, money_number, require_amount, split_bands, tool_schema

TAX_YEAR = "2026-27"
REGIONS = ("england", "wales", "northern_ireland")

# GOV.UK, Open Government Licence v3.0.
# https://www.gov.uk/income-tax-rates#your-tax-free-personal-allowance
PERSONAL_ALLOWANCE = 12_570
TAPER_START = 100_000
# https://www.gov.uk/government/publications/rates-and-allowances-income-tax/income-tax-rates-and-allowances-current-and-past#england-northern-ireland-and-wales
INCOME_CEILINGS = (37_700, 125_140)
INCOME_RATES = (20, 40, 45)
# https://www.gov.uk/capital-gains-tax/rates#if-you-pay-basic-rate-income-tax (method and Examples 1–2)
CGT_EXEMPT_AMOUNT = 3_000
CGT_RATES = (18, 24)
ALLOWANCES = {
    # https://www.gov.uk/tax-on-dividends#how-dividends-are-taxed
    "dividend": 500,
    # https://www.gov.uk/individual-savings-accounts (Overview, 2026 to 2027)
    "isa": 20_000,
}


def _validate_scope(region: str, tax_year: str) -> None:
    if tax_year != TAX_YEAR:
        raise ValueError("tax_year must be 2026-27 for UK tax tools")
    if region not in REGIONS:
        raise ValueError("region must be england, wales, or northern_ireland")


def _band_tax(amounts: tuple[Decimal, ...], rates: tuple[int, ...]) -> Decimal:
    # HMRC Tax Logic 2026–27, non-savings bands (lines 523–527) and CGT steps 39–47.
    # https://developer.service.hmrc.gov.uk/guides/tax-logic-service-guide/documentation/ty2627/tax-calculation.html
    return sum(
        (
            (amount * rate / 100).quantize(CENT, rounding=ROUND_DOWN)
            for amount, rate in zip(amounts, rates, strict=True)
        ),
        ZERO,
    )


def uk_income_tax(gross_income: float, region: str, tax_year: str = TAX_YEAR) -> dict:
    """Estimate income tax when all income is non-savings and non-dividend income."""
    _validate_scope(region, tax_year)
    gross = require_amount(gross_income, "gross_income")
    # Income Tax Act 2007 §35(2)–(3) tapers and rounds the remaining allowance up.
    # https://www.legislation.gov.uk/ukpga/2007/3/section/35
    reduction = max(ZERO, gross - TAPER_START) // 2
    allowance = max(ZERO, PERSONAL_ALLOWANCE - reduction)
    taxable = max(ZERO, gross - allowance)
    tax = _band_tax(split_bands(ZERO, taxable, INCOME_CEILINGS), INCOME_RATES)
    return {
        "currency": "GBP",
        "personal_allowance": int(allowance),
        "taxable_income": money_number(taxable),
        "total_tax": money_number(tax),
    }


def uk_capital_gains_tax(net_gains: float, taxable_income: float, region: str, tax_year: str = TAX_YEAR) -> dict:
    """Estimate individual CGT at the main rates using the full annual exemption."""
    _validate_scope(region, tax_year)
    gains = require_amount(net_gains, "net_gains")
    income = require_amount(taxable_income, "taxable_income")
    taxable = max(ZERO, gains - CGT_EXEMPT_AMOUNT)
    lower, upper = split_bands(income, income + taxable, INCOME_CEILINGS[:1])
    tax = _band_tax((lower, upper), CGT_RATES)
    return {
        "currency": "GBP",
        "annual_exempt_amount": CGT_EXEMPT_AMOUNT,
        "taxable_gains": money_number(taxable),
        "gains_at_18_pct": money_number(lower),
        "gains_at_24_pct": money_number(upper),
        "total_tax": money_number(tax),
    }


def uk_allowance(allowance: str, region: str, tax_year: str = TAX_YEAR) -> dict:
    """Look up the dividend allowance or the overall ISA subscription limit."""
    _validate_scope(region, tax_year)
    if not isinstance(allowance, str) or allowance not in ALLOWANCES:
        raise ValueError("allowance must be dividend or isa")
    return {"currency": "GBP", "allowance": allowance, "amount": ALLOWANCES[allowance]}


_YEAR = {"type": "string", "enum": [TAX_YEAR], "description": "UK tax year, default 2026-27."}
_REGION = {"type": "string", "enum": list(REGIONS), "description": "UK tax region."}
TOOL_SCHEMAS = [
    tool_schema(
        uk_income_tax,
        "Estimate income tax in England, Wales or Northern Ireland with the standard Personal Allowance and its taper. "
        "For non-savings, non-dividend income only. Excludes National Insurance, other allowances and reliefs.",
        {
            "gross_income": amount_schema(
                "Annual income in GBP before Personal Allowance, equal to adjusted net income in this estimate."
            ),
            "region": _REGION,
            "tax_year": _YEAR,
        },
        ["gross_income", "region"],
    ),
    tool_schema(
        uk_capital_gains_tax,
        "Estimate UK individual capital gains tax at the main rates. Assumes the full annual exempt amount and "
        "unextended UK basic rate band. Excludes special rates and reliefs.",
        {
            "net_gains": amount_schema("Aggregate gains in GBP after allowable losses, before the annual exemption."),
            "taxable_income": amount_schema("Income in GBP after income tax allowances, before adding gains."),
            "region": _REGION,
            "tax_year": _YEAR,
        },
        ["net_gains", "taxable_income", "region"],
    ),
    tool_schema(
        uk_allowance,
        "Look up the UK dividend allowance or the overall adult ISA subscription limit.",
        {"allowance": {"type": "string", "enum": list(ALLOWANCES)}, "region": _REGION, "tax_year": _YEAR},
        ["allowance", "region"],
    ),
]
TOOLS = {function.__name__: function for function in (uk_income_tax, uk_capital_gains_tax, uk_allowance)}
