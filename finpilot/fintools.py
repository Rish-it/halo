"""Personal-finance calculators used as the model's tools: an educational calculator, not financial advice.

India-only tools (income_tax, equity_capital_gains, hra_exemption) follow the Income-tax Act, 2025 for tax year
2026-27 (FY 2026-27): resident salaried individuals below 60, total income up to Rs 50 lakh (surcharge only when
include_surcharge is set). Every
rule lives in RULES with its section and source. The other tools are plain maths in INR or USD. Each tool states its
scope and assumptions in its output instead of modelling every legal case.
"""

from __future__ import annotations

import json
import math
import re
from decimal import ROUND_HALF_UP, Decimal, localcontext

if __package__:
    from . import fintools_dept, fintools_uk, fintools_us
    from .fincalc import CALCULATE_SCHEMA, calculate
else:  # the eval and data scripts import from this directory
    import fintools_dept
    import fintools_uk
    import fintools_us
    from fincalc import CALCULATE_SCHEMA, calculate

ACT_URL = "https://www.incometaxindia.gov.in/documents/d/guest/income_tax_act_2025_as_amended_by_fa_act_2026-pdf"  # Income-tax Act 2025 as amended by the Finance Act 2026
RULES = {
    "fy": "2026-27",  # "tax year 2026-27" under the Income-tax Act, 2025, in force from 1 Apr 2026
    "cess": 0.04,  # Finance Bill 2026 memo, https://www.indiabudget.gov.in/doc/memo.pdf
    # s.516: total income and tax payable are rounded to the nearest Rs 10, paise ignored, a last digit of 5 rounds up
    "rounding_source": f"s.516; {ACT_URL}",
    "new_regime": {
        "source": "s.202 slabs, s.19 standard deduction (limited to salary), s.156(2) rebate and marginal relief; "
                  f"https://www.indiabudget.gov.in/doc/memo.pdf, {ACT_URL}",
        "standard_deduction": 75_000,
        # (upper bound of slab, rate)
        "slabs": [(400_000, 0.0), (800_000, 0.05), (1_200_000, 0.10), (1_600_000, 0.15),
                  (2_000_000, 0.20), (2_400_000, 0.25), (math.inf, 0.30)],
        "rebate_income_limit": 1_200_000,
        "rebate_max": 60_000,
        "surcharge": ((5_000_000, 0.10), (10_000_000, 0.15), (20_000_000, 0.25)),
    },
    "old_regime": {
        "source": "First Schedule Part I-B slabs, s.19 standard deduction (limited to salary), s.156(1) rebate (no "
                  "marginal relief); deductions are taken as already-eligible amounts: s.123 (old 80C) cap, s.126 "
                  "(old 80D) ceiling, s.22(2) self-occupied home-loan interest; "
                  f"https://www.indiabudget.gov.in/doc/memo.pdf, {ACT_URL}",
        "standard_deduction": 50_000,
        "slabs": [(250_000, 0.0), (500_000, 0.05), (1_000_000, 0.20), (math.inf, 0.30)],
        "rebate_income_limit": 500_000,
        "rebate_max": 12_500,
        "cap_80c": 150_000,
        "cap_80d": 100_000,  # most s.126 can give (self/family + parents, seniors); the input is the eligible amount
        "cap_home_loan_interest": 200_000,
        "surcharge": ((5_000_000, 0.10), (10_000_000, 0.15), (20_000_000, 0.25), (50_000_000, 0.37)),
    },
    "equity_cg": {"source": "s.198 LTCG, s.196 STCG on STT-paid listed equity, s.2(101) short term up to 12 months; "
                            "ss.108 and 111 loss set-off and 8-year carry forward, s.121 loss carried forward only "
                            f"from a s.263(1) return filed by the due date; {ACT_URL}",
                  "ltcg_rate": 0.125, "stcg_rate": 0.20, "ltcg_exemption": 125_000, "long_term_months": 12},
    "hra": {"source": "Schedule III Sl.11 + Income-tax Rules 2026 Rule 279; "
                      "https://www.incometaxindia.gov.in/documents/d/guest/en-notified-it-rules-2026-20-03-2026-pdf",
            "metro_pct": 0.50, "other_pct": 0.40, "rent_floor_pct": 0.10,
            "metro_cities": ("mumbai", "kolkata", "delhi", "chennai", "hyderabad", "pune", "ahmedabad", "bengaluru"),
            "city_aliases": {"bombay": "mumbai", "calcutta": "kolkata", "new delhi": "delhi", "madras": "chennai",
                             "bangalore": "bengaluru"}},
    "max_income_supported": 5_000_000,  # total (taxable) income; surcharge starts above it
}
CURRENCIES = ("INR", "USD")
MAX_SIP_YEARS = 100  # sip_future_value loops once a month, so a model-written 1e9 years must fail before the loop
SURCHARGE_ERROR = "Total income above Rs 50 lakh attracts surcharge, which this calculator does not cover."

MONEY_LOCALES = {"USD": "en-US", "EUR": "de-DE", "GBP": "en-GB", "INR": "en-IN"}
MONEY_SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£", "INR": "₹"}
# CLDR 48.2 numbers.json: symbols-numberSystem-latn, currencyFormats-numberSystem-latn, and compact patterns.
# https://github.com/unicode-org/cldr-json/tree/48.2.0/cldr-json/cldr-numbers-full/main
_SEPARATORS = {
    "en-US": (".", ","),
    "en-GB": (".", ","),
    "en-IN": (".", ","),
    "de-DE": (",", "."),
    "fr-FR": (",", "\u202f"),
}
_CURRENCY_MARKS = {
    **{code: code for code in MONEY_SYMBOLS},
    **{symbol: code for code, symbol in MONEY_SYMBOLS.items()},
}
_SCALES = {"k": 3, "m": 6, "bn": 9, "l": 5, "lakh": 5, "lakhs": 5, "cr": 7, "crore": 7, "crores": 7}
_MONEY_TEXT = re.compile(
    r"(?P<sign>[+\-−])?\s*(?P<prefix>USD|EUR|GBP|INR|[$€£₹])?\s*(?P<inner_sign>[+\-−])?\s*"
    r"(?P<number>[0-9.,\u202f\u00a0 ]*[0-9])\s*(?P<scale>lakhs?|crores?|bn|cr|[kml])?\s*"
    r"(?P<suffix>USD|EUR|GBP|INR|[$€£₹])?",
    re.IGNORECASE,
)
_TVM_FIELDS = ("pv", "fv", "pmt", "rate_pct", "n")
_MAX_CASH_FLOWS = 1201


def _r(x: float) -> int:
    return int(round(x))


def _r10(x: Decimal) -> int:
    """s.516 rounding of a non-negative total income or tax: drop paise, then nearest Rs 10, 5 rounds up."""
    return (int(x) + 5) // 10 * 10


def _money(x) -> Decimal:
    """The amount as written (551005.07 stays 551005.07), so no binary-float error crosses a s.516 boundary."""
    return Decimal(str(x))


def _locale(locale: str) -> tuple[str, str]:
    if locale not in _SEPARATORS:
        raise ValueError(f"Use a supported locale: {', '.join(_SEPARATORS)}")
    return _SEPARATORS[locale]


def _grouped_integer(digits: str, separator: str, secondary: int) -> bool:
    if re.fullmatch(r"[0-9]+", digits):
        return True
    groups = digits.split(separator)
    return (
        len(groups) > 1
        and 1 <= len(groups[0]) <= secondary
        and groups[0][0] != "0"
        and len(groups[-1]) == 3
        and all(len(group) == secondary for group in groups[1:-1])
        and all(re.fullmatch(r"[0-9]+", group) for group in groups)
    )


def _json_amount(value: Decimal) -> int | float:
    if value == value.to_integral_value():
        return int(value)
    number = float(value)
    if Decimal(str(number)) != value:
        raise ValueError("Amount has too many digits for an exact fractional JSON number")
    return number


def parse_money(text: str, locale: str | None = None) -> dict:
    """Return unscaled amount and detected currency, or null currency for unmarked input."""
    if not isinstance(text, str) or len(text) > 100 or not (match := _MONEY_TEXT.fullmatch(text.strip())):
        raise ValueError("Pass one amount with optional currency and scale")
    sign, prefix, inner_sign, number, scale, suffix = match.groups()
    if (sign and inner_sign) or (prefix and suffix):
        raise ValueError("Use one sign and one currency marker")
    currency = _CURRENCY_MARKS[(prefix or suffix).upper()] if prefix or suffix else None
    if locale is None and currency == "EUR" and not scale and re.fullmatch(r"[1-9][0-9]{0,2}[.,][0-9]{3}", number):
        raise ValueError("Pass locale to distinguish grouping from a decimal mark in this EUR amount")
    point, separator = _locale(locale) if locale is not None else (".", ",")
    if locale == "fr-FR":
        number = number.replace("\u00a0", separator).replace(" ", separator)
    whole, dot, fraction = number.partition(point)
    widths = (2, 3) if locale is None else (2,) if locale == "en-IN" else (3,)
    if (
        (whole or not dot)
        and not any(_grouped_integer(whole, separator, width) for width in widths)
        or dot
        and not re.fullmatch(r"[0-9]+", fraction)
    ):
        raise ValueError("Amount has invalid digit grouping or decimal punctuation for this locale")
    raw = whole.replace(separator, "") + (f".{fraction}" if dot else "")
    with localcontext() as context:
        context.prec = len(text) + 10
        amount = Decimal(("-" if (sign or inner_sign) in ("-", "−") else "") + raw)
        amount = amount.scaleb(_SCALES[scale.lower()] if scale else 0)
    return {"amount": _json_amount(amount), "currency": currency}


def _finite(value: int | float, name: str) -> int | float:
    try:
        if type(value) in (int, float) and math.isfinite(value):
            return value
    except OverflowError:
        pass
    raise ValueError(f"{name} must be a finite number")


def _rounded_amount(amount: int | float, places: int) -> Decimal:
    value = _money(_finite(amount, "amount"))
    if type(places) is not int or not 0 <= places <= 12:
        raise ValueError("places must be a whole number from 0 through 12")
    # IRS Form 1040 instructions, "Rounding Off to Whole Dollars": a half unit rounds up.
    # https://www.irs.gov/instructions/i1040sd#en_US_2024_publink24331id0e493
    with localcontext() as context:
        context.prec = max(1, value.adjusted() + 1) + places + 1
        rounded = value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    return rounded if rounded else rounded.copy_abs()


def round_money(amount: int | float, places: int = 0) -> dict:
    """Round to decimal places, with ties away from zero."""
    return {"amount": _json_amount(_rounded_amount(amount, places))}


def format_money(amount: int | float, currency: str, locale: str | None = None, places: int = 2) -> dict:
    """Round and format an amount with the locale's grouping, decimal mark and currency position."""
    if currency not in MONEY_SYMBOLS:
        raise ValueError(f"Use a supported currency: {', '.join(MONEY_SYMBOLS)}")
    locale = MONEY_LOCALES[currency] if locale is None else locale
    point, separator = _locale(locale)
    rounded = _rounded_amount(amount, places)
    whole, dot, fraction = format(rounded.copy_abs(), "f").partition(".")
    if locale == "en-IN" and len(whole) > 3:
        leading, tail = whole[:-3], whole[-3:]
        first = len(leading) % 2 or 2
        groups = [leading[:first], *(leading[i : i + 2] for i in range(first, len(leading), 2)), tail]
        grouped = separator.join(groups)
    else:
        grouped = format(int(whole), ",").replace(",", separator)
    number = grouped + (point + fraction if dot else "")
    symbol = MONEY_SYMBOLS[currency]
    formatted = f"{number}\u00a0{symbol}" if locale in ("de-DE", "fr-FR") else symbol + number
    return {"formatted": ("-" if rounded < 0 else "") + formatted}


def percent_change(old: int | float, new: int | float) -> dict:
    """Return signed percentage change from a positive baseline."""
    _finite(old, "old")
    _finite(new, "new")
    if old <= 0:
        raise ValueError("old must be positive")
    # BLS CPI Math Calculations, p. 1: difference divided by the earlier value.
    # https://www.bls.gov/cpi/factsheets/cpi-math-calculations.pdf#page=1
    return {"change_pct": _finite(float((_money(new) - _money(old)) / _money(old) * 100), "change_pct")}


def _period_rate(rate_pct: int | float) -> float:
    rate = _finite(rate_pct, "rate_pct") / 100
    if rate <= -1:
        raise ValueError("rate_pct must be greater than -100")
    return rate


def _bisect_rate(value_at) -> float:
    """Find a unique root in log-growth space after the caller establishes a sign change."""
    if value_at(0) == 0:
        return 0.0
    lo, hi = -36.0, 64.0
    at_lo, at_hi = value_at(lo), value_at(hi)
    if at_lo == 0 or at_hi == 0 or (at_lo > 0) == (at_hi > 0):
        raise ValueError("The unique rate is outside the supported numeric range")
    for _ in range(100):
        mid = (lo + hi) / 2
        value = value_at(mid)
        if value == 0 or hi - lo <= 2e-15 * max(1, abs(mid)):
            return math.expm1(mid) * 100
        if (value > 0) == (at_lo > 0):
            lo = mid
        else:
            hi = mid
    raise ValueError("Rate did not converge")


def _sign_changes(cash_flows) -> int:
    signs = [value > 0 for value in cash_flows if value]
    return sum(left != right for left, right in zip(signs, signs[1:], strict=False))


def _tvm_rate(pv: float, fv: float, pmt: float, n: float) -> float:
    # For a recurring flow, the last payment and terminal value occur together at integer n.
    if n == 0:
        raise ValueError("A rate needs a positive number of periods")
    scale = max(abs(pv), abs(fv), abs(pmt))
    if scale == 0:
        raise ValueError("A rate needs nonzero cash flows")
    pv, fv, pmt = pv / scale, fv / scale, pmt / scale
    if _sign_changes((-pv, -pmt if n > 1 else 0, fv - pmt)) != 1:
        raise ValueError("A unique rate requires one cash-flow sign change")

    def balance(log_growth):
        if log_growth == 0:
            return math.fsum((pv, pmt * n, -fv))
        growth_delta = math.expm1(log_growth)
        if log_growth > 0:
            discount = math.exp(-n * log_growth)
            return math.fsum((pv, -pmt * math.expm1(-n * log_growth) / growth_delta, -fv * discount))
        growth = math.exp(n * log_growth)
        return math.fsum((pv * growth, pmt * math.expm1(n * log_growth) / growth_delta, -fv))

    return _bisect_rate(balance)


def tvm(solve_for: str, pv=None, fv=None, pmt=None, rate_pct=None, n=None) -> dict:
    """Solve one time-value input with end-period payments. Solving for n can interpolate between periods."""
    if solve_for not in _TVM_FIELDS:
        raise ValueError(f"solve_for must be one of {', '.join(_TVM_FIELDS)}")
    values = dict(zip(_TVM_FIELDS, (pv, fv, pmt, rate_pct, n), strict=True))
    if values[solve_for] is not None:
        raise ValueError(f"Omit {solve_for} when solving for it")
    if pmt is None and solve_for != "pmt":
        pmt = values["pmt"] = 0
    for name, value in values.items():
        if name != solve_for:
            _finite(value, name)
    if n is not None:
        if n < 0:
            raise ValueError("n must be nonnegative")
        if (pmt or solve_for == "pmt") and n != int(n):
            raise ValueError("End-period payments require a whole number of periods")
    if solve_for == "rate_pct":
        return {"rate_pct": _tvm_rate(pv, fv, pmt, n)}

    # NAVFAC P-442, Appendix D, p. 188: single-payment and uniform-series factors.
    # https://www.wbdg.org/NAVFAC/PPUBB/p442_2023.pdf#page=188
    rate = _period_rate(rate_pct)
    log_growth = math.log1p(rate)
    if solve_for == "n":
        per_period = pv * rate + pmt
        if per_period == 0:
            raise ValueError("These cash flows do not determine a unique number of periods")
        factor = (fv - pv) / per_period
        if rate and rate * factor <= -1:
            raise ValueError("No finite period reaches the target")
        result = math.log1p(rate * factor) / log_growth if rate else factor
        if result < 0:
            raise ValueError("The target would require a negative number of periods")
    else:
        exponent = n * log_growth
        if abs(exponent) > 700:
            raise ValueError("Rate and period combination exceeds the supported numeric range")
        growth = math.exp(exponent)
        annuity = math.expm1(exponent) / rate if rate else n
        if solve_for == "fv":
            result = pv * growth + pmt * annuity
        elif solve_for == "pv":
            result = (fv - pmt * annuity) / growth
        elif annuity == 0:
            raise ValueError("A payment needs a positive number of periods")
        else:
            result = (fv - pv * growth) / annuity
    return {solve_for: _finite(result, solve_for)}


def real_return(nominal_pct: int | float, inflation_pct: int | float, amount: int | float | None = None) -> dict:
    """Return the real rate and, if supplied, the period-end nominal amount in starting-period money."""
    _finite(nominal_pct, "nominal_pct")
    if nominal_pct < -100:
        raise ValueError("nominal_pct must be at least -100")
    inflation = _period_rate(inflation_pct)
    # NAVFAC P-442, p. 109, Eq. 10.2: (1 + nominal) / (1 + inflation) - 1.
    # https://www.wbdg.org/NAVFAC/PPUBB/p442_2023.pdf#page=109
    result = {"real_return_pct": _finite((nominal_pct - inflation_pct) / (1 + inflation), "real_return_pct")}
    if amount is not None:
        result["real_amount"] = _finite(_finite(amount, "amount") / (1 + inflation), "real_amount")
    return result


def npv_irr(cash_flows: list[int | float], rate_pct: int | float) -> dict:
    """Discount equally spaced flows from time zero and return IRR when one sign change establishes uniqueness."""
    if not isinstance(cash_flows, list) or not 2 <= len(cash_flows) <= _MAX_CASH_FLOWS:
        raise ValueError(f"Pass 2 through {_MAX_CASH_FLOWS} cash flows, starting at time zero")
    for amount in cash_flows:
        _finite(amount, "cash flow")
    rate = _period_rate(rate_pct)
    log_growth = math.log1p(rate)
    # HMRC CFM21180 Examples 1–2: NPV discounts future flows; IRR sets that sum, including time zero, to zero.
    # https://www.gov.uk/hmrc-internal-manuals/corporate-finance-manual/cfm21180#example-1
    flows = [(i, amount) for i, amount in enumerate(cash_flows) if amount]
    try:
        npv = math.fsum(amount * math.exp(-i * log_growth) for i, amount in flows)
    except OverflowError as exc:
        raise ValueError("Discounted cash flows exceed the supported numeric range") from exc
    irr = None
    if _sign_changes(cash_flows) == 1:
        scale = max(abs(amount) for _, amount in flows)
        normalized = [(i, amount / scale) for i, amount in flows]

        def balance(log_growth):
            edge = normalized[0 if log_growth >= 0 else -1][0]
            return math.fsum(amount * math.exp(-(i - edge) * log_growth) for i, amount in normalized)

        irr = _bisect_rate(balance)
    return {"npv": _finite(npv, "npv"), "irr_pct": irr}


_KINDS = {"amount": "number of 0 or more", "count": "whole number of 0 or more", "pct": "percent above -100"}


def _check(kind: str, **values) -> None:
    """Raise ValueError unless every value is a finite number of `kind`: amount >= 0, count whole >= 0, or pct > -100
    (so a growth base 1 + pct/100 stays positive; deflation and negative returns are valid)."""
    for name, v in values.items():
        ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        if not (ok and (v > -100 if kind == "pct" else v >= 0 and (kind == "amount" or v == int(v)))):
            raise ValueError(f"{name} must be a finite {_KINDS[kind]}, got {v!r}")


def _slab_tax(taxable: int, slabs) -> Decimal:
    tax, lower = Decimal(0), 0
    for upper, rate in slabs:
        if taxable <= lower:
            break
        tax += (min(taxable, upper) - lower) * _money(rate)
        lower = upper
    return tax


def _regime_tax(gross_salary: float, regime: str, deductions_80c=0.0, deductions_80d=0.0,
                hra_exemption=0.0, home_loan_interest=0.0, include_surcharge=False) -> dict:
    r = RULES[f"{regime}_regime"]
    gross = _money(gross_salary)
    breakdown = {"standard_deduction": min(_money(r["standard_deduction"]), gross)}
    if regime == "old":
        breakdown.update({"80c": min(_money(deductions_80c), _money(r["cap_80c"])),
                          "80d": min(_money(deductions_80d), _money(r["cap_80d"])),
                          "hra_exemption": _money(hra_exemption),
                          "home_loan_interest": min(_money(home_loan_interest), _money(r["cap_home_loan_interest"]))})
    taxable = _r10(max(Decimal(0), gross - sum(breakdown.values())))
    base = _slab_tax(taxable, r["slabs"])
    rebate = Decimal(0)
    if taxable <= r["rebate_income_limit"]:
        rebate = min(base, r["rebate_max"])
    elif regime == "new":
        # marginal relief: tax may not exceed the income above the rebate limit
        excess = taxable - r["rebate_income_limit"]
        if base > excess:
            rebate = base - excess
    after = base - rebate
    surcharge = {}
    if include_surcharge:
        nominal = relief = Decimal(0)
        prior_rate = Decimal(0)
        for threshold, rate in r["surcharge"]:
            if taxable <= threshold:
                break
            nominal = after * _money(rate)
            cap = _slab_tax(threshold, r["slabs"]) * (1 + prior_rate) + (taxable - threshold)
            relief = max(Decimal(0), after + nominal - cap)
            prior_rate = _money(rate)
        after += nominal - relief
        surcharge = {"surcharge": _r(nominal - relief), "surcharge_relief": _r(relief)}
    cess = after * _money(RULES["cess"])
    total = _r10(after + cess)
    return {"regime": regime, "gross_salary": _r(gross_salary), "deductions": {k: _r(v) for k, v in breakdown.items()},
            "taxable_income": taxable, "tax_on_slabs": _r(base), "rebate_or_relief": _r(rebate),
            "cess": _r(cess), "total_tax": total, "monthly_tax": _r(total / 12),
            "effective_rate_pct": round(100 * total / gross_salary, 2) if gross_salary else 0.0, **surcharge}


def income_tax(gross_salary: float, regime: str = "compare", deductions_80c: float = 0, deductions_80d: float = 0,
               hra_exemption: float = 0, home_loan_interest: float = 0, include_surcharge: bool = False) -> dict:
    args = {
        "deductions_80c": deductions_80c,
        "deductions_80d": deductions_80d,
        "hra_exemption": hra_exemption,
        "home_loan_interest": home_loan_interest,
    }
    _check("amount", gross_salary=gross_salary, **args)
    if regime not in ("new", "old", "compare"):
        raise ValueError(f"regime must be new, old or compare, got {regime!r}")
    if not isinstance(include_surcharge, bool):
        raise ValueError(f"include_surcharge must be true or false, got {include_surcharge!r}")
    out = {k: _regime_tax(gross_salary, k, **args, include_surcharge=include_surcharge)
           for k in ("new", "old") if regime in (k, "compare")}
    if not include_surcharge and any(o["taxable_income"] > RULES["max_income_supported"] for o in out.values()):
        return {"error": SURCHARGE_ERROR}
    if regime != "compare":
        return {"fy": RULES["fy"], **out[regime]}
    new, old = out["new"]["total_tax"], out["old"]["total_tax"]
    better = "tie" if new == old else "new" if new < old else "old"
    return {"fy": RULES["fy"], "new_regime": out["new"], "old_regime": out["old"], "better_regime": better,
            "saving": abs(new - old)}


def _currency(currency: str) -> str:
    if currency not in CURRENCIES:
        raise ValueError(f"currency must be one of {CURRENCIES}, got {currency!r}")
    return currency


def _sip_factor(monthly_rate: float, months: int) -> float:
    """Future value of 1 paid at the start of each month for `months` months (annuity due)."""
    if monthly_rate == 0:
        return float(months)
    return (1 + monthly_rate) * math.expm1(months * math.log1p(monthly_rate)) / monthly_rate


def _plan(target: float, months: int, monthly_rate: float, current_savings: float) -> dict:
    """Monthly SIP and lump sum today that reach `target` in `months`, after `current_savings` grows."""
    grow = math.exp(months * math.log1p(monthly_rate))
    gap = max(0.0, target - current_savings * grow)
    out = {"horizon_months": months, "savings_grow_to": _r(current_savings * grow), "shortfall": _r(gap),
           "monthly_sip_needed": _r(gap / _sip_factor(monthly_rate, months)) if months else None,
           "lump_sum_needed_today": _r(gap / grow)}
    if not months:
        out["note"] = "Due now: the shortfall is needed today, so there are no monthly instalments."
    return out


def emi(principal: float, annual_rate_pct: float, tenure_months: int, currency: str = "INR") -> dict:
    currency = _currency(currency)
    _check("amount", principal=principal)
    _check("count", tenure_months=tenure_months)
    _check("pct", annual_rate_pct=annual_rate_pct)
    r, n = annual_rate_pct / 1200, int(tenure_months)
    if n == 0:
        raise ValueError("tenure_months must be at least 1")
    e = principal / n if r == 0 else principal * r / -math.expm1(-n * math.log1p(r))
    total = e * n
    return {"emi": _r(e), "total_payment": _r(total), "total_interest": _r(total - principal),
            "principal": _r(principal), "tenure_months": n, "annual_rate_pct": annual_rate_pct, "currency": currency}


def sip_future_value(monthly_amount: float, annual_return_pct: float, years: int,
                     annual_step_up_pct: float = 0, currency: str = "INR") -> dict:
    currency = _currency(currency)
    _check("amount", monthly_amount=monthly_amount)
    _check("count", years=years)
    if years > MAX_SIP_YEARS:
        raise ValueError(f"years must be at most {MAX_SIP_YEARS}, got {years!r}")
    _check("pct", annual_return_pct=annual_return_pct, annual_step_up_pct=annual_step_up_pct)
    r = annual_return_pct / 1200
    value, invested, amt = 0.0, 0.0, monthly_amount
    for m in range(int(years) * 12):
        if m and m % 12 == 0:
            amt *= 1 + annual_step_up_pct / 100
        value = (value + amt) * (1 + r)  # paid at the start of each month
        invested += amt
    return {"invested": _r(invested), "future_value": _r(value), "gains": _r(value - invested),
            "final_monthly_amount": _r(amt), "years": int(years), "annual_return_pct": annual_return_pct,
            "annual_step_up_pct": annual_step_up_pct, "currency": currency}


def fd_maturity(principal: float, annual_rate_pct: float, years: float, compounding: str = "quarterly",
                currency: str = "INR") -> dict:
    currency = _currency(currency)
    _check("amount", principal=principal, years=years)
    _check("pct", annual_rate_pct=annual_rate_pct)
    k = {"daily": 365, "monthly": 12, "quarterly": 4, "half-yearly": 2, "yearly": 1}[compounding]
    m = principal * (1 + annual_rate_pct / (100 * k)) ** (k * years)
    return {"maturity_value": _r(m), "interest_earned": _r(m - principal), "principal": _r(principal),
            "years": years, "compounding": compounding, "annual_rate_pct": annual_rate_pct, "currency": currency}


def inflation_adjust(amount: float, years: float, inflation_pct: float, currency: str = "INR") -> dict:
    currency = _currency(currency)
    _check("amount", amount=amount, years=years)
    _check("pct", inflation_pct=inflation_pct)
    f = (1 + inflation_pct / 100) ** years
    return {"amount": _r(amount), "future_cost": _r(amount * f), "todays_value_of_amount_then": _r(amount / f),
            "years": years, "inflation_pct": inflation_pct, "currency": currency}


def goal_plan(target_today: float, years: float, annual_return_pct: float, inflation_pct: float = 0,
              current_savings: float = 0, currency: str = "INR") -> dict:
    currency = _currency(currency)
    _check("amount", target_today=target_today, years=years, current_savings=current_savings)
    _check("pct", annual_return_pct=annual_return_pct, inflation_pct=inflation_pct)
    n = round(years * 12)  # the horizon is whole months, for inflation and investing alike
    future = target_today * (1 + inflation_pct / 100) ** (n / 12)
    return {"target_today": _r(target_today), "future_target": _r(future),
            **_plan(future, n, annual_return_pct / 1200, current_savings), "years": years,
            "annual_return_pct": annual_return_pct, "inflation_pct": inflation_pct, "currency": currency}


def retirement_corpus(monthly_expense_today: float, years_to_retirement: int, years_in_retirement: int,
                      annual_return_pct: float, inflation_pct: float, current_savings: float = 0,
                      currency: str = "INR") -> dict:
    currency = _currency(currency)
    _check("amount", monthly_expense_today=monthly_expense_today, current_savings=current_savings)
    _check("count", years_to_retirement=years_to_retirement, years_in_retirement=years_in_retirement)
    _check("pct", annual_return_pct=annual_return_pct, inflation_pct=inflation_pct)
    lr, lg, n = math.log1p(annual_return_pct / 100), math.log1p(inflation_pct / 100), int(years_in_retirement)
    first_year = 12 * monthly_expense_today * (1 + inflation_pct / 100) ** years_to_retirement
    # annual_return_pct is one effective annual rate in both phases. Withdrawals: each year's expense at its start,
    # growing with inflation (growing annuity due), summed as sum(q^k, k < n) with q = (1+g)/(1+r), stable near r = g.
    d = lg - lr
    corpus = n * first_year if d == 0 else first_year * math.expm1(n * d) / math.expm1(d)
    return {"first_year_expense": _r(first_year), "corpus_needed": _r(corpus),
            **_plan(corpus, 12 * int(years_to_retirement), math.expm1(lr / 12), current_savings),
            "years_to_retirement": int(years_to_retirement), "years_in_retirement": n,
            "annual_return_pct": annual_return_pct, "inflation_pct": inflation_pct, "currency": currency}


def equity_capital_gains(buy_value: float, sell_value: float, holding_months: int,
                         other_ltcg_this_year: float = 0, fmv_2018=None, capital_loss=None, loss_term=None) -> dict:
    _check("amount", buy_value=buy_value, sell_value=sell_value, other_ltcg_this_year=other_ltcg_this_year)
    _check("count", holding_months=holding_months)
    if fmv_2018 is not None:
        _check("amount", fmv_2018=fmv_2018)
    if capital_loss is not None:
        _check("amount", capital_loss=capital_loss)
    c = RULES["equity_cg"]
    long_term = holding_months > c["long_term_months"]
    details = {}
    if fmv_2018 is not None:
        if not long_term:
            raise ValueError("fmv_2018 requires a nonnegative FMV and an eligible long-term asset")
        buy_value = max(buy_value, min(fmv_2018, sell_value))
        details["deemed_cost"] = _r(buy_value)
    gain = sell_value - buy_value
    if capital_loss is not None or loss_term is not None:
        if capital_loss is None or loss_term not in ("short", "long") or gain <= 0:
            raise ValueError("Set-off requires a positive gain, nonnegative capital_loss and a short or long loss_term")
        allowed = long_term or loss_term == "short"
        offset = min(gain, capital_loss) if allowed else 0
        details.update(can_set_off=allowed, loss_set_off=_r(offset), unabsorbed_loss=_r(capital_loss - offset))
        gain -= offset
    if gain <= 0:
        if gain == 0:
            note = "No gain and no loss, so no tax."
        elif long_term:
            note = ("A long-term capital loss can be set off only against long-term capital gains; the rest carries "
                    "forward for up to 8 tax years if the return is filed by its due date.")
        else:
            note = ("A short-term capital loss can be set off against short-term or long-term capital gains; the rest "
                    "carries forward for up to 8 tax years if the return is filed by its due date.")
        return {"type": "LTCG" if long_term else "STCG", "gain": _r(gain), "taxable_gain": 0, "tax": 0, "cess": 0,
                "total_tax": 0, "net_gain_after_tax": _r(gain), "note": note, **details}
    # Total income holds this gain, the earlier LTCG and, as assumed, other income of at least the lowest basic
    # exemption limit (old regime); above Rs 50 lakh surcharge applies, which this tool does not compute.
    total_income = (_money(sell_value) - _money(buy_value) + _money(other_ltcg_this_year)
                    + RULES["old_regime"]["slabs"][0][0])
    if _r10(total_income) > RULES["max_income_supported"]:
        return {"error": SURCHARGE_ERROR}
    if long_term:
        exemption_left = max(0.0, c["ltcg_exemption"] - other_ltcg_this_year)
        taxable = max(0.0, gain - exemption_left)
        tax = taxable * c["ltcg_rate"]
    else:
        exemption_left, taxable = 0.0, gain
        tax = taxable * c["stcg_rate"]
    cess = tax * RULES["cess"]
    assumes = ("Listed equity shares or equity-oriented fund units with STT paid where the Act requires "
               "it (on the sale; for long-term gains on shares also on the purchase, save notified "
               "exceptions); gain is sale value minus purchase cost (no expenses"
               + ("; purchase cost is the grandfathered cost from the 31 January 2018 FMV" if fmv_2018 is not None
                  else ", no grandfathered cost for holdings bought before 1 Feb 2018")
               + "); your other income already uses your basic exemption "
               "limit and no rebate applies, otherwise a resident may owe less; total income, these gains "
               "included, is at most Rs 50 lakh, so no surcharge applies.")
    return {"type": "LTCG" if long_term else "STCG", "gain": _r(gain), "exemption_used": _r(min(gain, exemption_left)),
            "taxable_gain": _r(taxable), "rate_pct": 100 * (c["ltcg_rate"] if long_term else c["stcg_rate"]),
            "tax": _r(tax), "cess": _r(cess), "total_tax": _r(tax + cess), "net_gain_after_tax": _r(gain - tax - cess),
            **details, "assumes": assumes}


def hra_exemption(basic_annual: float, hra_received_annual: float, rent_paid_annual: float, city: str) -> dict:
    _check("amount", basic_annual=basic_annual, hra_received_annual=hra_received_annual,
           rent_paid_annual=rent_paid_annual)
    h = RULES["hra"]
    name = city.strip().lower()
    metro = h["city_aliases"].get(name, name) in h["metro_cities"]
    a = hra_received_annual
    b = max(0.0, rent_paid_annual - h["rent_floor_pct"] * basic_annual)
    c = (h["metro_pct"] if metro else h["other_pct"]) * basic_annual
    ex = min(a, b, c)
    return {"exemption": _r(ex), "taxable_hra": _r(a - ex), "actual_hra": _r(a), "rent_minus_10pct_basic": _r(b),
            "pct_of_basic_limit": _r(c), "city": city, "metro": metro,
            "assumes": "The same rent, HRA, basic salary and city for the whole year; basic includes DA only where the "
                       "terms of employment provide for it. HRA exemption applies only under the old regime."}


TOOLS = {"income_tax": income_tax, "emi": emi, "sip_future_value": sip_future_value, "fd_maturity": fd_maturity,
         "inflation_adjust": inflation_adjust, "goal_plan": goal_plan, "retirement_corpus": retirement_corpus,
         "equity_capital_gains": equity_capital_gains, "hra_exemption": hra_exemption}


def _fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


num = lambda d: {"type": "number", "description": d}  # noqa: E731
CUR = {"type": "string", "enum": list(CURRENCIES), "description": "Currency of every amount, default INR"}
TOOL_SCHEMAS = [
    _fn("income_tax", "Indian income tax for a salaried resident below 60, tax year (FY) 2026-27 under the Income-tax "
        "Act 2025, under the new regime, the old regime, or both compared, for total income up to 50 lakh. Applies "
        "standard deduction, slabs, section 156 rebate, marginal relief, 4% cess and section 516 rounding to the "
        "nearest 10 rupees. Deductions are amounts already eligible under their own rules.",
        {"gross_salary": num("Annual gross taxable salary in rupees (not CTC)"),
         "regime": {"type": "string", "enum": ["new", "old", "compare"]},
         "deductions_80c": num("Eligible section 123 (old 80C) deductions in rupees; old regime only, capped at "
                               "1.5 lakh"),
         "deductions_80d": num("Eligible section 126 (old 80D) health-insurance deduction in rupees, after its "
                               "applicable self/family and parents limits; old regime only"),
         "hra_exemption": num("Exempt HRA already worked out (hra_exemption tool) in rupees; old regime only"),
         "home_loan_interest": num("Deductible self-occupied home-loan interest under section 22 in rupees, where its "
                                   "conditions are met; old regime only, capped at 2 lakh")},
        ["gross_salary"]),
    _fn("emi", "Monthly EMI or mortgage payment, total interest and total payment of a fixed-rate loan with "
        "reducing-balance interest.",
        {"principal": num("Loan amount"),
         "annual_rate_pct": num("Annual interest rate in percent (the loan rate, not the APR)"),
         "tenure_months": {"type": "integer", "description": "Tenure in months"}, "currency": CUR},
        ["principal", "annual_rate_pct", "tenure_months"]),
    _fn("sip_future_value", "Future value of a monthly investment (SIP, index fund, brokerage account), paid at the "
        "start of each month, optionally stepped up every year.",
        {"monthly_amount": num("Monthly investment"), "annual_return_pct": num("Expected annual return in percent"),
         "years": {"type": "integer", "description": f"Investment period in years, at most {MAX_SIP_YEARS}"},
         "annual_step_up_pct": num("Yearly increase of the monthly amount in percent, 0 for none"), "currency": CUR},
        ["monthly_amount", "annual_return_pct", "years"]),
    _fn("fd_maturity", "Maturity value and interest of a fixed deposit (FD) or certificate of deposit (CD).",
        {"principal": num("Deposit"), "annual_rate_pct": num("Annual rate in percent"),
         "years": num("Tenure in years"),
         "compounding": {"type": "string", "enum": ["daily", "monthly", "quarterly", "half-yearly", "yearly"]},
         "currency": CUR},
        ["principal", "annual_rate_pct", "years"]),
    _fn("inflation_adjust", "What an amount in today's money will cost after some years of inflation, and what that "
        "same amount will be worth in today's money then.",
        {"amount": num("Amount in today's money"), "years": num("Years ahead"),
         "inflation_pct": num("Annual inflation in percent"), "currency": CUR},
        ["amount", "years", "inflation_pct"]),
    _fn("goal_plan", "Monthly investment and lump sum needed today to reach a goal (education, house, car) priced in "
        "today's money, after inflation and existing savings.",
        {"target_today": num("Goal cost in today's money"), "years": num("Years to the goal, rounded to whole months"),
         "annual_return_pct": num("Expected annual return in percent"),
         "inflation_pct": num("Annual inflation of the goal's cost in percent, 0 for none"),
         "current_savings": num("Savings already set aside for the goal"), "currency": CUR},
        ["target_today", "years", "annual_return_pct"]),
    _fn("retirement_corpus", "Corpus needed at retirement to pay inflation-rising expenses for the retirement years, "
        "and the monthly investment or lump sum today that builds it.",
        {"monthly_expense_today": num("Monthly expenses in today's money"),
         "years_to_retirement": {"type": "integer", "description": "Years until retirement"},
         "years_in_retirement": {"type": "integer", "description": "Years the corpus must last"},
         "annual_return_pct": num("Expected effective annual return in percent, before and after retirement"),
         "inflation_pct": num("Annual inflation in percent"),
         "current_savings": num("Retirement savings already invested"), "currency": CUR},
        ["monthly_expense_today", "years_to_retirement", "years_in_retirement", "annual_return_pct", "inflation_pct"]),
    _fn("equity_capital_gains", "Indian tax on selling listed shares or equity mutual funds: LTCG above 12 months at "
        "12.5% over the 1.25 lakh yearly exemption, STCG at 20%, plus 4% cess. Assumes STT paid where the Act "
        "requires it (on the sale; for long-term gains on shares also on the purchase, save notified exceptions), "
        "cost is the purchase price (no expenses, no grandfathering before 1 Feb 2018), other income already uses "
        "the basic exemption limit, and total income with the gains is up to 50 lakh (no surcharge).",
        {"buy_value": num("Total purchase cost in rupees"), "sell_value": num("Total sale value in rupees"),
         "holding_months": {"type": "integer", "description": "Whole months held; long term needs more than 12, so "
                                                              "12 months and some days counts as 13"},
         "other_ltcg_this_year": num("Equity LTCG already booked this financial year in rupees")},
        ["buy_value", "sell_value", "holding_months"]),
    _fn("hra_exemption", "Indian exempt and taxable HRA under the old regime; 50% of basic in Mumbai, Kolkata, Delhi, "
        "Chennai, Hyderabad, Pune, Ahmedabad and Bengaluru, 40% elsewhere. Assumes the same rent, pay and city for "
        "the whole year.",
        {"basic_annual": num("Annual basic salary in rupees, plus DA where the employment terms provide for it"),
         "hra_received_annual": num("Annual HRA received in rupees"),
         "rent_paid_annual": num("Annual rent paid in rupees"),
         "city": {"type": "string", "description": "City where the rented home is"}},
        ["basic_annual", "hra_received_annual", "rent_paid_annual", "city"]),
]


def _with_extra_properties(schemas, extras):
    extended = json.loads(json.dumps(schemas))
    for schema in extended:
        schema["function"]["parameters"]["properties"].update(extras.get(schema["function"]["name"], {}))
    return extended


# Opt-in extension arguments live here, not in TOOL_SCHEMAS: the frozen India prompt stays byte-identical
# to the B17 contract, and items that use an extension carry EXTENDED_TOOL_SCHEMAS as their own tools list.
EXTENDED_TOOL_SCHEMAS = _with_extra_properties(
    TOOL_SCHEMAS,
    {
        "income_tax": {
            "include_surcharge": {"type": "boolean", "description": "Include surcharge and its marginal relief for "
                                                                    "salary-only income above Rs 50 lakh. Defaults to "
                                                                    "false, with a taxable income limit of 50 lakh."}
        },
        "equity_capital_gains": {
            "fmv_2018": num("Total FMV on 31 January 2018 for an eligible long-term asset acquired before February 2018"),
            "capital_loss": num("Nonnegative current-year capital loss from one other sale, for set-off against this gain"),
            "loss_term": {"type": "string", "enum": ["short", "long"], "description": "Holding term of the other sale"},
        },
    },
)


def _common_schema(function, description, properties, required):
    return function, _fn(function.__name__, description, properties, required)


_LOCALE_SCHEMA = {"type": "string", "enum": list(_SEPARATORS), "description": "Grouping and decimal convention"}
_PLACES_SCHEMA = {"type": "integer", "minimum": 0, "maximum": 12, "description": "Decimal places"}
_COMMON_SPECS = [
    _common_schema(
        parse_money,
        "Expand an amount exactly, including grouping, currency markers, k, M, bn, "
        "lakh, crore, L and Cr. Currency markers identify units without converting them.",
        {"text": {"type": "string", "description": "One amount exactly as written"}, "locale": _LOCALE_SCHEMA},
        ["text"],
    ),
    _common_schema(
        format_money,
        "Display a numeric amount with the chosen currency and locale. Defaults to "
        "two decimal places and the default locale for the currency.",
        {
            "amount": num("Unscaled numeric amount"),
            "currency": {"type": "string", "enum": list(MONEY_SYMBOLS)},
            "locale": _LOCALE_SCHEMA,
            "places": _PLACES_SCHEMA,
        },
        ["amount", "currency"],
    ),
    _common_schema(
        percent_change,
        "Signed percentage change from a positive baseline.",
        {"old": num("Positive baseline"), "new": num("New value in the same units")},
        ["old", "new"],
    ),
    _common_schema(
        round_money,
        "Round a numeric amount to the selected decimal places, default zero. Half units round away from zero.",
        {"amount": num("Unscaled numeric amount"), "places": _PLACES_SCHEMA},
        ["amount"],
    ),
    _common_schema(
        tvm,
        "Solve one time-value input at a constant periodic rate. Payments occur at the end of "
        "each period. Supply the known inputs and omit the field named by solve_for.",
        {
            "solve_for": {"type": "string", "enum": list(_TVM_FIELDS)},
            "pv": num("Starting balance"),
            "fv": num("Ending balance"),
            "pmt": num("End-period contribution, negative for a withdrawal, defaults to zero"),
            "rate_pct": num("Effective rate per period as a percentage"),
            "n": num("Number of periods"),
        },
        ["solve_for"],
    ),
    _common_schema(
        real_return,
        "Adjust a nominal rate for inflation over the same period. Optionally deflate "
        "an end-period amount to starting-period purchasing power.",
        {
            "nominal_pct": num("Nominal return as a percentage"),
            "inflation_pct": num("Inflation as a percentage"),
            "amount": num("Nominal amount at period end"),
        },
        ["nominal_pct", "inflation_pct"],
    ),
    _common_schema(
        npv_irr,
        "Net present value of equally spaced flows and internal rate of return when the "
        "nonzero flows have one sign change.",
        {
            "cash_flows": {
                "type": "array",
                "items": num("Positive receipt or negative payment"),
                "description": "Cash flows in time order, starting at time zero",
            },
            "rate_pct": num("Discount rate per period as a percentage"),
        },
        ["cash_flows", "rate_pct"],
    ),
]
_COMMON_TOOLS = {function.__name__: function for function, _ in _COMMON_SPECS}
COMMON_TOOL_SCHEMAS = [schema for _, schema in _COMMON_SPECS]
# Keep the frozen evaluator's declaration and accepted names on its paired B17 contract.
_TOOL_GROUPS = (
    (TOOLS, TOOL_SCHEMAS),
    (_COMMON_TOOLS, COMMON_TOOL_SCHEMAS),
    (fintools_us.TOOLS, fintools_us.TOOL_SCHEMAS),
    (fintools_uk.TOOLS, fintools_uk.TOOL_SCHEMAS),
    (fintools_dept.TOOLS, fintools_dept.TOOL_SCHEMAS),
    ({"calculate": calculate}, [CALCULATE_SCHEMA]),
)
ALL_TOOLS = {name: function for functions, _ in _TOOL_GROUPS for name, function in functions.items()}
ALL_TOOL_SCHEMAS = [schema for _, schemas in _TOOL_GROUPS for schema in schemas]

_INR_DISPLAY_FIELDS = {
    "sip_future_value": ("future_value", "invested", "gains", "final_monthly_amount"),
    "retirement_corpus": ("corpus_needed", "monthly_sip_needed", "lump_sum_needed_today", "first_year_expense",
                          "savings_grow_to", "shortfall"),
}


def call_tool(name: str, arguments, *, tools=TOOLS) -> str:
    """Run a tool call and return JSON, with display strings for INR investment projections."""
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
        tool = tools[name]
        result = tool(**args)
        reply = json.dumps(result)
    except Exception as exc:  # the model sees its own mistake
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"})

    fields = _INR_DISPLAY_FIELDS.get(name)
    if fields and tool is TOOLS.get(name) and isinstance(result, dict) and result.get("currency") == "INR":
        try:
            formatted = {
                field: format_money(result[field], "INR", places=0)["formatted"]
                for field in fields
                if result.get(field) is not None
            }
            return json.dumps({**result, "formatted": formatted}, ensure_ascii=False)
        except Exception:
            # Display formatting is optional once the numeric reply is available.
            return reply
    return reply


if __name__ == "__main__":
    # sanity checks against published worked examples
    assert income_tax(1_275_000, "new")["total_tax"] == 0                      # 12.75L salary -> nil
    assert income_tax(1_500_000, "new")["total_tax"] == 97_500                 # 14.25L taxable: 93,750 + 4% cess (ClearTax example)
    assert _slab_tax(1_200_000, RULES["new_regime"]["slabs"]) == 60_000
    assert emi(1_000_000, 12, 12)["emi"] == 88_849
    print(json.dumps(income_tax(1_800_000, "compare", deductions_80c=150_000, deductions_80d=25_000), indent=1))  # noqa: T201
    print("ok")  # noqa: T201
