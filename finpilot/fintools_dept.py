"""Department calculators for corporate finance, accounting, banking, investments, and fixed income."""

from __future__ import annotations

import math

if __package__:
    from .fintax import tool_schema
else:
    from fintax import tool_schema

_MAX_BOND_YEARS = 1000
_MAX_HOLDINGS = 200


def _num_val(value: int | float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _pos_num(value: int | float, name: str) -> float:
    num = _num_val(value, name)
    if num <= 0:
        raise ValueError(f"{name} must be positive")
    return num


def _nonneg_num(value: int | float, name: str) -> float:
    num = _num_val(value, name)
    if num < 0:
        raise ValueError(f"{name} must be nonnegative")
    return num


def _whole_years(value: int | float, name: str = "years") -> int:
    num = _num_val(value, name)
    if not 1 <= num <= _MAX_BOND_YEARS or num != int(num):
        raise ValueError(f"{name} must be a whole number from 1 through {_MAX_BOND_YEARS}")
    return int(num)


def _rate_log_growth(rate_pct: int | float, name: str, years: int) -> float:
    rate = _num_val(rate_pct, name) / 100
    if rate <= -1:
        raise ValueError(f"{name} must be greater than -100")
    log_g = math.log1p(rate)
    if abs(years * log_g) > 700:
        raise ValueError("Yield and maturity exceed the supported numeric range")
    return log_g


def _bond_pvs(face_value: float, coupon_rate_pct: float, yield_pct: float, years: int) -> tuple[float, list[tuple[int, float]]]:
    face = _pos_num(face_value, "face_value")
    coupon_rate = _nonneg_num(coupon_rate_pct, "coupon_rate_pct")
    n = _whole_years(years)
    log_g = _rate_log_growth(yield_pct, "yield_pct", n)
    coupon = face * (coupon_rate / 100)
    pvs = [
        (t, (coupon + (face if t == n else 0.0)) * math.exp(-t * log_g))
        for t in range(1, n + 1)
    ]
    return coupon, pvs


def bond_price(face_value: float, coupon_rate_pct: float, yield_pct: float, years: int) -> dict:
    """Dirty price of an annual-pay bullet bond from yield to maturity."""
    coupon, pvs = _bond_pvs(face_value, coupon_rate_pct, yield_pct, years)
    price = _num_val(math.fsum(pv for _, pv in pvs), "price")
    return {"price": price, "annual_coupon": _num_val(coupon, "annual_coupon")}


def bond_yield(face_value: float, coupon_rate_pct: float, price: float, years: int) -> dict:
    """Annual yield to maturity of an annual-pay bullet bond from its dirty price."""
    face = _pos_num(face_value, "face_value")
    px = _pos_num(price, "price")
    coupon_rate = _nonneg_num(coupon_rate_pct, "coupon_rate_pct")
    n = _whole_years(years)
    coupon = face * (coupon_rate / 100)
    scale = max(px, face, coupon)
    s_px, s_face, s_coupon = px / scale, face / scale, coupon / scale

    def diff(log_g: float) -> float:
        if log_g >= 0:
            pv = math.fsum(
                (s_coupon + (s_face if t == n else 0.0)) * math.exp(-t * log_g)
                for t in range(1, n + 1)
            )
            return pv - s_px
        pv_shifted = math.fsum(
            (s_coupon + (s_face if t == n else 0.0)) * math.exp((n - t) * log_g)
            for t in range(1, n + 1)
        )
        return pv_shifted - s_px * math.exp(n * log_g)

    if diff(0.0) == 0.0:
        return {"yield_pct": 0.0, "annual_coupon": _num_val(coupon, "annual_coupon")}
    lo, hi = -36.0, 64.0
    at_lo, at_hi = diff(lo), diff(hi)
    if at_lo == 0.0 or at_hi == 0.0 or (at_lo > 0) == (at_hi > 0):
        raise ValueError("Bond yield is outside the supported numeric range")
    for _ in range(100):
        mid = (lo + hi) / 2
        val = diff(mid)
        if val == 0.0 or hi - lo <= 2e-15 * max(1.0, abs(mid)):
            return {
                "yield_pct": _num_val(math.expm1(mid) * 100, "yield_pct"),
                "annual_coupon": _num_val(coupon, "annual_coupon"),
            }
        if (val > 0) == (at_lo > 0):
            lo = mid
        else:
            hi = mid
    raise ValueError("Bond yield did not converge")


def macaulay_duration(face_value: float, coupon_rate_pct: float, yield_pct: float, years: int) -> dict:
    """Macaulay duration in years of an annual-pay bullet bond."""
    _, pvs = _bond_pvs(face_value, coupon_rate_pct, yield_pct, years)
    price = _pos_num(math.fsum(pv for _, pv in pvs), "price")
    duration = _num_val(math.fsum(t * pv for t, pv in pvs) / price, "macaulay_duration")
    return {"macaulay_duration": duration, "price": price}


def wacc(
    equity_value: float,
    debt_value: float,
    cost_of_equity_pct: float,
    cost_of_debt_pct: float,
    tax_rate_pct: float = 0.0,
) -> dict:
    """Weighted average cost of capital from market values, component costs, and corporate tax rate."""
    eq = _nonneg_num(equity_value, "equity_value")
    debt = _nonneg_num(debt_value, "debt_value")
    total = eq + debt
    if total <= 0:
        raise ValueError("equity_value + debt_value must be positive")
    ke = _num_val(cost_of_equity_pct, "cost_of_equity_pct")
    kd = _num_val(cost_of_debt_pct, "cost_of_debt_pct")
    if ke <= -100 or kd <= -100:
        raise ValueError("Component costs must be greater than -100")
    tax = _num_val(tax_rate_pct, "tax_rate_pct")
    if not 0 <= tax <= 100:
        raise ValueError("tax_rate_pct must be between 0 and 100")
    we, wd = eq / total, debt / total
    after_tax_kd = kd * (1 - tax / 100)
    result = we * ke + wd * after_tax_kd
    return {
        "wacc_pct": _num_val(result, "wacc_pct"),
        "equity_weight": we,
        "debt_weight": wd,
        "after_tax_cost_of_debt_pct": after_tax_kd,
    }


def portfolio_return(weights: list[float], returns_pct: list[float]) -> dict:
    """Weighted portfolio return and each holding's percentage-point contribution."""
    if not isinstance(weights, list) or not isinstance(returns_pct, list):
        raise ValueError("weights and returns_pct must be lists")
    if not 1 <= len(weights) <= _MAX_HOLDINGS or len(weights) != len(returns_pct):
        raise ValueError(f"Pass 1 through {_MAX_HOLDINGS} matching weights and returns")
    clean_w = [_num_val(w, "weight") for w in weights]
    clean_r = [_num_val(r, "return_pct") for r in returns_pct]
    if abs(math.fsum(clean_w) - 1.0) > 1e-4:
        raise ValueError("weights must sum to 1")
    contributions = [_num_val(w * r, "contribution_pct") for w, r in zip(clean_w, clean_r, strict=True)]
    total = _num_val(math.fsum(contributions), "portfolio_return_pct")
    return {"portfolio_return_pct": total, "contributions_pct": contributions}


def ratio(numerator: float, denominator: float) -> dict:
    """Divide numerator by denominator and return both the multiple and percentage."""
    num = _num_val(numerator, "numerator")
    den = _num_val(denominator, "denominator")
    if den == 0:
        raise ValueError("denominator must be nonzero")
    val = _num_val(num / den, "ratio")
    return {"ratio": val, "percent": _num_val(val * 100, "percent")}


def gross_margin(revenue: float, cogs: float) -> dict:
    """Gross profit and gross margin percentage from revenue and cost of goods sold."""
    rev = _pos_num(revenue, "revenue")
    cost = _nonneg_num(cogs, "cogs")
    gp = _num_val(rev - cost, "gross_profit")
    pct = _num_val((gp / rev) * 100, "gross_margin_pct")
    return {"gross_profit": gp, "gross_margin_pct": pct}


def _num(description: str) -> dict:
    return {"type": "number", "description": description}


def _int(description: str) -> dict:
    return {"type": "integer", "description": description}


TOOL_SCHEMAS = [
    tool_schema(
        bond_price,
        "Dirty price of an annual-pay bullet bond given face value, annual coupon rate, yield to maturity, and whole years to maturity.",
        {
            "face_value": _num("Par or face value"),
            "coupon_rate_pct": _num("Annual coupon rate in percent"),
            "yield_pct": _num("Annual yield to maturity in percent"),
            "years": _int("Whole years to maturity (at least 1)"),
        },
        ["face_value", "coupon_rate_pct", "yield_pct", "years"],
    ),
    tool_schema(
        bond_yield,
        "Annual yield to maturity in percent for an annual-pay bullet bond given face value, coupon rate, dirty price, and whole years to maturity.",
        {
            "face_value": _num("Par or face value"),
            "coupon_rate_pct": _num("Annual coupon rate in percent"),
            "price": _num("Current dirty price"),
            "years": _int("Whole years to maturity (at least 1)"),
        },
        ["face_value", "coupon_rate_pct", "price", "years"],
    ),
    tool_schema(
        macaulay_duration,
        "Macaulay duration in years of an annual-pay bullet bond from face value, coupon rate, yield to maturity, and whole years to maturity.",
        {
            "face_value": _num("Par or face value"),
            "coupon_rate_pct": _num("Annual coupon rate in percent"),
            "yield_pct": _num("Annual yield to maturity in percent"),
            "years": _int("Whole years to maturity (at least 1)"),
        },
        ["face_value", "coupon_rate_pct", "yield_pct", "years"],
    ),
    tool_schema(
        wacc,
        "Weighted average cost of capital in percent from equity value, debt value, component costs, and corporate tax rate.",
        {
            "equity_value": _num("Market value of equity (or equity share)"),
            "debt_value": _num("Market value of debt (or debt share)"),
            "cost_of_equity_pct": _num("Cost of equity in percent"),
            "cost_of_debt_pct": _num("Pre-tax cost of debt in percent"),
            "tax_rate_pct": _num("Corporate tax rate in percent, default 0"),
        },
        ["equity_value", "debt_value", "cost_of_equity_pct", "cost_of_debt_pct"],
    ),
    tool_schema(
        portfolio_return,
        "Weighted return of a portfolio and each holding's contribution in percentage points. Weights are decimals summing to 1.",
        {
            "weights": {"type": "array", "items": _num("Decimal weight"), "description": "Portfolio weights summing to 1"},
            "returns_pct": {"type": "array", "items": _num("Return in percent"), "description": "Holding returns in percent"},
        },
        ["weights", "returns_pct"],
    ),
    tool_schema(
        ratio,
        "Compute a financial ratio (numerator / denominator) as both a decimal multiple and a percentage, for current ratio, debt-to-equity, interest coverage, operating margin, LTV, DSCR, or common-size share.",
        {
            "numerator": _num("Numerator amount"),
            "denominator": _num("Nonzero denominator amount"),
        },
        ["numerator", "denominator"],
    ),
    tool_schema(
        gross_margin,
        "Compute gross profit and gross margin percentage from total revenue and cost of goods sold (COGS).",
        {
            "revenue": _num("Total revenue or sales"),
            "cogs": _num("Cost of goods sold"),
        },
        ["revenue", "cogs"],
    ),
]
TOOLS = {
    fn.__name__: fn
    for fn in (bond_price, bond_yield, macaulay_duration, wacc, portfolio_return, ratio, gross_margin)
}
