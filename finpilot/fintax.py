"""Shared arithmetic and tool schemas for the country tax calculators."""

from decimal import ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")
ZERO = Decimal(0)
# Keep cent resolution in JSON float outputs even when adding three inputs.
AMOUNT_LIMIT = 1 << 44


def require_amount(value: int | float, field: str) -> Decimal:
    """Return a finite, nonnegative JSON amount below the cent-precision limit."""
    if type(value) not in (int, float) or not 0 <= value < AMOUNT_LIMIT:
        raise ValueError(f"{field} must be a finite nonnegative number below {AMOUNT_LIMIT:,}")
    return Decimal(str(value))


def split_bands(lower: Decimal, upper: Decimal, ceilings: tuple[int, ...]) -> tuple[Decimal, ...]:
    """Split the interval [lower, upper] across successive taxable-income bands."""
    amounts = []
    for ceiling in ceilings:
        amounts.append(max(ZERO, min(upper, ceiling) - lower))
        lower = max(lower, Decimal(ceiling))
    return (*amounts, max(ZERO, upper - lower))


def money_number(amount: Decimal) -> float:
    """Return a JSON number rounded to the currency's smallest unit."""
    return float(amount.quantize(CENT, rounding=ROUND_HALF_UP))


def amount_schema(description: str) -> dict:
    return {"type": "number", "minimum": 0, "exclusiveMaximum": AMOUNT_LIMIT, "description": description}


def tool_schema(function, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": function.__name__,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }
