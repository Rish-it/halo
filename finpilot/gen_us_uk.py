"""Generate B17-format US and UK SFT rows from the country calculators."""

from __future__ import annotations

import argparse
import json
import random
from itertools import pairwise
from pathlib import Path

if __package__:
    from . import fintools_uk as uk
    from . import fintools_us as us
else:
    import fintools_uk as uk
    import fintools_us as us

SEED = 24
SYSTEM = (
    "You are FinPilot, an educational finance calculator for {jurisdiction}. "
    "Use a tool for tax calculations and limits. Use the result to show the main amounts and assumptions. "
    "If a required fact is missing, ask for it before calculating."
)
US_STATUS = {
    "single": "single",
    "mfj": "married filing jointly",
    "mfs": "married filing separately",
    "hoh": "head of household",
}
UK_REGION = {"england": "England", "wales": "Wales", "northern_ireland": "Northern Ireland"}
US_ORDINARY = (
    "I file {status} in the US and have {ordinary} in 2026 wages. What is my regular federal income tax with the basic standard deduction?",
    "Estimate my 2026 US federal tax. My filing status is {status}, and my only income is {ordinary} in wages. Apply the basic standard deduction.",
    "For a US taxpayer filing {status}, how much regular federal income tax do {ordinary} in 2026 wages generate after the basic standard deduction?",
    "What would I owe in regular US federal income tax for 2026 if I file {status}, claim the basic standard deduction and earn {ordinary} in wages?",
)
US_STACKED = (
    "For my 2026 US federal return, I file {status}. Before deductions I have {ordinary} of ordinary income, plus {gains} of eligible net long-term gains and {dividends} of qualified dividends. Estimate regular tax with the basic standard deduction.",
    "Estimate 2026 regular US federal income tax for {status} with {ordinary} in wages, {gains} in net long-term stock gains, and {dividends} in qualified dividends. Use the basic standard deduction and the preferential rates.",
    "I plan to claim the basic standard deduction for 2026 on my US federal return and file {status}. My wages are {ordinary}. Include {dividends} of qualified dividends and {gains} in eligible net long-term gains. How much regular tax should I estimate?",
)
US_DEDUCTION = (
    "What is the basic 2026 US federal standard deduction for someone filing {status}?",
    "I file {status} for US tax year 2026. How large is the basic standard deduction if I am eligible for it?",
    "Which standard deduction amount applies for a US federal return with filing status {status} in 2026? Use the basic amount.",
)
US_RETIREMENT = (
    "I'll be {age} at the end of 2026. What is the US contribution ceiling for {plan}, including any age-based catch-up?",
    "For a US saver aged {age} at year-end, what's the 2026 contribution limit for {plan} with the catch-up if eligible?",
    "What are the base and catch-up limits for {plan} in 2026 in the US if I finish the year aged {age}?",
)
UK_INCOME = (
    "I live in {region} and have {gross} in gross pay for 2026-27. Work out my income tax with the usual Personal Allowance and any taper.",
    "In {region}, what income tax will I owe for tax year 2026-27 on {gross} in wages? Wages are my only income and I have no reliefs.",
    "Estimate 2026-27 income tax in {region} on {gross} of gross wages as my only income. Apply the standard Personal Allowance rules.",
    "How much income tax would someone in {region} pay on gross annual pay of {gross} in 2026-27 with only the Personal Allowance?",
)
UK_GAINS = (
    "I live in {region}. For 2026-27 my taxable income after allowances is {income}, and my capital gains after losses are {gains} before the annual exemption. Estimate my capital gains tax at the main rates.",
    "Work out my 2026-27 capital gains tax in {region}. I have {gains} in gains after allowable losses and {income} in taxable income after income tax allowances. I can use the full annual exemption and the main rates apply.",
    "How much capital gains tax do I owe in {region} in 2026-27 at the main rates? My taxable income is {income} after income tax allowances. My net gains are {gains} before the full annual exemption.",
)
UK_ALLOWANCE = (
    "What is the {allowance} in {region} for 2026-27?",
    "I live in {region}. Can you look up the 2026-27 {allowance}?",
    "For the 2026-27 tax year, how much is the {allowance} for an adult in {region}?",
)


def _money(value: int | float, symbol: str) -> str:
    return symbol + (f"{value:,.2f}" if value % 1 else f"{value:,.0f}")


def _prompt_amount(rng: random.Random, value: int, symbol: str, currency: str) -> str:
    return rng.choice((_money(value, symbol), f"{symbol}{value}", f"{currency} {value:,}"))


def _tax_answer(name: str, result: dict) -> str:
    symbol = "$" if result["currency"] == "USD" else "£"
    total = _money(result["total_tax"], symbol)
    if name == "us_income_tax":
        deduction = _money(result["standard_deduction"], symbol)
        taxable = _money(result["taxable_income"], symbol)
        answer = (
            f"Estimated regular federal income tax is {total}. "
            f"Assuming you qualify for the {deduction} basic standard deduction, taxable income is {taxable}."
        )
        if result["used_ordinary_rate_cap"]:
            return answer + " The ordinary-rate calculation gives the lower total in this case."
        if any(result[f"preferential_at_{rate}_pct"] for rate in (0, 15, 20)):
            amounts = [_money(result[f"preferential_at_{rate}_pct"], symbol) for rate in (0, 15, 20)]
            answer += f" The preferential portion is split into {amounts[0]} at 0%, {amounts[1]} at 15%, and {amounts[2]} at 20%."
        return answer
    if name == "uk_income_tax":
        allowance = _money(result["personal_allowance"], symbol)
        taxable = _money(result["taxable_income"], symbol)
        return (
            f"With wages as your only income and the standard allowance rules, estimated income tax is {total}. "
            f"Your Personal Allowance is {allowance}, leaving {taxable} taxable."
        )
    exempt = _money(result["annual_exempt_amount"], symbol)
    lower = _money(result["gains_at_18_pct"], symbol)
    upper = _money(result["gains_at_24_pct"], symbol)
    return (
        f"Estimated capital gains tax at the main rates is {total}. "
        f"After the full {exempt} annual exemption, {lower} is at 18% and {upper} is at 24%."
    )


def _answer(name: str, result: dict) -> str:
    if "total_tax" in result:
        return _tax_answer(name, result)
    if name == "us_standard_deduction":
        return f"The basic standard deduction is {_money(result['standard_deduction'], '$')}."
    if name == "us_retirement_limit":
        base = _money(result["base_limit"], "$")
        catch_up = _money(result["catch_up"], "$")
        total = _money(result["total_limit"], "$")
        return f"The base limit is {base}, with a {catch_up} catch-up at your age. The total limit is {total} if eligible."
    label = "dividend allowance" if result["allowance"] == "dividend" else "overall ISA subscription limit"
    return f"The {label} is {_money(result['amount'], '£')}."


def _us_cases(rng: random.Random):
    for status, status_text in US_STATUS.items():
        deduction = us.STANDARD_DEDUCTIONS[status]
        ordinary_ceils = us.ORDINARY_CEILINGS[status]
        # Include the deduction and every ordinary bracket edge, then sample within each band.
        edges = (deduction, *(deduction + bound for bound in ordinary_ceils))
        ordinary_samples = {edge + delta for edge in edges for delta in (-1, 0, 1)}
        bands = (0, *edges, edges[-1] + 150_000)
        for lower, upper in pairwise(bands):
            ordinary_samples.update(rng.sample(range(lower + 2, upper - 1), 6))
        while len(ordinary_samples) < 75:
            ordinary_samples.add(rng.randint(0, bands[-1]))
        for ordinary in sorted(ordinary_samples):
            prompt = rng.choice(US_ORDINARY).format(
                status=status_text, ordinary=_prompt_amount(rng, ordinary, "$", "USD")
            )
            yield "us_income_tax", {"ordinary_income": ordinary, "filing_status": status}, prompt

        zero, fifteen = us.PREFERENTIAL_CEILINGS[status]
        stack_samples = (
            # Deduction spillover, 0% cutoff, ordinary-rate cap, 20% cutoff.
            (deduction - 1_000, 1_001, 0),
            (deduction + zero - 1, 0, 2),
            (deduction + zero, ordinary_ceils[1] - zero, 0),
            (deduction + fifteen - 1, 2, 0),
        )
        cases = set(stack_samples)
        while len(cases) < 60:
            ordinary = rng.choice(
                (
                    rng.randint(0, deduction),
                    deduction + zero + rng.randint(-9_000, 9_000),
                    deduction + fifteen + rng.randint(-80_000, 50_000),
                    rng.randint(deduction, edges[-1]),
                )
            )
            gains = rng.choice((0, rng.randint(1, 40_000), rng.randint(40_001, 700_000)))
            dividends = rng.randint(1, 35_000) if not gains or rng.random() < 0.6 else 0
            cases.add((ordinary, gains, dividends))
        for ordinary, gains, dividends in sorted(cases):
            prompt = rng.choice(US_STACKED).format(
                status=status_text,
                ordinary=_prompt_amount(rng, ordinary, "$", "USD"),
                gains=_prompt_amount(rng, gains, "$", "USD"),
                dividends=_prompt_amount(rng, dividends, "$", "USD"),
            )
            yield (
                "us_income_tax",
                {
                    "ordinary_income": ordinary,
                    "filing_status": status,
                    "long_term_capital_gain": gains,
                    "qualified_dividends": dividends,
                },
                prompt,
            )

        for template in US_DEDUCTION:
            yield "us_standard_deduction", {"filing_status": status}, template.format(status=status_text)

    for plan, label in (("401k", "regular 401(k) employee deferrals"), ("ira", "traditional and Roth IRAs combined")):
        ages = (
            *rng.sample(range(19, 49), 8),
            *range(49, 51),
            *rng.sample(range(51, 59), 4),
            *range(59, 65),
            *rng.sample(range(65, 80), 4),
        )
        for age in ages:
            prompt = rng.choice(US_RETIREMENT).format(age=age, plan=label)
            yield "us_retirement_limit", {"plan": plan, "age": age}, prompt


def _uk_cases(rng: random.Random):
    basic, higher = uk.INCOME_CEILINGS
    for region, region_text in UK_REGION.items():
        edges = (uk.PERSONAL_ALLOWANCE, uk.PERSONAL_ALLOWANCE + basic, uk.TAPER_START, higher)
        incomes = {edge + delta for edge in edges for delta in (-2, -1, 0, 1, 2)}
        bands = (0, *edges, 250_000)
        for lower, upper in pairwise(bands):
            incomes.update(rng.sample(range(lower + 3, upper - 2), 8))
        while len(incomes) < 64:
            incomes.add(rng.randint(0, bands[-1]))
        for gross in sorted(incomes):
            prompt = rng.choice(UK_INCOME).format(region=region_text, gross=_prompt_amount(rng, gross, "£", "GBP"))
            yield "uk_income_tax", {"gross_income": gross, "region": region}, prompt

        exemption = uk.CGT_EXEMPT_AMOUNT
        cases = {(income, exemption + delta) for income in (0, basic - 1, basic, basic + 1) for delta in (-1, 0, 1)}
        while len(cases) < (64 if region == "england" else 63):
            income = rng.choice((rng.randint(0, basic), rng.randint(basic, higher), rng.randint(higher, 250_000)))
            gains = rng.choice(
                (rng.randint(0, exemption), rng.randint(exemption, 35_000), rng.randint(35_001, 90_000))
            )
            cases.add((income, gains))
        for income, gains in sorted(cases):
            prompt = rng.choice(UK_GAINS).format(
                region=region_text,
                income=_prompt_amount(rng, income, "£", "GBP"),
                gains=_prompt_amount(rng, gains, "£", "GBP"),
            )
            yield "uk_capital_gains_tax", {"net_gains": gains, "taxable_income": income, "region": region}, prompt

        for allowance, label in (("dividend", "dividend allowance"), ("isa", "overall ISA subscription limit")):
            for template in UK_ALLOWANCE:
                yield (
                    "uk_allowance",
                    {"allowance": allowance, "region": region},
                    template.format(region=region_text, allowance=label),
                )


def build_rows(jurisdiction: str, seed: int = SEED) -> list[dict]:
    """Return a deterministic country-only set of B17 SFT rows."""
    rng = random.Random(seed)
    if jurisdiction == "us":
        module, cases, label = us, _us_cases(rng), "US federal individual tax"
    elif jurisdiction == "uk":
        module, cases, label = uk, _uk_cases(rng), "tax in England, Wales and Northern Ireland"
    else:
        raise ValueError("jurisdiction must be us or uk")
    rows = []
    for name, args, prompt in cases:
        result = module.TOOLS[name](**args)
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM.format(jurisdiction=label)},
                    {"role": "user", "content": prompt},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "call_0", "type": "function", "function": {"name": name, "arguments": args}}
                        ],
                    },
                    {"role": "tool", "content": json.dumps(result), "name": name, "tool_call_id": "call_0"},
                    {"role": "assistant", "content": _answer(name, result)},
                ],
                "tools": module.TOOL_SCHEMAS,
                "reasoning_effort": "none",
            }
        )
    rng.shuffle(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jurisdiction", choices=("us", "uk"), required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = build_rows(args.jurisdiction, args.seed)
    # Use an exclusive create so the generator cannot replace an existing corpus.
    with args.out.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
