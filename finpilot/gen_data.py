"""Generate tool-use SFT conversations and exact-answer eval items for FinPilot.

Every number in every answer comes from running fintools, so the data has no arithmetic errors.
Train and eval use different question templates and different seeds, and `--split fresh --seed N`
makes a brand-new eval set on demand (what the judges' "fresh items" check needs).

    python gen_data.py --split train --n 2400 --seed 1   -> data/train.jsonl
    python gen_data.py --split test  --n 120  --seed 2   -> data/test.jsonl   (SFT loss eval, train templates)
    python gen_data.py --split eval  --n 200  --seed 3   -> data/eval.jsonl   (held-out templates, scored)
    python gen_data.py --split fresh --n 200  --seed 99  -> data/fresh_99.jsonl
    python gen_data.py --split train --family common-core --n 1000 --seed 23 --out data/b23/common-core.jsonl
    python gen_data.py --split train --family money-copy --n 200 --seed 23 --out data/b23/money-copy.jsonl

A held-out split reads train.jsonl in the same folder, redraws any item that repeats a train calculation (the same
tool and arguments), and prints its wording and calculation overlap with train.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

if __package__:
    from .fintools import (
        ALL_TOOL_SCHEMAS,
        ALL_TOOLS,
        COMMON_TOOL_SCHEMAS,
        MONEY_LOCALES,
        MONEY_SYMBOLS,
        TOOL_SCHEMAS,
        format_money,
        parse_money,
        round_money,
        tvm,
    )
else:
    from fintools import (
        ALL_TOOL_SCHEMAS,
        ALL_TOOLS,
        COMMON_TOOL_SCHEMAS,
        MONEY_LOCALES,
        MONEY_SYMBOLS,
        TOOL_SCHEMAS,
        format_money,
        parse_money,
        round_money,
        tvm,
    )

SYSTEM = ("You are FinPilot, an educational finance calculator: Indian income tax, capital gains and HRA for tax year "
          "2026-27, and loan, investment, deposit, inflation, goal and retirement maths in rupees or US dollars. "
          "For any tax rule or calculation, call a tool and answer from its result; never work out figures or recall "
          "rules from memory. If a number you need is missing, ask for it instead of assuming one. Show the key "
          "working and the assumptions behind each result, in the user's currency (rupees with Indian digit "
          "grouping). You give general education, not financial advice. Keep answers short.")
UNIVERSAL = {f["function"]["name"] for f in TOOL_SCHEMAS if "currency" in f["function"]["parameters"]["properties"]}
USD_SHARE = 0.3
TAX_ASSUMES = ("Assumes tax year 2026-27, a resident salaried individual below 60, gross taxable salary, and only the "
               "deductions you listed, taken as already-eligible amounts. Total income and tax are rounded to the "
               "nearest ten rupees (section 516).")
AMOUNT_PATTERN = re.compile(
    r"(?<![\w.,])(?P<sign>-)?(?P<prefix>₹|\$|Rs\.?\s+|USD\s+)?"
    r"(?P<number>\d+(?:,\d+)*(?:\.\d+)?)(?P<unit> lakhs?| crores?| dollars|L|k(?: USD)?)?(?!\w|[,.]\d)"
)
AMOUNT_UNITS = {" lakh": 100_000, " crore": 10_000_000, "L": 100_000, "k": 1_000, "k USD": 1_000}
MONEY_ARGUMENTS = {
    "income_tax": ("gross_salary", "deductions_80c", "deductions_80d", "home_loan_interest", "hra_exemption"),
    "emi": ("principal",),
    "sip_future_value": ("monthly_amount",),
    "fd_maturity": ("principal",),
    "inflation_adjust": ("amount",),
    "goal_plan": ("target_today", "current_savings"),
    "retirement_corpus": ("monthly_expense_today", "current_savings"),
    "equity_capital_gains": ("buy_value", "sell_value", "other_ltcg_this_year"),
    "hra_exemption": ("basic_annual", "hra_received_annual", "rent_paid_annual"),
}
LARGE_INR_AMOUNTS = {
    "emi": ("principal", 15_100_000, 45_000_000, 100_000),
    "sip_future_value": ("monthly_amount", 105_000, 350_000, 1_000),
    "fd_maturity": ("principal", 8_300_000, 35_000_000, 100_000),
    "inflation_adjust": ("amount", 8_300_000, 35_000_000, 100_000),
    "goal_plan": ("target_today", 10_100_000, 40_000_000, 100_000),
    "retirement_corpus": ("monthly_expense_today", 225_000, 500_000, 1_000),
}
TOOL_PARAMETERS = {f["function"]["name"]: f["function"]["parameters"] for f in ALL_TOOL_SCHEMAS}
COMMON_SYSTEM = ("You are FinPilot, an educational finance calculator. Use the available tools for calculations. "
                 "Preserve all digits and currency units when copying amounts into calls. Base your answer on the "
                 "tool result. State amounts in {currency} unless the user asks for a different display convention.")
_COPY_FORMS = (("k", 1_000), ("M", 1_000_000), ("bn", 1_000_000_000))
_INR_COPY_FORMS = (*_COPY_FORMS, ("L", 100_000), (" lakh", 100_000), (" Cr", 10_000_000), (" crore", 10_000_000))
_DISPLAY_AMOUNTS = re.compile(r"-?(?:[$£₹][0-9,]+\.[0-9]{2}(?![0-9])|[0-9.]+,[0-9]{2}\u00a0€)")
_PERCENTAGES = re.compile(r"(-?[0-9]+(?:\.[0-9]+)?)%")
_LOCALE_TAGS = re.compile(r"\b[a-z]{2}-[A-Z]{2}\b")
_TVM_AMOUNTS = {
    "fv": ("pv", "pmt"),
    "pv": ("fv", "pmt"),
    "pmt": ("pv", "fv"),
    "rate_pct": ("pv", "pmt", "fv"),
    "n": ("pv", "pmt", "fv"),
}


# ---------- formatting ----------
def inr(x: int | float | Decimal) -> str:
    neg, x = x < 0, abs(int(round(x)))
    s = str(x)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts) + "," + tail
    return ("-₹" if neg else "₹") + s


def usd(x: int | float | Decimal) -> str:
    return ("-$" if x < 0 else "$") + f"{abs(int(round(x))):,}"


def money(x: int | float | Decimal, currency: str) -> str:
    return usd(x) if currency == "USD" else inr(x)


def say_amount(rng: random.Random, x: float, currency: str = "INR") -> str:
    """How a user might type an amount."""
    x = int(x)
    if currency == "USD":
        opts = [usd(x), f"{x:,} dollars", f"USD {x:,}"]
        if x >= 1_000 and x % 1_000 == 0:
            opts += [f"${x // 1000}k", f"{x // 1000}k USD"]  # never a bare 1k: INR is the tools' default
        return rng.choice(opts)
    opts = [inr(x), f"Rs {x:,}", f"Rs. {inr(x)[1:]}"]
    if x >= 100_000:
        lakh = x / 100_000
        opts.append(f"{lakh:g} lakh" if lakh == round(lakh, 2) else inr(x))
        opts.append(f"₹{lakh:g}L" if lakh == round(lakh, 2) else inr(x))
    if x >= 10_000_000 and (x / 10_000_000) == round(x / 10_000_000, 2):
        opts.append(f"{x / 10_000_000:g} crore")
    if 1_000 <= x < 100_000 and x % 1000 == 0:
        opts.append(f"{x // 1000}k")
    return rng.choice(opts)


def _read_amount(match: re.Match) -> tuple[str, Decimal]:
    prefix, number, unit = match.group("prefix", "number", "unit")
    currency = "USD" if (prefix or "").strip() in ("$", "USD") or unit in (" dollars", "k USD") else "INR"
    scale = AMOUNT_UNITS.get((unit or "").removesuffix("s"), 1)
    return currency, Decimal((match["sign"] or "") + number.replace(",", "")) * scale


def question_amounts(text: str) -> list[tuple[str, Decimal]]:
    """Read explicit currency and scaled-amount phrases in a generated question."""
    return [_read_amount(m) for m in AMOUNT_PATTERN.finditer(text) if m["prefix"] or m["unit"]]


def say_sft_amount(rng: random.Random, x: int, currency: str = "INR") -> str:
    """Render a rupee input without rounding away digits in the abbreviated forms."""
    if currency == "USD":
        return say_amount(rng, x, currency)
    grouped = inr(x)[1:]
    if rng.random() < 0.1:
        text = f"Rs {x:,}"
    else:
        options = [f"₹{grouped}", f"Rs {grouped}", f"Rs. {grouped}"]
        if x >= 100_000 and x % 1_000 == 0:
            lakh = format((Decimal(x) / 100_000).normalize(), "f")
            options += [f"{lakh} lakh", f"₹{lakh}L"]
        if x >= 10_000_000 and x % 100_000 == 0:
            crore = format((Decimal(x) / 10_000_000).normalize(), "f")
            options += [f"{crore} crore", f"₹{crore} crore"]
        if 1_000 <= x < 100_000 and x % 1_000 == 0:
            options.append(f"{x // 1_000}k")
        text = rng.choice(options)
    if question_amounts(text) != [(currency, x)]:
        raise ValueError(f"Amount {text!r} does not round-trip to {currency} {x}")
    return text


def pick(rng, lo, hi, step):
    return rng.randrange(lo // step, hi // step + 1) * step


def _large_inr_args(rng, name, args, slots):
    if name in LARGE_INR_AMOUNTS and (name != "emi" or slots["kind"] == "home"):
        key, lo, hi, step = LARGE_INR_AMOUNTS[name]
        return {**args, key: pick(rng, lo, hi, step)}
    if name == "hra_exemption":
        basic = pick(rng, 25_000_000, 40_000_000, 100_000)
        return {**args, "basic_annual": basic, "hra_received_annual": basic * rng.choice([40, 50]) // 100,
                "rent_paid_annual": pick(rng, 12_000_000, 24_000_000, 100_000)}
    if name == "equity_capital_gains" and args["sell_value"] < args["buy_value"]:
        # The calculator accepts losses of this size, while a gain at this scale requires surcharge.
        buy = pick(rng, 70_000_000, 180_000_000, 100_000)
        return {**args, "buy_value": buy, "sell_value": buy * 85 // 100}
    return args


def currency(rng):
    return "USD" if rng.random() < USD_SHARE else "INR"


# ---------- scenario samplers: (tool args, slots for question text) ----------
def s_tax(rng):
    sal = pick(rng, 500_000, 4_800_000, 25_000)
    mode = rng.choice(["compare", "compare", "new", "old"])
    a = {"gross_salary": sal, "regime": mode}
    if mode != "new" and rng.random() < 0.8:
        a["deductions_80c"] = rng.choice([50_000, 100_000, 150_000, 150_000])
        if rng.random() < 0.6:
            a["deductions_80d"] = rng.choice([15_000, 25_000, 50_000])
        if rng.random() < 0.3:
            a["home_loan_interest"] = pick(rng, 100_000, 200_000, 10_000)
        if rng.random() < 0.3:
            a["hra_exemption"] = pick(rng, 60_000, 300_000, 10_000)
    return a


def s_emi(rng):
    cur = currency(rng)
    if cur == "USD":
        kind = rng.choice(["mortgage", "auto loan", "personal loan", "student loan"])
        p = {"mortgage": (150_000, 900_000, 5_000), "auto loan": (15_000, 60_000, 1_000),
             "personal loan": (5_000, 40_000, 1_000), "student loan": (10_000, 100_000, 1_000)}[kind]
        rate = {"mortgage": (550, 775), "auto loan": (450, 950), "personal loan": (800, 2000),
                "student loan": (450, 850)}[kind]
        yrs = {"mortgage": [15, 20, 30, 30], "auto loan": [3, 4, 5, 6], "personal loan": [2, 3, 4, 5],
               "student loan": [10, 15, 20]}[kind]
    else:
        kind = rng.choice(["home", "car", "personal", "education"])
        p = {"home": (2_000_000, 15_000_000, 100_000), "car": (300_000, 2_000_000, 50_000),
             "personal": (100_000, 1_500_000, 25_000), "education": (500_000, 4_000_000, 100_000)}[kind]
        rate = {"home": (750, 950), "car": (850, 1150), "personal": (1050, 1800), "education": (850, 1250)}[kind]
        yrs = {"home": [10, 15, 20, 25, 30], "car": [3, 4, 5, 7], "personal": [1, 2, 3, 4, 5],
               "education": [5, 7, 10, 15]}[kind]
    return {"principal": pick(rng, *p), "annual_rate_pct": rng.randrange(*rate, 5) / 100,
            "tenure_months": rng.choice(yrs) * 12, "currency": cur}, {"kind": kind}


def s_sip(rng):
    cur = currency(rng)
    a = {"monthly_amount": rng.choice([100, 200, 250, 300, 500, 750, 1000, 1500, 2000] if cur == "USD" else
                                      [1000, 2000, 2500, 3000, 5000, 7500, 10000, 15000, 20000, 25000, 50000]),
         "annual_return_pct": rng.choice([6, 7, 7, 8, 9, 10] if cur == "USD" else [8, 10, 11, 12, 12, 13, 14, 15]),
         "years": rng.choice([3, 5, 7, 10, 12, 15, 20, 25, 30]), "currency": cur}
    if rng.random() < 0.4:
        a["annual_step_up_pct"] = rng.choice([5, 10, 10, 15])
    return a


def s_fd(rng):
    if currency(rng) == "USD":
        return {"principal": pick(rng, 1_000, 100_000, 500), "annual_rate_pct": rng.randrange(350, 525, 5) / 100,
                "years": rng.choice([1, 2, 3, 5]), "compounding": rng.choice(["daily", "daily", "monthly"]),
                "currency": "USD"}
    return {"principal": pick(rng, 50_000, 5_000_000, 10_000), "annual_rate_pct": rng.randrange(600, 800, 5) / 100,
            "years": rng.choice([1, 2, 3, 5, 7, 10]),
            "compounding": rng.choice(["quarterly", "quarterly", "quarterly", "monthly", "yearly", "half-yearly"]),
            "currency": "INR"}


def s_infl(rng):
    usd_ = currency(rng) == "USD"
    return {"amount": pick(rng, 1_000, 500_000, 500) if usd_ else pick(rng, 10_000, 5_000_000, 5_000),
            "years": rng.choice([5, 10, 15, 20, 25, 30]),
            "inflation_pct": rng.choice([2, 2.5, 3, 3.5, 4] if usd_ else [4, 5, 6, 6, 7]),
            "currency": "USD" if usd_ else "INR"}


def s_goal(rng):
    usd_ = currency(rng) == "USD"
    kind = rng.choice(["college", "house down payment", "car", "wedding"] if usd_ else
                      ["child's education", "house down payment", "car", "wedding"])
    a = {"target_today": pick(rng, 20_000, 500_000, 5_000) if usd_ else pick(rng, 500_000, 10_000_000, 50_000),
         "years": rng.choice([3, 5, 7, 10, 12, 15, 18]),
         "annual_return_pct": rng.choice([5, 6, 7, 8] if usd_ else [10, 11, 12, 13]),
         "inflation_pct": rng.choice([2.5, 3, 4, 5] if usd_ else [5, 6, 7, 8]), "currency": "USD" if usd_ else "INR"}
    if rng.random() < 0.3:
        a["current_savings"] = pick(rng, 1_000, 50_000, 1_000) if usd_ else pick(rng, 50_000, 1_000_000, 10_000)
    return a, {"kind": kind}


def s_ret(rng):
    usd_ = currency(rng) == "USD"
    a = {"monthly_expense_today": pick(rng, 2_000, 10_000, 250) if usd_ else pick(rng, 30_000, 200_000, 5_000),
         "years_to_retirement": rng.choice([10, 15, 20, 25, 30]), "years_in_retirement": rng.choice([20, 25, 30]),
         "annual_return_pct": rng.choice([5, 6, 7] if usd_ else [8, 9, 10, 11]),
         "inflation_pct": rng.choice([2.5, 3, 3.5] if usd_ else [5, 6, 7]), "currency": "USD" if usd_ else "INR"}
    if rng.random() < 0.3:
        a["current_savings"] = pick(rng, 10_000, 300_000, 5_000) if usd_ else pick(rng, 200_000, 5_000_000, 50_000)
    return a


def s_cg(rng):
    buy = pick(rng, 50_000, 3_000_000, 5_000)
    mult = rng.choice([0.85, 1.1, 1.2, 1.35, 1.5, 1.8, 2.2, 3.0])
    a = {"buy_value": buy, "sell_value": int(round(buy * mult, -3)), "holding_months": rng.choice(
        [3, 6, 9, 11, 12, 13, 18, 24, 36, 60])}
    if a["holding_months"] > 12 and rng.random() < 0.25:
        a["other_ltcg_this_year"] = pick(rng, 20_000, 150_000, 5_000)
    return a


METRO_CITIES = ["Mumbai", "Kolkata", "Delhi", "Chennai", "Hyderabad", "Pune", "Ahmedabad", "Bengaluru", "Bangalore"]
OTHER_CITIES = ["Jaipur", "Noida", "Gurugram", "Lucknow", "Kochi", "Indore", "Chandigarh", "Coimbatore"]


def s_hra(rng):
    basic = pick(rng, 300_000, 3_000_000, 12_000)
    return {"basic_annual": basic, "hra_received_annual": int(round(basic * rng.choice([0.4, 0.5]), -3)),
            "rent_paid_annual": pick(rng, 120_000, 900_000, 6_000),
            "city": rng.choice(METRO_CITIES if rng.random() < 0.55 else OTHER_CITIES)}


# ---------- question templates (train | eval held out) ----------
def q_tax(rng, a, held_out, amount=say_amount):
    sal = amount(rng, a["gross_salary"])
    # deductions are already-eligible amounts; held-out items word them differently from train
    words = (("qualifying 80C: {}", "80D for health cover: {}", "self-occupied home-loan interest I can deduct: {}",
              "exempt HRA: {}", " Deductions, all eligible: ") if held_out else
             ("{} of eligible 80C deductions", "an eligible 80D health-insurance deduction of {}",
              "{} of deductible self-occupied home-loan interest", "HRA exemption of {}", " I have "))
    ded = [w.format(amount(rng, a[k])) for k, w in zip(
        ("deductions_80c", "deductions_80d", "home_loan_interest", "hra_exemption"), words[:4], strict=True) if a.get(k)]
    d = (words[4] + ", ".join(ded) + ".") if ded else ""
    m = a["regime"]
    if held_out:
        t = {"compare": [f"Gross salary is {sal} a year.{d} Old or new regime for FY 2026-27, and by how much?",
                         f"Help me pick a tax regime. Gross pay {sal}.{d}"],
             "new": [f"With {sal} annual salary, what will my tax be if I stay in the default regime?"],
             "old": [f"Under the old tax regime, how much tax do I owe on a {sal} salary?{d}"]}[m]
    else:
        t = {"compare": [f"My salary is {sal} per year.{d} Which tax regime is better for me?",
                         f"I earn {sal} annually.{d} Compare old vs new regime tax.",
                         f"old vs new regime for {sal} salary?{d}",
                         f"Should I switch to the old regime? Gross salary {sal}.{d}"],
             "new": [f"How much income tax will I pay on {sal} salary under the new regime?",
                     f"new regime tax on {sal} gross salary for FY 2026-27?",
                     f"I make {sal} a year. What's my monthly tax outgo in the new regime?"],
             "old": [f"Calculate my tax under the old regime. Salary {sal}.{d}",
                     f"Old regime tax for {sal} gross?{d}"]}[m]
    return rng.choice(t)


def q_emi(rng, a, slots, held_out, amount=say_amount):
    cur = a["currency"]
    p, r, n = amount(rng, a["principal"], cur), a["annual_rate_pct"], a["tenure_months"]
    k, y = slots["kind"], n // 12
    if cur == "USD" and held_out:
        t = [f"Lender quoted a {r}% interest rate on a {p} {k}, {y}-year term. Payment per month, and interest over the life of it?",
             f"Borrowing {p} for {n} months at {r}%. What does it cost me in total?"]
    elif cur == "USD":
        t = [f"What's the monthly payment on a {p} {k} at {r}% for {y} years?",
             f"I'm looking at a {y}-year {k} for {p} at {r}%. Monthly payment and total interest?",
             f"{k} calculator: {p}, {r}% rate, {y} years",
             f"How much interest will I pay on a {p} {k} at {r}% over {y} years?"]
    elif held_out:
        t = [f"Bank approved {p} {k} loan, {r}% p.a., {y} years. Monthly instalment and total interest?",
             f"If I borrow {p} at {r}% for {n} months, how much do I repay in total?"]
    else:
        t = [f"What's the EMI on a {p} {k} loan at {r}% for {y} years?",
             f"EMI for {p} at {r}% interest, tenure {y} years?",
             f"I'm taking a {k} loan of {p} at {r}% for {n} months. What will my EMI and total interest be?",
             f"calculate emi: {p}, {r}%, {y} yrs",
             f"How much interest will I pay on a {p} {k} loan over {y} years at {r}%?"]
    return rng.choice(t)


def q_sip(rng, a, held_out, amount=say_amount):
    cur = a["currency"]
    m, r, y = amount(rng, a["monthly_amount"], cur), a["annual_return_pct"], a["years"]
    su = a.get("annual_step_up_pct")
    s = f", increasing it by {su}% every year" if su else ""
    if cur == "USD" and held_out:
        t = [f"Contributing {m} a month to my investment account{s}. Assuming {r}% growth, balance in {y} years?",
             f"{y} years of {m}/month into a brokerage account{s}, {r}% annual return. Where do I end up?"]
    elif cur == "USD":
        t = [f"If I put {m} a month into an index fund for {y} years at {r}%{s}, how much will I have?",
             f"I invest {m} monthly in an ETF{s}. At {r}% a year, what's it worth after {y} years?",
             f"monthly investing: {m}, {r}% return, {y} years{s}. Future value and gains?"]
    elif held_out:
        t = [f"Planning to put {m} monthly into an index fund{s}. At {r}% a year, what's the corpus after {y} years?",
             f"{y}-year goal: SIP of {m}{s}, expected return {r}%. Ending value?"]
    else:
        t = [f"If I invest {m} per month in a SIP for {y} years at {r}% return{s}, how much will I have?",
             f"SIP {m}/month, {r}% return, {y} years{s}. Final value?",
             f"What will a {m} monthly SIP grow to in {y} years at {r}%{s}?",
             f"I want to start a SIP of {m}{s}. Assuming {r}% returns, what's the value after {y} years and how much is gain?"]
    return rng.choice(t)


def q_fd(rng, a, held_out, amount=say_amount):
    cur = a["currency"]
    p, r, y, c = amount(rng, a["principal"], cur), a["annual_rate_pct"], a["years"], a["compounding"]
    if cur == "USD" and held_out:
        t = [f"Locking {p} into a {y}-year certificate at {r}%, interest compounded {c}. Payout when it matures?"]
    elif cur == "USD":
        t = [f"{y}-year CD, {p} at {r}%, compounded {c}. How much at maturity?",
             f"How much interest does a {p} CD earn at {r}% for {y} years with {c} compounding?"]
    elif held_out:
        t = [f"Parking {p} in a bank deposit for {y} years at {r}%, {c} compounding. What comes back at maturity?"]
    else:
        t = [f"FD of {p} at {r}% for {y} years, compounded {c}. Maturity amount?",
             f"How much interest will I earn on {p} in a {y}-year FD at {r}% ({c} compounding)?",
             f"What is the maturity value of a {p} fixed deposit at {r}% for {y} years with {c} compounding?"]
    return rng.choice(t)


def q_infl(rng, a, held_out, amount=say_amount):
    cur = a["currency"]
    m, y, i = amount(rng, a["amount"], cur), a["years"], a["inflation_pct"]
    if held_out:
        t = [f"Something priced at {m} now: with prices climbing {i}% yearly, what's the tag {y} years out?",
             f"Assume {i}% annual inflation. {m} of spending today equals how much in {y} years?"]
    else:
        t = [f"What will {m} of today's expenses cost in {y} years at {i}% inflation?",
             f"If inflation is {i}% a year, how much will something that costs {m} today cost after {y} years?",
             f"inflation-adjust {m} over {y} years at {i}%"]
    return rng.choice(t)


def q_goal(rng, a, slots, held_out, amount=say_amount):
    cur = a["currency"]
    m, y, r, i, k = amount(rng, a["target_today"], cur), a["years"], a["annual_return_pct"], a["inflation_pct"], slots["kind"]
    sv = a.get("current_savings")
    have = f" I already have {amount(rng, sv, cur)} saved for it." if sv else ""
    if held_out:
        t = [f"Target: {k} in {y} years, costs {m} in today's money, inflation {i}%, returns {r}%.{have} Required monthly investment?",
             f"My {k} fund needs {m} at today's prices, {y} years from now.{have} With {i}% inflation and {r}% growth, what do I set aside each month?"]
    else:
        t = [f"I need {m} for my {k} in {y} years (today's cost). With {i}% inflation and {r}% returns, how much should I invest monthly?{have}",
             f"How much {'monthly investment' if cur == 'USD' else 'SIP'} do I need for a {k} costing {m} today, {y} years away? Assume {r}% return and {i}% inflation.{have}",
             f"Goal: {k}, {m} in today's money, {y} years, {r}% return, {i}% inflation.{have} Monthly investment needed?"]
    return rng.choice(t)


def q_ret(rng, a, held_out, amount=say_amount):
    cur = a["currency"]
    e, yr, n = amount(rng, a["monthly_expense_today"], cur), a["years_to_retirement"], a["years_in_retirement"]
    r, i = a["annual_return_pct"], a["inflation_pct"]
    sv = a.get("current_savings")
    have = f" I've already got {amount(rng, sv, cur)} invested for retirement." if sv else ""
    if held_out:
        t = [f"Retiring {yr} years from now, want the money to last {n} years. I live on {e} a month today. "
             f"Inflation {i}%, return {r}%.{have} What nest egg do I need, and the monthly saving to build it?"]
    else:
        t = [f"I spend {e} a month and want to retire in {yr} years, with savings lasting {n} years. "
             f"Assume {i}% inflation and {r}% returns.{have} How big a corpus do I need and how much should I invest monthly?",
             f"Retirement corpus: expenses {e}/month today, {yr} years to retire, {n} years in retirement, {r}% return, "
             f"{i}% inflation.{have} Corpus and monthly SIP?",
             f"How much do I need to retire in {yr} years if I spend {e} a month now? Plan for {n} years, "
             f"{i}% inflation, {r}% return.{have} And what should I save each month?"]
    return rng.choice(t)


def q_cg(rng, a, held_out, amount=say_amount):
    b, s, h = amount(rng, a["buy_value"]), amount(rng, a["sell_value"]), a["holding_months"]
    o = a.get("other_ltcg_this_year")
    extra = f" I've already booked {amount(rng, o)} of equity LTCG this year." if o else ""
    if held_out:
        t = [f"Selling equity mutual fund units worth {s} that cost me {b}, held {h} months.{extra} Tax payable?"]
    else:
        t = [f"I bought shares for {b} and sold them for {s} after {h} months.{extra} How much tax do I pay?",
             f"Capital gains tax on equity bought at {b}, sold at {s}, holding period {h} months?{extra}",
             f"Equity MF: invested {b}, redeemed {s} after {h} months.{extra} What's my tax and net gain?"]
    return rng.choice(t)


def q_hra(rng, a, held_out, amount=say_amount):
    b, h, r = amount(rng, a["basic_annual"]), amount(rng, a["hra_received_annual"]), amount(rng, a["rent_paid_annual"])
    city = a["city"]
    if held_out:
        t = [f"Living in {city}, rent {r} a year, basic {b}, HRA component {h}. How much HRA is tax-free?"]
    else:
        t = [f"My basic salary is {b} a year and HRA is {h}. I pay {r} rent annually in {city}. How much HRA exemption can I claim?",
             f"HRA exemption calc: basic {b}, HRA received {h}, rent paid {r}, city {city}.",
             f"I live in {city}, pay {r} rent per year. Basic {b}, HRA {h}. Taxable HRA?"]
    return rng.choice(t)


# ---------- answers composed from tool output ----------
def a_tax(o):
    if "new_regime" in o:
        n, ol = o["new_regime"], o["old_regime"]
        b = o["better_regime"]
        if b == "tie":
            head = [f"Both regimes give the **same tax**, {inr(n['total_tax'])}."]
        else:
            low, other = (n, ol) if b == "new" else (ol, n)
            other_name = "old" if b == "new" else "new"
            head = [
                f"Total tax is lower under the {b} regime: {inr(low['total_tax'])}.",
                f"Under the {other_name} regime, total tax is {inr(other['total_tax'])}.",
            ]
        lines = [*head, "",
                 f"- New regime: taxable income {inr(n['taxable_income'])}, total tax {inr(n['total_tax'])} (incl. 4% cess)",
                 f"- Old regime: taxable income {inr(ol['taxable_income'])}, total tax {inr(ol['total_tax'])} (incl. 4% cess)"]
        if n["rebate_or_relief"]:
            lines.append(f"- New regime gets {inr(n['rebate_or_relief'])} of section 156 rebate or marginal relief.")
        lines += ["", TAX_ASSUMES]
        return "\n".join(lines)
    lines = [f"Your total tax under the **{o['regime']} regime** is **{inr(o['total_tax'])}** "
             f"(about {inr(o['monthly_tax'])} a month), an effective rate of {o['effective_rate_pct']}%.", "",
             f"- Taxable income after deductions: {inr(o['taxable_income'])}",
             f"- Tax on slabs: {inr(o['tax_on_slabs'])}"]
    if o["rebate_or_relief"]:
        lines.append(f"- Less section 156 rebate / marginal relief: {inr(o['rebate_or_relief'])}")
    lines += [f"- Plus 4% cess: {inr(o['cess'])}", "",
              TAX_ASSUMES]
    return "\n".join(lines)


def a_emi(o):
    c = o["currency"]
    word = "monthly payment" if c == "USD" else "EMI"
    return (f"Your {word} is **{money(o['emi'], c)}** a month.\n\n- Total interest: {money(o['total_interest'], c)}\n"
            f"- Total payment over {o['tenure_months']} months: {money(o['total_payment'], c)}\n\n"
            f"Assumes a fixed {o['annual_rate_pct']}% rate with monthly reducing-balance interest; a floating rate "
            f"changes the {word} or tenure.")


def a_sip(o):
    c = o["currency"]
    su = f", stepped up {o['annual_step_up_pct']:g}% a year (last instalment {money(o['final_monthly_amount'], c)})" if o["annual_step_up_pct"] else ""
    tax = "before taxes and fees" if c == "USD" else "gains are taxable on redemption"
    return (f"After {o['years']} years your investment would be worth about **{money(o['future_value'], c)}**.\n\n"
            f"- You invest: {money(o['invested'], c)}{su}\n- Estimated gains: {money(o['gains'], c)}\n\n"
            f"Assumes a steady {o['annual_return_pct']:g}% a year, compounded monthly, with each instalment paid at the "
            f"start of the month; real returns vary, and {tax}.")


def a_fd(o):
    c = o["currency"]
    kind, tax = ("CD", "CD interest is generally taxable income") if c == "USD" else (
        "FD", "FD interest is added to your income and taxed at your slab rate")
    return (f"Your {kind} matures at **{money(o['maturity_value'], c)}**, so you earn {money(o['interest_earned'], c)} "
            f"in interest over {o['years']:g} years ({o['compounding']} compounding at {o['annual_rate_pct']}%).\n\n"
            f"Assumes the rate stays fixed and nothing is withdrawn early. {tax}.")


def a_infl(o):
    c = o["currency"]
    return (f"At {o['inflation_pct']:g}% inflation, {money(o['amount'], c)} of today's spending will cost about "
            f"**{money(o['future_cost'], c)}** in {o['years']:g} years.\n\n"
            f"Put the other way, {money(o['amount'], c)} received then is worth only {money(o['todays_value_of_amount_then'], c)} "
            f"in today's money.\n\nAssumes inflation stays at {o['inflation_pct']:g}% every year.")


def a_goal(o):
    c = o["currency"]
    sv = f"\n- Your existing savings grow to {money(o['savings_grow_to'], c)}, leaving {money(o['shortfall'], c)} to build" if o["savings_grow_to"] else ""
    head = (f"Invest about **{money(o['monthly_sip_needed'], c)} a month** to reach this goal."
            if o["monthly_sip_needed"] is not None else f"Set aside **{money(o['shortfall'], c)}** now. {o['note']}")
    return (f"{head}\n\n"
            f"- Goal in today's money: {money(o['target_today'], c)}; after {o['inflation_pct']:g}% inflation for "
            f"{o['years']:g} years it costs {money(o['future_target'], c)}{sv}\n"
            f"- Or a lump sum of {money(o['lump_sum_needed_today'], c)} invested today\n\n"
            f"Assumes a steady {o['annual_return_pct']:g}% return, compounded monthly, with each instalment paid at the "
            f"start of the month; real returns vary.")


def a_ret(o):
    c = o["currency"]
    other_income = "a pension or Social Security" if c == "USD" else "a pension"
    sv = f"\n- Your existing savings grow to {money(o['savings_grow_to'], c)}, leaving {money(o['shortfall'], c)} to build" if o["savings_grow_to"] else ""
    build = (f"which takes about **{money(o['monthly_sip_needed'], c)} a month** invested from now."
             if o["monthly_sip_needed"] is not None else f"so **{money(o['shortfall'], c)}** is short now. {o['note']}")
    return (f"You need a corpus of about **{money(o['corpus_needed'], c)}** at retirement, {build}\n\n"
            f"- First-year expenses after {o['years_to_retirement']} years of {o['inflation_pct']:g}% inflation: "
            f"{money(o['first_year_expense'], c)}{sv}\n"
            f"- Or a lump sum of {money(o['lump_sum_needed_today'], c)} invested today\n\n"
            f"Assumes a steady {o['annual_return_pct']:g}% effective annual return before and after retirement, "
            f"expenses rising {o['inflation_pct']:g}% a year and drawn at the start of each year for {o['years_in_retirement']} years, "
            f"and no other income such as {other_income}.")


def a_cg(o):
    if "note" in o:  # no gain; the note tells a loss (even a sub-rupee one) from an exact break-even
        if o["gain"] < 0:
            return f"You made a {o['type']} loss of {inr(-o['gain'])}, so there is **no tax**. {o['note']}"
        return f"There is **no tax**. {o['note']}"
    ex = f" after using {inr(o['exemption_used'])} of the annual LTCG exemption" if o["type"] == "LTCG" else ""
    assumes = AMOUNT_PATTERN.sub(
        lambda m: inr(_read_amount(m)[1]) if (m["prefix"] or "").strip() in ("Rs", "Rs.") else m[0], o["assumes"]
    )
    return (f"This is **{o['type']}**. Gain {inr(o['gain'])}, taxable {inr(o['taxable_gain'])}{ex}.\n\n"
            f"- Tax at {o['rate_pct']:g}%: {inr(o['tax'])}\n- Cess: {inr(o['cess'])}\n"
            f"- **Total tax: {inr(o['total_tax'])}**\n- Net gain after tax: {inr(o['net_gain_after_tax'])}\n\n"
            f"Assumes: {assumes}")


def a_hra(o):
    return (f"You can claim **{inr(o['exemption'])}** as HRA exemption; {inr(o['taxable_hra'])} of your HRA stays taxable.\n\n"
            f"It is the lowest of: actual HRA {inr(o['actual_hra'])}, rent minus 10% of basic {inr(o['rent_minus_10pct_basic'])}, "
            f"and {'50' if o['metro'] else '40'}% of basic {inr(o['pct_of_basic_limit'])} "
            f"({o['city']} is {'one of' if o['metro'] else 'outside'} the 8 metro cities of Rule 279).\n\n"
            f"Assumes: {o['assumes']}")


# ---------- gold numbers the eval checks ----------
def gold(name, o):
    if name == "income_tax":
        if "new_regime" in o:
            b = o["better_regime"]  # a tie has no regime to pick
            return {"new_total_tax": o["new_regime"]["total_tax"], "old_total_tax": o["old_regime"]["total_tax"]}, (
                None if b == "tie" else b)
        return {"total_tax": o["total_tax"]}, None
    keys = {"emi": ["emi", "total_interest"], "sip_future_value": ["future_value"],
            "fd_maturity": ["maturity_value"], "inflation_adjust": ["future_cost"],
            "goal_plan": ["monthly_sip_needed"], "retirement_corpus": ["corpus_needed", "monthly_sip_needed"],
            "equity_capital_gains": ["total_tax"], "hra_exemption": ["exemption"]}
    return {k: o[k] for k in keys[name]}, None


SPECS = {
    "income_tax": (0.20, lambda r: (s_tax(r), {}), lambda r, a, s, h, amount: q_tax(r, a, h, amount), a_tax),
    "emi": (0.13, s_emi, q_emi, a_emi),
    "sip_future_value": (0.12, lambda r: (s_sip(r), {}), lambda r, a, s, h, amount: q_sip(r, a, h, amount), a_sip),
    "fd_maturity": (0.08, lambda r: (s_fd(r), {}), lambda r, a, s, h, amount: q_fd(r, a, h, amount), a_fd),
    "inflation_adjust": (0.06, lambda r: (s_infl(r), {}), lambda r, a, s, h, amount: q_infl(r, a, h, amount), a_infl),
    "goal_plan": (0.09, s_goal, q_goal, a_goal),
    "retirement_corpus": (0.08, lambda r: (s_ret(r), {}), lambda r, a, s, h, amount: q_ret(r, a, h, amount), a_ret),
    "equity_capital_gains": (0.13, lambda r: (s_cg(r), {}), lambda r, a, s, h, amount: q_cg(r, a, h, amount), a_cg),
    "hra_exemption": (0.11, lambda r: (s_hra(r), {}), lambda r, a, s, h, amount: q_hra(r, a, h, amount), a_hra),
}

FOLLOWUPS = {  # change one argument, ask again in the same chat (multi-turn is Inkling's weak spot)
    "emi": [("tenure_months", lambda v: v + 60, "What if I stretch it by 5 more years?"),
            ("annual_rate_pct", lambda v: round(v - 0.5, 2), "And if the rate drops by 0.5%?")],
    "sip_future_value": [("years", lambda v: v + 5, "What if I continue for 5 more years?"),
                         ("monthly_amount", lambda v: v * 2, "And if I double the monthly amount?")],
    "fd_maturity": [("years", lambda v: v + 2, "What about keeping it 2 more years?")],
    "income_tax": [("deductions_80c", lambda v: 150_000, "What if I max out 80C at 1.5 lakh?")],
    "goal_plan": [("years", lambda v: v + 5, "What if I give myself 5 more years?")],
    "retirement_corpus": [("years_to_retirement", lambda v: v + 5, "What if I retire 5 years later?")],
}
FOLLOWUP_COMPARE = " Compare old and new regimes then."

HELD_OUT_FOLLOWUP = {
    "What if I stretch it by 5 more years?": "Run it again with a tenure 5 years longer.",
    "And if the rate drops by 0.5%?": "Suppose the bank cuts the rate by half a percent. New numbers?",
    "What if I continue for 5 more years?": "How about if I keep going another 5 years?",
    "And if I double the monthly amount?": "Same thing but with twice the monthly SIP?",
    "What about keeping it 2 more years?": "Redo it for a tenure 2 years longer.",
    "What if I max out 80C at 1.5 lakh?": "Recalculate assuming my 80C is the full 1.5 lakh.",
    "What if I give myself 5 more years?": "Push the deadline out by another 5 years and redo it.",
    "What if I retire 5 years later?": "Redo it with retirement 5 years further away.",
}

CLARIFY = [
    ("What will my EMI be on a home loan?", "Happy to work it out. I need three things: the loan amount, the interest rate, and the tenure in years."),
    ("How much tax will I pay this year?", "To calculate it I need your annual gross salary. If you want the old regime too, tell me your eligible 80C, 80D and home-loan interest deductions and your exempt HRA."),
    ("Is my SIP enough?", "Tell me the monthly SIP amount, how many years you'll invest, and what return you want to assume, and I'll project the corpus."),
    ("How much tax on my mutual fund redemption?", "I need the purchase cost, the sale value, and how many months you held the units. Is it an equity fund?"),
    ("Calculate my HRA exemption", "Please share your annual basic salary, annual HRA received, annual rent paid, and your city."),
    ("What would my monthly mortgage payment be?", "I can work that out. Tell me the loan amount, the interest rate, and the term in years."),
    ("How much do I need to retire?", "I need your monthly expenses today, the years until you retire, how many years the money should last, and the return and inflation rates to assume."),
    ("How much should I save each month for my kid's college?", "Tell me what it would cost in today's money, how many years away it is, the return and inflation to assume, and anything already saved for it."),
]


def tool_round(name, args, idx):
    cid = f"call_{idx}"
    out = ALL_TOOLS[name](**args)
    return [{"role": "assistant", "content": "", "tool_calls": [
        {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}]},
        {"role": "tool", "tool_call_id": cid, "name": name, "content": json.dumps(out)}], out


def _shorthand(rng, currency, index, fractional=False):
    if fractional:
        suffix, scale = _COPY_FORMS[0]
        coefficient = rng.randrange(1_000, 1_000_000) * 100 + rng.choice((25, 49, 50, 51, 75))
        places = 5
    else:
        forms = _INR_COPY_FORMS if currency == "INR" else _COPY_FORMS
        suffix, scale = forms[index % len(forms)]
        coefficient = rng.randrange(101, 9_999)
        places = 2
    if index % 11 == 0:
        coefficient = -coefficient
    compact = Decimal(coefficient).scaleb(-places)
    digits = format(compact.normalize(), "f")
    sign, digits = ("-", digits[1:]) if digits.startswith("-") else ("", digits)
    text = f"{sign}{MONEY_SYMBOLS[currency]}{digits}{suffix}"
    parsed = parse_money(text)
    if Decimal(str(parsed["amount"])) != compact * scale or parsed["currency"] != currency:
        raise ValueError(f"Shorthand does not represent the intended amount: {text!r}")
    return text, parsed["amount"]


def _display(amount, currency, **options):
    return format_money(amount, currency, **options)["formatted"]


def _common_answer(name, args, output, currency):
    def display(amount, **options):
        return _display(amount, currency, **options)

    if name == "parse_money":
        return f"The full amount is {display(output['amount'], places=0)}."
    if name == "format_money":
        return f"Written in full, the amount is {output['formatted']}."
    if name == "round_money":
        return f"The rounded amount is {display(output['amount'], places=args.get('places', 0))}."
    if name == "percent_change":
        change = round_money(output["change_pct"], 2)["amount"]
        return f"The change from the starting value is {change}%."
    if name == "tvm":
        target = args["solve_for"]
        value = output[target]
        if target == "rate_pct":
            return f"The required rate per period is {round_money(value, 4)['amount']}%."
        if target == "n":
            return f"The target takes about {round_money(value, 2)['amount']} periods."
        label = {"pv": "starting balance", "fv": "ending balance", "pmt": "end-period contribution"}[target]
        return f"The {label} is {display(value)}."
    if name == "real_return":
        rate = round_money(output["real_return_pct"], 2)["amount"]
        return (
            f"The inflation-adjusted return is {rate}%. "
            f"The ending amount has {display(output['real_amount'])} of starting-period purchasing power."
        )
    if name == "npv_irr":
        irr = round_money(output["irr_pct"], 2)["amount"]
        return f"The net present value is {display(output['npv'])}. The internal rate of return is {irr}% per period."
    raise ValueError(f"Unknown common tool: {name}")


def _notation_turns(rng, currency, index):
    text, amount = _shorthand(rng, currency, index)
    locale = "fr-FR" if currency == "EUR" and index % 2 else MONEY_LOCALES[currency]
    if index % 4 == 1:
        text = _display(amount, currency, locale=locale)
        parse_args = {"text": text, "locale": locale}
    else:
        parse_args = {"text": text}
    first = rng.choice(
        (
            f"The balance column has ‘{text}’. What amount does this entry represent?",
            f"I have a ledger entry of ‘{text}’. Can you expand it for me?",
            f"Please read ‘{text}’ as a full monetary amount.",
            f"The source export shows ‘{text}’. Tell me the value in full units.",
        )
    )
    if "locale" in parse_args:
        first += f" The entry uses {locale} formatting."
    output = parse_money(**parse_args)
    places = rng.choice((0, 2))
    precision = "without decimal places" if places == 0 else "with two decimal places"
    second = rng.choice(
        (
            f"How would that same amount appear using {locale} formatting {precision}?",
            f"Use the {locale} convention for the full display, {precision}.",
            f"Write the result for a {locale} ledger {precision}, with the currency symbol.",
        )
    )
    return (
        (first, "parse_money", parse_args),
        (
            second,
            "format_money",
            {"amount": output["amount"], "currency": currency, "locale": locale, "places": places},
        ),
    )


def _percent_turns(rng, currency, _index):
    baseline = rng.randrange(50, 15_000) * 10
    first, revision = (value * 10 for value in rng.sample(range(25, 20_000), 2))
    old, new, amended = (_display(value, currency) for value in (baseline, first, revision))
    question = rng.choice(
        (
            f"Our materials bill went from {old} to {new}. What was the percentage change?",
            f"A catalog price was {old} when the period began and {new} when it closed. "
            "Express the change as a percentage of the opening price.",
            f"The opening balance was {old}. It ended at {new}. How large was the relative change?",
        )
    )
    followup = rng.choice(
        (
            f"The closing entry was revised to {amended}. What percentage change does that give from the original?",
            f"Use {amended} as the final value and keep the starting value. What is the revised percentage change?",
        )
    )
    return (
        (question, "percent_change", {"old": baseline, "new": first}),
        (followup, "percent_change", {"old": baseline, "new": revision}),
    )


def _tvm_question(target, inputs, currency, followup):
    prefix = "For the same savings plan, " if followup else "For a savings plan, "
    money = {k: _display(inputs[k], currency) for k in ("pv", "fv", "pmt")}
    pv, fv, pmt = (money[k] for k in ("pv", "fv", "pmt"))
    n, rate = inputs["n"], inputs["rate_pct"]
    body = {
        "fv": f"start with {pv}, add {pmt} at each year end and earn {rate}% each year. "
        f"How much is there after {n} years?",
        "pv": f"aim for {fv} after {n} years, adding {pmt} each year end at {rate}% annual growth. "
        "What opening balance is needed?",
        "pmt": f"start with {pv} and target {fv} in {n} years at {rate}% annual growth. "
        "What should each year-end contribution be?",
        "rate_pct": f"start with {pv}, contribute {pmt} each year end and target {fv} after {n} years. "
        "What annual growth rate would reach the target?",
        "n": f"start with {pv}, contribute {pmt} each year end and earn {rate}% a year. "
        f"Approximately how many annual periods until the balance reaches {fv}?",
    }[target]
    return prefix + body


def _tvm_turns(rng, currency, index):
    values = {
        "pv": rng.randrange(10, 400) * 100,
        "pmt": rng.randrange(1, 75) * 100,
        "rate_pct": rng.randrange(0, 31) / 4,
        "n": rng.randrange(2, 26),
    }
    fv = tvm("fv", **values)["fv"]
    values["fv"] = round_money(fv, 2)["amount"]
    targets = ("pv", "fv", "pmt", "rate_pct", "n")
    first, second = targets[index % len(targets)], targets[(index + 2) % len(targets)]
    return tuple(
        (
            _tvm_question(target, values, currency, bool(turn)),
            "tvm",
            {"solve_for": target, **{k: v for k, v in values.items() if k != target}},
        )
        for turn, target in enumerate((first, second))
    )


def _real_return_turns(rng, currency, _index):
    amount = rng.randrange(20, 3_000) * 100
    shown = _display(amount, currency)
    nominal = rng.randrange(-4, 44) / 4
    inflation, revised = (value / 4 for value in rng.sample(range(-4, 31), 2))
    first = rng.choice(
        (
            f"The account ends the year at {shown} after earning {nominal}% before inflation. "
            f"The signed price change was {inflation}%. What was the real return and purchasing power?",
            f"An investment finished at {shown} with a nominal return of {nominal}%. "
            f"Use signed price inflation of {inflation}%. Give the real return and the balance in opening-year money.",
        )
    )
    second = rng.choice(
        (
            f"Replace the price change with {revised}% and keep the nominal figures. What are the revised real figures?",
            f"Recalculate both inflation-adjusted figures with {revised}% inflation.",
        )
    )
    return (
        (first, "real_return", {"amount": amount, "nominal_pct": nominal, "inflation_pct": inflation}),
        (second, "real_return", {"amount": amount, "nominal_pct": nominal, "inflation_pct": revised}),
    )


def _discount_turns(rng, currency, _index):
    cost = -rng.randrange(40, 600) * 100
    receipts = [rng.randrange(10, 220) * 100 for _ in range(rng.randrange(3, 6))]
    flows = [cost, *receipts]
    stream = ", ".join(_display(value, currency) for value in receipts)
    rate, revised = (value / 4 for value in rng.sample(range(1, 45), 2))
    first = rng.choice(
        (
            f"A project costs {_display(-cost, currency)} now. Annual net receipts in order are {stream}. "
            f"Find its NPV at {rate}% and its IRR.",
            f"At signing we pay {_display(-cost, currency)}, then receive {stream} at successive year ends. "
            f"What are the NPV at a {rate}% discount rate and the IRR?",
        )
    )
    second = rng.choice(
        (
            f"Swap in a discount rate of {revised}%. Give the NPV and IRR for the same flows.",
            f"Use the same schedule but discount at {revised}%. Recheck both measures.",
        )
    )
    return (
        (first, "npv_irr", {"cash_flows": flows, "rate_pct": rate}),
        (second, "npv_irr", {"cash_flows": flows, "rate_pct": revised}),
    )


def _copy_turns(rng, currency, index):
    text, amount = _shorthand(rng, currency, index)
    next_text, next_amount = _shorthand(rng, currency, index + 1, fractional=index % 4 == 0)
    first = rng.choice(
        (
            f"Rewrite ‘{text}’ as a fully grouped amount with two decimal places.",
            f"The register abbreviates this entry as ‘{text}’. How should the full currency amount appear?",
            f"I need ‘{text}’ displayed in full for a reconciliation sheet, including the minor units.",
            f"For the statement, print ‘{text}’ with digit groups and two decimal places.",
        )
    )
    second = rng.choice(
        (
            f"Round the separate entry ‘{next_text}’ to the nearest whole unit.",
            f"The next entry says ‘{next_text}’. Give its rounded amount with zero decimal places.",
            f"Take ‘{next_text}’ from the same sheet and round it to the nearest unit.",
        )
    )
    return (
        (first, "format_money", {"amount": amount, "currency": currency}),
        (second, "round_money", {"amount": next_amount}),
    )


_COMMON_TURNS = (_notation_turns, _percent_turns, _tvm_turns, _real_return_turns, _discount_turns)


def common_sft_rows(family: str, n: int, seed: int):
    """Yield balanced, two-turn training rows with the shared common tool declarations."""
    if family not in ("common-core", "money-copy") or n <= 0:
        raise ValueError("Choose common-core or money-copy and a positive row count")
    rng = random.Random(f"{seed}:{family}")
    samplers = (_copy_turns,) if family == "money-copy" else _COMMON_TURNS
    slots = [(currency, sampler) for currency in MONEY_LOCALES for sampler in samplers]
    rng.shuffle(slots)
    for i in range(n):
        currency, sampler = slots[i % len(slots)]
        messages = [{"role": "system", "content": COMMON_SYSTEM.format(currency=currency)}]
        for idx, (question, name, args) in enumerate(sampler(rng, currency, i // len(slots))):
            messages.append({"role": "user", "content": question})
            exchange, output = tool_round(name, args, idx)
            messages.extend(exchange)
            messages.append({"role": "assistant", "content": _common_answer(name, args, output, currency)})
        row = {"messages": messages, "tools": COMMON_TOOL_SCHEMAS, "reasoning_effort": "none"}
        validate_sft_row(row)
        yield row


def make_item(rng, held_out, allow_followup=True, *, sft_rng=None):
    names, weights = zip(*[(k, v[0]) for k, v in SPECS.items()], strict=True)
    name = rng.choices(names, weights)[0]
    _, sampler, qfn, afn = SPECS[name]
    args, slots = sampler(rng)
    q = qfn(rng, args, slots, held_out, say_amount)
    rnd, out = tool_round(name, args, 0)
    if "error" in out:  # outside the tool's scope (surcharge): no gold to give
        return None
    augmented = False
    if sft_rng is not None and not held_out and args.get("currency", "INR") == "INR":
        large_args = _large_inr_args(sft_rng, name, args, slots) if sft_rng.random() < 0.4 else args
        augmented = large_args != args
        if augmented:
            args = large_args
            rnd, out = tool_round(name, args, 0)
            if "error" in out:
                raise ValueError(f"Large-amount scenario for {name} failed: {out['error']}")
        q = qfn(sft_rng, args, slots, False, say_sft_amount)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    msgs += rnd + [{"role": "assistant", "content": afn(out)}]
    g, choice = gold(name, out)
    turns = [{"user": q, "gold": g, "choice": choice, "args": args}]
    if allow_followup and name in FOLLOWUPS and rng.random() < 0.25:
        key, change, text = rng.choice(FOLLOWUPS[name])
        if key in args or key == "deductions_80c":
            args2 = dict(args)
            args2[key] = change(args.get(key, 0))
            if held_out:
                text = HELD_OUT_FOLLOWUP.get(text, text)
            if name == "income_tax" and args2.get("regime") == "new":  # 80C counts only in the old regime
                args2["regime"] = "compare"  # so the user asks for the comparison in so many words
                text = ("Recalculate with my 80C at the full 1.5 lakh, and put the old regime next to the new one."
                        if held_out else text + FOLLOWUP_COMPARE)
            msgs.append({"role": "user", "content": text})
            rnd, out2 = tool_round(name, args2, 1)
            if "error" in out2:
                if augmented:
                    raise ValueError(f"Large-amount follow-up for {name} failed: {out2['error']}")
                return None
            msgs += rnd + [{"role": "assistant", "content": afn(out2)}]
            g2, c2 = gold(name, out2)
            turns.append({"user": text, "gold": g2, "choice": c2, "args": args2})
    return name, msgs, turns


def validate_tool_arguments(name: str, args: dict) -> None:
    """Validate the declared argument types and reject undeclared keys."""
    schema = TOOL_PARAMETERS[name]
    properties = schema["properties"]
    extra = args.keys() - properties.keys()
    missing = set(schema["required"]) - args.keys()
    if extra or missing:
        raise ValueError(f"{name} schema mismatch: extra {sorted(extra)}, missing {sorted(missing)}")
    for key, value in args.items():
        if not _valid_schema_value(value, properties[key]):
            raise ValueError(f"{name}.{key} has invalid value {value!r} for its schema")


def _valid_schema_value(value, spec):
    match spec["type"]:
        case "integer":
            valid = type(value) is int and spec.get("minimum", value) <= value <= spec.get("maximum", value)
        case "number":
            valid = type(value) is int or (type(value) is float and math.isfinite(value))
        case "string":
            valid = isinstance(value, str)
        case "array":
            valid = isinstance(value, list) and all(_valid_schema_value(item, spec["items"]) for item in value)
        case _:
            valid = False
    return valid and ("enum" not in spec or value in spec["enum"])


def _validate_finance_inputs(name, args, text, currency, prior_args):
    amounts, percentages, periods = [], [], []
    if name == "percent_change":
        amounts = [args["new"]] if prior_args else [args["old"], args["new"]]
        retained = ("old",)
    elif name == "tvm":
        amounts = [args[key] for key in _TVM_AMOUNTS[args["solve_for"]]]
        percentages = [args["rate_pct"]] if "rate_pct" in args else []
        periods = [args["n"]] if "n" in args else []
        retained = ()
    elif name == "real_return":
        amounts = [] if prior_args else [args["amount"]]
        percentages = [args["inflation_pct"]] if prior_args else [args["nominal_pct"], args["inflation_pct"]]
        retained = ("amount", "nominal_pct")
    else:
        first, *receipts = args["cash_flows"]
        amounts = [] if prior_args else [-first, *receipts]
        percentages = [args["rate_pct"]]
        retained = ("cash_flows",)
    if prior_args and any(args[key] != prior_args[key] for key in retained):
        raise ValueError(f"{name} changed an argument the follow-up retained")
    observed = [parse_money(value, MONEY_LOCALES[currency]) for value in _DISPLAY_AMOUNTS.findall(text)]
    if observed != [{"amount": amount, "currency": currency} for amount in amounts]:
        raise ValueError(f"{name} amounts do not match its prompt")
    if [Decimal(value) for value in _PERCENTAGES.findall(text)] != [Decimal(str(value)) for value in percentages]:
        raise ValueError(f"{name} rates do not match its prompt")
    if [int(term) for term in re.findall(r"\b([0-9]+) years\b", text)] != periods:
        raise ValueError(f"{name} periods do not match its prompt")


def _validate_notation_inputs(name, args, text, currency, prior_output):
    quoted = re.findall(r"‘([^’]+)’", text)
    locales = [args["locale"]] if "locale" in args else []
    if _LOCALE_TAGS.findall(text) != locales:
        raise ValueError(f"{name} locale does not match its prompt")
    if name == "parse_money":
        if quoted != [args["text"]]:
            raise ValueError("parse_money input does not match the user's entry")
        return
    expected = parse_money(quoted[0]) if len(quoted) == 1 else prior_output
    if expected != {"amount": args["amount"], "currency": currency}:
        raise ValueError("Numeric tool argument does not match the exact amount in context")
    if name == "format_money":
        places = 0 if "without decimal places" in text else 2
        if args["currency"] != currency or args.get("places", 2) != places:
            raise ValueError("format_money currency or precision does not match its prompt")
    elif args.get("places", 0) != 0:
        raise ValueError("round_money precision does not match its prompt")


def _validate_common_row(row, declared):
    messages = row["messages"]
    currency = next(
        (code for code in MONEY_LOCALES if COMMON_SYSTEM.format(currency=code) == messages[0]["content"]), None
    )
    roles = ["system", *(["user", "assistant", "tool", "assistant"] * 2)]
    if currency is None or row["reasoning_effort"] != "none" or [message["role"] for message in messages] != roles:
        raise ValueError("Invalid common-core conversation structure")
    prior_args, prior_output = None, None
    for pos in (1, 5):
        user, request, response, answer = messages[pos : pos + 4]
        (call,) = request["tool_calls"]
        name, args = call["function"]["name"], call["function"]["arguments"]
        if name not in declared or response["name"] != name or response["tool_call_id"] != call["id"]:
            raise ValueError("Common-core tool call and response do not match")
        validate_tool_arguments(name, args)
        output = ALL_TOOLS[name](**args)
        if json.loads(response["content"]) != output:
            raise ValueError(f"{name} tool result does not match recompute")
        if name in ("parse_money", "format_money", "round_money"):
            _validate_notation_inputs(name, args, user["content"], currency, prior_output)
        else:
            _validate_finance_inputs(name, args, user["content"], currency, prior_args)
        if answer["content"] != _common_answer(name, args, output, currency):
            raise ValueError(f"{name} answer does not match its tool result")
        prior_args, prior_output = args, output


def _validate_question(name, args, text, previous):
    cur = args.get("currency", "INR")
    if previous is None:
        keys = MONEY_ARGUMENTS[name]
        if name == "hra_exemption" and text.startswith("I live in "):
            keys = ("rent_paid_annual", "basic_annual", "hra_received_annual")
        required = TOOL_PARAMETERS[name]["required"]
        expected = [(cur, args[key]) for key in keys if key in required or args.get(key)]
    else:
        prompt = text.removesuffix(FOLLOWUP_COMPARE)
        update = next(((key, change) for key, change, wording in FOLLOWUPS.get(name, ()) if wording == prompt), None)
        if update is None:
            raise ValueError(f"{name} has an unknown follow-up question: {text!r}")
        key, change = update
        followup = {**previous, key: change(previous.get(key, 0))}
        if prompt != text:
            followup["regime"] = "compare"
        if args != followup:
            raise ValueError(f"{name} follow-up arguments do not match its requested change")
        expected = [(cur, args[key])] if key == "deductions_80c" else []
    if question_amounts(text) != expected:
        raise ValueError(f"{name} question amounts do not match its arguments: {text!r} vs {expected}")


def _answer_amounts(output, currency):
    """Return the canonical money strings available from a tool result."""
    amounts = set()
    for key, value in output.items():
        if isinstance(value, dict):
            amounts.update(_answer_amounts(value, currency))
        elif (type(value) in (int, float) and not key.endswith(("_pct", "_months"))
              and key not in ("years", "years_to_retirement", "years_in_retirement")):
            amounts.add(money(value, currency))
        elif isinstance(value, str):
            amounts.update(money(amount, cur) for cur, amount in question_amounts(value))
    if output.get("gain", 0) < 0:
        amounts.add(inr(-output["gain"]))
    return amounts


def validate_sft_row(row: dict) -> None:
    """Replay generated calls and validate the source and formatting of their monetary values."""
    declared = {schema["function"]["name"] for schema in row.get("tools", TOOL_SCHEMAS)}
    if row.get("tools") == COMMON_TOOL_SCHEMAS:
        _validate_common_row(row, declared)
        return
    messages = row["messages"]
    if len(messages) == 3 and not messages[-1].get("tool_calls"):
        if question_amounts(messages[-1]["content"]):
            raise ValueError("A clarification answer must not state a calculated amount")
        return
    previous = None
    for pos in range(1, len(messages), 4):
        user, call, result, answer = messages[pos:pos + 4]
        function = call["tool_calls"][0]["function"]
        name, args = function["name"], function["arguments"]
        if name not in declared:
            raise ValueError(f"{name} is missing from the row's tool declarations")
        validate_tool_arguments(name, args)
        _validate_question(name, args, user["content"], previous)
        output = ALL_TOOLS[name](**args)
        if "error" in output or json.loads(result["content"]) != output:
            raise ValueError(f"{name} tool result does not match recompute")
        amounts = _answer_amounts(output, output.get("currency", "INR"))
        text = answer["content"]
        observed = {m[0] for m in AMOUNT_PATTERN.finditer(text) if m["prefix"] or m["unit"] or "," in m["number"]}
        if observed - amounts or text != SPECS[name][3](output):
            raise ValueError(f"{name} answer does not match its tool result or currency formatting")
        previous = args


def _call_key(name: str, args: dict) -> str:
    """One string per calculation: the tool, its arguments with defaults filled in, numbers as floats."""
    bound = inspect.signature(ALL_TOOLS[name]).bind(**args)
    bound.apply_defaults()
    return json.dumps(
        [name, {k: float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v
                for k, v in bound.arguments.items()}],
        sort_keys=True)


def _calls(path: Path) -> list[str]:
    rows = [json.loads(line) for line in path.open()]
    return [_call_key(r["tool"], t["args"]) for r in rows for t in r["turns"]] if rows and "turns" in rows[0] else [
        _call_key(c["function"]["name"], c["function"]["arguments"])
        for r in rows for m in r["messages"] for c in m.get("tool_calls", [])]


def _user_texts(path: Path) -> list[str]:
    rows = [json.loads(line) for line in path.open()]
    return [t["user"] for r in rows for t in r["turns"]] if rows and "turns" in rows[0] else [
        m["content"] for r in rows for m in r["messages"] if m["role"] == "user"]


def _grams(text: str) -> frozenset:
    words = re.sub(r"\d+", "0", text.lower()).split()  # digit-masked, so only the template's wording counts
    return frozenset(zip(*(words[k:] for k in range(5)), strict=False))


def print_overlap(train: Path, held: Path) -> None:
    """Exact and digit-masked 5-gram Jaccard overlap of the held-out user turns with the train user turns, and how many
    held-out calculations repeat a train one."""
    tr, ho = _user_texts(train), _user_texts(held)
    tr_calls = set(_calls(train))
    tr_masked = {re.sub(r"\d+", "0", t.lower()) for t in tr}
    tr_grams = list({_grams(t) for t in tr})
    # ponytail: brute force over distinct train gram sets, fine at a few thousand rows
    best = [max((len(g & t) / len(g | t) for t in tr_grams if g | t), default=0.0) for g in map(_grams, ho)]
    print(json.dumps({"overlap_vs": str(train), "held_out_user_turns": len(ho),  # noqa: T201
                      "exact": sum(t in set(tr) for t in ho),
                      "exact_digit_masked": sum(re.sub(r"\d+", "0", t.lower()) in tr_masked for t in ho),
                      "jaccard5_max": round(max(best), 3), "jaccard5_mean": round(sum(best) / len(best), 3),
                      "jaccard5_ge_0.5": sum(b >= 0.5 for b in best),
                      "exact_tool_call": sum(k in tr_calls for k in _calls(held))}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test", "eval", "fresh"], required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--family", choices=("common-core", "money-copy"))
    ap.add_argument(
        "--original-train-sampling",
        action="store_true",
        help="Recreate the original training exclusions for the frozen India-200 evaluation.",
    )
    a = ap.parse_args()
    if a.original_train_sampling and (a.split != "train" or a.family):
        ap.error("--original-train-sampling requires the default train family")
    if a.family:
        if a.split != "train" or a.out is None or a.n <= 0:
            ap.error("--family requires --split train, a positive --n and a new --out path")
        rows = list(common_sft_rows(a.family, a.n, a.seed))
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        print(json.dumps({"family": a.family, "wrote": len(rows), "to": str(out)}))  # noqa: T201
        return
    rng = random.Random(a.seed)
    held_out = a.split in ("eval", "fresh")
    # Keep SFT amounts and wording independent of tool selection, retries and follow-ups.
    sft_rng = None if held_out or a.original_train_sampling else random.Random(f"{a.seed}:sft")
    out = Path(a.out or f"data/{'fresh_' + str(a.seed) if a.split == 'fresh' else a.split}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    train = out.parent / "train.jsonl"
    if held_out and not train.exists():
        ap.error(f"{train} is missing: generate the train split into the same folder first")
    train_calls = set(_calls(train)) if held_out else set()
    stats = Counter()
    with out.open("x" if held_out and out.exists() and train.samefile(out) else "w") as f:
        for i in range(a.n):
            if a.split in ("train", "test") and rng.random() < 0.04:
                q, ans = rng.choice(CLARIFY)
                row = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q},
                                    {"role": "assistant", "content": ans}], "tools": TOOL_SCHEMAS}
                stats["ask"] += 1
            else:
                item, attempt = make_item(rng, held_out, sft_rng=sft_rng), 0
                # out of the tool's scope, or a calculation train already holds: redraw item i on its own stream,
                # so the items after it stay unchanged
                while item is None or any(_call_key(item[0], t["args"]) in train_calls for t in item[2]):
                    attempt += 1
                    item = make_item(random.Random(f"{a.seed}-{i}-{attempt}"), held_out, sft_rng=sft_rng)
                name, msgs, turns = item
                stats["followup"] += len(turns) > 1
                if name in UNIVERSAL:
                    stats["universal"] += 1
                    stats["usd"] += turns[0]["args"]["currency"] == "USD"
                if held_out:
                    row = {"id": f"{a.split}-{a.seed}-{i}", "tool": name, "system": SYSTEM, "turns": turns}
                else:
                    row = {"messages": msgs, "tools": TOOL_SCHEMAS}
            if not held_out:
                row["reasoning_effort"] = "none"  # the level eval_agent renders at --thinking off
                validate_sft_row(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    pct = lambda k, d: round(100 * stats[k] / max(1, d), 1)  # noqa: E731
    print(json.dumps({"wrote": a.n, "to": str(out), "pct_followup": pct("followup", a.n), "pct_ask": pct("ask", a.n),  # noqa: T201
                      "pct_usd_of_universal": pct("usd", stats["universal"])}))
    if held_out:
        print_overlap(train, out)


if __name__ == "__main__":
    main()
