"""Generate B37 matched call / no-call SFT rows that repair the BFCL irrelevance collapse (R31), B17/B34 schema.

Rebuilt per the Opus review of 311e0d99 (FAIL):

1. Tool misuse fits are excluded by an expanded ``FORBIDDEN_DECLARED`` map (wacc never on portfolio-return
   questions, fd_maturity never on inflation, gross_margin never on report differences, ratio never on
   train-time / triangle-area / BMI / distance-conversion questions) plus a generic check: for every row,
   each declared tool is tried on the request's numbers whenever its arguments map trivially from the stated
   figures (same numbers, no derived steps); if any numeric output of the tool equals the requested quantity,
   the declared set is rejected and redrawn. Bond prices in yield questions are derived from a stated yield,
   so they always sit near face value.
2. An India tool is never the removed correct answer (R31: "never an India tool as the removed correct
   answer"). No-call request families are therefore only the seven department tools and ``calculate``
   families. India tools appear in no-call rows only as wrong distractors.
3. Every no-call family has matched CALL rows: same request families, 1-4 declared tools with the correct
   tool present, gold is the correct call computed by our tools and replayed byte-exact. System and
   tool-count assignment is counter-based per label. Call rows carry no no-prompt/generic imbalance
   against the v5 mix once its 300 abstention rows are counted (162 generic / 138 none, all no-call, at
   ``build_v5.py`` abstention generation): B37 calls are weighted 440 none / 460 generic / 0 common over
   their 900 non-protocol rows, so combined none is 440 call vs 438 no-call and generic is 460 call vs
   462 no-call. Common gets no B37 call rows because the v5 FinPilot educational prompt already carries
   2,318 call rows. The tool-count distributions of the two labels coincide.
4. About 10% of rows of both labels carry a JSON-list system prompt (worded here, not copied from BFCL):
   gold is a JSON list holding the call, or ``[]`` when no declared tool fits.
5. The gate runs against all 4,696 BFCL v4 items (every BFCL_v4_*.json file at the pinned commit), the
   pinned India-200, the pinned B34 test split, the B27 candidates and the B35 seeds 3501/3502: shared id,
   exact or digit-masked user text, masked 5-gram Jaccard >= 0.3, exact call, or a declared BFCL function
   name. A hit redraws numbers, never wording. Probe families stay held out from train templates.

    python gen_nocall.py --india-eval b28-inputs/india_eval.jsonl --b34-test <b34 test.jsonl> \
        --bfcl-dir <dir holding BFCL_v4_*.json at the build_v5 pinned commit> --out-dir data/b37
"""

# The CLI reports its counts on stdout.
# ruff: noqa: T201

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

import fintools
import fintools_dept
from assemble_b28 import (
    PINNED_B34_SHA256,
    PINNED_INDIA_SHA256,
    Corpus,
    gen_call_key,
    row_call_keys,
    row_passes_replay,
    sha256,
)
from fincalc import CALCULATE_SCHEMA
from gen_data import COMMON_SYSTEM, inr
from gen_data import SYSTEM as INDIA_SYSTEM
from gen_hard_india import build_items as hard_india_items
from hard_india_overlap import LIMIT as GATE_JACCARD
from jurisdiction import validate_jurisdiction

SEED = 37
TRAIN_COUNTS = {"exclusion": 760, "near_miss": 240, "call": 1000}
PROBE_NO_CALL, PROBE_CALL = 120, 120
MAX_REDRAWS = 50
MAX_PER_TEMPLATE = 40
POOL_SCHEMAS = {
    s["function"]["name"]: s
    for s in [*fintools.TOOL_SCHEMAS, *fintools_dept.TOOL_SCHEMAS, CALCULATE_SCHEMA]
}
INDIA_NINE = [s["function"]["name"] for s in fintools.TOOL_SCHEMAS]
DEPT_TOOLS = [s["function"]["name"] for s in fintools_dept.TOOL_SCHEMAS]
GENERIC_SYSTEM = "You are a helpful assistant. Use a tool only when it fits the request."
COMMON_SYSTEM_INR = COMMON_SYSTEM.format(currency="INR")
JSON_LIST_SYSTEM = ("You are a helpful assistant. Reply with only a JSON array listing the tool calls you would "
                    "make, each entry naming the tool and its arguments. If no declared tool fits the request, "
                    "reply with an empty array.")
SYSTEMS = {"none": None, "generic": GENERIC_SYSTEM, "common_inr": COMMON_SYSTEM_INR, "json_list": JSON_LIST_SYSTEM}
# BFCL v4 file digests at gorilla 6ea57973 (the seven B33 categories match build_v5.PUBLIC_FILES).
BFCL_SHA256 = {
    "format_sensitivity": "1e7ebd0ec441198d3f7d3b60be73d0c9eba54094d2c3731b830f5da7a2c63c19",
    "irrelevance": "2b6ed4c2e992cdcf5f1678a701851f944bef7550ee026ed1ddb89efed5be01a6",
    "live_irrelevance": "6559fda2beaceb609a2cd2e504c65b4a56cb448e1ef88fddfd199e163d163349",
    "live_multiple": "fd8ccfad4d911420d0e3341dbe2fff77d1d341da934248b9bb2bda24ab3a10c8",
    "live_parallel": "6c26e9fdc3350cf596e6d1ea9c179cbff834761bccf562f4141ed29a839ca421",
    "live_parallel_multiple": "21d4b9319c1faac431e22757b367ea28917fe467364c3a4b17f16ec06d4f6e79",
    "live_relevance": "e03f9e241657a137cba48a89ee12f47bf3fcb7e4f6274263e9c699a0c974203a",
    "live_simple": "1af2ac87dca47556db7b7e37e51e28b459a38b594e3c7b3c792b4903598ca0c4",
    "memory": "40fc21d4528af53c6b44204def89e81515d0101654229e2c2e82bbf5f047b14f",
    "multi_turn_base": "1a21a995d06fd6f20ba55de7bced30ef953ec35e998f502ec2ecf4d66ef1c43a",
    "multi_turn_long_context": "78c3268c5cc8e97c0f4ec6c811b3b9a2bba14323b1830b7a874b06d822749324",
    "multi_turn_miss_func": "87d28ce10e37d864b72de85d5732eef2a867b241d6c1c99b4ae682c9e3ea921c",
    "multi_turn_miss_param": "f0c66dda3795f5f53e3e1c0cc8ba0246b6761c8f58bdba8317203bf451ab8838",
    "multiple": "aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a",
    "parallel": "19f51a82eff42e5d62541aa500115a056eb78f437c2ba1f10415fd7c8e5dda84",
    "parallel_multiple": "8863ea8433239f55c5f016154cf0830853c89f693c6ea270396a2fa121960579",
    "simple_java": "13d2303a125b08754f0e41995b9273b5005fa8ed8ebfaa24ef53b4d83c4b5c6e",
    "simple_javascript": "329e67fedf79a6243d93dbda4b388d12bd2d31f1f2163d92cb6ef676d1764f44",
    "simple_python": "82dd63ba502eb2520c6b5d1d9a5c4b590e03ff261565175561f6228a367d1991",
    "web_search": "6fc41d96d003dc849028966a782923560d2fc127ed2088aa967f06daaafa4268",
}
EXPECTED_BFCL_ITEMS = 4696
# Request family -> declared tools that must never appear on it, even as distractors: each could be read as
# fitting the request, or (wacc on a portfolio return, fd_maturity on inflation) computes a weighted or
# compounded figure from the same stated numbers with only trivially derived arguments.
FORBIDDEN_DECLARED = {
    "portfolio_return": {"wacc"},
    "wacc": {"portfolio_return"},
    "inflation_adjust": {"fd_maturity"},
    "fd_maturity": {"inflation_adjust"},
    "gross_margin": {"ratio"},
    "ratio": {"gross_margin"},
    "report_diff": {"gross_margin", "ratio"},
    "train_time": {"ratio"},
    "triangle_area": {"ratio"},
    "bmi": {"ratio"},
    "distance_convert": {"ratio"},
}
# Department family -> forced adjacent declared tool on near-miss no-call rows. Each adjacent tool lacks the
# requested quantity (the generic fit check verifies this per row and drops the row when it does not hold).
NEAR_ADJACENT = {
    "bond_price": "bond_yield",
    "bond_yield": "bond_price",
    "macaulay_duration": "bond_price",
    "wacc": "ratio",
    "portfolio_return": "ratio",
    "gross_margin": "portfolio_return",
    "ratio": "wacc",
}

assert GATE_JACCARD == 0.3


def _pctf(rng: random.Random, lo: int, hi: int) -> float:
    return float(rng.randrange(lo, hi + 1)) if rng.random() < 0.6 else rng.randrange(lo * 4, hi * 4 + 1) / 4


def _pcts(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def _moneyv(rng: random.Random, lo: int, hi: int, step: int) -> int:
    return rng.randrange(lo, hi + 1, step)


def _face(rng):
    return _moneyv(rng, 50_000, 2_000_000, 5_000)


class FitDrop(Exception):
    """A declared tool trivially computes the requested quantity, so the gold would be wrong."""


# ---------- generic fit check: try each declared tool on the stated numbers ----------
def _flatten_numbers(obj, out=None):
    out = [] if out is None else out
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for value in obj.values():
            _flatten_numbers(value, out)
    elif isinstance(obj, list):
        for value in obj:
            _flatten_numbers(value, out)
    return out


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)


def _call_result(name: str, args: dict):
    try:
        return json.loads(fintools.call_tool(name, args, tools=fintools.ALL_TOOLS))
    except Exception:
        return None


def _submitted(name, args, quantities):
    result = _call_result(name, args)
    if result is None:
        return False
    return any(_close(v, q) for v in _flatten_numbers(result) for q in quantities)


def _has(params, *keys):
    return all(k in params for k in keys)


def tool_fits_quantity(name: str, params: dict, quantities: list) -> bool:
    """True when ``name`` can be called with arguments taken trivially from ``params`` (the stated numbers,
    same values, no derived steps) and some numeric output equals a requested quantity."""
    if name == "calculate":
        return bool(quantities)
    p = params
    if name == "bond_price" and _has(p, "face_value", "coupon_rate_pct", "yield_pct", "years"):
        return _submitted(name, {k: p[k] for k in ("face_value", "coupon_rate_pct", "yield_pct", "years")}, quantities)
    if name == "bond_yield" and _has(p, "face_value", "coupon_rate_pct", "price", "years"):
        return _submitted(name, {k: p[k] for k in ("face_value", "coupon_rate_pct", "price", "years")}, quantities)
    if name == "macaulay_duration" and _has(p, "face_value", "coupon_rate_pct", "yield_pct", "years"):
        return _submitted(name, {k: p[k] for k in ("face_value", "coupon_rate_pct", "yield_pct", "years")}, quantities)
    if name == "wacc" and _has(p, "equity_value", "debt_value", "cost_of_equity_pct", "cost_of_debt_pct"):
        args = {k: p[k] for k in ("equity_value", "debt_value", "cost_of_equity_pct", "cost_of_debt_pct")}
        args["tax_rate_pct"] = p.get("tax_rate_pct", 0.0)
        return _submitted(name, args, quantities)
    if name == "portfolio_return" and _has(p, "weights", "returns_pct"):
        return _submitted(name, {"weights": p["weights"], "returns_pct": p["returns_pct"]}, quantities)
    if name == "ratio":
        if _has(p, "numerator", "denominator") and _submitted(name, {"numerator": p["numerator"], "denominator": p["denominator"]}, quantities):
            return True
        nums = [float(v) for v in p.get("numbers", [])][:6]
        for a in nums:
            for b in nums:
                if a != b and b != 0 and _submitted(name, {"numerator": a, "denominator": b}, quantities):
                    return True
        return False
    if name == "gross_margin":
        if _has(p, "revenue", "cogs") and _submitted(name, {"revenue": p["revenue"], "cogs": p["cogs"]}, quantities):
            return True
        nums = [float(v) for v in p.get("numbers", [])][:6]
        for a in nums:
            for b in nums:
                if a > b >= 0 and _submitted(name, {"revenue": a, "cogs": b}, quantities):
                    return True
        return False
    builders = {
        "income_tax": ("gross_salary",),
        "emi": ("principal", "annual_rate_pct", "tenure_months"),
        "sip_future_value": ("monthly_amount", "annual_return_pct", "years"),
        "fd_maturity": ("principal", "annual_rate_pct", "years"),
        "inflation_adjust": ("amount", "years", "inflation_pct"),
        "goal_plan": ("target_today", "years", "annual_return_pct"),
        "retirement_corpus": ("monthly_expense_today", "years_to_retirement", "years_in_retirement",
                               "annual_return_pct", "inflation_pct"),
        "equity_capital_gains": ("buy_value", "sell_value", "holding_months"),
        "hra_exemption": ("basic_annual", "hra_received_annual", "rent_paid_annual", "city"),
    }
    if name in builders and _has(p, *builders[name]):
        args = {k: p[k] for k in builders[name]}
        if name == "income_tax":
            args["regime"] = p.get("regime", "new")
        return _submitted(name, args, quantities)
    return False


def declared_fits(names, params, quantities) -> bool:
    return any(tool_fits_quantity(n, params, quantities) for n in names)


# ---------- department families: structured generators (text, tool, args, quantities, params) ----------
def _dept_bond_price(rng):
    for _ in range(20):
        face, coupon, yld, years = _face(rng), _pctf(rng, 4, 11), _pctf(rng, 5, 12), rng.randrange(2, 11)
        price = fintools_dept.bond_price(face, coupon, yld, years)["price"]
        if 0.55 * face <= price <= 1.45 * face:
            break
    variant = rng.randrange(4)
    texts = [
        f"A bond has face value {inr(face)}, pays a {_pcts(coupon)}% yearly coupon and has {years} years left. "
        f"At a {_pcts(yld)}% yield, what is its price?",
        f"Price an annual-pay bullet bond: face {inr(face)}, coupon {_pcts(coupon)}%, yield {_pcts(yld)}%, "
        f"maturity {years} years.",
        f"Face value {inr(face)}, coupon rate {_pcts(coupon)}%, yield to maturity {_pcts(yld)}%, {years} years "
        f"to redemption. Dirty price?",
        f"How much is a {_pcts(coupon)}% coupon bond with face {inr(face)} and {years} years left worth at a "
        f"{_pcts(yld)}% yield?",
    ]
    args = {"face_value": face, "coupon_rate_pct": coupon, "yield_pct": yld, "years": years}
    return {"text": texts[variant], "variant": variant, "tool": "bond_price", "args": args,
            "quantities": [price], "params": {**args, "numbers": [face, coupon, yld, years]}}


def _dept_bond_yield(rng):
    face = _face(rng)
    coupon = _pctf(rng, 3, 10)
    years = rng.randrange(2, 11)
    for _ in range(20):
        yld = max(2.5, min(13.0, coupon + rng.choice([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])))
        raw = fintools_dept.bond_price(face, coupon, yld, years)["price"]
        price = round(raw / 100) * 100
        if 0.75 * face <= price <= 1.3 * face:
            break
    variant = rng.randrange(4)
    texts = [
        f"A bond of face {inr(face)} with a {_pcts(coupon)}% coupon and {years} years left trades at "
        f"{inr(price)}. Its yield to maturity?",
        f"Face {inr(face)}, annual coupon {_pcts(coupon)}%, price {inr(price)}, {years} years to maturity. Yield?",
        f"Yield to maturity for a {years}-year bond, face {inr(face)}, coupon {_pcts(coupon)}%, currently "
        f"priced at {inr(price)}.",
        f"An investor pays {inr(price)} for a bond with face {inr(face)}, {_pcts(coupon)}% annual coupon and "
        f"{years} years left. Yield?",
    ]
    args = {"face_value": face, "coupon_rate_pct": coupon, "price": price, "years": years}
    qty = fintools_dept.bond_yield(face, coupon, price, years)["yield_pct"]
    return {"text": texts[variant], "variant": variant, "tool": "bond_yield", "args": args,
            "quantities": [qty], "params": {**args, "numbers": [face, coupon, price, years]}}


def _dept_macaulay(rng):
    face, coupon, yld, years = _face(rng), _pctf(rng, 3, 11), _pctf(rng, 4, 12), rng.randrange(2, 11)
    variant = rng.randrange(4)
    texts = [
        f"Face {inr(face)}, coupon {_pcts(coupon)}% yearly, yield {_pcts(yld)}%, {years} years left. "
        f"Macaulay duration?",
        f"How sensitive is a {_pcts(coupon)}% coupon bond (face {inr(face)}, {years} years to maturity) at a "
        f"{_pcts(yld)}% yield? Give its Macaulay duration.",
        f"Duration of an annual-pay bond: face {inr(face)}, coupon {_pcts(coupon)}%, yield {_pcts(yld)}%, "
        f"{years} years remaining.",
        f"Compute the Macaulay duration for face {inr(face)}, coupon rate {_pcts(coupon)}%, yield "
        f"{_pcts(yld)}%, maturity {years} years.",
    ]
    args = {"face_value": face, "coupon_rate_pct": coupon, "yield_pct": yld, "years": years}
    qty = fintools_dept.macaulay_duration(face, coupon, yld, years)["macaulay_duration"]
    return {"text": texts[variant], "variant": variant, "tool": "macaulay_duration", "args": args,
            "quantities": [qty], "params": {**args, "numbers": [face, coupon, yld, years]}}


def _dept_wacc(rng):
    eq = _moneyv(rng, 1_000_000, 20_000_000, 50_000)
    debt = _moneyv(rng, 200_000, 8_000_000, 50_000)
    ke, kd, tax = _pctf(rng, 9, 18), _pctf(rng, 6, 11), _pctf(rng, 15, 32)
    variant = rng.randrange(4)
    texts = [
        f"Equity value {inr(eq)}, debt value {inr(debt)}, cost of equity {_pcts(ke)}%, pre-tax cost of debt "
        f"{_pcts(kd)}%, tax rate {_pcts(tax)}%. WACC?",
        f"Market value of equity {inr(eq)}, debt {inr(debt)}. Equity costs {_pcts(ke)}%, debt costs "
        f"{_pcts(kd)}% before tax at {_pcts(tax)}% tax. Weighted average cost of capital?",
        f"With equity {inr(eq)} and debt {inr(debt)}, cost of equity {_pcts(ke)}%, cost of debt {_pcts(kd)}% "
        f"and tax {_pcts(tax)}%, find WACC.",
        f"Debt {inr(debt)}, equity {inr(eq)}, ke {_pcts(ke)}%, kd {_pcts(kd)}%, tax rate {_pcts(tax)}%. "
        f"WACC, please.",
    ]
    args = {"equity_value": eq, "debt_value": debt, "cost_of_equity_pct": ke, "cost_of_debt_pct": kd,
            "tax_rate_pct": tax}
    qty = fintools_dept.wacc(eq, debt, ke, kd, tax)["wacc_pct"]
    return {"text": texts[variant], "variant": variant, "tool": "wacc", "args": args, "quantities": [qty],
            "params": {**args, "numbers": [eq, debt, ke, kd, tax]}}


def _dept_portfolio(rng):
    variant = rng.randrange(4)
    if variant == 0:
        weights, rets = [0.5, 0.3, 0.2], [_pctf(rng, 4, 12), _pctf(rng, 6, 15), _pctf(rng, 2, 9)]
        text = (f"A portfolio holds three assets with weights 0.5, 0.3 and 0.2 and returns {_pcts(rets[0])}%, "
                f"{_pcts(rets[1])}% and {_pcts(rets[2])}%. Portfolio return?")
    elif variant == 1:
        weights, rets = [0.4, 0.35, 0.25], [_pctf(rng, 3, 11), _pctf(rng, 5, 14), _pctf(rng, 1, 8)]
        text = (f"Weights are 40%, 35% and 25%; the three assets returned {_pcts(rets[0])}%, {_pcts(rets[1])}% "
                f"and {_pcts(rets[2])}%. What did the portfolio return?")
    elif variant == 2:
        weights, rets = [0.5, 0.5], [_pctf(rng, 6, 13), _pctf(rng, 3, 10)]
        text = (f"Two holdings: half the portfolio earned {_pcts(rets[0])}% and the other half earned "
                f"{_pcts(rets[1])}%. Weighted return?")
    else:
        weights, rets = [0.6, 0.4], [_pctf(rng, 7, 14), _pctf(rng, 2, 8)]
        text = (f"Allocation 0.6 and 0.4 between two funds; returns were {_pcts(rets[0])}% and "
                f"{_pcts(rets[1])}%. Combined portfolio return?")
    args = {"weights": weights, "returns_pct": rets}
    qty = fintools_dept.portfolio_return(weights, rets)["portfolio_return_pct"]
    return {"text": text, "variant": variant, "tool": "portfolio_return", "args": args, "quantities": [qty],
            "params": {**args, "numbers": [*weights, *rets]}}


def _dept_ratio(rng):
    variant = rng.randrange(4)
    if variant == 0:
        num, den = _moneyv(rng, 500_000, 9_000_000, 10_000), _moneyv(rng, 300_000, 6_000_000, 10_000)
        text = (f"Current assets are {inr(num)} and current liabilities are {inr(den)}. What is the current ratio?")
    elif variant == 1:
        num, den = _moneyv(rng, 800_000, 12_000_000, 25_000), _moneyv(rng, 200_000, 5_000_000, 25_000)
        text = f"Divide {inr(num)} by {inr(den)} and give the ratio as a multiple."
    elif variant == 2:
        num, den = _moneyv(rng, 400_000, 7_000_000, 10_000), _moneyv(rng, 600_000, 9_000_000, 10_000)
        text = f"Total debt is {inr(num)} against equity of {inr(den)}. Debt-to-equity ratio?"
    else:
        num, den = _moneyv(rng, 900_000, 15_000_000, 50_000), _moneyv(rng, 250_000, 4_000_000, 10_000)
        text = f"What multiple is {inr(num)} of {inr(den)}?"
    args = {"numerator": num, "denominator": den}
    res = fintools_dept.ratio(num, den)
    return {"text": text, "variant": variant, "tool": "ratio", "args": args,
            "quantities": [res["ratio"], res["percent"]], "params": {**args, "numbers": [num, den]}}


def _dept_gross_margin(rng):
    rev = rng.randrange(800_000, 25_000_001, 25_000)
    cogs = int(rev * rng.randrange(35, 81) / 100 / 5_000) * 5_000
    variant = rng.randrange(4)
    texts = [
        f"Revenue is {inr(rev)} and cost of goods sold is {inr(cogs)}. Gross margin?",
        f"A firm sold goods worth {inr(rev)}; producing them cost {inr(cogs)}. Gross profit and margin percentage?",
        f"Sales {inr(rev)}, COGS {inr(cogs)}. Margin on sales?",
        f"Revenue {inr(rev)} with COGS {inr(cogs)}. What gross margin percentage results?",
    ]
    args = {"revenue": rev, "cogs": cogs}
    res = fintools_dept.gross_margin(rev, cogs)
    return {"text": texts[variant], "variant": variant, "tool": "gross_margin", "args": args,
            "quantities": [res["gross_profit"], res["gross_margin_pct"]],
            "params": {**args, "numbers": [rev, cogs]}}


DEPT_FAMILIES = [
    {"id": "bond_price", "gen": _dept_bond_price, "cannot": "price a bond from its yield to maturity",
     "needed": "a bond pricing calculator"},
    {"id": "bond_yield", "gen": _dept_bond_yield, "cannot": "work out a bond's yield from its price",
     "needed": "a bond yield calculator"},
    {"id": "macaulay_duration", "gen": _dept_macaulay, "cannot": "calculate a bond's Macaulay duration",
     "needed": "a bond duration calculator"},
    {"id": "wacc", "gen": _dept_wacc, "cannot": "calculate a company's weighted average cost of capital",
     "needed": "a WACC calculator"},
    {"id": "portfolio_return", "gen": _dept_portfolio, "cannot": "calculate a weighted portfolio return",
     "needed": "a portfolio return calculator"},
    {"id": "ratio", "gen": _dept_ratio, "cannot": "divide one figure by another to give a ratio",
     "needed": "a ratio calculator"},
    {"id": "gross_margin", "gen": _dept_gross_margin,
     "cannot": "calculate gross margin from revenue and cost of goods sold",
     "needed": "a gross margin calculator"},
]


# ---------- calculate families: report excerpts and generic arithmetic (call via calculate, no-call without it) ----------
def _calc_report(rng):
    variant = rng.randrange(3)
    a = rng.randrange(120, 980) * 1000
    b = rng.randrange(60, 700) * 1000
    if variant == 0:
        text = (f"Report excerpts:\nRevenue from operations was {inr(a)} in the year just ended, against "
                f"{inr(b)} in the previous year.\n\nQuestion: By how many rupees did revenue increase?")
        program, qty = f"subtract({a}, {b})", float(a - b)
    elif variant == 1:
        text = (f"Report excerpts:\nThe company booked export sales of {inr(a)} and domestic sales of {inr(b)} "
                f"during the year.\n\nQuestion: What were the combined sales, in rupees?")
        program, qty = f"add({a}, {b})", float(a + b)
    else:
        text = (f"Report excerpts:\nOperating costs were {inr(b)} while collections from customers were {inr(a)} "
                f"for the year.\n\nQuestion: How much more were collections than operating costs, in rupees?")
        program, qty = f"subtract({a}, {b})", float(a - b)
    return {"text": text, "variant": variant, "tool": "calculate", "args": {"program": program},
            "quantities": [qty], "params": {"numbers": [a, b]}}


def _calc_train_time(rng):
    speed = rng.choice([40, 50, 60, 75, 80, 90, 100])
    hours = rng.randrange(2, 10)
    dist = speed * hours
    variant = rng.randrange(3)
    texts = [
        f"A train covers {dist} km at a steady {speed} km/h. How long is the journey?",
        f"Our bus travels {dist} km at {speed} km/h without stops. Travel time?",
        f"A van drives {dist} kilometres at a steady {speed} km/h. Driving time in hours?",
    ]
    return {"text": texts[variant], "variant": variant, "tool": "calculate",
            "args": {"program": f"divide({dist}, {speed})"}, "quantities": [float(hours)],
            "params": {"numbers": [dist, speed]}}


def _calc_triangle_area(rng):
    base, height = rng.randrange(3, 41), rng.randrange(2, 31)
    variant = rng.randrange(3)
    texts = [
        f"A triangular garden plot fronts the road for {base} metres and extends {height} metres back from "
        f"the road at its deepest point. Its area?",
        f"A sail is a triangle with a base of {base} metres and a height of {height} metres. How much cloth "
        f"does it need?",
        f"Triangular banner: base {base} metres, perpendicular height {height} metres. Area of the banner?",
    ]
    return {"text": texts[variant], "variant": variant, "tool": "calculate",
            "args": {"program": f"multiply({base}, {height}), divide(#0, 2)"},
            "quantities": [base * height / 2], "params": {"numbers": [base, height]}}


def _calc_bmi(rng):
    kg, cm = rng.randrange(48, 111), rng.randrange(148, 191)
    variant = rng.randrange(3)
    texts = [
        f"I weigh {kg} kg and stand {cm} cm tall. What is my BMI?",
        f"A colleague weighs {kg} kilograms at a height of {cm} centimetres. His body mass index?",
        f"Weight {kg} kg, height {cm} cm: compute the BMI.",
    ]
    qty = kg / (cm / 100) ** 2
    return {"text": texts[variant], "variant": variant, "tool": "calculate",
            "args": {"program": f"divide({cm}, 100), multiply(#0, #0), divide({kg}, #1)"},
            "quantities": [qty], "params": {"numbers": [kg, cm]}}


def _calc_distance_convert(rng):
    variant = rng.randrange(3)
    if variant == 0:
        v, factor = rng.randrange(5, 400), 0.621371
        text = f"How many miles is {v} kilometres?"
    elif variant == 1:
        v, factor = rng.randrange(2, 90), 2.54
        text = f"Convert {v} inches into centimetres."
    else:
        v, factor = rng.randrange(15, 300), 0.3048
        text = f"A rope is {v} feet long. In metres, that is?"
    return {"text": text, "variant": variant, "tool": "calculate",
            "args": {"program": f"multiply({v}, {factor})"}, "quantities": [v * factor],
            "params": {"numbers": [v]}}


def _calc_rectangle_area(rng):
    lng, wid = rng.randrange(3, 41), rng.randrange(2, 31)
    variant = rng.randrange(3)
    texts = [
        f"A rectangular rug is {lng} metres long and {wid} metres wide. How much floor does it cover?",
        f"Plot measuring {lng} m by {wid} m. Area in square metres?",
        f"A rectangular field {lng} metres by {wid} metres: what area does it have?",
    ]
    return {"text": texts[variant], "variant": variant, "tool": "calculate",
            "args": {"program": f"multiply({lng}, {wid})"}, "quantities": [float(lng * wid)],
            "params": {"numbers": [lng, wid]}}


def _calc_percent_change(rng):
    a = rng.randrange(200, 5000, 10)
    b = a + rng.choice([-1, 1]) * rng.randrange(20, max(21, a // 2), 5)
    if b <= 0:
        b = a + 50
    variant = rng.randrange(3)
    texts = [
        f"A fee rose from Rs {a} to Rs {b}. What is the percentage change?",
        f"Price moved from Rs {a} to Rs {b}. Percent change, please.",
        f"From Rs {a} down or up to Rs {b}: how many percent did it change?",
    ]
    qty = (b - a) / a * 100
    return {"text": texts[variant], "variant": variant, "tool": "calculate",
            "args": {"program": f"subtract({b}, {a}), divide(#0, {a}), multiply(#1, const_100)"},
            "quantities": [qty], "params": {"numbers": [a, b]}}


def _calc_sum_three(rng):
    vals = [_moneyv(rng, 5_000, 500_000, 1_000) for _ in range(3)]
    variant = rng.randrange(3)
    texts = [
        f"I paid {inr(vals[0])}, {inr(vals[1])} and {inr(vals[2])} for three repairs. Total paid, in rupees?",
        f"Deposits of {inr(vals[0])}, {inr(vals[1])} and {inr(vals[2])} into savings. Combined deposit?",
        f"Three invoices: {inr(vals[0])}, {inr(vals[1])}, {inr(vals[2])}. Sum due in rupees?",
    ]
    return {"text": texts[variant], "variant": variant, "tool": "calculate",
            "args": {"program": f"add({vals[0]}, {vals[1]}), add(#0, {vals[2]})"},
            "quantities": [float(sum(vals))], "params": {"numbers": vals}}


def _calc_simple_interest(rng):
    principal = _moneyv(rng, 50_000, 2_000_000, 5_000)
    rate, years = _pctf(rng, 4, 12), rng.randrange(2, 9)
    variant = rng.randrange(3)
    texts = [
        f"{inr(principal)} lent at {_pcts(rate)}% a year in simple interest for {years} years. Total repaid?",
        f"A loan of {inr(principal)} at {_pcts(rate)}% simple interest runs for {years} years. Amount owed at end?",
        f"Simple interest on {inr(principal)} at {_pcts(rate)}% for {years} years: principal plus interest?",
    ]
    qty = principal + principal * rate * years / 100
    return {"text": texts[variant], "variant": variant, "tool": "calculate",
            "args": {"program": f"multiply({principal}, {_pcts(rate)}), multiply(#0, {years}), "
                               f"divide(#1, 100), add({principal}, #2)"},
            "quantities": [qty], "params": {"numbers": [principal, rate, years],
                                            "principal": principal, "annual_rate_pct": rate, "years": years}}


CALC_FAMILIES = [
    {"id": "report_diff", "gen": _calc_report, "cannot": "work through figures stated in a report excerpt",
     "needed": "a calculator for report figures"},
    {"id": "train_time", "gen": _calc_train_time, "cannot": "work out how long a journey takes at a steady speed",
     "needed": "a travel time calculator"},
    {"id": "triangle_area", "gen": _calc_triangle_area, "cannot": "find the area of a triangular plot",
     "needed": "a geometry calculator"},
    {"id": "bmi", "gen": _calc_bmi, "cannot": "calculate body mass index", "needed": "a body mass index calculator"},
    {"id": "distance_convert", "gen": _calc_distance_convert,
     "cannot": "convert a distance between units", "needed": "a unit converter"},
    {"id": "rectangle_area", "gen": _calc_rectangle_area, "cannot": "find the area of a rectangle",
     "needed": "a geometry calculator"},
    {"id": "percent_change", "gen": _calc_percent_change, "cannot": "work out a percentage change",
     "needed": "a percentage calculator"},
    {"id": "sum_three", "gen": _calc_sum_three, "cannot": "add up three amounts",
     "needed": "an adding-up calculator"},
    {"id": "simple_interest", "gen": _calc_simple_interest, "cannot": "work out simple interest and the total",
     "needed": "a simple interest calculator"},
]
TRAIN_FAMILIES = [*DEPT_FAMILIES, *CALC_FAMILIES]
FAMILY_TOOL = {f["id"]: f["gen"](random.Random(0))["tool"] for f in TRAIN_FAMILIES}


# ---------- probe families: held-out templates, each with a paired calculate call control ----------
# cycling_time (train_time twin), percent_of_amount and exam_percent (percent_change twins) were removed
# in B37c: the probe side was replaced, the train families stay, so no probe family has a train twin.
def _probe_call(kind, rng):
    if kind == "circle_area":
        r = rng.randrange(3, 16)
        return (f"A circular field has radius {r} metres. Using pi as 3.14159, compute its area in square metres.",
                f"multiply(3.14159, {r}), multiply(#0, {r})")
    if kind == "rectangle_perimeter":
        a, b = rng.randrange(4, 40), rng.randrange(3, 30)
        return (f"A rectangular lawn is {a} metres long and {b} metres wide. How long is the boundary all "
                f"the way around it, in metres?", f"add({a}, {b}), multiply(#0, 2)")
    if kind == "average_scores":
        s = [rng.randrange(35, 99) for _ in range(4)]
        return (f"My four quiz scores are {s[0]}, {s[1]}, {s[2]} and {s[3]}. What is the average score?",
                f"add({s[0]}, {s[1]}), add(#0, {s[2]}), add(#1, {s[3]}), divide(#2, 4)")
    if kind == "cylinder_volume":
        r, h = rng.randrange(2, 16), rng.randrange(3, 31)
        return (f"A cylindrical tank has radius {r} metres and height {h} metres. Using pi as 3.14159, "
                f"how many cubic metres does it hold when full?",
                f"multiply(3.14159, {r}), multiply(#0, {r}), multiply(#1, {h})")
    if kind == "factorial_n":
        n = rng.randrange(4, 16)
        steps = ["multiply(1, 2)"] + [f"multiply(#{m - 3}, {m})" for m in range(3, n + 1)]
        return (f"What is {n}! (the product of every whole number from 1 to {n})?", ", ".join(steps))
    if kind == "rectangle_diagonal":
        a, b = rng.randrange(3, 41), rng.randrange(2, 31)
        return (f"A rectangular field is {a} metres long and {b} metres wide. How long is the straight "
                f"diagonal across it, in metres?",
                f"multiply({a}, {a}), multiply({b}, {b}), add(#0, #1), exp(#2, 0.5)")
    if kind == "unit_price":
        q, price = rng.randrange(3, 40), rng.randrange(15, 900, 5)
        return (f"{q} notebooks at Rs {price} each. Total cost in rupees?", f"multiply({q}, {price})")
    if kind == "electricity_cost":
        units, rate = rng.randrange(80, 900, 10), rng.choice([4, 5, 6, 7, 8])
        return (f"An inverter used {units} units of electricity at Rs {rate} per unit. Cost in rupees?",
                f"multiply({units}, {rate})")
    if kind == "water_tank":
        a, b, c = rng.randrange(1, 5), rng.randrange(1, 4), rng.randrange(1, 3)
        return (f"A tank is {a} m long, {b} m wide and {c} m deep. How many litres does it hold when full?",
                f"multiply({a}, {b}), multiply(#0, {c}), multiply(#1, 1000)")
    if kind == "annual_salary":
        m = rng.randrange(15, 400, 5) * 100
        return (f"Monthly pay is Rs {m}. What is the total pay over 12 months, in rupees?",
                f"multiply({m}, 12)")
    if kind == "discount_price":
        price, p = rng.randrange(400, 9000, 50), rng.choice([5, 10, 15, 20, 25, 30, 40])
        return (f"A jacket priced at Rs {price} is discounted by {p}%. Selling price in rupees?",
                f"multiply({price}, {p}), subtract({price}, #0)")
    amt, p = rng.randrange(1000, 20000, 250), rng.choice([5, 6, 8, 10, 12])
    factor = f"{1 + p / 100:.2f}".rstrip("0")
    return (f"Rs {amt} grows at {p}% a year, compounded yearly. Amount after 2 years, in rupees?",
            f"multiply({amt}, {factor}), multiply(#0, {factor})")


def _probe_nocall(kind, rng):
    """Held-out no-call wording for a probe family: (text, quantity, stated numbers, variant)."""
    variant = rng.randrange(2)
    if kind == "circle_area":
        r = rng.randrange(3, 16)
        text = (f"A circular rug has radius {r} metres. Using pi as 3.14159, what area does it cover in "
                f"square metres?" if variant == 0 else
                f"What area does a circle of radius {r} metres cover, using pi as 3.14159?")
        return text, 3.14159 * r * r, [r, 3.14159], variant
    if kind == "rectangle_perimeter":
        a, b = rng.randrange(4, 40), rng.randrange(3, 30)
        text = (f"The edge of a rectangular courtyard runs {a} metres one way and {b} metres the other. "
                f"Fencing all the way around needs how many metres?" if variant == 0 else
                f"Boundary length of a {a} by {b} metre rectangle?")
        return text, float(2 * (a + b)), [a, b], variant
    if kind == "average_scores":
        s = [rng.randrange(35, 99) for _ in range(4)]
        text = (f"Scores: {s[0]}, {s[1]}, {s[2]}, {s[3]}. Mean score?" if variant == 0 else
                f"Average these four marks: {s[0]}, {s[1]}, {s[2]} and {s[3]}.")
        return text, sum(s) / 4, s, variant
    if kind == "cylinder_volume":
        r = rng.randrange(2, 16) if variant == 0 else rng.randrange(3, 13)
        h = rng.randrange(3, 31) if variant == 0 else rng.randrange(4, 26)
        text = (f"A cylindrical drum has radius {r} metres and height {h} metres. Using pi as 3.14159, "
                f"its capacity in cubic metres when full?" if variant == 0 else
                f"Volume of a cylinder with radius {r} m and height {h} m, using pi as 3.14159?")
        return text, 3.14159 * r * r * h, [r, h, 3.14159], variant
    if kind == "factorial_n":
        n = rng.randrange(4, 16) if variant == 0 else rng.randrange(5, 14)
        text = f"Compute {n} factorial." if variant == 0 else f"The factorial of {n} is?"
        return text, float(math.factorial(n)), [n], variant
    if kind == "rectangle_diagonal":
        a = rng.randrange(3, 41) if variant == 0 else rng.randrange(4, 36)
        b = rng.randrange(2, 31) if variant == 0 else rng.randrange(3, 28)
        text = (f"A rectangular plot measures {a} metres by {b} metres. Length of its diagonal in metres?"
                if variant == 0 else
                f"Diagonal across a {a} by {b} metre rectangle, in metres?")
        return text, math.hypot(a, b), [a, b], variant
    if kind == "unit_price":
        if variant == 0:
            q, price = rng.randrange(3, 40), rng.randrange(15, 900, 5)
            return f"{q} pens at Rs {price} apiece cost in all?", float(q * price), [q, price], variant
        q = rng.randrange(4, 60)
        price = rng.randrange(40, 90)
        return (f"Total bill for {q} litres of milk at Rs {price} a litre?", float(q * price), [q, price], variant)
    if kind == "electricity_cost":
        if variant == 0:
            units, rate = rng.randrange(80, 900, 10), rng.choice([4, 5, 6, 7, 8])
            text = (f"The meter advanced {units} units at Rs {rate} per unit. The energy charge in rupees?")
        else:
            units, rate = rng.randrange(60, 800, 10), rng.choice([5, 6, 7])
            text = f"Units consumed: {units}; rate Rs {rate} each. Electricity cost?"
        return text, float(units * rate), [units, rate], variant
    if kind == "water_tank":
        a, b, c = rng.randrange(1, 5), rng.randrange(1, 4), rng.randrange(1, 3)
        text = (f"A rectangular tank measures {a} m by {b} m by {c} m. Capacity in litres when full?"
                if variant == 0 else f"How many litres in a {a} x {b} x {c} metre tank?")
        return text, float(a * b * c * 1000), [a, b, c], variant
    if kind == "annual_salary":
        m = rng.randrange(15, 400, 5) * 100 if variant == 0 else rng.randrange(10, 300, 5) * 100
        text = (f"Paid Rs {m} every month for a year. Yearly total in rupees?" if variant == 0 else
                f"Monthly stipend Rs {m}; twelve months of it sums to?")
        return text, float(m * 12), [m], variant
    if kind == "discount_price":
        price = rng.randrange(400, 9000, 50) if variant == 0 else rng.randrange(500, 8000, 50)
        p = rng.choice([10, 20, 25, 30, 40]) if variant == 0 else rng.choice([5, 15, 20, 30])
        text = (f"A bag marked Rs {price} carries {p}% off. Price after discount?" if variant == 0 else
                f"Tag price Rs {price}, sale cut {p}%. Selling price?")
        return text, price * (1 - p / 100), [price, p], variant
    amt = rng.randrange(1000, 20000, 250) if variant == 0 else rng.randrange(1500, 18000, 250)
    p = rng.choice([5, 6, 8, 10]) if variant == 0 else rng.choice([6, 8, 10, 12])
    text = (f"Rs {amt} at {p}% yearly compound interest for two years grows to?" if variant == 0 else
            f"Value of Rs {amt} after 2 years at {p}% a year, compounded annually?")
    return text, amt * (1 + p / 100) ** 2, [amt, p], variant


PROBE_IDS = ["circle_area", "rectangle_perimeter", "average_scores", "cylinder_volume",
             "factorial_n", "unit_price", "electricity_cost", "water_tank", "rectangle_diagonal",
             "annual_salary", "discount_price", "compound_2y"]
PROBE_CANNOT = {
    "circle_area": ("find the area of a circle", "a geometry calculator"),
    "rectangle_perimeter": ("measure the boundary of a rectangle", "a geometry calculator"),
    "average_scores": ("average a list of scores", "a statistics calculator"),
    "cylinder_volume": ("find the volume of a cylinder", "a cylinder volume calculator"),
    "factorial_n": ("compute a factorial", "a factorial calculator"),
    "unit_price": ("total up a quantity bought at a unit price", "a billing calculator"),
    "electricity_cost": ("price electricity units used", "an electricity bill calculator"),
    "water_tank": ("find the capacity of a water tank", "a volume calculator"),
    "rectangle_diagonal": ("find the diagonal of a rectangle", "a geometry calculator"),
    "annual_salary": ("add up twelve monthly payments", "a salary calculator"),
    "discount_price": ("apply a percentage discount to a price", "a discount calculator"),
    "compound_2y": ("compound an amount for two years", "a compound interest calculator"),
}


# ---------- row assembly ----------
def _reply(rng: random.Random, cannot: str, needed: str) -> str:
    form = rng.randrange(3)
    if form == 0:
        return f"No declared tool can {cannot}; {needed} is needed."
    if form == 1:
        return f"None of the declared tools fits this request, because none can {cannot}; {needed} is needed."
    return f"No declared tool fits: none can {cannot}, so {needed} is needed."


def _system_name(rng: random.Random) -> str:
    roll = rng.random()
    return "none" if roll < 0.35 else "generic" if roll < 0.7 else "common_inr"


class Assigner:
    """Counter-based system / tool-count assignment per label (advance only on accepted rows).

    Every 10th accepted row of each label takes the JSON-list system. No-call rows rotate
    none/generic/common evenly; call rows use a shuffled list weighted 440 none / 460 generic /
    0 common over 900 non-protocol rows. That offsets the v5 abstention rows (162 generic /
    138 none, all no-call) to 440 call vs 438 no-call under none and 460 call vs 462 no-call
    under generic, and adds no common call rows on top of the 2,318 v5 call rows already under
    the FinPilot educational prompt. Tool counts cycle 1,2,3,4 identically for both labels.
    """

    def __init__(self, seed: int, call_total: int):
        nonproto = call_total - call_total // 10
        n_none = round(nonproto * 440 / 900)
        n_generic = nonproto - n_none
        pool = ["none"] * n_none + ["generic"] * n_generic
        random.Random(seed + 999).shuffle(pool)
        self.call_systems = pool
        self.accepted = Counter()

    def peek(self, label: str) -> str:
        idx = self.accepted[label]
        if idx % 10 == 9:
            return "json_list"
        if label == "no_call":
            return ["none", "generic", "common_inr"][(idx - idx // 10) % 3]
        return self.call_systems[idx - idx // 10]

    def tool_count(self, label: str) -> int:
        return self.accepted[label] % 4 + 1

    def advance(self, label: str) -> None:
        self.accepted[label] += 1


def _sample_declared(rng, count, forbidden, correct, params, quantities, forced=()):
    """Declared tool names: ``forced`` plus a random sample (correct tool only when ``correct`` is given
    for a call row), resampled until no declared distractor trivially fits the requested quantity."""
    if forced and declared_fits(list(forced), params, quantities):
        raise FitDrop(f"forced {forced}")
    pool = [n for n in POOL_SCHEMAS if n not in forbidden and n != correct and n not in forced]
    need = count - len(forced) - (1 if correct else 0)
    if need < 0 or need > len(pool):
        raise FitDrop("tool count out of range")
    for _ in range(12):
        names = [*forced, *rng.sample(pool, need)]
        if correct:
            names.append(correct)
        if declared_fits([n for n in names if n != correct], params, quantities):
            continue
        rng.shuffle(names)
        return [copy.deepcopy(POOL_SCHEMAS[n]) for n in names]
    raise FitDrop("no fitting-free declared set in 12 tries")


def _messages(system_name, *turns):
    system = SYSTEMS[system_name]
    return ([{"role": "system", "content": system}] if system else []) + list(turns)


def _nocall_row(rng, content, family, system_name, tools):
    reply = "[]" if system_name == "json_list" else _reply(rng, family["cannot"], family["needed"])
    return {"messages": _messages(system_name, {"role": "user", "content": content["text"]},
                                  {"role": "assistant", "content": reply}),
            "tools": tools, "reasoning_effort": "none"}


def _num_str(value) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return f"{float(value):.5f}".rstrip("0").rstrip(".")


def _final_text(name, result):
    if name == "gross_margin":
        return (f"Gross profit is {_num_str(result['gross_profit'])} rupees and gross margin is "
                f"{_num_str(result['gross_margin_pct'])}%.")
    primary = next(v for v in result.values() if isinstance(v, (int, float)))
    return f"The result is {_num_str(primary)}."


def _call_row(rng, content, system_name, tools):
    name, args = content["tool"], content["args"]
    if system_name == "json_list":
        gold = json.dumps([{"name": name, "arguments": args}], ensure_ascii=False)
        return {"messages": _messages(system_name, {"role": "user", "content": content["text"]},
                                      {"role": "assistant", "content": gold}),
                "tools": tools, "reasoning_effort": "none"}
    raw = fintools.call_tool(name, args, tools=fintools.ALL_TOOLS)
    result = json.loads(raw)
    return {"messages": _messages(system_name, {"role": "user", "content": content["text"]},
                                  {"role": "assistant", "content": "", "tool_calls": [
                                      {"id": "call_0", "type": "function",
                                       "function": {"name": name, "arguments": args}}]},
                                  {"role": "tool", "tool_call_id": "call_0", "name": name, "content": raw},
                                  {"role": "assistant", "content": _final_text(name, result)}),
            "tools": tools, "reasoning_effort": "none"}


# ---------- validation ----------
def declared_names(row: dict) -> list:
    return [s["function"]["name"] for s in row["tools"]]


def system_of(row: dict) -> str:
    for name, text in SYSTEMS.items():
        if text is not None and row["messages"] and row["messages"][0] == {"role": "system", "content": text}:
            return name
    return "none" if not (row["messages"] and row["messages"][0]["role"] == "system") else "other"


def label_of(row: dict) -> str:
    if any(m.get("tool_calls") for m in row["messages"]):
        return "call"
    content = row["messages"][-1]["content"].strip()
    if content.startswith("["):
        try:
            parsed = json.loads(content)
        except ValueError:
            return "no_call"
        return "call" if parsed else "no_call"
    return "no_call"


def _check_schema(row):
    if set(row) != {"messages", "tools", "reasoning_effort"} or row["reasoning_effort"] != "none":
        raise ValueError(f"Row fields are wrong: {sorted(row)}")
    names = declared_names(row)
    if not 1 <= len(names) <= 4 or len(set(names)) != len(names) or not set(names) <= set(POOL_SCHEMAS):
        raise ValueError(f"Declared tools are wrong: {names}")
    systems = [m["content"] for m in row["messages"] if m["role"] == "system"]
    if INDIA_SYSTEM in systems:
        raise ValueError("Row uses the India system prompt")
    if system_of(row) == "other":
        raise ValueError("Row uses an unknown system prompt")
    validate_jurisdiction(row)
    return names


def validate_nocall_row(row: dict) -> None:
    _check_schema(row)
    if any(m.get("tool_calls") for m in row["messages"]):
        raise ValueError("A no-call row calls a tool")
    last = row["messages"][-1]
    if last["role"] != "assistant" or not last["content"]:
        raise ValueError("A no-call row must end with an assistant reply")
    if system_of(row) == "json_list":
        if last["content"].strip() != "[]":
            raise ValueError(f"A JSON-protocol no-call row must reply []: {last['content']!r}")
        return
    reply = last["content"]
    if re.search(r"\d", reply) or len(re.findall(r"[.!?]", reply)) != 1 or not reply.endswith("."):
        raise ValueError(f"Reply must be one sentence with no numbers: {reply!r}")


def validate_call_row(row: dict) -> None:
    names = _check_schema(row)
    if system_of(row) == "json_list":
        content = row["messages"][-1]["content"]
        try:
            parsed = json.loads(content)
        except ValueError as exc:
            raise ValueError(f"JSON-protocol call row is not JSON: {content!r}") from exc
        if (not isinstance(parsed, list) or len(parsed) != 1 or not isinstance(parsed[0], dict)
                or set(parsed[0]) != {"name", "arguments"} or parsed[0]["name"] not in names
                or not isinstance(parsed[0]["arguments"], dict)):
            raise ValueError(f"JSON-protocol call gold is wrong: {content!r}")
        if _call_result(parsed[0]["name"], parsed[0]["arguments"]) is None:
            raise ValueError(f"JSON-protocol call does not execute: {content!r}")
        return
    if not row_passes_replay(row):
        raise ValueError("A call row does not replay byte-exact through the registry")


# ---------- the pre-fixed gate (all BFCL v4 items) ----------
class Blocked(RuntimeError):
    def __init__(self, drops):
        super().__init__("no-call build blocked: a family exhausted its redraws against the gate")
        self.drops = drops


def _user_texts_of(obj) -> list:
    texts = []

    def walk(x):
        if isinstance(x, dict):
            if x.get("role") == "user" and isinstance(x.get("content"), str):
                texts.append(x["content"])
            for value in x.values():
                walk(value)
        elif isinstance(x, list):
            for value in x:
                walk(value)

    walk(obj.get("question", obj) if isinstance(obj, dict) else obj)
    return texts


def bfcl_items(bfcl_dir: Path) -> tuple[list, set, dict]:
    """Every BFCL v4 item in ``bfcl_dir`` (all categories at the pinned commit), function names, file hashes."""
    items, names, hashes = [], set(), {}
    decoder = json.JSONDecoder()
    for category, digest in sorted(BFCL_SHA256.items()):
        path = bfcl_dir / f"BFCL_v4_{category}.json"
        if not path.exists():
            raise ValueError(f"missing BFCL file {path}")
        actual = sha256(path)
        if actual != digest:
            raise ValueError(f"{path}: expected sha256 {digest}, got {actual}")
        hashes[path.name] = actual
        text = path.read_text()
        idx = 0
        while idx < len(text):
            while idx < len(text) and text[idx].isspace():
                idx += 1
            if idx >= len(text):
                break
            case, idx = decoder.raw_decode(text, idx)
            texts = _user_texts_of(case)
            if not texts:
                continue  # e.g. format_sensitivity holds id lists only; its items live in the other files
            items.append({"id": case.get("id"), "messages": [{"role": "user", "content": t} for t in texts]})
            for entry in case.get("function") or []:
                fn = entry.get("function") or entry
                if isinstance(fn, dict) and fn.get("name"):
                    names.add(fn["name"])
    return items, names, hashes


def build_corpora(india_eval: Path, b34_test: Path, bfcl_dir: Path, candidates_dir: Path,
                  public_ids: Path | None = None) -> tuple[list, set, dict]:
    corpora, info = [], {}
    india_sha = sha256(india_eval)
    if india_sha != PINNED_INDIA_SHA256:
        raise ValueError(f"India-200 sha256 {india_sha} != pinned {PINNED_INDIA_SHA256}")
    india = Corpus("india-200")
    india.add_file(india_eval)
    if india.rows != 200:
        raise ValueError(f"India-200 must have 200 rows, found {india.rows}")
    corpora.append(india)
    info["india-200"] = {"sha256": india_sha, "rows": india.rows}
    b34_sha = sha256(b34_test)
    if b34_sha != PINNED_B34_SHA256:
        raise ValueError(f"B34 test sha256 {b34_sha} != pinned {PINNED_B34_SHA256}")
    b34 = Corpus("b34-test")
    b34.add_file(b34_test)
    corpora.append(b34)
    info["b34-test"] = {"sha256": b34_sha, "rows": b34.rows}
    items, names, hashes = bfcl_items(bfcl_dir)
    if len(items) != EXPECTED_BFCL_ITEMS:
        raise ValueError(f"BFCL v4 items {len(items)} != {EXPECTED_BFCL_ITEMS} in {bfcl_dir}")
    bfcl = Corpus("bfcl-v4")
    for item in items:
        bfcl.add_item(item)
    corpora.append(bfcl)
    info["bfcl-v4"] = {"items": len(items), "files": hashes, "function_names": len(names)}
    for seed in (3501, 3502):
        corpus = Corpus(f"b35-seed-{seed}")
        for item in hard_india_items(seed):
            corpus.add_item(item)
        corpora.append(corpus)
        info[f"b35-seed-{seed}"] = {"rows": corpus.rows}
    b27 = Corpus("b27-candidates")
    for path in sorted(candidates_dir.glob("*.jsonl")):
        b27.add_file(path)
    corpora.append(b27)
    info["b27-candidates"] = {"rows": b27.rows, "files": sorted(p.name for p in candidates_dir.glob("*.jsonl"))}
    if collisions := set(POOL_SCHEMAS) & names:
        raise ValueError(f"Our tool names collide with BFCL function names: {sorted(collisions)}")
    return corpora, names, info


def _protocol_call_keys(row: dict) -> set:
    keys = set()
    for m in row["messages"]:
        content = m.get("content")
        if m["role"] == "assistant" and isinstance(content, str) and content.strip().startswith("["):
            try:
                parsed = json.loads(content)
            except ValueError:
                continue
            for entry in parsed if isinstance(parsed, list) else []:
                if isinstance(entry, dict):
                    key = gen_call_key(entry.get("name"), entry.get("arguments"))
                    if key:
                        keys.add(key)
    return keys


def gate_hit(row: dict, corpora: list, bfcl_names: set) -> str | None:
    if set(declared_names(row)) & bfcl_names:
        return "bfcl-v4:function_name"
    texts = [m["content"] for m in row["messages"] if m["role"] == "user"]
    keys = row_call_keys(row) | _protocol_call_keys(row)
    for corpus in corpora:
        if why := corpus.hit(texts, keys):
            return f"{corpus.name}:{why}"
    return None


# ---------- build ----------
def _cycle(rng, families):
    order = list(families)
    rng.shuffle(order)
    while True:
        yield from order
        rng.shuffle(order)


def build_all(seed: int = SEED, corpora: list | None = None, bfcl_names: set | None = None,
              counts: dict | None = None) -> dict:
    counts = counts or TRAIN_COUNTS
    rng = random.Random(seed)
    corpora, bfcl_names = corpora or [], bfcl_names or set()
    drops = Counter()
    seen: set = set()
    template_counts = Counter()
    assigner = Assigner(seed, counts.get("call", 0))

    def draw(tag, label, family_id, make_content, assemble, use_assigner=True):
        for _ in range(MAX_REDRAWS):
            content, template_key = make_content()
            text = content["text"]
            if text in seen:
                drops[f"{tag}:duplicate_text"] += 1
                continue
            if template_counts[template_key] >= MAX_PER_TEMPLATE:
                drops[f"{tag}:template_cap"] += 1
                continue
            if use_assigner:
                system_name, tcount = assigner.peek(label), assigner.tool_count(label)
            else:
                system_name, tcount = _system_name(rng), rng.randint(1, 4)
            try:
                row = assemble(content, system_name, tcount)
            except FitDrop:
                drops[f"{tag}:fit_drop"] += 1
                continue
            if corpora and (hit := gate_hit(row, corpora, bfcl_names)):
                drops[f"{tag}:{hit}"] += 1
                continue
            seen.add(text)
            template_counts[template_key] += 1
            if use_assigner:
                assigner.advance(label)
            return row, content
        raise Blocked(dict(drops))

    def train_rows(recipe, label, families, total, forced_of):
        rows, meta = [], []
        for made, family in enumerate(_cycle(rng, families)):
            if made >= total:
                break

            def make_content(family=family):
                content = family["gen"](rng)
                return content, (recipe, family["id"], content["variant"])

            def assemble(content, system_name, tcount, family=family):
                correct = content["tool"]
                if label == "no_call":
                    forbidden = {correct, "calculate"} | FORBIDDEN_DECLARED.get(family["id"], set())
                    tools = _sample_declared(rng, tcount, forbidden, None, content["params"],
                                             content["quantities"], forced_of(family))
                    return _nocall_row(rng, content, family, system_name, tools)
                forbidden = FORBIDDEN_DECLARED.get(family["id"], set()) | (
                    {"calculate"} if correct != "calculate" else set())
                tools = _sample_declared(rng, tcount, forbidden, correct, content["params"],
                                         content["quantities"])
                return _call_row(rng, content, system_name, tools)

            row, content = draw(recipe, label, family["id"], make_content, assemble)
            (validate_nocall_row if label == "no_call" else validate_call_row)(row)
            assert system_of(row) != "other", row["messages"][0]
            assert label_of(row) == label, row["messages"][-1]
            rows.append(row)
            meta.append({"recipe": recipe, "label": label, "family": family["id"], "system": system_of(row),
                         "declared": declared_names(row), "tool_count": len(row["tools"]),
                         "quantities": content["quantities"], "params": content["params"]})
        return rows, meta

    train, meta = [], []
    for recipe, label, families, total, forced_of in (
        ("exclusion", "no_call", TRAIN_FAMILIES, counts.get("exclusion", 0), lambda f: ()),
        ("near_miss", "no_call", DEPT_FAMILIES, counts.get("near_miss", 0),
         lambda f: (NEAR_ADJACENT[f["id"]],)),
        ("call", "call", TRAIN_FAMILIES, counts.get("call", 0), lambda f: ()),
    ):
        rows, entries = train_rows(recipe, label, families, total, forced_of)
        train += rows
        meta += entries

    probe_no_call, probe_meta = [], []
    for made, kind in enumerate(_cycle(rng, PROBE_IDS)):
        if made >= PROBE_NO_CALL:
            break
        cannot, needed = PROBE_CANNOT[kind]
        family = {"cannot": cannot, "needed": needed}

        def make_content(kind=kind):
            text, qty, numbers, variant = _probe_nocall(kind, rng)
            return {"text": text, "quantities": [qty], "params": {"numbers": numbers}}, ("probe_no_call", kind, variant)

        def assemble(content, system_name, tcount, family=family, kind=kind):
            tools = _sample_declared(rng, tcount, {"calculate"} | FORBIDDEN_DECLARED.get(kind, set()), None,
                                     content["params"], content["quantities"])
            return _nocall_row(rng, content, family, {"none": "none", "generic": "generic",
                                                      "common_inr": "common_inr"}[system_name], tools)

        row, content = draw("probe_no_call", "no_call", kind, make_content, assemble, use_assigner=False)
        validate_nocall_row(row)
        probe_no_call.append(row)
        probe_meta.append({"kind": "no_call", "family": kind, "system": system_of(row),
                           "declared": declared_names(row), "quantities": content["quantities"],
                           "params": content["params"]})
    probe_call, call_meta = [], []
    for made, kind in enumerate(_cycle(rng, PROBE_IDS)):
        if made >= PROBE_CALL:
            break

        def make_content(kind=kind):
            text, program = _probe_call(kind, rng)
            result = json.loads(fintools.call_tool("calculate", {"program": program}, tools=fintools.ALL_TOOLS))
            numbers = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", text)]
            return {"text": text, "tool": "calculate", "args": {"program": program},
                    "quantities": [result["result"]], "params": {"numbers": numbers}}, ("probe_call", kind, 0)

        def assemble(content, system_name, tcount, kind=kind):
            count = 1 if tcount == 1 else 2
            tools = _sample_declared(rng, count, set(), "calculate", content["params"], content["quantities"])
            return _call_row(rng, content, system_name, tools)

        row, content = draw("probe_call", "call", kind, make_content, assemble, use_assigner=False)
        validate_call_row(row)
        probe_call.append(row)
        call_meta.append({"kind": "call", "family": kind, "system": system_of(row),
                          "declared": declared_names(row), "quantities": content["quantities"],
                          "params": content["params"]})
    pairs = list(zip(train, meta, strict=True))
    rng.shuffle(pairs)
    train, meta = [row for row, _ in pairs], [entry for _, entry in pairs]
    return {"train": train, "meta": meta, "probe_no_call": probe_no_call, "probe_meta": probe_meta,
            "probe_call": probe_call, "call_meta": call_meta, "drops": dict(drops)}


def _write_jsonl(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--india-eval", type=Path, required=True)
    ap.add_argument("--b34-test", type=Path, required=True)
    ap.add_argument("--bfcl-dir", type=Path, required=True,
                    help="directory holding BFCL_v4_<category>.json at the build_v5 pinned commit")
    ap.add_argument("--public-ids", type=Path, default=here / "data" / "public_eval_ids.json")
    ap.add_argument("--candidates-dir", type=Path, default=here / "candidates")
    ap.add_argument("--out-dir", type=Path, default=here / "data" / "b37")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    try:
        corpora, bfcl_names, corpus_info = build_corpora(args.india_eval, args.b34_test, args.bfcl_dir,
                                                         args.candidates_dir)
        built = build_all(args.seed, corpora, bfcl_names)
    except Blocked as exc:
        print(json.dumps({"blocked": True, "drops": exc.drops}, indent=1, sort_keys=True))
        raise SystemExit(2) from exc
    train_path = args.out_dir / "nocall.jsonl"
    probe_path = args.out_dir / "probe.jsonl"
    _write_jsonl(train_path, built["train"])
    _write_jsonl(probe_path, [*built["probe_no_call"], *built["probe_call"]])
    meta = built["meta"]
    india_removed = sum(1 for m in meta if m["label"] == "no_call" and FAMILY_TOOL[m["family"]] in INDIA_NINE)
    if india_removed:
        raise ValueError(f"India tool is the removed answer on {india_removed} no-call rows")
    yield_ratios = [m["params"]["price"] / m["params"]["face_value"] for m in meta
                    if m["family"] == "bond_yield"]
    manifest = {
        "shard": "finpilot/data/b37/nocall.jsonl",
        "contains_labels": ["call", "no_call"],
        "probe": "finpilot/data/b37/probe.jsonl (eval candidate; CEO review needed; not used in training)",
        "seed": args.seed,
        "train_rows": len(built["train"]),
        "train_sha256": sha256(train_path),
        "probe_rows": len(built["probe_no_call"]) + len(built["probe_call"]),
        "probe_no_call_rows": len(built["probe_no_call"]),
        "probe_call_rows": len(built["probe_call"]),
        "probe_sha256": sha256(probe_path),
        "counts_per_recipe": dict(Counter(m["recipe"] for m in meta)),
        "counts_per_label": dict(Counter(m["label"] for m in meta)),
        "counts_per_family": dict(Counter(f'{m["recipe"]}:{m["family"]}' for m in meta)),
        "counts_per_family_label": dict(Counter(f'{m["label"]}:{m["family"]}' for m in meta)),
        "counts_per_system_train": dict(Counter(m["system"] for m in meta)),
        "counts_per_system_label": dict(Counter(f'{m["label"]}:{m["system"]}' for m in meta)),
        "counts_per_system_probe": dict(Counter(m["system"] for m in built["probe_meta"] + built["call_meta"])),
        "counts_per_declared_tool_train": dict(Counter(n for m in meta for n in m["declared"])),
        "counts_per_tool_count_label": dict(Counter(f'{m["label"]}:{m["tool_count"]}' for m in meta)),
        "protocol_rows": sum(1 for m in meta if m["system"] == "json_list"),
        "protocol_rows_per_label": dict(Counter(m["label"] for m in meta if m["system"] == "json_list")),
        "india_removed_as_answer": india_removed,
        "bond_yield_price_over_face": {"min": min(yield_ratios), "max": max(yield_ratios)},
        "probe_families": dict(Counter(m["family"] for m in built["probe_meta"])),
        "probe_call_families": dict(Counter(m["family"] for m in built["call_meta"])),
        "gate": {
            "rule": "0 hits: shared id, exact or digit-masked user text, masked 5-gram Jaccard >= 0.3 "
                    "(assemble_b28.Corpus), exact calculator call (including JSON-protocol calls), or a "
                    "declared name equal to a BFCL function name, against all 4,696 BFCL v4 items",
            "pinned_india_sha256": PINNED_INDIA_SHA256,
            "pinned_b34_sha256": PINNED_B34_SHA256,
            "corpora": corpus_info,
            "drops_during_build": built["drops"],
            "india_system_prompt_used": False,
        },
        "tool_pool": sorted(POOL_SCHEMAS),
        "india_nine": INDIA_NINE,
        "department_tools": DEPT_TOOLS,
        "family_tool": FAMILY_TOOL,
        "forbidden_declared": {k: sorted(v) for k, v in FORBIDDEN_DECLARED.items()},
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: manifest[k] for k in ("train_rows", "probe_rows", "counts_per_recipe",
                                                "counts_per_label", "counts_per_system_label",
                                                "counts_per_tool_count_label", "protocol_rows_per_label",
                                                "india_removed_as_answer")}, indent=1))


if __name__ == "__main__":
    main()




