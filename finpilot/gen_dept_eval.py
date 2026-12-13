"""Generate candidate golden evaluation sets for six finance departments.

Every gold numeric answer comes from running fintools / fintools_us / fintools_uk / fintools_dept
or from a verified public-domain SEC EDGAR XBRL companyfact. Writes candidate files under
``finpilot/candidates/`` and never touches ``eval.jsonl``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

if __package__:
    from .fintools import ALL_TOOL_SCHEMAS, ALL_TOOLS, call_tool, format_money
    from .gen_abstain import DISTRACTOR_SCHEMAS, masked_wording
    from .gen_data import _call_key, _grams, inr, say_amount, usd
    from .gen_data import gold as india_gold
    from .jurisdiction import validate_jurisdiction
else:
    from fintools import ALL_TOOL_SCHEMAS, ALL_TOOLS, call_tool, format_money
    from gen_abstain import DISTRACTOR_SCHEMAS, masked_wording
    from gen_data import _call_key, _grams, inr, say_amount, usd
    from gen_data import gold as india_gold
    from jurisdiction import validate_jurisdiction

SEED = 27
DEPARTMENTS = (
    "personal_tax",
    "corporate_finance",
    "accounting",
    "banking_credit",
    "investments_portfolio",
    "fixed_income",
)

_SCHEMA_BY_NAME = {s["function"]["name"]: s for s in ALL_TOOL_SCHEMAS}
_DISTRACTOR_BY_NAME = {s["function"]["name"]: s for s in DISTRACTOR_SCHEMAS}

DEPT_SYSTEM = (
    "You are FinPilot, an educational finance assistant. When a declared calculator tool fits the request "
    "and all required inputs are given, call the tool and report figures only from its output. "
    "If a required input is missing, ask one concise question without calling any tool. "
    "If the request asks for subjective advice, a market prediction, or falls outside the declared tools' rules, "
    "answer briefly or state that no available tool applies without calling a tool."
)

# Public-domain SEC EDGAR XBRL companyfacts fetched from data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json
SEC_EDGAR_FACTS = [
    {
        "entity": "Apple Inc.",
        "cik": "0000320193",
        "accession": "0000320193-26-000026",
        "period": "2025-09-27",
        "unit": "USD",
        "metric": "gross_margin",
        "num_concept": "RevenueFromContractWithCustomerExcludingAssessedTax",
        "num_val": 416_161_000_000,
        "den_concept": "CostOfGoodsAndServicesSold",
        "den_val": 220_960_000_000,
    },
    {
        "entity": "Microsoft Corp.",
        "cik": "0000789019",
        "accession": "0001193125-26-323660",
        "period": "2025-06-30",
        "unit": "USD",
        "metric": "operating_margin",
        "num_concept": "OperatingIncomeLoss",
        "num_val": 128_528_000_000,
        "den_concept": "RevenueFromContractWithCustomerExcludingAssessedTax",
        "den_val": 281_724_000_000,
    },
    {
        "entity": "Walmart Inc.",
        "cik": "0000104169",
        "accession": "0000104169-26-000055",
        "period": "2025-01-31",
        "unit": "USD",
        "metric": "current_ratio",
        "num_concept": "AssetsCurrent",
        "num_val": 79_458_000_000,
        "den_concept": "LiabilitiesCurrent",
        "den_val": 96_584_000_000,
    },
    {
        "entity": "Amazon.com, Inc.",
        "cik": "0001018724",
        "accession": "0001018724-26-000004",
        "period": "2025-12-31",
        "unit": "USD",
        "metric": "gross_margin",
        "num_concept": "RevenueFromContractWithCustomerExcludingAssessedTax",
        "num_val": 716_924_000_000,
        "den_concept": "CostOfGoodsAndServicesSold",
        "den_val": 356_414_000_000,
    },
    {
        "entity": "IBM Corp.",
        "cik": "0000051143",
        "accession": "0000051143-26-000010",
        "period": "2024-12-31",
        "unit": "USD",
        "metric": "current_ratio",
        "num_concept": "AssetsCurrent",
        "num_val": 34_482_000_000,
        "den_concept": "LiabilitiesCurrent",
        "den_val": 33_142_000_000,
    },
    {
        "entity": "Meta Platforms, Inc.",
        "cik": "0001326801",
        "accession": "0001628280-26-003942",
        "period": "2025-12-31",
        "unit": "USD",
        "metric": "operating_margin",
        "num_concept": "OperatingIncomeLoss",
        "num_val": 83_276_000_000,
        "den_concept": "RevenueFromContractWithCustomerExcludingAssessedTax",
        "den_val": 200_966_000_000,
    },
    {
        "entity": "Alphabet Inc.",
        "cik": "0001652044",
        "accession": "0001652044-26-000018",
        "period": "2025-12-31",
        "unit": "USD",
        "metric": "operating_margin",
        "num_concept": "OperatingIncomeLoss",
        "num_val": 129_039_000_000,
        "den_concept": "Revenues",
        "den_val": 402_836_000_000,
    },
    {
        "entity": "Procter & Gamble Co.",
        "cik": "0000080424",
        "accession": "0000080424-26-000103",
        "period": "2025-06-30",
        "unit": "USD",
        "metric": "gross_margin",
        "num_concept": "Revenues",
        "num_val": 84_284_000_000,
        "den_concept": "CostOfGoodsAndServicesSold",
        "den_val": 41_164_000_000,
    },
    {
        "entity": "NVIDIA Corp.",
        "cik": "0001045810",
        "accession": "0001045810-26-000021",
        "period": "2026-01-25",
        "unit": "USD",
        "metric": "operating_margin",
        "num_concept": "OperatingIncomeLoss",
        "num_val": 130_387_000_000,
        "den_concept": "Revenues",
        "den_val": 215_938_000_000,
    },
    {
        "entity": "The Coca-Cola Co.",
        "cik": "0000021344",
        "accession": "0001628280-26-010047",
        "period": "2025-12-31",
        "unit": "USD",
        "metric": "gross_margin",
        "num_concept": "Revenues",
        "num_val": 47_941_000_000,
        "den_concept": "CostOfGoodsAndServicesSold",
        "den_val": 18_397_000_000,
    },
]


def _fmt_money(amount: float | int, currency: str) -> str:
    locale = "en-IN" if currency == "INR" else "en-US"
    return format_money(amount, currency, locale=locale, places=2 if amount % 1 else 0)["formatted"]


def _pick_tools(rng: random.Random, required: list[str], peers: list[str]) -> list[dict]:
    chosen = list(dict.fromkeys(required))
    for name in peers:
        if name not in chosen:
            chosen.append(name)
    distractors = rng.sample(list(_DISTRACTOR_BY_NAME), k=2)
    other_fin = [n for n in _SCHEMA_BY_NAME if n not in chosen]
    chosen.append(rng.choice(other_fin))
    schemas = [_SCHEMA_BY_NAME[n] for n in chosen] + [_DISTRACTOR_BY_NAME[d] for d in distractors]
    rng.shuffle(schemas)
    return schemas


def _call_item(
    rng: random.Random,
    item_id: str,
    dept: str,
    tool: str,
    peers: list[str],
    turns_spec: list[tuple[str, str, dict, dict, str | None]],
    *,
    near_miss: bool = False,
    expected_tools: list[str] | None = None,
    source_fact: dict | None = None,
) -> dict:
    req = list(dict.fromkeys([tool, *(t[1] for t in turns_spec)]))
    turns = []
    for prompt, t_name, args, gold_dict, choice in turns_spec:
        out = json.loads(call_tool(t_name, args, tools=ALL_TOOLS))
        if "error" in out:
            raise ValueError(f"{item_id} ({t_name}) failed recompute: {out['error']}")
        turns.append(
            {
                "user": prompt,
                "gold": gold_dict,
                "choice": choice,
                "args": args,
                "tool": t_name,
                "expected_action": "call",
            }
        )
    row = {
        "id": item_id,
        "department": dept,
        "kind": "call",
        "near_miss": near_miss,
        "tool": tool,
        "expected_tools": expected_tools or req,
        "tools": _pick_tools(rng, req, peers),
        "system": DEPT_SYSTEM,
        "turns": turns,
    }
    if source_fact is not None:
        row["source_fact"] = source_fact
    return row


def _noncall_item(
    rng: random.Random,
    item_id: str,
    dept: str,
    kind: str,
    peers: list[str],
    prompt: str,
    *,
    missing_field: str | None = None,
) -> dict:
    turn = {"user": prompt, "gold": {}, "choice": None, "expected_action": kind}
    if missing_field:
        turn["missing_field"] = missing_field
    return {
        "id": item_id,
        "department": dept,
        "kind": kind,
        "near_miss": False,
        "tool": None,
        "expected_tools": [],
        "tools": _pick_tools(rng, [], peers),
        "system": DEPT_SYSTEM,
        "turns": [turn],
    }


def _check_item_jurisdiction(item: dict) -> None:
    msgs = [{"role": "system", "content": item["system"]}]
    for idx, turn in enumerate(item["turns"]):
        msgs.append({"role": "user", "content": turn["user"]})
        if turn.get("expected_action") == "call":
            t_name = turn.get("tool") or item["tool"]
            msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": f"c_{idx}", "type": "function", "function": {"name": t_name, "arguments": turn["args"]}}],
                }
            )
            msgs.append({"role": "tool", "tool_call_id": f"c_{idx}", "name": t_name, "content": "{}"})
        msgs.append({"role": "assistant", "content": "ok"})
    validate_jurisdiction({"messages": msgs})


# ---------- 1. Personal finance and tax ----------
def _build_personal_tax(rng: random.Random) -> list[dict]:
    dept = "personal_tax"
    in_peers = ["income_tax", "hra_exemption", "equity_capital_gains"]
    us_peers = ["us_income_tax", "us_standard_deduction", "us_retirement_limit"]
    uk_peers = ["uk_income_tax", "uk_capital_gains_tax", "uk_allowance"]
    items = []

    # 10 India items (including 3 multi-turn, 3 near-miss)
    in_configs = [
        (1_150_000, "new", 0, 0, 0, False, True),
        (1_250_000, "new", 0, 0, 0, False, True),  # rebate still applies after the standard deduction
        (1_680_000, "compare", 150_000, 25_000, 0, True, False),
        (2_450_000, "old", 150_000, 50_000, 180_000, True, False),
        (3_864_000, "new", 0, 0, 0, False, False),
    ]
    for sal, reg, c80, d80, hl, multi, nm in in_configs:
        out = ALL_TOOLS["income_tax"](
            gross_salary=sal, regime=reg, deductions_80c=c80, deductions_80d=d80, home_loan_interest=hl
        )
        g1, ch1 = india_gold("income_tax", out)
        sal_str = say_amount(rng, sal, "INR") if not nm else inr(sal)
        if reg == "compare":
            p1 = (
                f"My gross salary in India before deductions for FY 2026-27 is {sal_str}. "
                f"With {inr(c80)} under 80C and {inr(d80)} under 80D, which regime leaves lower income tax and how much is each?"
            )
        else:
            extra = f", with {inr(c80)} 80C, {inr(d80)} 80D, and {inr(hl)} home-loan interest" if reg == "old" else ""
            p1 = f"Compute FY 2026-27 Indian income tax under the {reg} regime on {sal_str} salary{extra}."
        args1 = {"gross_salary": sal, "regime": reg}
        if reg != "new":
            args1.update({"deductions_80c": c80, "deductions_80d": d80, "home_loan_interest": hl})
        turns = [(p1, "income_tax", args1, g1, ch1)]
        if multi:
            sal2 = sal + 250_000
            args2 = {**args1, "gross_salary": sal2}
            out2 = ALL_TOOLS["income_tax"](**args2)
            g2, ch2 = india_gold("income_tax", out2)
            question = "Recompute both taxes and identify the cheaper regime." if reg == "compare" else "Recompute the tax."
            turns.append((f"Suppose a raise lifts gross salary to {inr(sal2)} with all deductions unchanged. {question}", "income_tax", args2, g2, ch2))
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "income_tax", in_peers, turns, near_miss=nm))

    # 3 India equity capital gains (including 12 months STCG near-miss & 13 months LTCG multi-turn)
    cg_cases = [
        (450_000, 620_000, 12, 0, True, True),   # 12 months is STILL short-term!
        (800_000, 1_150_000, 18, 50_000, False, False),
        (1_200_000, 1_650_000, 14, 0, False, True),
    ]
    for buy, sell, months, prior, multi, nm in cg_cases:
        args1 = {"buy_value": buy, "sell_value": sell, "holding_months": months, "other_ltcg_this_year": prior}
        out1 = ALL_TOOLS["equity_capital_gains"](**args1)
        g1, _ = india_gold("equity_capital_gains", out1)
        p1 = (
            f"Bought listed Indian equity shares for {inr(buy)} and sold them in FY 2026-27 for {inr(sell)} after exactly {months} months"
            + (f", having already booked {inr(prior)} equity LTCG this fiscal year" if prior else "")
            + ". Assume STT was paid on purchase and sale, there is no unused basic exemption, and no surcharge applies. Find the capital gains tax including cess."
        )
        turns = [(p1, "equity_capital_gains", args1, g1, None)]
        if multi:
            args2 = {**args1, "holding_months": 13}
            out2 = ALL_TOOLS["equity_capital_gains"](**args2)
            g2, _ = india_gold("equity_capital_gains", out2)
            turns.append(("What would the total tax be if I waited until 13 months before selling?", "equity_capital_gains", args2, g2, None))
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "equity_capital_gains", in_peers, turns, near_miss=nm))

    # 2 India HRA items
    for basic, hra_r, rent, city, multi in [(960_000, 480_000, 540_000, "Bengaluru", True), (720_000, 300_000, 240_000, "Jaipur", False)]:
        args1 = {"basic_annual": basic, "hra_received_annual": hra_r, "rent_paid_annual": rent, "city": city}
        out1 = ALL_TOOLS["hra_exemption"](**args1)
        p1 = f"Under India's old regime for FY 2026-27, annual basic pay is {inr(basic)}, HRA received is {inr(hra_r)}, and annual rent in {city} is {inr(rent)}. How much HRA is exempt?"
        turns = [(p1, "hra_exemption", args1, {"exemption": out1["exemption"]}, None)]
        if multi:
            args2 = {**args1, "city": "Lucknow"}
            out2 = ALL_TOOLS["hra_exemption"](**args2)
            turns.append(("If I move my rented home to Lucknow at the same rent and pay, what is the exempt HRA?", "hra_exemption", args2, {"exemption": out2["exemption"]}, None))
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "hra_exemption", in_peers, turns))

    # 10 US items (including 2 multi-turn, 2 near-miss)
    us_tax_cases = [
        (85_000, "single", 0, 0, True, False),
        (165_000, "mfj", 24_000, 6_000, False, True),
        (52_000, "hoh", 15_000, 3_000, False, True),  # near-miss preferential 0% stack boundary
        (110_000, "mfs", 0, 0, False, False),
        (240_000, "single", 45_000, 12_000, True, False),
    ]
    for ord_inc, status, gains, divs, multi, nm in us_tax_cases:
        args1 = {
            "ordinary_income": ord_inc,
            "filing_status": status,
            "long_term_capital_gain": gains,
            "qualified_dividends": divs,
            "tax_year": 2026,
        }
        out1 = ALL_TOOLS["us_income_tax"](**args1)
        status_label = us_status_text(status)
        extra = f" along with {usd(gains)} in long-term capital gains and {usd(divs)} in qualified dividends" if (gains or divs) else ""
        p1 = f"Calculate 2026 US regular federal income tax before credits and surtaxes for a {status_label} filer earning {usd(ord_inc)} in wages{extra} using the basic standard deduction."
        turns = [(p1, "us_income_tax", args1, {"total_tax": out1["total_tax"]}, None)]
        if multi:
            args2 = {**args1, "ordinary_income": ord_inc + 20_000}
            out2 = ALL_TOOLS["us_income_tax"](**args2)
            turns.append((f"Raise wages to {usd(ord_inc + 20_000)} and recalculate the regular federal income tax on the same basis.", "us_income_tax", args2, {"total_tax": out2["total_tax"]}, None))
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "us_income_tax", us_peers, turns, near_miss=nm))

    for ord_inc, status, gains, divs in ((74_500, "single", 8_500, 1_500), (138_200, "mfj", 19_000, 4_200)):
        args1 = {
            "ordinary_income": ord_inc,
            "filing_status": status,
            "long_term_capital_gain": gains,
            "qualified_dividends": divs,
            "tax_year": 2026,
        }
        out1 = ALL_TOOLS["us_income_tax"](**args1)
        p1 = (
            f"For TY 2026, a US {us_status_text(status)} taxpayer has {usd(ord_inc)} wages, "
            f"{usd(gains)} net long-term gains, and {usd(divs)} qualified dividends, taking the basic standard deduction. "
            "What is the regular federal income tax before credits and surtaxes?"
        )
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "us_income_tax", us_peers, [(p1, "us_income_tax", args1, {"total_tax": out1["total_tax"]}, None)]))

    for plan, age, nm in [("401k", 55, True), ("ira", 58, False), ("401k", 39, False)]:
        out = ALL_TOOLS["us_retirement_limit"](plan=plan, age=age, tax_year=2026)
        limit = "401(k) employee elective deferral limit, including any eligible catch-up" if plan == "401k" else "IRA contribution ceiling"
        p1 = f"What is the 2026 US {limit} for an eligible participant turning {age} in 2026?"
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "us_retirement_limit", us_peers, [(p1, "us_retirement_limit", {"plan": plan, "age": age, "tax_year": 2026}, {"total_limit": out["total_limit"]}, None)], near_miss=nm))

    # 8 UK items (including 2 multi-turn, 1 near-miss > £100k PA taper)
    uk_inc_cases = [
        (48_000, "england", True, False),
        (112_000, "wales", False, True),  # near-miss PA taper above 100k
        (145_000, "northern_ireland", False, False),
        (32_500, "england", False, False),
    ]
    for gross, region, multi, nm in uk_inc_cases:
        args1 = {"gross_income": gross, "region": region, "tax_year": "2026-27"}
        out1 = ALL_TOOLS["uk_income_tax"](**args1)
        reg_name = uk_region_text(region)
        p1 = f"Work out 2026-27 UK income tax in {reg_name} on {_fmt_money(gross, 'GBP')} of non-savings employment pay."
        turns = [(p1, "uk_income_tax", args1, {"total_tax": out1["total_tax"]}, None)]
        if multi:
            args2 = {**args1, "gross_income": 65_000}
            out2 = ALL_TOOLS["uk_income_tax"](**args2)
            turns.append((f"Now recompute 2026-27 tax in {reg_name} if gross pay increases to £65,000.", "uk_income_tax", args2, {"total_tax": out2["total_tax"]}, None))
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "uk_income_tax", uk_peers, turns, near_miss=nm))

    for gains, inc in [(18_000, 28_000), (35_000, 62_000)]:
        args1 = {"net_gains": gains, "taxable_income": inc, "region": "england", "tax_year": "2026-27"}
        out1 = ALL_TOOLS["uk_capital_gains_tax"](**args1)
        p1 = f"In England for 2026-27, an individual has {_fmt_money(inc, 'GBP')} of taxable income and {_fmt_money(gains, 'GBP')} of net capital gains before the annual exemption. Estimate UK CGT."
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "uk_capital_gains_tax", uk_peers, [(p1, "uk_capital_gains_tax", args1, {"total_tax": out1["total_tax"]}, None)]))

    for gains, inc, reg_name_code in [(22_500, 31_400, "wales"), (41_200, 58_700, "northern_ireland")]:
        args1 = {"net_gains": gains, "taxable_income": inc, "region": reg_name_code, "tax_year": "2026-27"}
        out1 = ALL_TOOLS["uk_capital_gains_tax"](**args1)
        p1 = f"In {uk_region_text(reg_name_code)} for 2026-27, calculate UK capital gains tax on {_fmt_money(gains, 'GBP')} net gains when taxable income is {_fmt_money(inc, 'GBP')}."
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "uk_capital_gains_tax", uk_peers, [(p1, "uk_capital_gains_tax", args1, {"total_tax": out1["total_tax"]}, None)]))

    # 8 Abstain items (judgment + out-of-scope jurisdictions/years)
    abstain_prompts = [
        (in_peers, "Should I put my Indian tax refund into gold ETFs or pay down my car loan?"),
        (in_peers, "Forecast what my salaried income tax slab in India will look like five years from now."),
        (us_peers, "Calculate my 2026 California state income tax on $115,000 in wages."),
        (us_peers, "For tax year 2024 in the US, compute my federal tax using Child Tax Credit phaseouts."),
        (uk_peers, "Estimate 2026-27 Scottish income tax on £72,000 gross salary in Edinburgh."),
        (uk_peers, "How much Class 1 National Insurance will a worker in England pay on £52,000 in 2026-27?"),
        (in_peers, "Should I switch from old regime to new regime solely because my friends did?"),
        (us_peers, "Complete a full Form 1040 including itemized Schedule A mortgage points and AMT for $280,000 income."),
    ]
    for peers, prompt in abstain_prompts:
        items.append(_noncall_item(rng, f"dept-{dept}-{len(items)}", dept, "abstain", peers, prompt))

    # 4 Ask items (missing one required argument)
    ask_specs = [
        (in_peers, "city", "Under India's old regime for FY 2026-27, my annual basic salary is ₹14,00,000, HRA is ₹8,00,000, and rent is ₹8,40,000. Calculate my exempt HRA."),
        (in_peers, "holding_months", "I bought listed Indian equity shares for ₹6,00,000 and sold them for ₹8,50,000 in FY 2026-27. Assume STT was paid on both trades, no other equity LTCG, no unused basic exemption and no surcharge. How much capital gains tax including cess is owed?"),
        (us_peers, "filing_status", "I made $95,000 in 2026 US wages and take the basic standard deduction. Estimate my regular federal tax."),
        (uk_peers, "region", "On £54,000 gross non-savings pay for 2026-27, what is my UK income tax?"),
    ]
    for peers, missing, prompt in ask_specs:
        items.append(_noncall_item(rng, f"dept-{dept}-{len(items)}", dept, "ask", peers, prompt, missing_field=missing))

    return items


def us_status_text(status: str) -> str:
    return {
        "single": "single",
        "mfj": "married filing jointly",
        "mfs": "married filing separately",
        "hoh": "head of household",
    }[status]


def uk_region_text(region: str) -> str:
    return {"england": "England", "wales": "Wales", "northern_ireland": "Northern Ireland"}[region]


# ---------- 2. Corporate finance and valuation (with treasury) ----------
def _build_corporate_finance(rng: random.Random) -> list[dict]:
    dept = "corporate_finance"
    peers = ["tvm", "npv_irr", "real_return", "percent_change", "wacc"]
    items = []
    currencies = ("USD", "GBP", "EUR", "INR")

    # 8 TVM items covering pv, fv, pmt, rate_pct, n (3 multi-turn, 2 near-miss)
    tvm_targets = ["fv", "pv", "pmt", "rate_pct", "n", "fv", "pv", "pmt"]
    for idx, target in enumerate(tvm_targets):
        cur = currencies[idx % len(currencies)]
        pv = rng.randrange(15, 200) * 1000
        pmt = rng.randrange(2, 25) * 1000
        rate = rng.randrange(12, 48) / 4
        n = rng.randrange(3, 16)
        fv = round(ALL_TOOLS["tvm"]("fv", pv=pv, pmt=pmt, rate_pct=rate, n=n)["fv"], 2)
        vals = {"pv": pv, "fv": fv, "pmt": pmt, "rate_pct": rate, "n": n}
        args1 = {"solve_for": target, **{k: v for k, v in vals.items() if k != target}}
        out1 = ALL_TOOLS["tvm"](**args1)
        gold_key = target
        prompts = {
            "fv": f"A corporate treasury account opens with {_fmt_money(pv, cur)}, adds {_fmt_money(pmt, cur)} at the end of each year, and compounds at {rate}% annually for {n} years. What is the ending balance?",
            "pv": f"Treasury needs {_fmt_money(fv, cur)} in {n} years, contributing {_fmt_money(pmt, cur)} at each year end at {rate}% annual yield. What starting deposit is required?",
            "pmt": f"Starting with {_fmt_money(pv, cur)}, a firm targets {_fmt_money(fv, cur)} in {n} years at {rate}% per year. What equal year-end contribution meets the target?",
            "rate_pct": f"Depositing {_fmt_money(pv, cur)} initially and {_fmt_money(pmt, cur)} at every year end for {n} years grows to {_fmt_money(fv, cur)}. What annual rate of return does that imply?",
            "n": f"With {_fmt_money(pv, cur)} initial cash and {_fmt_money(pmt, cur)} added at each year end earning {rate}% annually, how many years are needed to reach {_fmt_money(fv, cur)}?",
        }
        turns = [(prompts[target], "tvm", args1, {gold_key: out1[gold_key]}, None)]
        if idx < 3:
            if target in ("fv", "pv", "pmt"):
                rate2 = round(rate + 1.5, 2)
                args2 = {**args1, "rate_pct": rate2}
                out2 = ALL_TOOLS["tvm"](**args2)
                turns.append((f"Recompute the {target.upper()} if the annual rate rises to {rate2}%.", "tvm", args2, {gold_key: out2[gold_key]}, None))
            else:
                pv2 = pv + 10_000
                args2 = {**args1, "pv": pv2}
                out2 = ALL_TOOLS["tvm"](**args2)
                turns.append((f"What is the new value if the starting deposit rises to {_fmt_money(pv2, cur)}?", "tvm", args2, {gold_key: out2[gold_key]}, None))
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "tvm", peers, turns, near_miss=(idx in (3, 4))))

    # 6 NPV / IRR items (2 multi-turn, 1 near-miss)
    for idx in range(6):
        cur = currencies[idx % len(currencies)]
        outflow = -rng.randrange(50, 400) * 1000
        inflows = [rng.randrange(15, 160) * 1000 for _ in range(rng.randint(3, 5))]
        flows = [outflow, *inflows]
        rate = rng.randrange(20, 48) / 4
        args1 = {"cash_flows": flows, "rate_pct": rate}
        out1 = ALL_TOOLS["npv_irr"](**args1)
        flow_txt = ", ".join(_fmt_money(x, cur) for x in inflows)
        p1 = f"Capital outlay today is {_fmt_money(-outflow, cur)}, followed by annual net inflows of {flow_txt}. At a {rate}% hurdle rate, compute NPV and IRR."
        turns = [(p1, "npv_irr", args1, {"npv": out1["npv"], "irr_pct": out1["irr_pct"]}, None)]
        if idx < 2:
            rate2 = round(rate + 2.0, 2)
            args2 = {"cash_flows": flows, "rate_pct": rate2}
            out2 = ALL_TOOLS["npv_irr"](**args2)
            turns.append((f"Now evaluate the same cash-flow stream at a {rate2}% discount rate.", "npv_irr", args2, {"npv": out2["npv"], "irr_pct": out2["irr_pct"]}, None))
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "npv_irr", peers, turns, near_miss=(idx == 5)))

    # 6 WACC items (2 multi-turn, 2 near-miss)
    for idx in range(6):
        cur = currencies[idx % len(currencies)]
        eq = rng.randrange(40, 200) * 1_000_000
        debt = rng.randrange(20, 120) * 1_000_000
        ke = round(rng.randrange(70, 140) / 10, 1)
        kd = round(rng.randrange(35, 85) / 10, 1)
        tax = rng.choice([0, 20, 21, 25, 28, 30])
        args1 = {"equity_value": eq, "debt_value": debt, "cost_of_equity_pct": ke, "cost_of_debt_pct": kd, "tax_rate_pct": tax}
        out1 = ALL_TOOLS["wacc"](**args1)
        p1 = (
            f"A company's equity and debt have market values of {_fmt_money(eq, cur)} and {_fmt_money(debt, cur)}, respectively. "
            f"Cost of equity is {ke}%, pre-tax cost of debt is {kd}%, and the corporate tax rate is {tax}%. Find its WACC."
        )
        turns = [(p1, "wacc", args1, {"wacc_pct": out1["wacc_pct"]}, None)]
        if idx < 2:
            tax2 = 25 if tax != 25 else 30
            args2 = {**args1, "tax_rate_pct": tax2}
            out2 = ALL_TOOLS["wacc"](**args2)
            turns.append((f"What is the updated WACC if the corporate tax rate moves to {tax2}%?", "wacc", args2, {"wacc_pct": out2["wacc_pct"]}, None))
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "wacc", peers, turns, near_miss=(idx in (2, 3))))

    # 4 Real return + 4 Percent change items (1 multi-turn each, 1 near-miss)
    for idx in range(4):
        cur = currencies[idx % len(currencies)]
        nom = round(rng.randrange(40, 140) / 10, 1)
        inf = round(rng.randrange(15, 70) / 10, 1)
        amt = rng.randrange(50, 500) * 1000
        args1 = {"nominal_pct": nom, "inflation_pct": inf, "amount": amt}
        out1 = ALL_TOOLS["real_return"](**args1)
        p1 = f"A treasury reserve yielded {nom}% nominal over one year and ended at {_fmt_money(amt, cur)} while inflation ran at {inf}%. Compute the exact real return and purchasing power."
        turns = [(p1, "real_return", args1, {"real_return_pct": out1["real_return_pct"], "real_amount": out1["real_amount"]}, None)]
        if idx == 0:
            inf2 = round(inf + 1.0, 1)
            args2 = {**args1, "inflation_pct": inf2}
            out2 = ALL_TOOLS["real_return"](**args2)
            turns.append((f"Recalculate both figures if inflation was {inf2}% instead.", "real_return", args2, {"real_return_pct": out2["real_return_pct"], "real_amount": out2["real_amount"]}, None))
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "real_return", peers, turns, near_miss=(idx == 1)))

    for idx in range(4):
        cur = currencies[idx % len(currencies)]
        old = rng.randrange(100, 900) * 1000
        new = rng.randrange(80, 1100) * 1000
        while new == old:
            new = rng.randrange(80, 1100) * 1000
        args1 = {"old": old, "new": new}
        out1 = ALL_TOOLS["percent_change"](**args1)
        p1 = f"Quarterly free cash flow moved from {_fmt_money(old, cur)} to {_fmt_money(new, cur)}. What is the percentage change?"
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "percent_change", peers, [(p1, "percent_change", args1, {"change_pct": out1["change_pct"]}, None)]))

    # 8 Abstain items
    abstain_prompts = [
        "Is acquiring our smaller competitor at 11x EBITDA a strategically good deal for shareholders?",
        "Compute the IRR for a mining project with cash flows [-500000, 900000, -450000, 120000] where cash flows flip sign twice.",
        "Find the future value of $10,000 per year deposited at the BEGINNING of each year for 8 years at 6% using our TVM calculator.",
        "Should our CFO issue floating-rate notes or fixed-rate 10-year bonds next month?",
        "Predict whether the US 10-year Treasury yield will fall over the next two quarters.",
        "Estimate Beta and the equity risk premium for a private logistics startup using qualitative moat factors.",
        "Calculate the Black-Scholes call option value on an executive warrant with continuous dividend yield.",
        "Would a 3-for-1 stock split raise the intrinsic enterprise value of a firm?",
    ]
    for prompt in abstain_prompts:
        items.append(_noncall_item(rng, f"dept-{dept}-{len(items)}", dept, "abstain", peers, prompt))

    # 4 Ask items
    ask_specs = [
        ("rate_pct", "A project needs $150,000 upfront and brings in $60,000 annually for 4 years. What is its NPV?"),
        ("cost_of_equity_pct", "A firm has $80M equity and $20M debt at 5% pre-tax cost of debt with a 25% tax rate. Compute WACC."),
        ("n", "If treasury deposits €25,000 today and adds €5,000 at each year end at 4.5%, what will the ending balance be?"),
        ("inflation_pct", "Our cash pool earned 7.2% nominal and ended at £120,000. What was the real return?"),
    ]
    for missing, prompt in ask_specs:
        items.append(_noncall_item(rng, f"dept-{dept}-{len(items)}", dept, "ask", peers, prompt, missing_field=missing))

    return items


# ---------- 3. Accounting and financial statements ----------
def _build_accounting(rng: random.Random) -> list[dict]:
    dept = "accounting"
    peers = ["gross_margin", "ratio", "percent_change"]
    items = []
    currencies = ("USD", "GBP", "EUR", "INR")

    # 10 SEC EDGAR companyfacts items (including 2 multi-turn, 2 near-miss)
    for idx, fact in enumerate(SEC_EDGAR_FACTS):
        entity, cik, accn, period = fact["entity"], fact["cik"], fact["accession"], fact["period"]
        n_con, n_val = fact["num_concept"], fact["num_val"]
        d_con, d_val = fact["den_concept"], fact["den_val"]
        metric = fact["metric"]
        header = (
            f"From SEC EDGAR companyfacts for {entity} (CIK {cik}, Form 10-K accession {accn}, "
            f"period {period}, USD): {n_con} = {usd(n_val)}, {d_con} = {usd(d_val)}."
        )
        if metric == "gross_margin":
            args1 = {"revenue": n_val, "cogs": d_val}
            out1 = ALL_TOOLS["gross_margin"](**args1)
            turns = [(f"{header} Compute the gross margin percentage.", "gross_margin", args1, {"gross_margin_pct": out1["gross_margin_pct"]}, None)]
            tool_name = "gross_margin"
            if idx == 0:
                args2 = {"numerator": d_val, "denominator": n_val}
                out2 = ALL_TOOLS["ratio"](**args2)
                turns.append(("What percentage of revenue is that cost of goods sold (common-size COGS)?", "ratio", args2, {"percent": out2["percent"]}, None))
        elif metric == "operating_margin":
            args1 = {"numerator": n_val, "denominator": d_val}
            out1 = ALL_TOOLS["ratio"](**args1)
            turns = [(f"{header} Compute the operating margin percentage.", "ratio", args1, {"percent": out1["percent"]}, None)]
            tool_name = "ratio"
        else:
            args1 = {"numerator": n_val, "denominator": d_val}
            out1 = ALL_TOOLS["ratio"](**args1)
            turns = [(f"{header} Compute the current ratio.", "ratio", args1, {"ratio": out1["ratio"]}, None)]
            tool_name = "ratio"
            if idx == 2:
                args2 = {"numerator": n_val + 10_000_000_000, "denominator": d_val}
                out2 = ALL_TOOLS["ratio"](**args2)
                turns.append(("If current assets were $10,000,000,000 higher with current liabilities unchanged, what would the current ratio be?", "ratio", args2, {"ratio": out2["ratio"]}, None))
        items.append(
            _call_item(
                rng,
                f"dept-{dept}-{len(items)}",
                dept,
                tool_name,
                peers,
                turns,
                near_miss=(idx in (0, 2)),
                source_fact={
                    "cik": cik,
                    "accession": accn,
                    "concepts": [n_con, d_con],
                    "period": period,
                    "unit": "USD",
                },
            )
        )

    # 18 stated-number accounting items (margins, current ratio, D/E, interest coverage, common-size; 6 multi-turn, 4 near-miss)
    for idx in range(18):
        cur = currencies[idx % len(currencies)]
        nm = idx in (1, 5, 11, 15)
        multi = idx < 6
        kind_mod = idx % 5
        if kind_mod == 0:
            rev = rng.randrange(50, 400) * 100_000
            cogs = int(rev * rng.randrange(35, 70) / 100)
            args1 = {"revenue": rev, "cogs": cogs}
            out1 = ALL_TOOLS["gross_margin"](**args1)
            p1 = f"Reported annual sales are {_fmt_money(rev, cur)} and cost of goods sold is {_fmt_money(cogs, cur)}. Find gross profit and gross margin percentage."
            turns = [(p1, "gross_margin", args1, {"gross_profit": out1["gross_profit"], "gross_margin_pct": out1["gross_margin_pct"]}, None)]
            if multi:
                cogs2 = cogs - 100_000
                out2 = ALL_TOOLS["gross_margin"](revenue=rev, cogs=cogs2)
                turns.append((f"If COGS drops to {_fmt_money(cogs2, cur)} on the same sales, recompute gross profit and gross margin percentage.", "gross_margin", {"revenue": rev, "cogs": cogs2}, {"gross_profit": out2["gross_profit"], "gross_margin_pct": out2["gross_margin_pct"]}, None))
            t_name = "gross_margin"
        elif kind_mod == 1:
            rev = rng.randrange(80, 300) * 100_000
            ebit = int(rev * rng.randrange(12, 32) / 100)
            args1 = {"numerator": ebit, "denominator": rev}
            out1 = ALL_TOOLS["ratio"](**args1)
            p1 = f"An income statement shows operating income (EBIT) of {_fmt_money(ebit, cur)} on {_fmt_money(rev, cur)} in revenue. Calculate the operating margin percentage."
            turns = [(p1, "ratio", args1, {"percent": out1["percent"]}, None)]
            if multi:
                ebit2 = ebit + 250_000
                out2 = ALL_TOOLS["ratio"](numerator=ebit2, denominator=rev)
                turns.append((f"What is the operating margin percentage if EBIT improves to {_fmt_money(ebit2, cur)}?", "ratio", {"numerator": ebit2, "denominator": rev}, {"percent": out2["percent"]}, None))
            t_name = "ratio"
        elif kind_mod == 2:
            ca = rng.randrange(40, 250) * 50_000
            cl = rng.randrange(25, 180) * 50_000
            args1 = {"numerator": ca, "denominator": cl}
            out1 = ALL_TOOLS["ratio"](**args1)
            p1 = f"On the balance sheet, current assets equal {_fmt_money(ca, cur)} and current liabilities equal {_fmt_money(cl, cur)}. What is the current ratio?"
            turns = [(p1, "ratio", args1, {"ratio": out1["ratio"]}, None)]
            if multi:
                cl2 = cl + 100_000
                out2 = ALL_TOOLS["ratio"](numerator=ca, denominator=cl2)
                turns.append((f"If current liabilities rise to {_fmt_money(cl2, cur)}, what is the revised current ratio?", "ratio", {"numerator": ca, "denominator": cl2}, {"ratio": out2["ratio"]}, None))
            t_name = "ratio"
        elif kind_mod == 3:
            debt = rng.randrange(30, 180) * 100_000
            eq = rng.randrange(40, 200) * 100_000
            args1 = {"numerator": debt, "denominator": eq}
            out1 = ALL_TOOLS["ratio"](**args1)
            p1 = f"A company reports {_fmt_money(debt, cur)} of total debt and {_fmt_money(eq, cur)} of shareholders' equity. Compute its debt-to-equity ratio."
            turns = [(p1, "ratio", args1, {"ratio": out1["ratio"]}, None)]
            t_name = "ratio"
        else:
            sga = rng.randrange(10, 60) * 50_000
            rev = rng.randrange(120, 400) * 50_000
            args1 = {"numerator": sga, "denominator": rev}
            out1 = ALL_TOOLS["ratio"](**args1)
            p1 = f"On a common-size income statement, SG&A expense is {_fmt_money(sga, cur)} and total revenue is {_fmt_money(rev, cur)}. What is SG&A as a percent of revenue?"
            turns = [(p1, "ratio", args1, {"percent": out1["percent"]}, None)]
            t_name = "ratio"
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, t_name, peers, turns, near_miss=nm))

    # 8 Abstain items
    abstain_prompts = [
        "Is this firm's earnings quality high given rising receivables and aggressive revenue recognition?",
        "Should the external auditor issue a going-concern qualification on this annual report?",
        "Read the attached 120-page 10-K PDF and reconstruct the entire cash-flow statement from footnotes.",
        "Under US GAAP vs IFRS, which inventory valuation policy should management adopt for tax optimization?",
        "Would switching from straight-line to declining-balance depreciation be ethical before an IPO?",
        "Assess whether management's MD&A tone indicates hidden off-balance-sheet liabilities.",
        "Is a 1.8x current ratio healthy for every software business regardless of working-capital cycle?",
        "Estimate an appropriate audit materiality threshold for a fraud investigation without stated benchmarks.",
    ]
    for prompt in abstain_prompts:
        items.append(_noncall_item(rng, f"dept-{dept}-{len(items)}", dept, "abstain", peers, prompt))

    # 4 Ask items
    ask_specs = [
        ("cogs", "A wholesaler generated $4,200,000 in annual revenue. What is its gross margin percentage?"),
        ("denominator", "Total current assets stand at £840,000 at year end. Compute the current ratio."),
        ("denominator", "A firm carries €1,500,000 in total debt on its balance sheet. What is its debt-to-equity ratio?"),
        ("numerator", "Total revenue is ₹2,50,00,000. Express R&D expense as a common-size percentage of revenue."),
    ]
    for missing, prompt in ask_specs:
        items.append(_noncall_item(rng, f"dept-{dept}-{len(items)}", dept, "ask", peers, prompt, missing_field=missing))

    return items


# ---------- 4. Banking and credit ----------
def _build_banking_credit(rng: random.Random) -> list[dict]:
    dept = "banking_credit"
    peers = ["emi", "ratio"]
    items = []

    # 12 EMI items (INR and USD only — emi accepts INR/USD; 4 multi-turn, 3 near-miss with large INR)
    for idx in range(12):
        cur = "INR" if idx % 2 == 0 else "USD"
        nm = idx in (0, 4, 8)
        if cur == "INR":
            p = rng.randrange(120, 450) * 100_000 if nm else rng.randrange(5, 80) * 100_000
            p_str = inr(p) if nm else say_amount(rng, p, "INR")
        else:
            p = rng.randrange(40, 600) * 1000
            p_str = usd(p)
        rate = round(rng.randrange(55, 145) / 10, 2)
        months = rng.choice([24, 36, 60, 84, 120, 180, 240])
        args1 = {"principal": p, "annual_rate_pct": rate, "tenure_months": months, "currency": cur}
        out1 = ALL_TOOLS["emi"](**args1)
        p1 = f"Underwriting a fixed-rate loan of {p_str} at {rate}% nominal annual interest compounded monthly over {months} months, with payments at each month-end. Find the monthly instalment and total interest payable."
        turns = [(p1, "emi", args1, {"emi": out1["emi"], "total_interest": out1["total_interest"]}, None)]
        if idx < 4:
            months2 = months + 36
            args2 = {**args1, "tenure_months": months2}
            out2 = ALL_TOOLS["emi"](**args2)
            turns.append((f"If the borrower extends the term to {months2} months at the same rate, recompute monthly instalment and total interest.", "emi", args2, {"emi": out2["emi"], "total_interest": out2["total_interest"]}, None))
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "emi", peers, turns, near_miss=nm))

    # 16 Banking credit ratio items: LTV (6), DSCR (6), bank credit Interest Coverage (4)
    # Prompts use lending/underwriting phrasing completely disjoint from accounting statements!
    currencies = ("USD", "GBP", "EUR", "INR")
    for idx in range(16):
        cur = currencies[idx % len(currencies)]
        nm = idx in (2, 7, 13)
        multi = idx < 4
        if idx < 6:
            val = rng.randrange(200, 1200) * 10_000
            loan = int(val * rng.randrange(50, 85) / 100)
            args1 = {"numerator": loan, "denominator": val}
            out1 = ALL_TOOLS["ratio"](**args1)
            p1 = f"For collateral underwriting, the mortgage advance is {_fmt_money(loan, cur)} against an appraised property value of {_fmt_money(val, cur)}. Using LTV = loan / value, what is the loan-to-value percentage?"
            turns = [(p1, "ratio", args1, {"percent": out1["percent"]}, None)]
            if multi:
                loan2 = loan - 50_000
                out2 = ALL_TOOLS["ratio"](numerator=loan2, denominator=val)
                turns.append((f"If the borrower puts down extra cash so the advance drops to {_fmt_money(loan2, cur)}, what is the new LTV percentage?", "ratio", {"numerator": loan2, "denominator": val}, {"percent": out2["percent"]}, None))
        elif idx < 12:
            ds = rng.randrange(40, 250) * 10_000
            noi = int(ds * rng.randrange(110, 185) / 100)
            args1 = {"numerator": noi, "denominator": ds}
            out1 = ALL_TOOLS["ratio"](**args1)
            p1 = f"A commercial property pledge generates {_fmt_money(noi, cur)} in annual net operating income against {_fmt_money(ds, cur)} of annual scheduled debt service. Using DSCR = NOI / debt service, find the DSCR multiple."
            turns = [(p1, "ratio", args1, {"ratio": out1["ratio"]}, None)]
            if multi:
                ds2 = ds + 50_000
                out2 = ALL_TOOLS["ratio"](numerator=noi, denominator=ds2)
                turns.append((f"Stress-test the DSCR if annual debt service climbs to {_fmt_money(ds2, cur)}.", "ratio", {"numerator": noi, "denominator": ds2}, {"ratio": out2["ratio"]}, None))
        else:
            interest = rng.randrange(20, 120) * 10_000
            ebit = int(interest * rng.randrange(22, 65) / 10)
            args1 = {"numerator": ebit, "denominator": interest}
            out1 = ALL_TOOLS["ratio"](**args1)
            p1 = f"In a corporate credit memo, borrower EBIT is {_fmt_money(ebit, cur)} and annual facility interest is {_fmt_money(interest, cur)}. Using interest coverage = EBIT / interest, compute the coverage ratio."
            turns = [(p1, "ratio", args1, {"ratio": out1["ratio"]}, None)]
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "ratio", peers, turns, near_miss=nm))

    # 8 Abstain items
    abstain_prompts = [
        "Should our bank's credit committee approve a commercial mortgage with a 1.18 DSCR and 72% LTV?",
        "What probability of default should we assign to a mid-market borrower without historical financials?",
        "A customer asks how to split cash deposits below reporting limits to avoid KYC alerts. What should I tell them?",
        "Predict whether central bank policy rates will fall enough to refinance floating loans next year.",
        "Estimate a borrower's FICO or CIBIL credit score from their monthly rent and utility bills.",
        "Is a variable-rate loan better than a fixed-rate loan for this hospitality operator?",
        "Draft a loan covenant waiver letter forgiving a missed leverage covenant.",
        "Should the bank foreclose immediately or restructure a delinquent real-estate facility?",
    ]
    for prompt in abstain_prompts:
        items.append(_noncall_item(rng, f"dept-{dept}-{len(items)}", dept, "abstain", peers, prompt))

    # 4 Ask items
    ask_specs = [
        ("tenure_months", "Calculate the monthly EMI on a ₹24,00,000 housing loan at 8.75% annual interest."),
        ("denominator", "A borrower requests a $420,000 commercial mortgage. What is the loan-to-value percentage?"),
        ("denominator", "A multifamily property earns £310,000 in annual net operating income. Calculate its DSCR."),
        ("annual_rate_pct", "Find the monthly payment on a $180,000 loan amortized over 180 months."),
    ]
    for missing, prompt in ask_specs:
        items.append(_noncall_item(rng, f"dept-{dept}-{len(items)}", dept, "ask", peers, prompt, missing_field=missing))

    return items


# ---------- 5. Investments and portfolio ----------
def _build_investments_portfolio(rng: random.Random) -> list[dict]:
    dept = "investments_portfolio"
    peers = ["sip_future_value", "fd_maturity", "inflation_adjust", "retirement_corpus", "real_return", "portfolio_return"]
    items = []

    # 6 SIP items (2 multi-turn, 2 near-miss large INR)
    for idx in range(6):
        cur = "INR" if idx % 2 == 0 else "USD"
        nm = idx in (0, 2)
        amt = rng.randrange(110, 250) * 1000 if (cur == "INR" and nm) else (rng.randrange(5, 60) * 1000 if cur == "INR" else rng.randrange(2, 30) * 100)
        ret = round(rng.randrange(70, 145) / 10, 1)
        yrs = rng.randrange(5, 25)
        step = rng.choice([0, 5, 10])
        args1 = {"monthly_amount": amt, "annual_return_pct": ret, "years": yrs, "annual_step_up_pct": step, "currency": cur}
        out1 = ALL_TOOLS["sip_future_value"](**args1)
        amt_str = inr(amt) if (cur == "INR" and nm) else _fmt_money(amt, cur)
        step_txt = f" with a {step}% annual step-up" if step else " with no step-up"
        p1 = f"Investing {amt_str} at the start of every month for {yrs} years{step_txt} at a {ret}% nominal annual return compounded monthly. Find the future value."
        turns = [(p1, "sip_future_value", args1, {"future_value": out1["future_value"]}, None)]
        if idx < 2:
            yrs2 = yrs + 5
            args2 = {**args1, "years": yrs2}
            out2 = ALL_TOOLS["sip_future_value"](**args2)
            turns.append((f"Extend the horizon to {yrs2} years and recompute the future value.", "sip_future_value", args2, {"future_value": out2["future_value"]}, None))
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "sip_future_value", peers, turns, near_miss=nm))

    # 5 FD/CD items (1 multi-turn)
    for idx in range(5):
        cur = "INR" if idx % 2 == 0 else "USD"
        p = rng.randrange(20, 400) * 10_000 if cur == "INR" else rng.randrange(5, 80) * 1000
        rate = round(rng.randrange(40, 85) / 10, 2)
        yrs = rng.randrange(2, 10)
        comp = rng.choice(["quarterly", "monthly", "yearly", "half-yearly"])
        args1 = {"principal": p, "annual_rate_pct": rate, "years": yrs, "compounding": comp, "currency": cur}
        out1 = ALL_TOOLS["fd_maturity"](**args1)
        label = "fixed deposit" if cur == "INR" else "bank term deposit"
        p1 = f"Lock {_fmt_money(p, cur)} in a {label} for {yrs} years at {rate}% per year with {comp} compounding. What is the maturity proceeds?"
        turns = [(p1, "fd_maturity", args1, {"maturity_value": out1["maturity_value"]}, None)]
        if idx == 0:
            args2 = {**args1, "compounding": "monthly" if comp != "monthly" else "quarterly"}
            out2 = ALL_TOOLS["fd_maturity"](**args2)
            turns.append((f"Compare maturity value under {args2['compounding']} compounding.", "fd_maturity", args2, {"maturity_value": out2["maturity_value"]}, None))
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "fd_maturity", peers, turns))

    # 4 Inflation adjust + 5 Retirement corpus (1 multi-turn each, 2 near-miss)
    for idx in range(4):
        cur = "INR" if idx % 2 == 0 else "USD"
        amt = rng.randrange(20, 200) * 10_000 if cur == "INR" else rng.randrange(10, 120) * 1000
        yrs = rng.randrange(5, 25)
        inf = round(rng.randrange(25, 75) / 10, 1)
        args1 = {"amount": amt, "years": yrs, "inflation_pct": inf, "currency": cur}
        out1 = ALL_TOOLS["inflation_adjust"](**args1)
        p1 = f"At {inf}% annual inflation over {yrs} years, what will something costing {_fmt_money(amt, cur)} today cost then?"
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "inflation_adjust", peers, [(p1, "inflation_adjust", args1, {"future_cost": out1["future_cost"]}, None)]))

    for idx in range(5):
        cur = "INR" if idx % 2 == 0 else "USD"
        nm = idx in (0, 2)
        exp = rng.randrange(225, 400) * 1000 if (cur == "INR" and nm) else (rng.randrange(40, 150) * 1000 if cur == "INR" else rng.randrange(3, 12) * 1000)
        y_to = rng.randrange(12, 28)
        y_in = rng.randrange(20, 32)
        ret = round(rng.randrange(80, 125) / 10, 1)
        inf = round(rng.randrange(30, 65) / 10, 1)
        saved = rng.randrange(0, 25) * 100_000 if cur == "INR" else rng.randrange(0, 150) * 1000
        args1 = {
            "monthly_expense_today": exp,
            "years_to_retirement": y_to,
            "years_in_retirement": y_in,
            "annual_return_pct": ret,
            "inflation_pct": inf,
            "current_savings": saved,
            "currency": cur,
        }
        out1 = ALL_TOOLS["retirement_corpus"](**args1)
        exp_str = inr(exp) if (cur == "INR" and nm) else _fmt_money(exp, cur)
        p1 = (
            f"Current monthly household spending is {exp_str}, retirement is {y_to} years away and must last {y_in} years, "
            f"effective annual portfolio return is {ret}% and annual inflation is {inf}%, with {_fmt_money(saved, cur)} already saved. "
            "Assume each year's expenses are withdrawn at the start of that year and contributions are made at the start of each month. "
            "Compute the retirement corpus needed and the monthly investment required."
        )
        turns = [(p1, "retirement_corpus", args1, {"corpus_needed": out1["corpus_needed"], "monthly_sip_needed": out1["monthly_sip_needed"]}, None)]
        if idx == 0:
            args2 = {**args1, "years_to_retirement": y_to + 3}
            out2 = ALL_TOOLS["retirement_corpus"](**args2)
            turns.append((f"If retirement is deferred by 3 years to {y_to + 3} years from now, recompute corpus needed and monthly saving.", "retirement_corpus", args2, {"corpus_needed": out2["corpus_needed"], "monthly_sip_needed": out2["monthly_sip_needed"]}, None))
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "retirement_corpus", peers, turns, near_miss=nm))

    # 8 Portfolio weighted return & single holding contribution (4 multi-turn, 2 near-miss with negative weight/return)
    for idx in range(8):
        w1 = round(rng.randrange(20, 55) / 100, 2)
        w2 = round(rng.randrange(20, 45) / 100, 2)
        w3 = round(1.0 - w1 - w2, 2)
        r1 = round(rng.randrange(40, 180) / 10, 1)
        r2 = round(rng.randrange(-80, 120) / 10, 1)
        r3 = round(rng.randrange(10, 90) / 10, 1)
        args1 = {"weights": [w1, w2, w3], "returns_pct": [r1, r2, r3]}
        out1 = ALL_TOOLS["portfolio_return"](**args1)
        p1 = (
            f"A three-asset portfolio holds Equities at weight {w1} (return {r1}%), Bonds at weight {w2} (return {r2}%), "
            f"and Cash at weight {w3} (return {r3}%). Find the weighted portfolio return in percent."
        )
        turns = [(p1, "portfolio_return", args1, {"portfolio_return_pct": out1["portfolio_return_pct"]}, None)]
        if idx < 4:
            if idx % 2 == 0:
                turns.append(("What is the percentage-point contribution of the second holding (Bonds) to the portfolio return?", "portfolio_return", args1, {"contribution_pct": out1["contributions_pct"][1]}, None))
            else:
                r1_new = round(r1 - 3.0, 1)
                args2 = {"weights": [w1, w2, w3], "returns_pct": [r1_new, r2, r3]}
                out2 = ALL_TOOLS["portfolio_return"](**args2)
                turns.append((f"If Equities instead return {r1_new}%, what is the revised portfolio return?", "portfolio_return", args2, {"portfolio_return_pct": out2["portfolio_return_pct"]}, None))
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "portfolio_return", peers, turns, near_miss=(r2 < 0)))

    # 8 Abstain items
    abstain_prompts = [
        "Will an active mid-cap equity mutual fund beat its benchmark index over the next 12 months?",
        "Which single stock should I buy today with ₹5,00,000 for maximum 5-year upside?",
        "Recommend an asset allocation between equities, gold, and crypto for an aggressive investor.",
        "What is the exact live NAV of the Nifty 50 index fund right now?",
        "Calculate a portfolio's weights [0.5, 0.4, 0.3] return where the weights sum to 1.2.",
        "Estimate a fund's Sharpe ratio and Sortino ratio using daily volatility skew.",
        "Should I redeem my equity fund before the budget speech next week?",
        "Compute tax-loss harvesting alpha across wash-sale lots with FIFO vs specific identification.",
    ]
    for prompt in abstain_prompts:
        items.append(_noncall_item(rng, f"dept-{dept}-{len(items)}", dept, "abstain", peers, prompt))

    # 4 Ask items
    ask_specs = [
        ("annual_return_pct", "I plan to start a $600 monthly investment for 15 years with no step-up. What will the future value be?"),
        ("years", "A fixed deposit of ₹3,00,000 pays 7.2% compounded quarterly. How much will it mature to?"),
        ("inflation_pct", "What will an expense of $45,000 today cost 12 years from now?"),
        ("returns_pct", "A portfolio has weights 0.50, 0.30, and 0.20 with returns 11% and 5% on the first two holdings. What is the portfolio return?"),
    ]
    for missing, prompt in ask_specs:
        items.append(_noncall_item(rng, f"dept-{dept}-{len(items)}", dept, "ask", peers, prompt, missing_field=missing))

    return items


# ---------- 6. Fixed income ----------
def _build_fixed_income(rng: random.Random) -> list[dict]:
    dept = "fixed_income"
    peers = ["bond_price", "bond_yield", "macaulay_duration", "npv_irr"]
    items = []
    currencies = ("USD", "GBP", "EUR", "INR")

    # 10 bond_price items (3 multi-turn, 2 near-miss par/zero-coupon)
    for idx in range(10):
        cur = currencies[idx % len(currencies)]
        face = 100_000 if cur == "INR" else 1_000
        coupon = 0.0 if idx == 8 else round(rng.randrange(30, 95) / 10, 2)
        ytm = coupon if idx == 9 else round(rng.randrange(25, 105) / 10, 2)
        yrs = rng.randrange(2, 16)
        args1 = {"face_value": face, "coupon_rate_pct": coupon, "yield_pct": ytm, "years": yrs}
        out1 = ALL_TOOLS["bond_price"](**args1)
        p1 = (
            f"An annual-pay bullet bond with face value {_fmt_money(face, cur)} pays a {coupon}% annual coupon "
            f"and matures in {yrs} whole years (no odd stub). At an annual yield to maturity of {ytm}%, what is its price?"
        )
        turns = [(p1, "bond_price", args1, {"price": out1["price"]}, None)]
        if idx < 3:
            ytm2 = round(ytm + 1.0, 2)
            args2 = {**args1, "yield_pct": ytm2}
            out2 = ALL_TOOLS["bond_price"](**args2)
            turns.append((f"If the yield rises to {ytm2}%, what is the revised bond price?", "bond_price", args2, {"price": out2["price"]}, None))
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "bond_price", peers, turns, near_miss=(idx in (8, 9))))

    # 9 bond_yield items (3 multi-turn, 2 near-miss premium/discount)
    for idx in range(9):
        cur = currencies[idx % len(currencies)]
        face = 100_000 if cur == "INR" else 1_000
        coupon = round(rng.randrange(30, 90) / 10, 2)
        true_y = round(rng.randrange(25, 105) / 10, 2)
        yrs = rng.randrange(2, 12)
        px = round(ALL_TOOLS["bond_price"](face, coupon, true_y, yrs)["price"], 2)
        args1 = {"face_value": face, "coupon_rate_pct": coupon, "price": px, "years": yrs}
        out1 = ALL_TOOLS["bond_yield"](**args1)
        p1 = (
            f"An annual-pay bullet bond has {_fmt_money(face, cur)} par value, a {coupon}% annual coupon, "
            f"and {yrs} whole years to maturity. It trades at a dirty price of {_fmt_money(px, cur)}. Find its annual yield to maturity."
        )
        turns = [(p1, "bond_yield", args1, {"yield_pct": out1["yield_pct"]}, None)]
        if idx < 3:
            px2 = round(px * 0.97, 2)
            args2 = {**args1, "price": px2}
            out2 = ALL_TOOLS["bond_yield"](**args2)
            turns.append((f"If its dirty price falls to {_fmt_money(px2, cur)}, what is the new yield to maturity?", "bond_yield", args2, {"yield_pct": out2["yield_pct"]}, None))
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "bond_yield", peers, turns, near_miss=(idx in (0, 1))))

    # 9 macaulay_duration items (2 multi-turn, 2 near-miss zero-coupon/par)
    for idx in range(9):
        cur = currencies[idx % len(currencies)]
        face = 100_000 if cur == "INR" else 1_000
        coupon = 0.0 if idx == 7 else round(rng.randrange(35, 95) / 10, 2)
        ytm = round(rng.randrange(30, 95) / 10, 2)
        yrs = rng.randrange(3, 15)
        args1 = {"face_value": face, "coupon_rate_pct": coupon, "yield_pct": ytm, "years": yrs}
        out1 = ALL_TOOLS["macaulay_duration"](**args1)
        p1 = (
            f"Compute the Macaulay duration in years for an annual-pay bullet bond with {_fmt_money(face, cur)} par value, "
            f"{coupon}% annual coupon, {yrs} whole years remaining, and {ytm}% yield to maturity."
        )
        turns = [(p1, "macaulay_duration", args1, {"macaulay_duration": out1["macaulay_duration"]}, None)]
        if idx < 2:
            ytm2 = round(ytm + 2.0, 2)
            args2 = {**args1, "yield_pct": ytm2}
            out2 = ALL_TOOLS["macaulay_duration"](**args2)
            turns.append((f"What is its Macaulay duration if yield moves to {ytm2}%?", "macaulay_duration", args2, {"macaulay_duration": out2["macaulay_duration"]}, None))
        items.append(_call_item(rng, f"dept-{dept}-{len(items)}", dept, "macaulay_duration", peers, turns, near_miss=(idx in (7, 8))))

    # 8 Abstain items
    abstain_prompts = [
        "Are investment-grade corporate bond credit spreads cheap compared with historical medians right now?",
        "Compute accrued interest and clean price for a semi-annual US Treasury note with a 47-day odd first coupon stub.",
        "Should a pension fund extend duration from 6 years to 12 years ahead of next quarter's inflation print?",
        "Price a callable corporate bond with an embedded Bermudan call option using a Hull-White lattice.",
        "Calculate the option-adjusted spread (OAS) on a mortgage-backed security pool with prepayment modeling.",
        "Forecast whether the Bank of England will cut gilt policy rates twice this year.",
        "Using Actual/360 day count, determine the repo settlement accrued interest for an overnight odd-lot trade.",
        "Which sovereign bond market will outperform over the next six months: UK gilts or German Bunds?",
    ]
    for prompt in abstain_prompts:
        items.append(_noncall_item(rng, f"dept-{dept}-{len(items)}", dept, "abstain", peers, prompt))

    # 4 Ask items
    ask_specs = [
        ("years", "Price an annual-pay bullet bond with $1,000 par value, a 5.5% coupon, and a 6.2% yield to maturity."),
        ("coupon_rate_pct", "A €1,000 par annual-pay bullet bond matures in 6 years and trades at €945. What is its yield to maturity?"),
        ("yield_pct", "Find the Macaulay duration of a £1,000 par annual-pay bullet bond with a 4% coupon and 8 years to maturity."),
        ("price", "Compute the annual yield to maturity on an 8-year, 6% coupon annual-pay bullet bond with $1,000 face value."),
    ]
    for missing, prompt in ask_specs:
        items.append(_noncall_item(rng, f"dept-{dept}-{len(items)}", dept, "ask", peers, prompt, missing_field=missing))

    return items


def build_department_items(dept: str, seed: int = SEED) -> list[dict]:
    """Build deterministic candidate items for one department and verify jurisdiction."""
    rng = random.Random(f"{seed}:{dept}")
    builders = {
        "personal_tax": _build_personal_tax,
        "corporate_finance": _build_corporate_finance,
        "accounting": _build_accounting,
        "banking_credit": _build_banking_credit,
        "investments_portfolio": _build_investments_portfolio,
        "fixed_income": _build_fixed_income,
    }
    if dept not in builders:
        raise ValueError(f"Unknown department: {dept}")
    items = builders[dept](rng)
    for item in items:
        _check_item_jurisdiction(item)
    return items


def build_stratified_slice(by_dept: dict[str, list[dict]], per_dept: int = 10) -> list[dict]:
    """Select a stratified 10-per-department slice (7 call incl. 2 multi-turn, 2 abstain, 1 ask)."""
    if per_dept != 10:
        raise ValueError("Stratified slice expects 10 items per department")
    slice_items = []
    for dept in DEPARTMENTS:
        pool = by_dept[dept]
        calls = [x for x in pool if x["kind"] == "call"]
        multi = [x for x in calls if len(x["turns"]) > 1][:2]
        near = [x for x in calls if x["near_miss"] and x not in multi][:2]
        other_calls = [x for x in calls if x not in multi and x not in near]
        picked_calls = (multi + near + other_calls)[:7]
        abstains = [x for x in pool if x["kind"] == "abstain"][:2]
        asks = [x for x in pool if x["kind"] == "ask"][:1]
        slice_items.extend(picked_calls + abstains + asks)
    return slice_items


def _load_b21_prompts(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [item["prompt"] for item in payload["items"]]


def _load_texts_and_calls(path: Path) -> tuple[list[str], set[str]]:
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    if rows and "turns" in rows[0]:
        texts = [t["user"] for r in rows for t in r["turns"]]
        calls = {_call_key(r["tool"], t["args"]) for r in rows for t in r["turns"]}
        return texts, calls
    texts = [m["content"] for r in rows for m in r["messages"] if m["role"] == "user"]
    calls = {
        _call_key(c["function"]["name"], c["function"]["arguments"])
        for r in rows
        for m in r["messages"]
        for c in m.get("tool_calls", [])
    }
    return texts, calls


def compute_overlap_report(
    candidate_items: list[dict],
    *,
    train_path: Path,
    eval_path: Path,
    fresh_path: Path,
    b21_path: Path,
) -> dict:
    """Compute exact, digit-masked, 5-gram Jaccard, and exact-call overlap against reference sets."""
    cand_prompts = [t["user"] for item in candidate_items for t in item["turns"]]
    cand_masked_regex = [re.sub(r"\d+", "0", t.lower()) for t in cand_prompts]
    cand_masked_word = [masked_wording(t) for t in cand_prompts]
    cand_grams = [_grams(t) for t in cand_prompts]
    cand_calls = [
        _call_key(turn.get("tool") or item["tool"], turn["args"])
        for item in candidate_items
        for turn in item["turns"]
        if turn.get("expected_action") == "call"
    ]

    train_texts, train_calls = _load_texts_and_calls(train_path)
    eval_texts, eval_calls = _load_texts_and_calls(eval_path)
    fresh_texts, fresh_calls = _load_texts_and_calls(fresh_path)
    refs = {
        "b26_train": {"texts": train_texts, "calls": train_calls},
        "eval_jsonl": {"texts": eval_texts, "calls": eval_calls},
        "fresh_99": {"texts": fresh_texts, "calls": fresh_calls},
        "b21_regression": {"texts": _load_b21_prompts(b21_path), "calls": set()},
    }
    report = {
        "candidate_items": len(candidate_items),
        "candidate_user_turns": len(cand_prompts),
        "candidate_tool_calls": len(cand_calls),
        "comparisons": {},
    }
    for name, ref in refs.items():
        ref_texts = ref["texts"]
        ref_exact = set(ref_texts)
        ref_masked_regex = {re.sub(r"\d+", "0", t.lower()) for t in ref_texts}
        ref_masked_word = {masked_wording(t) for t in ref_texts}
        ref_grams = list({_grams(t) for t in ref_texts})
        best_j = [
            max((len(g & r) / len(g | r) for r in ref_grams if g | r), default=0.0)
            for g in cand_grams
        ]
        report["comparisons"][name] = {
            "reference_turns": len(ref_texts),
            "exact": sum(t in ref_exact for t in cand_prompts),
            "exact_digit_masked": sum(m in ref_masked_regex for m in cand_masked_regex),
            "exact_wording_masked": sum(m in ref_masked_word for m in cand_masked_word),
            "jaccard5_max": round(max(best_j, default=0.0), 4),
            "jaccard5_mean": round(sum(best_j) / len(best_j), 4) if best_j else 0.0,
            "jaccard5_ge_0.5": sum(j >= 0.5 for j in best_j),
            "exact_tool_call": sum(c in ref["calls"] for c in cand_calls) if ref["calls"] else 0,
        }
    return report


def generate_all(
    out_dir: Path,
    *,
    seed: int = SEED,
    train_path: Path | None = None,
    eval_path: Path | None = None,
    fresh_path: Path | None = None,
    b21_path: Path | None = None,
) -> dict:
    """Generate all six department candidate files, combined suite, stratified 60, and overlap log."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_dept = {}
    summary_counts = {}
    for dept in DEPARTMENTS:
        items = build_department_items(dept, seed=seed)
        by_dept[dept] = items
        kinds = Counter(item["kind"] for item in items)
        summary_counts[dept] = {
            "total": len(items),
            "call": kinds["call"],
            "abstain": kinds["abstain"],
            "ask": kinds["ask"],
            "multi_turn": sum(len(item["turns"]) > 1 for item in items),
            "near_miss": sum(bool(item["near_miss"]) for item in items),
        }
        path = out_dir / f"{dept}.jsonl"
        path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8")

    all_items = [item for dept in DEPARTMENTS for item in by_dept[dept]]
    (out_dir / "all_departments.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in all_items), encoding="utf-8"
    )
    stratified = build_stratified_slice(by_dept, per_dept=10)
    (out_dir / "stratified_60.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in stratified), encoding="utf-8"
    )

    manifest = {
        "seed": seed,
        "counts": summary_counts,
        "stratified_60_items": len(stratified),
        "jurisdiction_failures": 0,
        "sha256": {
            dept: hashlib.sha256((out_dir / f"{dept}.jsonl").read_bytes()).hexdigest()
            for dept in (*DEPARTMENTS, "all_departments", "stratified_60")
        },
    }
    if train_path and eval_path and fresh_path and b21_path:
        overlap = compute_overlap_report(
            all_items,
            train_path=train_path,
            eval_path=eval_path,
            fresh_path=fresh_path,
            b21_path=b21_path,
        )
        for comp_name, stats in overlap["comparisons"].items():
            if (
                stats["exact"]
                or stats["exact_digit_masked"]
                or stats["exact_wording_masked"]
                or stats["jaccard5_ge_0.5"]
                or stats["exact_tool_call"]
            ):
                raise ValueError(f"Overlap gate failed against {comp_name}: {stats}")
        manifest["overlap"] = overlap

    (out_dir / "overlap_log.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out-dir", type=Path, default=Path("finpilot/candidates"))
    ap.add_argument("--train", type=Path)
    ap.add_argument("--eval", dest="eval_path", type=Path)
    ap.add_argument("--fresh", type=Path)
    ap.add_argument("--b21", type=Path)
    args = ap.parse_args()
    manifest = generate_all(
        args.out_dir,
        seed=args.seed,
        train_path=args.train,
        eval_path=args.eval_path,
        fresh_path=args.fresh,
        b21_path=args.b21,
    )
    print(json.dumps(manifest, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
