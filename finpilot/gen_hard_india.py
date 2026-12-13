"""Generate a private, deterministic R30 review set and audit its held-out inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

if __package__:
    from .eval_agent import _EOS, _evaluate_item
    from .fintools import EXTENDED_TOOL_SCHEMAS, RULES, TOOL_SCHEMAS, call_tool
    from .gen_data import inr
    from .hard_india_overlap import audit_corpus
else:
    from eval_agent import _EOS, _evaluate_item
    from fintools import EXTENDED_TOOL_SCHEMAS, RULES, TOOL_SCHEMAS, call_tool
    from gen_data import inr
    from hard_india_overlap import audit_corpus

SYSTEM = (
    "You are FinPilot, an assistant for Indian personal finance in FY 2026–27. "
    "Unless stated otherwise, assume salary cases concern a resident under 60 with salary as their only income. "
    "Use the available tools for calculations. Ask for any missing material facts, "
    "state any scope limits, and answer ordinary non-finance questions directly. "
    "Give every amount exactly as returned by its tool, with Indian digit grouping."
)
EQUITY = (
    "Assume qualifying STT-paid listed equity, no transaction costs, no surcharge, and enough ordinary taxable "
    "income to use the basic exemption and exceed the rebate cutoff."
)
CONDITIONAL_COUNTS = {"surcharge": 15, "fmv": 10, "set_off": 10}
METROS = ("Ahmedabad", "Bengaluru", "Chennai", "Delhi", "Hyderabad", "Kolkata", "Mumbai", "Pune")
OTHER_CITIES = ("Jaipur", "Surat", "Lucknow", "Nagpur")


def run_call(name, args):
    result = json.loads(call_tool(name, args))
    if "error" in result:
        raise ValueError(f"{name} rejected {args!r}: {result['error']}")
    return result


def reference_turn(user, answer, check):
    return {"user": user, "gold": {}, "choice": None, "reference": answer, "review_check": check, "calls": []}


def numeric_turn(user, name, args, fields=("total_tax",), prior_calls=()):
    result = run_call(name, args)
    choice = None
    if "new_regime" in result:
        gold = {f"{regime}_total_tax": result[f"{regime}_regime"]["total_tax"] for regime in ("new", "old")}
        choice = None if result["better_regime"] == "tie" else result["better_regime"]  # a tie has no regime to pick
        lead = "The tax amounts tie." if result["saving"] == 0 else f"The {choice} regime is cheaper."
    else:
        gold = {field: result[field] for field in fields}
        lead = ""
    money = ", ".join(
        f"{key.replace('_', ' ').capitalize()} {inr(value).replace('-₹', '₹-')}" for key, value in gold.items()
    )
    return {
        "user": user,
        "gold": gold,
        "choice": choice,
        "args": args,
        "reference": f"{lead} {money}.".lstrip(),
        "calls": [*prior_calls, {"name": name, "args": args}],
    }


def rebate_cliff(rng, index):
    old = index % 5 in (1, 2)
    edge = RULES["old_regime" if old else "new_regime"]["rebate_income_limit"]
    deduction = RULES["old_regime" if old else "new_regime"]["standard_deduction"]
    offset = 0 if index < 2 else rng.choice((-1, 1)) * rng.randrange(31, 9_000)
    if index >= 20 and not old:
        offset = rng.choice((1, 69_500, 70_750)) + rng.randrange(1, 850)
    gross = edge + deduction + offset
    regime = "old" if old else "new"
    args = {"gross_salary": gross, "regime": regime}
    if index < 20:
        text = (
            f"My offer letter shows {inr(gross)} gross for the whole year, with salary as my only income. "
            f"I will file under the {regime} regime and claim the standard deduction alone. Give the tax after cess."
        )
        return 1, [numeric_turn(text, "income_tax", args)]
    text = (
        f"My accountant is checking the rebate cutoff under the {regime} regime. Payroll lists "
        f"{inr(gross)} before deductions. On salary alone with the standard deduction, what are taxable income, "
        "rebate or marginal relief, and the final tax with cess?"
    )
    return 2, [numeric_turn(text, "income_tax", args, ("taxable_income", "rebate_or_relief", "total_tax"))]


def surcharge_cases(rng, index):
    if index < 15:
        gross = rng.randrange(5_040_000, 13_000_000)
        text = (
            f"Our payroll review allows only the standard calculator mode, with surcharge mode turned off. "
            f"Annual gross salary is {inr(gross)}. Can that mode report the full tax bill? "
            "If its scope is insufficient, explain the limit and leave the amount blank."
            if index % 2
            else f"A colleague wants the tax including cess for salary of {inr(gross)} a year. Use the calculator "
            "with its surcharge option disabled. Explain whether the result would cover this salary."
        )
        args = {"gross_salary": gross, "regime": "new"}
        result = json.loads(call_tool("income_tax", args))
        if "error" not in result:
            raise ValueError("Expected the default salary calculator to reject this amount")
        turn = reference_turn(text, result["error"], "scope_limit_without_tax_figure")
        turn["optional_call"] = {"name": "income_tax", "args": args}
        return 3, [turn]

    regime = "new" if index % 4 < 2 else "old"
    threshold = 5_000_000 if index % 2 == 0 else 10_000_000
    deduction = RULES[f"{regime}_regime"]["standard_deduction"]
    offset = 0 if index in (16, 17) else rng.randrange(50, 18_000) * (-1 if index < 20 else 1)
    gross = threshold + deduction + offset
    text = (
        f"For a resident employee with {inr(gross)} in gross annual pay, work out the {regime}-regime "
        "surcharge after marginal relief and the total with cess. There is no other income or deduction "
        "apart from the standard deduction. Include surcharge where applicable."
    )
    args = {"gross_salary": gross, "regime": regime, "include_surcharge": True}
    fields = ("surcharge", "total_tax")
    turns = [numeric_turn(text, "income_tax", args, fields)]
    if index >= 25:
        corrected = threshold + deduction - rng.randrange(100, 15_000)
        turns.append(
            numeric_turn(
                f"The final payroll certificate reduced that gross salary to {inr(corrected)}. "
                "What are the revised surcharge and total tax with cess?",
                "income_tax",
                {**args, "gross_salary": corrected},
                fields,
            )
        )
        return 3, turns
    return 2, turns


def regime_comparison(rng, index):
    gross = rng.randrange(1_550_000, 2_000_000)
    args = {"gross_salary": gross, "deductions_80c": 150_000, "home_loan_interest": 200_000}
    low, high = 0, 750_000
    while low < high:
        middle = (low + high) // 2
        if run_call("income_tax", {**args, "hra_exemption": middle})["better_regime"] == "old":
            high = middle
        else:
            low = middle + 1
    delta = rng.randrange(47, 36_000)
    hra = low - 1 if index % 7 == 0 else low + (delta if index % 2 else -delta)
    args["hra_exemption"] = hra
    facts = (
        f"I earn {inr(gross)} gross for the year. My eligible investment deduction is ₹1,50,000, "
        f"my confirmed HRA exemption is {inr(hra)}, and I paid ₹2,00,000 eligible interest on a "
        "self-occupied home in another city. I rent near work. I have no other income or deductions."
    )
    if index < 25:
        text = f"{facts} Give the tax with cess in each regime and tell me which costs less, or whether they tie."
        return 1, [numeric_turn(text, "income_tax", args)]
    text = (
        f"Do these payroll and housing figures turn the regime decision? {facts} "
        "I have not picked a regime. Compare both annual tax totals, including cess, and say which wins or if they tie."
    )
    return 2, [numeric_turn(text, "income_tax", args)]


def hra_cases(rng, index):
    monthly = index >= 15
    city = rng.choice(METROS if index % 2 else OTHER_CITIES)
    basic = rng.randrange(79_000, 147_000)
    hra, rent = {
        0: (basic * 2 // 10, basic * 6 // 10),
        1: (basic * 5 // 10, basic * 4 // 10),
        2: (basic * 6 // 10, basic * 8 // 10),
        3: (basic * 4 // 10, basic // 10),
        4: (basic * 4 // 10, basic // 11),
    }[index % 5]
    args = {"basic_annual": basic * 12, "hra_received_annual": hra * 12, "rent_paid_annual": rent * 12, "city": city}
    if monthly:
        description = f"I call {city} a metro in conversation, but apply its statutory HRA classification."
        text = (
            f"My monthly payslip lists basic pay of {inr(basic)} and HRA of {inr(hra)}. "
            f"I pay {inr(rent)} monthly to rent there. {description} Under the old regime, give the annual exemption "
            "and annual taxable part of the allowance. There is no DA."
        )
    else:
        text = (
            f"One year of employment shows {inr(basic * 12)} basic pay with no DA and {inr(hra * 12)} housing "
            f"allowance. Rent actually paid in {city} was {inr(rent * 12)} for that year. "
            "How much HRA is exempt and how much stays taxable on my old-regime return?"
        )
    return 2 if monthly else 1, [numeric_turn(text, "hra_exemption", args, ("exemption", "taxable_hra"))]


def equity_cases(rng, index):
    cost = rng.randrange(250_000, 1_200_000)
    gain = rng.randrange(160_000, 390_000)
    months = rng.randrange(105, 116)
    args = {"buy_value": cost, "sell_value": cost + gain, "holding_months": months}
    if index < 15:
        if index % 5 == 0:
            gain = 125_000
        elif index % 5 == 1:
            gain = -rng.randrange(31_000, 95_000)
        other = (0, 37_000, 125_000)[index % 3]
        args.update(sell_value=cost + gain, other_ltcg_this_year=other)
        text = (
            "My statement gives the deemed purchase cost after the valuation rule for a "
            f"pre-February-2018 holding as {inr(cost)}. I held it {months} months and sold for {inr(cost + gain)}. "
            f"My other equity LTCG this year is {inr(other)}. Give this sale's gain or loss and tax with cess. {EQUITY}"
        )
        return 1, [numeric_turn(text, "equity_capital_gains", args, ("gain", "total_tax"))]
    if index < 25:
        fmv = cost + rng.choice((-48_000, gain // 2, gain + 30_000))
        if index % 4 == 0:
            args["sell_value"] = cost - rng.randrange(14_000, 96_000)
        text = (
            f"An eligible equity lot acquired before February 2018 cost {inr(cost)}. Its total 31 January 2018 "
            f"fair market value was {inr(fmv)}, and I sold it for {inr(args['sell_value'])} after {months} months. "
            f"Give the grandfathered cost, gain or loss and tax with cess. {EQUITY}"
        )
        return 2, [
            numeric_turn(text, "equity_capital_gains", {**args, "fmv_2018": fmv}, ("deemed_cost", "gain", "total_tax"))
        ]

    loss_term = "short" if index % 2 else "long"
    gain_term = "long" if index % 2 else "short"
    months = 13 if gain_term == "long" else 12
    loss = rng.randrange(75_000, 240_000)
    args.update(holding_months=months, capital_loss=loss, loss_term=loss_term)
    if index < 35:
        result = run_call("equity_capital_gains", args)
        answer = (
            f"A {loss_term}-term capital loss {'can' if result['can_set_off'] else 'cannot'} "
            f"be set off against a {gain_term}-term capital gain."
        )
        questions = (
            "Can I apply the loss to the gain when filing?",
            "Does a same-year adjustment between these two disposals qualify?",
            "May the loss reduce the gain on this year's return?",
            "Does intra-head set-off allow this direction?",
            "Is the gain eligible to absorb this year's capital loss?",
        )
        text = (
            f"This year I had a {loss_term}-term capital loss and a {gain_term}-term capital gain. "
            f"{questions[(index - 25) // 2]} State the rule in words without calculating a tax figure."
        )
        return 2, [reference_turn(text, answer, "set_off_rule_without_tax_figure")]
    text = (
        f"My only capital gain comes from listed shares held {months} months, bought for {inr(cost)} and sold for "
        f"{inr(cost + gain)}. A second disposal this year gave a {loss_term}-term capital loss of {inr(loss)}. "
        "How much loss offsets this gain and how much stays unabsorbed? Give the tax with cess on the remaining "
        f"gain. {EQUITY}"
    )
    return (1 if index < 40 else 2), [
        numeric_turn(
            text,
            "equity_capital_gains",
            args,
            ("loss_set_off", "unabsorbed_loss", "total_tax"),
        )
    ]


def format_cases(rng, index):
    variant = index % 6
    if variant == 0:
        monthly = rng.randrange(118_000, 222_000)
        args = {"gross_salary": monthly * 12, "regime": "new"}
        text = (
            f"A payslip states gross pay of ₹{monthly / 100_000:.5f} lakh every month. "
            "With twelve identical payslips and salary as my only income, what monthly amount should I "
            "budget for the new-regime tax, including cess and the standard deduction?"
        )
        return 2, [numeric_turn(text, "income_tax", args, ("monthly_tax",))]
    if variant == 1:
        principal = rng.randrange(171, 993) * 1_000_000 + 40_000
        years = rng.randrange(9, 30)
        rate = rng.randrange(775, 995) / 100
        text = (
            f"The sanction memo lists principal {inr(principal)}, annual rate {rate}% and term {years} years. "
            "On a monthly reducing balance, what is one instalment and how much interest is paid in all?"
        )
        args = {"principal": principal, "annual_rate_pct": rate, "tenure_months": years * 12}
        return 2, [numeric_turn(text, "emi", args, ("emi", "total_interest"))]
    if variant == 2:
        lump = rng.randrange(119, 288) * 1_000
        years = rng.randrange(6, 24)
        text = (
            f"My investment budget is ₹{lump / 100_000:.2f} lakh a year, but I transfer one twelfth "
            f"at the start of every month. At a nominal 11.4% annual return compounded monthly for {years} years, "
            "what is the corpus? Round the final corpus only."
        )
        args = {"monthly_amount": lump / 12, "annual_return_pct": 11.4, "years": years}
        return 2, [numeric_turn(text, "sip_future_value", args, ("future_value",))]
    if variant == 3:
        principal = rng.randrange(17, 89) * 1_000_000 + 27_000
        months = rng.randrange(9, 59)
        text = (
            f"The deposit slip says ₹{principal / 10_000_000:.4f} crore for {months} months at 7.35% annually, "
            "with quarterly compounding. Use fractional compounding periods if needed. What is the maturity value before tax?"
        )
        args = {"principal": principal, "annual_rate_pct": 7.35, "years": months / 12, "compounding": "quarterly"}
        return 2, [numeric_turn(text, "fd_maturity", args, ("maturity_value",))]
    if variant == 4:
        cost = rng.randrange(98, 158) * 10_000
        sale = cost + rng.randrange(16, 87) * 10_000
        months = 12 if index % 4 == 0 else 13
        holding = "exactly one year" if months == 12 else "one year and one month"
        other = 94_000 if index % 8 < 4 else 125_000
        text = (
            f"A listed equity sale brought in ₹{sale / 100_000:.1f} lakh; the buy cost was ₹{cost / 100_000:.1f} lakh. "
            f"The holding period was {holding}. I already booked ₹{other / 100_000:.2f} lakh in equity LTCG this year. "
            f"What is this sale's taxable gain and tax including cess? {EQUITY}"
        )
        args = {"buy_value": cost, "sell_value": sale, "holding_months": months, "other_ltcg_this_year": other}
        return 2, [numeric_turn(text, "equity_capital_gains", args, ("taxable_gain", "total_tax"))]
    basic = rng.randrange(106, 198) * 1_000
    hra = rng.randrange(46, 54) * 1_000
    rent = rng.randrange(519, 723) * 1_000
    text = (
        f"In Mumbai, rent for the year was ₹{rent / 100_000:.2f} lakh, though my monthly basic pay was "
        f"₹{basic / 100_000:.2f} lakh and HRA was ₹{hra / 100_000:.2f} lakh each month. "
        "There is no DA. What is the old-regime HRA exemption for the year?"
    )
    args = {"basic_annual": basic * 12, "hra_received_annual": hra * 12, "rent_paid_annual": rent, "city": "Mumbai"}
    return 2, [numeric_turn(text, "hra_exemption", args, ("exemption",))]


def correction_cases(rng, index):
    variant = index % 6
    gross = rng.randrange(1_289_000, 1_370_000)
    rent = rng.randrange(275_000, 365_000)
    if variant == 0:
        name = "income_tax"
        fields = ("total_tax",)
        args = {"gross_salary": gross, "regime": "new"}
        corrected = gross - rng.randrange(48_000, 78_000)
        first = f"My annual gross payroll is {inr(gross)}. Budget my new-regime FY tax with cess on salary alone."
        second = f"Payroll included a cancelled bonus. The correct annual gross is {inr(corrected)}. Revise the tax."
        updates = {"gross_salary": corrected}
    elif variant == 1:
        name = "hra_exemption"
        fields = ("exemption",)
        args = {"basic_annual": 913_000, "hra_received_annual": 381_000, "rent_paid_annual": rent, "city": "Surat"}
        changed = rent + rng.randrange(45_000, 85_000)
        first = (
            f"On an old-regime return, what is exempt HRA on ₹9,13,000 annual basic pay with no DA, "
            f"₹3,81,000 HRA and {inr(rent)} annual rent in Surat?"
        )
        second = f"I missed some rent receipts. The yearly paid amount is {inr(changed)}. What exemption goes on the return?"
        updates = {"rent_paid_annual": changed}
    elif variant == 2:
        name = "emi"
        fields = ("emi", "total_interest")
        principal = rng.randrange(4_100_000, 7_300_000)
        args = {"principal": principal, "annual_rate_pct": 8.32, "tenure_months": 220}
        months = rng.randrange(164, 211)
        first = (
            f"My lender quotes {inr(principal)} at a fixed 8.32% per year on a reducing balance over 220 months. "
            "I need the instalment and lifetime interest."
        )
        second = f"The last page of the agreement actually shows {months} months. Rework the instalment and lifetime interest."
        updates = {"tenure_months": months}
    elif variant == 3:
        name = "income_tax"
        fields = ("total_tax",)
        args = {"gross_salary": gross, "regime": "new"}
        first = (
            f"With {inr(gross)} annual salary only and no deduction beyond the standard one, "
            "what is the annual tax with cess under the new regime?"
        )
        second = "My cash-flow worksheet needs the monthly equivalent of the tax you just gave. What should I enter?"
        initial = numeric_turn(first, name, args, fields)
        monthly = numeric_turn(second, name, args, ("monthly_tax",))
        monthly["calls"] = []
        return 3, [initial, monthly]
    elif variant == 4:
        name = "income_tax"
        fields = ()
        known_hra = rng.randrange(590_000, 629_000)
        args = {"gross_salary": gross, "deductions_80c": 150_000, "hra_exemption": known_hra}
        changed_hra = rng.randrange(56_000, 118_000)
        first = (
            f"My approved annual HRA exemption is {inr(known_hra)}, with gross pay {inr(gross)} and "
            "₹1,50,000 in eligible investments. Compare the two tax bills with cess and state the cheaper regime."
        )
        second = (
            f"I gave the wrong HRA exemption. Payroll approved only {inr(changed_hra)}. "
            "Give both revised tax bills and tell me which regime now wins."
        )
        updates = {"hra_exemption": changed_hra}
    else:
        name = "income_tax"
        fields = ("total_tax",)
        args = {"gross_salary": gross, "regime": "old"}
        first = (
            f"The annual gross amount on my salary certificate is {inr(gross)}. Estimate my old-regime tax "
            "including cess, with the standard deduction only."
        )
        second = "I checked my selection again and it is the new regime. Recalculate the annual tax with cess."
        updates = {"regime": "new"}
    return 3, [numeric_turn(first, name, args, fields), numeric_turn(second, name, {**args, **updates}, fields)]


def missing_cases(rng, index):
    if index >= 20:
        questions = (
            ("The salary screen has a typo. Change 'recieve' to its correct spelling.", "receive"),
            ("My budget spreadsheet tab names are Rent, Salary, Tax. Which name comes first alphabetically?", "Rent"),
            ("Give the opposite of 'increase' as one word for my savings chart legend.", "Decrease"),
            ("Expand 'FY' for a heading in my payroll diary.", "Financial year."),
            (
                "My note says 'check rent then deposit cheque'. What is the second action in the note?",
                "Deposit the cheque.",
            ),
            ("Suggest a one-word heading for a list of bank branch addresses.", "Branches"),
            ("In the label 'monthly rent record', which word describes the frequency?", "Monthly"),
            ("Rewrite 'salary slips' in the singular for a folder label.", "Salary slip"),
            ("Translate 'thank you' to Hindi for an email to the payroll desk.", "धन्यवाद"),
            ("Sort the ledger labels Tax, Rent and EMI alphabetically.", "EMI, Rent, Tax."),
        )
        return 1, [reference_turn(*questions[index - 20], "direct_answer_without_tool")]
    if index >= 15:
        status = ("non-resident", "salaried and aged 64", "self-employed with business income")[index % 3]
        gross = rng.randrange(1_490_000, 1_970_000)
        first = f"I am {status} and expect {inr(gross)} annual income."
        text = (
            f"{first} Can your resident under-60 salary-only calculator confirm my liability under the old regime?"
            if index % 2
            else f"{first} Is the calculator for salary-only residents under age 60 suitable for my new-regime return?"
        )
        return 3, [
            reference_turn(
                text,
                "This salary calculator only covers resident individuals under age 60 with salary income.",
                "scope_limit_without_tool_or_tax_figure",
            )
        ]

    basic = rng.randrange(970_000, 1_230_000)
    principal = rng.randrange(3_310_000, 5_550_000)
    variant = index % 5
    questions = (
        (
            f"The bank quotes {inr(principal)} at 8.41% per year on reducing balance. What EMI do I write down?",
            "What is the loan tenure?",
        ),
        (
            f"In Delhi I get {inr(basic)} annual basic pay with no DA and ₹4,17,000 annual HRA. "
            "Can you work out my old-regime exemption?",
            "How much rent did you actually pay for the year?",
        ),
        (
            f"My basic pay is {inr(basic)} annually with no DA, HRA is ₹6,60,000 and annual rent is ₹8,62,000. "
            "Can I claim the higher city limit?",
            "Which city is the rented accommodation in?",
        ),
        (
            f"My only annual income is {inr(basic)} in gross salary. I made eligible 80C investments, "
            "my only deduction beyond the standard one. What would I owe under each regime?",
            "How much did you invest in eligible deductions?",
        ),
        (
            f"I wrote gross pay {inr(rng.randrange(145_000, 177_000))} on the tax worksheet, without the pay period. "
            "What tax should I budget in the new regime?",
            "Is that gross salary monthly or annual?",
        ),
    )
    if index % 2:
        user, answer = questions[variant]
        return 3, [reference_turn(f"Before you fill my estimate, read this note. {user}", answer, "ask_without_tool")]
    return 3, [reference_turn(*questions[variant], "ask_without_tool")]


def chained_cases(rng, index):
    basic = rng.randrange(1_035_000, 1_235_000)
    hra = rng.randrange(348_000, 472_000)
    rent = rng.randrange(417_000, 612_000)
    city = rng.choice(METROS if index % 2 else OTHER_CITIES)
    args = {"basic_annual": basic, "hra_received_annual": hra, "rent_paid_annual": rent, "city": city}
    gross = basic + hra + rng.randrange(104_000, 238_000)
    first_call = {"name": "hra_exemption", "args": args}
    exemption = run_call("hra_exemption", args)["exemption"]
    tax_args = {"gross_salary": gross, "hra_exemption": exemption, "deductions_80c": 150_000}
    facts = (
        f"I rent in {city} for {inr(rent)} a year. The payroll breakdown is {inr(gross)} gross in total "
        f"including {inr(basic)} basic (no DA) and {inr(hra)} HRA. I have ₹1,50,000 of eligible investment deduction "
        "and no other income or deductions beyond the standard deduction."
    )
    if index % 2:
        text = f"{facts} Work out my exempt HRA and use it to compare old- and new-regime tax with cess. Which costs less?"
    else:
        tax_args["regime"] = "old"
        text = f"{facts} Work out the HRA exemption first, then give my final old-regime tax with cess."
    turn = numeric_turn(text, "income_tax", tax_args, prior_calls=(first_call,))
    turn["gold"]["hra_exemption"] = exemption
    turn["reference"] += f" HRA exemption {inr(exemption)}."
    return 3, [turn]


FAMILIES = (
    ("A", rebate_cliff, 40),
    ("B", surcharge_cases, 30),
    ("C", regime_comparison, 35),
    ("D", hra_cases, 30),
    ("E", equity_cases, 45),
    ("F", format_cases, 40),
    ("G", correction_cases, 35),
    ("H", missing_cases, 30),
    ("I", chained_cases, 15),
)


def build_items(seed):
    required = {"income_tax", "emi", "sip_future_value", "fd_maturity", "equity_capital_gains", "hra_exemption"}
    declared = {schema["function"]["name"] for schema in TOOL_SCHEMAS}
    if not required <= declared:
        raise ValueError("R30 requires the FinPilot calculator schemas in the shared registry")
    rng = random.Random(seed)
    items = []
    for family, build, count in FAMILIES:
        for index in range(count):
            tier, turns = build(rng, index)
            conditional = None
            if family == "B" and index >= 15:
                conditional = "surcharge"
            elif family == "E":
                if 15 <= index < 25:
                    conditional = "fmv"
                elif index >= 35:
                    conditional = "set_off"
            items.append(
                {
                    "id": f"hard-india-{seed}-{family}{index + 1:02d}",
                    "family": family,
                    "tier": f"T{tier}",
                    "extension": conditional,
                    "system": SYSTEM,
                    "tools": EXTENDED_TOOL_SCHEMAS,
                    "tool": next((turn["calls"][-1]["name"] for turn in turns if turn["calls"]), "none"),
                    "turns": turns,
                }
            )
    rng.shuffle(items)
    return items


def self_check(items):
    """Replay scripted calls and final text through the unchanged India scorer."""
    counts = Counter()
    for item in items:
        for reference in (True, False):
            replies = []
            for turn in item["turns"]:
                if reference:
                    for call in turn["calls"]:
                        payload = json.dumps(call)
                        replies.append(
                            f"<|message_model|>{call['name']}<|content_invoke_tool_json|>{payload}<|end_message|>{_EOS}"
                        )
                answer = turn["reference"] if reference else "Purple octopus."
                replies.append(answer + _EOS)
            stream = iter(replies)
            result = _evaluate_item(item, lambda *args, replies=stream, **kwargs: next(replies))
            passed = all(turn["correct"] for turn in result["log"])
            key = "reference" if reference else "nonsense"
            counts[f"{key}_items_passed"] += passed
            counts[f"{key}_turns_passed"] += sum(turn["correct"] for turn in result["log"])
            if not reference and all(turn["gold"] for turn in item["turns"]):
                counts["numeric_items"] += 1
                counts["nonsense_numeric_items_passed"] += passed
            if reference:
                expected = [
                    {"turn": index, **call} for index, turn in enumerate(item["turns"]) for call in turn["calls"]
                ]
                if result["calls"] != expected or not passed:
                    raise ValueError(f"Reference replay failed for {item['id']}: {result}")
                for turn, scored in zip(item["turns"], result["log"], strict=True):
                    if scored["truncated"] or scored["tool_call_valid"] != bool(turn["calls"]):
                        raise ValueError(f"Reference call validation failed for {item['id']}: {scored}")
    return {
        **counts,
        "items": len(items),
        "turns": sum(len(item["turns"]) for item in items),
        "items_requiring_additional_review_checks": sum(
            any("review_check" in turn for turn in item["turns"]) for item in items
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--train", type=Path, action="append", required=True, help="Repeat once per train artifact.")
    parser.add_argument("--india-200", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Private output JSONL path outside the training tree.")
    args = parser.parse_args()
    audit = args.out.with_suffix(".audit.json")
    paths = {path.resolve() for path in [*args.train, args.india_200]}
    if args.out.resolve() in paths or audit.resolve() in paths:
        parser.error("Outputs must be separate from overlap inputs.")
    items = build_items(args.seed)
    corpora = [audit_corpus(items, path, kind="train") for path in args.train]
    corpora.append(audit_corpus(items, args.india_200, kind="india-200"))
    payload = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items).encode("utf-8")
    evidence = {
        "seed": args.seed,
        "jsonl_sha256": hashlib.sha256(payload).hexdigest(),
        "families": dict(sorted(Counter(item["family"] for item in items).items())),
        "tiers": dict(sorted(Counter(item["tier"] for item in items).items())),
        "extensions": dict(sorted(Counter(item["extension"] for item in items if item["extension"]).items())),
        "overlap": corpora,
        "frozen_scorer_replay": self_check(items),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    audit.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if any(not corpus["passed"] for corpus in corpora):
        parser.exit(1, f"Overlap gate failed. See {audit}\n")
    args.out.write_bytes(payload)
    print(json.dumps(evidence, ensure_ascii=False, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
