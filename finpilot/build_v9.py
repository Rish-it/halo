"""Build the FinPilot SFT v9 continuation dataset from the pinned SFT v7 baseline.

Applies the four measured N09 fixes (audited {"program": ...} replay, TAT-QA scale replay, full BFCL replay, a capped
and system-prompted department slice) and adds a clarifying-question family for the departments-240 ask gap.
Every department and ask row carries a system prompt; every ask row asks for an input its prompt provably lacks.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

from finpilot import build_v7 as b7
from finpilot import eval_agent
from finpilot.fintools import ALL_TOOL_SCHEMAS
from finpilot.gen_abstain import DISTRACTOR_SCHEMAS
from finpilot.gen_dept_eval import DEPT_SYSTEM
from finpilot.public_eval_calculate import REPORT_SYSTEM
from finpilot.public_eval_finance import finance_prompt, load_finance_scorers, score_finance
from finpilot.verify_distill import SYSTEM as DISTILL_SYSTEM

V7_CONTINUATION_SHA256 = "87cce021968dd38e3f5aca9dca4cc6cf415b574547d33207b8117c32e841193f"
DEPT_POOL_SHA256 = "bfcc920c46452c73060a61e2ec7b24f60edba53ecf0ac3b5ebe137ba0c772317"
B28_DISTILL_SHA256 = "02582825c2910d02b68c515d651079ddda669d67e6df894b37d18742c8640d0c"
DEPARTMENTS_240_SHA256 = "95c49653a3bd5c69699d56067a23eae95da3c9da8feb5239d90490b62db85824"

SEED = 9071
PACKED_LIMIT = b7.PACKED_LIMIT
MAX_CALL_REPEATS = 4
MAX_DEPT_ASK_SHARE = 0.25
MAX_ASK_SHARE = 0.05
MIN_BFCL_SHARE = 0.28
MAX_ABSTAIN_ROW_SHARE = 0.10
MAX_NEMOTRON_ROWS = 250
MAX_DEPT_ABSTAIN_ROWS = 100

V9_TARGETS = MappingProxyType(
    {
        "finance_none_finqa": 400,
        "finance_none_convfinqa": 200,
        "tatqa_calculate": 450,
        "tatqa_direct": 350,
        "tatqa_scaled_json": 200,
        "convfinqa_replay": 1108,
        "finqa_replay": 1000,
        "bfcl_replay": 1600,
        "india_b28_replay": 800,
        "dept": 1200,
        "ask_clarify": 360,
    }
)
FINANCE_NONE_SLICES = ("finance_none_finqa", "finance_none_convfinqa")
DEPARTMENTS = (
    "accounting",
    "banking_credit",
    "corporate_finance",
    "fixed_income",
    "investments_portfolio",
    "personal_tax",
)
DEPT_ROWS_PER_DEPARTMENT = 200
DEPT_NEMOTRON_QUOTA = MappingProxyType({"accounting": 60, "banking_credit": 60, "corporate_finance": 60})
DEPT_ABSTAIN_QUOTA = MappingProxyType({"investments_portfolio": 50, "personal_tax": 50})
ASK_ROWS_PER_DEPARTMENT = 60
ASK_B28_PER_DEPARTMENT = 20
ASK_B28_MAX_PER_PROMPT = 2
NEMOTRON_SOURCE = "nemotron_finance_v1"
FIXED_INCOME_TOOLS = frozenset({"bond_price", "bond_yield", "macaulay_duration"})
LOCALE_TOOLS = frozenset({"parse_money", "format_money", "round_money"})
_BFCL_COLLIDING_DISTRACTORS = frozenset({"get_weather_forecast", "send_email"})
SEC_REPORT_SYSTEM = (
    "You are FinPilot, an SEC filing analyst. Answer questions about the 10-K or 10-Q excerpt the user gives you. "
    "For any arithmetic, call calculate with a program over the filing's figures and answer from its result. "
    "Keep answers short."
)
BARE_PROGRAM = re.compile(r"^(?:<\|message_model\|>)?(?:add|subtract|multiply|divide|exp|greater|table_\w+)\(")
ADVICE_WORDING = re.compile(r"better for you", re.IGNORECASE)
B28_PROMPT_ID = re.compile(r"b28-(?P<department>[a-z_]+)-ask-\d+$")
NUMBER_TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?")
SCALE_WORDS = re.compile(r"\b(?:thousand|million|billion)\b|%", re.IGNORECASE)


@dataclass(frozen=True)
class Entry:
    slice: str
    row: dict
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Gates:
    """Row audits: overlap for newly built rows, a narrower overlap for replayed rows, and tool-result replay."""

    overlap: Callable[[dict], str | None] = lambda row: None
    replay_overlap: Callable[[dict], str | None] = lambda row: None
    replays: Callable[[dict], bool] = lambda row: True


def stable_key(value: str) -> bytes:
    return hashlib.sha256(f"v9:{value}".encode()).digest()


def completion_chars(row: dict) -> int:
    """Assistant content characters, the completion-share metric of N09 and the brief's shares."""
    return sum(len(m.get("content") or "") for m in row["messages"] if m["role"] == "assistant")


def completion_chars_with_calls(row: dict) -> int:
    """completion_chars plus each assistant tool call's serialized function, the build_v8_dept measure."""
    calls = (c["function"] for m in row["messages"] if m["role"] == "assistant" for c in m.get("tool_calls") or [])
    return completion_chars(row) + sum(len(json.dumps(call, ensure_ascii=False)) for call in calls)


def _assistant_texts(row: dict) -> list[str]:
    return [m.get("content") or "" for m in row["messages"] if m["role"] == "assistant"]


def _called_names(row: dict) -> set[str]:
    return {c["function"]["name"] for m in row["messages"] for c in m.get("tool_calls") or []}


def _has_tool_calls(row: dict) -> bool:
    return any(m.get("tool_calls") for m in row["messages"] if m["role"] == "assistant")


def _system_text(row: dict) -> str:
    first = row["messages"][0]
    return first["content"] if first["role"] == "system" else ""


def _user_texts(row: dict) -> list[str]:
    return [m["content"] for m in row["messages"] if m["role"] == "user"]


def _with_system(row: dict, system: str) -> dict:
    out = copy.deepcopy(row)
    first = {"role": "system", "content": system}
    if out["messages"][0]["role"] == "system":
        out["messages"][0] = first
    else:
        out["messages"].insert(0, first)
    return out


def _quota(total: int, weights: dict[str, int]) -> dict[str, int]:
    """Largest-remainder split of total over weights."""
    weight_sum = sum(weights.values())
    exact = {k: total * w / weight_sum for k, w in weights.items()}
    out = {k: int(v) for k, v in exact.items()}
    for key in sorted(exact, key=lambda k: (out[k] - exact[k], k))[: total - sum(out.values())]:
        out[key] += 1
    return out


# ---------- finance-none: {"program": ...} replies the v5 to v8 continuations never replayed ----------
LOOKUP_REPLY = re.compile(r"^The report gives (?P<literal>.+)\.$")
SCALED_JSON_SYSTEM_PREFIX = "Read the financial report and give the requested value."
CLEANED_POOLS = ("convfinqa", "convfinqa_calculate", "finqa", "finqa_calculate")


def program_system(benchmark: str) -> str:
    """The system message the public eval sends for a no-tool finance program."""
    stub = SimpleNamespace(
        benchmark=benchmark,
        row={
            "pre_text": [],
            "post_text": [],
            "table": [],
            "qa": {"question": ""},
            "annotation": {"dialogue_break": ["", ""]},
        },
    )
    return finance_prompt(stub, 1)[0]


def _program_reply(program: str) -> str:
    return json.dumps({"program": program}, ensure_ascii=False, separators=(",", ":"))


def finance_none_row(row: dict, benchmark: str) -> tuple[dict, list]:
    """Rewrite an audited calculate row as a tool-free row that replies {"program": ...}; returns it and each gold."""
    if _system_text(row) != REPORT_SYSTEM:
        raise ValueError("finance-none rows start from a REPORT_SYSTEM calculate row")
    messages = [{"role": "system", "content": program_system(benchmark)}]
    program = gold = None
    golds = []
    for msg in row["messages"][1:]:
        if msg["role"] == "user":
            messages.append(copy.deepcopy(msg))
        elif msg["role"] == "tool":
            gold = json.loads(msg["content"])["result"]
        elif calls := msg.get("tool_calls"):
            if len(calls) != 1 or calls[0]["function"]["name"] != "calculate":
                raise ValueError("expected exactly one calculate call per turn")
            program = calls[0]["function"]["arguments"]["program"]
        else:
            if program is None:  # a ConvFinQA lookup turn: the report states the number
                if not (match := LOOKUP_REPLY.match(msg["content"])):
                    raise ValueError(f"unrecognised lookup reply {msg['content']!r}")
                program = match["literal"]
                reported = {
                    _norm_number(t)
                    for m in messages
                    if m["role"] == "user"
                    for t in NUMBER_TOKEN.findall(m["content"])
                }
                if _norm_number(program) not in reported:
                    raise ValueError(f"lookup literal {program!r} is not in the report")
                gold = float(_norm_number(program))
            messages.append({"role": "assistant", "content": _program_reply(program)})
            golds.append(gold)
            program = gold = None
    if program is not None or not golds:
        raise ValueError("a calculate call has no final reply")
    return {"messages": messages, "tools": [], "reasoning_effort": "none"}, golds


def _table_of(user_text: str) -> list[list[str]]:
    block = user_text.split("\n\nTable:\n", 1)[1].split("\n\nQuestion:", 1)[0]
    return [[cell.strip() for cell in line.split(" | ")] for line in block.splitlines() if " | " in line]


def validate_program_row(row: dict, benchmark: str, golds: list, scorer, key: str) -> None:
    """Raise ValueError unless every reply is exactly {"program": str} and the official scorer marks it correct."""
    replies = [json.loads(text) for text in _assistant_texts(row)]
    if len(replies) != len(golds):
        raise ValueError(f"{key}: {len(replies)} replies for {len(golds)} gold values")
    programs = []
    for reply in replies:
        if not isinstance(reply, dict) or set(reply) != {"program"} or not isinstance(reply["program"], str):
            raise ValueError(f"{key}: reply is not a {{'program': str}} object: {reply!r}")
        programs.append(reply["program"])
    table = _table_of(_user_texts(row)[0])
    if benchmark == "finqa":
        gold_row = {"table": table, "qa": {"program": programs[0], "exe_ans": golds[0]}}
    else:
        gold_row = {"table": table, "annotation": {"turn_program": programs, "exe_ans_list": golds}}
    item = SimpleNamespace(benchmark=benchmark, id=key, row=gold_row)
    for turn, reply in enumerate(replies):
        if not score_finance(item, turn, reply, scorer)["correct"]:
            raise ValueError(f"{key}: turn {turn} program {reply['program']!r} is not correct under the scorer")


def without_overlap(
    pairs: list[tuple[str, dict]], overlap: Callable[[dict], str | None], drops: Counter, tag: str
) -> list[tuple[str, dict]]:
    """pairs minus every row a held-out corpus names a reason for, counted under tag."""
    kept = [pair for pair in pairs if not overlap(pair[1])]
    drops[f"{tag}: overlap"] += len(pairs) - len(kept)
    return kept


def finance_none_slice(
    pairs: list[tuple[str, dict]],
    benchmark: str,
    count: int,
    tag: str,
    scorer,
    drops: Counter,
    overlap: Callable[[dict], str | None] = lambda row: None,
) -> list[dict]:
    """The first count audited rows, in stable order, that rewrite, score correct and clear the overlap gate."""
    out = []
    for key, row in sorted(pairs, key=lambda pair: stable_key(f"{tag}:{pair[0]}")):
        try:
            new, golds = finance_none_row(row, benchmark)
            validate_program_row(new, benchmark, golds, scorer, key)
        except (ValueError, KeyError, IndexError) as exc:
            drops[f"{tag}: {type(exc).__name__}"] += 1
            continue
        if overlap(new):
            drops[f"{tag}: overlap"] += 1
            continue
        out.append(new)
        if len(out) == count:
            return out
    raise ValueError(
        f"{tag}: only {len(out)} of {count} audited rows rewrite to a correct program (drops={dict(drops)})"
    )


# ---------- replay slices ----------
def clean_pools(buckets: dict) -> dict:
    """Copies of the four FinQA/ConvFinQA pools with each 'percentage points.' calculate reply cleaned, as in v7."""
    cleaned = dict(buckets)
    for name in CLEANED_POOLS:
        pool = []
        for key, row in buckets[name]:
            row = copy.deepcopy(row)
            b7.clean_calculate_percentage_points(row)
            pool.append((key, row))
        cleaned[name] = pool
    return cleaned


def finance_replay_slices(buckets: dict, targets: dict) -> dict[str, list[dict]]:
    """The v7 ConvFinQA (every audited row twice) and FinQA (v6 additions plus a v5 sample) replay slices."""
    conv = [row for name in ("convfinqa", "convfinqa_calculate") for _, row in buckets[name]]
    if len(conv) * 2 != targets["convfinqa_replay"]:
        raise ValueError(f"Expected {targets['convfinqa_replay'] // 2} audited ConvFinQA rows, got {len(conv)}")
    v6_finqa = [row for _, row in buckets["finqa_calculate"]]
    v5_finqa = b7._sample_deterministic(buckets["finqa"], targets["finqa_replay"] - len(v6_finqa), "finqa_v5")
    return {
        "convfinqa_replay": [*conv, *copy.deepcopy(conv)],
        "finqa_replay": [*v6_finqa, *(row for _, row in v5_finqa)],
    }


def tatqa_slices(buckets: dict, targets: dict) -> dict[str, list[dict]]:
    """TAT-QA calculate (v6 scaled rows first, then scale-bearing v5 rows), direct span and scaled JSON slices."""
    calc = [row for _, row in buckets["tatqa_calculate"]]
    extra = targets["tatqa_calculate"] - len(calc)
    if extra < 0:
        raise ValueError(f"{len(calc)} v6 TAT-QA calculate rows exceed the {targets['tatqa_calculate']} target")
    arithmetic = sorted(
        buckets["tatqa_arithmetic"],
        key=lambda pair: (not SCALE_WORDS.search(_assistant_texts(pair[1])[-1]), stable_key(f"tatqa_calc:{pair[0]}")),
    )
    if len(arithmetic) < extra:
        raise ValueError(f"Only {len(arithmetic)} v5 TAT-QA arithmetic rows for {extra} extra calculate rows")
    direct = b7._sample_deterministic(buckets["tatqa_direct"], targets["tatqa_direct"], "tatqa_direct")
    scaled = b7._sample_deterministic(buckets["tatqa_scaled_answer"], targets["tatqa_scaled_json"], "tatqa_scaled")
    return {
        "tatqa_calculate": [*calc, *(row for _, row in arithmetic[:extra])],
        "tatqa_direct": [row for _, row in direct],
        "tatqa_scaled_json": [row for _, row in scaled],
    }


def split_v7_rows(v7_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """The v7 continuation's BFCL JSON-list rows and its India plus B28 rows (everything not finance or BFCL)."""
    bfcl, india = [], []
    for row in v7_rows:
        system = _system_text(row)
        if system.startswith(b7.BFCL_JSON_SYSTEM):
            bfcl.append(row)
        elif system != REPORT_SYSTEM and not system.startswith(SCALED_JSON_SYSTEM_PREFIX):
            india.append(row)
    return bfcl, india


def replay_reject(row: dict) -> str | None:
    """Why an India or B28 replay row may not return: no system prompt, a money-locale call or advice wording."""
    if not _system_text(row).strip():
        return "system_less"
    if _called_names(row) & LOCALE_TOOLS:
        return "locale_tool"
    if any(ADVICE_WORDING.search(text) for text in _assistant_texts(row)):
        return "advice_phrase"
    return None


def select_india_rows(rows: list[dict], count: int, gates: Gates, drops: Counter) -> list[dict]:
    """count India and B28 replay rows, proportional over each row's first tool so every India tool stays covered."""
    groups = defaultdict(list)
    for row in rows:
        if reason := replay_reject(row) or gates.replay_overlap(row):
            drops[f"india_b28_replay: {reason}"] += 1
            continue
        names = sorted(_called_names(row))
        groups[names[0] if names else "none"].append(row)
    available = sum(len(group) for group in groups.values())
    if available < count:
        raise ValueError(f"Only {available} India and B28 replay rows survive the filters, need {count}")
    take = _quota(count, {name: len(group) for name, group in groups.items()})
    out = []
    for name in sorted(groups):
        ordered = sorted(groups[name], key=lambda row: stable_key(f"india:{b7._canonical_row(row)}"))
        out.extend(ordered[: take[name]])
    return out


# ---------- department slice ----------
def eval_department(pool_department: str, tool: str) -> str:
    """The departments-240 name of a verified-pool department row."""
    if pool_department in ("india_tax", "personal_finance_us_eu"):
        return "personal_tax"
    if pool_department == "investments":
        return "fixed_income" if tool in FIXED_INCOME_TOOLS else "investments_portfolio"
    return pool_department


def dept_candidate(row: dict, prov: dict) -> tuple[dict, dict] | str:
    """The row on its department prompt (SEC rows on SEC_REPORT_SYSTEM) with its meta, or the reason it is out."""
    if prov["kind"] not in ("call", "multi_turn", "abstain"):
        return "kind"
    system = _system_text(row)
    if not system.strip():
        return "system_less"
    if _called_names(row) & LOCALE_TOOLS:
        return "locale_tool"
    if any(ADVICE_WORDING.search(text) for text in _assistant_texts(row)):
        return "advice_phrase"
    is_nemotron = prov["source"] == NEMOTRON_SOURCE
    if is_nemotron:
        if system != REPORT_SYSTEM:
            return "unexpected_system"
        if "const_100" in json.dumps(row["messages"]):
            return "const_100"
        new = _with_system(row, SEC_REPORT_SYSTEM)
    elif system in (DEPT_SYSTEM, DISTILL_SYSTEM):
        new = _with_system(row, DEPT_SYSTEM)
    else:
        return "unexpected_system"
    meta = {
        "slice": "dept",
        "department": eval_department(prov["department"], prov["tool"]),
        "category": "abstain" if prov["kind"] == "abstain" else "nemotron" if is_nemotron else "teacher",
        "kind": prov["kind"],
        "source": prov["source"],
        "source_id": prov["source_id"],
        "tool": prov["tool"],
    }
    return new, meta


def _call_keys(row: dict) -> list[str]:
    return [json.dumps(c["function"], sort_keys=True) for m in row["messages"] for c in m.get("tool_calls") or []]


def select_dept_rows(
    rows: list[dict],
    provenance: list[dict],
    gates: Gates,
    drops: Counter,
    *,
    per_department: int = DEPT_ROWS_PER_DEPARTMENT,
    nemotron_quota: dict[str, int] = DEPT_NEMOTRON_QUOTA,
    abstain_quota: dict[str, int] = DEPT_ABSTAIN_QUOTA,
) -> list[Entry]:
    """per_department rows for each of the six departments from the verified pool under the N09 filters."""
    if len(rows) != len(provenance):
        raise ValueError("department provenance does not match the department rows")
    pools = defaultdict(list)
    for row, prov in zip(rows, provenance, strict=True):
        got = dept_candidate(row, prov)
        if isinstance(got, str):
            drops[f"dept: {got}"] += 1
        else:
            pools[(got[1]["department"], got[1]["category"])].append(got)
    entries, call_counts = [], Counter()
    for department in DEPARTMENTS:
        quotas = {"nemotron": nemotron_quota.get(department, 0), "abstain": abstain_quota.get(department, 0)}
        quotas["teacher"] = per_department - sum(quotas.values())
        for category, quota in quotas.items():
            taken = 0
            for row, meta in sorted(
                pools[(department, category)], key=lambda p: stable_key(f"dept:{p[1]['source_id']}")
            ):
                if taken == quota:
                    break
                keys = _call_keys(row)
                if any(call_counts[key] >= MAX_CALL_REPEATS for key in keys):
                    drops["dept: call_repeat"] += 1
                elif not gates.replays(row):
                    drops["dept: replay_mismatch"] += 1
                elif reason := gates.overlap(row):
                    drops[f"dept: {reason}"] += 1
                else:
                    taken += 1
                    call_counts.update(keys)
                    entries.append(Entry("dept", row, meta))
            if taken < quota:
                raise ValueError(
                    f"Department {department} {category}: only {taken} eligible rows for a quota of {quota}"
                )
    return entries


# ---------- clarifying questions: each prompt provably lacks the one input its reply asks for ----------
SCHEMA_BY_NAME = {s["function"]["name"]: s for s in ALL_TOOL_SCHEMAS}
SAFE_DISTRACTORS = [s for s in DISTRACTOR_SCHEMAS if s["function"]["name"] not in _BFCL_COLLIDING_DISTRACTORS]
CURRENCY_SYMBOL = {"INR": "₹", "USD": "$", "GBP": "£", "EUR": "€"}
LEADS = ("", "Quick one: ", "For my records: ", "Help me with this: ")
DEPARTMENT_TOOLS = {
    "accounting": ("gross_margin", "ratio", "percent_change", "real_return", "emi"),
    "banking_credit": ("emi", "fd_maturity", "ratio", "tvm", "inflation_adjust"),
    "corporate_finance": ("wacc", "npv_irr", "tvm", "real_return", "percent_change", "ratio"),
    "fixed_income": ("bond_price", "bond_yield", "macaulay_duration", "ratio", "real_return"),
    "investments_portfolio": ("sip_future_value", "portfolio_return", "inflation_adjust", "goal_plan", "fd_maturity"),
    "personal_tax": (
        "hra_exemption",
        "equity_capital_gains",
        "income_tax",
        "us_income_tax",
        "us_standard_deduction",
        "uk_income_tax",
        "uk_allowance",
        "uk_capital_gains_tax",
    ),
}


def _near_number(concept: str) -> str:
    """A number within a few words of the concept, in either order, inside one sentence."""
    return (
        rf"(?:\b(?:{concept})\b[^.?!\d]{{0,30}}\d|\d+(?:[,.]\d+)*\s*(?:%|percent)?[^.?!\d]{{0,30}}\b(?:{concept})\b)"
    )


_COUNT_UNIT = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)[- ](?:years?|yrs?|months?|quarters?|periods?)"
FIELD_CUES = MappingProxyType(
    {
        "annual_rate_pct": r"%|\bpercent\b|\bapr\b|\binterest rate\b|\bper annum\b",
        "annual_return_pct": r"%|\bpercent\b|\breturn|\bgrowth\b|\bcagr\b|\bappreciat|\bearn|\byield|\binterest\b|\brate\b",
        "city": (
            r"\bcity\b|\bmetro\b|\btown\b|\b(?:mumbai|delhi|kolkata|chennai|bengaluru|bangalore|hyderabad|pune|ahmedabad|"
            r"jaipur|surat|lucknow|nagpur|indore|bhopal|patna|gurgaon|gurugram|noida|kochi|chandigarh)\b|"
            r"\b(?:live|lives|living|rent|renting|based|reside|residing|located)\s+in\b"
        ),
        "cogs": r"\bcogs\b|cost of (?:goods|sales|revenue|products)|direct costs?|gross profit",
        "coupon_rate_pct": r"\bcoupon|\binterest\b|\bpays [^.?!]{0,25}%|\d\s*%\s*(?:annual\s+)?(?:bond|note|debenture)",
        "cost_of_equity_pct": r"cost of equity|equity cost|return on equity|required return|\broe\b|\bcapm\b",
        "denominator": _near_number(
            r"current liabilities|total equity|shareholders'? equity|book equity|property value|home value|"
            r"appraised value|valuation|debt service"
        ),
        "filing_status": (
            r"\bsingle\b|married|\bjoint|separate|head of household|\bmfj\b|\bmfs\b|\bhoh\b|filing|\bfiler|spouse|"
            r"\bwife\b|\bhusband\b|widow"
        ),
        "holding_months": (
            r"\bheld\b|\bholding\b|\bmonths?\b|\byears?\b|\bweeks?\b|\bdays?\b|\bsince\b|\bago\b|long[- ]term|"
            r"short[- ]term|\bltcg\b|\bstcg\b|\b(?:19|20)\d\d\b"
        ),
        "inflation_pct": _near_number(r"inflation|cpi|cost of living|price level"),
        "n": _COUNT_UNIT + r"|\bhorizon\b|\bterm\b|\bperiods?\b",
        "price": r"\bprice|\bpriced\b|\bquoted\b|\btrad(?:es|ed|ing)\b|\bbought\b|\bpaid\b|\bpurchase",
        "rate_pct": r"discount|hurdle|required return|cost of capital|\bwacc\b|\brate\b|%|\bpercent\b",
        "region": (
            r"england|scotland|wales|northern ireland|\bregion\b|\bnation\b|london|cardiff|belfast|edinburgh|glasgow|"
            r"manchester|scottish|welsh|\b(?:live|lives|living|based|reside|residing)\s+in\b"
        ),
        "tenure_months": _COUNT_UNIT + r"|\btenure\b|\bduration\b|\brepay|\bloan term\b",
        "yield_pct": r"\byield|\bytm\b|market rate|discount rate|required (?:return|rate)",
        "years": _COUNT_UNIT + r"|\bmatures? in\b|\bmaturing in\b|\bdue in\b|\bterm of\b",
    }
)


def _norm_number(token: str) -> str:
    return token.replace(",", "").rstrip(".")


def validate_ask_row(row: dict, missing_field: str, extra_cues: tuple[str, ...] = ()) -> None:
    """Raise ValueError unless row is one no-tool question for missing_field whose prompt never gives that input."""
    messages = row["messages"]
    if [m["role"] for m in messages] != ["system", "user", "assistant"]:
        raise ValueError("an ask row is exactly system, user, assistant")
    if messages[0]["content"] != DEPT_SYSTEM:
        raise ValueError("an ask row carries DEPT_SYSTEM")
    if messages[2].get("tool_calls") or _has_tool_calls(row):
        raise ValueError("an ask row never calls a tool")
    if not row["tools"] or row.get("reasoning_effort") != "none":
        raise ValueError("an ask row declares tools and reasoning_effort none")
    user, answer = messages[1]["content"], messages[2]["content"]
    if "?" not in answer:
        raise ValueError(f"the reply asks no question: {answer!r}")
    if ADVICE_WORDING.search(answer):
        raise ValueError("the reply carries advice wording")
    cue = FIELD_CUES.get(missing_field)
    if cue is None and not extra_cues:
        raise ValueError(f"no given-input cue for field {missing_field!r}")
    for pattern in (*([cue] if cue else []), *extra_cues):
        if re.search(pattern, user, re.IGNORECASE):
            raise ValueError(f"the prompt already gives {missing_field}, so asking for it is wrong: {user!r}")
    guessed = {_norm_number(t) for t in NUMBER_TOKEN.findall(answer)} - {
        _norm_number(t) for t in NUMBER_TOKEN.findall(user)
    }
    if guessed:
        raise ValueError(f"the reply states figures the prompt does not: {sorted(guessed)}")
    if not eval_agent._has_clarification_intent(answer, missing_field, [user]):
        raise ValueError(f"the scorer finds no clarification of {missing_field}: {answer!r}")


def infer_missing_field(answer: str, user: str) -> str | None:
    """The one scorer field the reply clarifies, or None when it clarifies none or several."""
    fields = [
        f for f in sorted(eval_agent._CLARIFICATION_ALIASES) if eval_agent._has_clarification_intent(answer, f, [user])
    ]
    return fields[0] if len(fields) == 1 else None


def select_b28_ask_rows(
    rows: list[dict], provenance: list[dict], gates: Gates, drops: Counter, *, per_department: int
) -> list[Entry]:
    """B28 teacher ask rows on DEPT_SYSTEM whose clarified field the scorer names and the prompt never gives."""
    if len(rows) != len(provenance):
        raise ValueError("B28 provenance does not match the B28 rows")
    pools = defaultdict(list)
    for row, prov in zip(rows, provenance, strict=True):
        match = B28_PROMPT_ID.match(prov["prompt_id"])
        if not match:
            continue
        messages = [m for m in row["messages"] if m["role"] != "system"]
        if [m["role"] for m in messages] != ["user", "assistant"] or _has_tool_calls(row):
            drops["b28_ask: shape"] += 1
            continue
        new = {
            "messages": [
                {"role": "system", "content": DEPT_SYSTEM},
                {"role": "user", "content": messages[0]["content"]},
                {"role": "assistant", "content": messages[1]["content"]},
            ],
            "tools": copy.deepcopy(row["tools"]),
            "reasoning_effort": "none",
        }
        if (field_name := infer_missing_field(messages[1]["content"], messages[0]["content"])) is None:
            drops["b28_ask: no single scorer field"] += 1
            continue
        try:
            validate_ask_row(new, field_name)
        except ValueError as exc:
            drops[f"b28_ask: {str(exc).split(':')[0][:40]}"] += 1
            continue
        meta = {
            "slice": "ask_clarify",
            "source": "b28",
            "department": match["department"],
            "missing_field": field_name,
            "prompt_id": prov["prompt_id"],
            "teacher": prov["teacher"],
        }
        pools[match["department"]].append((new, meta))
    entries = []
    for department in DEPARTMENTS:
        per_prompt = Counter()
        taken = 0
        for row, meta in sorted(
            pools[department], key=lambda p: stable_key(f"b28ask:{p[1]['prompt_id']}:{p[1]['teacher']}")
        ):
            if taken == per_department:
                break
            if per_prompt[meta["prompt_id"]] >= ASK_B28_MAX_PER_PROMPT:
                continue
            if reason := gates.overlap(row):
                drops[f"b28_ask: {reason}"] += 1
                continue
            per_prompt[meta["prompt_id"]] += 1
            taken += 1
            entries.append(Entry("ask_clarify", row, meta))
    return entries


def _indian_grouping(amount: int) -> str:
    digits = str(amount)
    if len(digits) <= 3:
        return digits
    head, tail = digits[:-3], digits[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return ",".join([*([head] if head else []), *groups, tail])


def _money(amount: int, currency: str) -> str:
    digits = _indian_grouping(amount) if currency == "INR" else f"{amount:,}"
    return f"{CURRENCY_SYMBOL[currency]}{digits}"


def _draw(rng: random.Random, spec: tuple, currency: str) -> str:
    kind, low, high, step = spec
    value = low + step * rng.randrange(int((high - low) / step) + 1)
    if kind == "money":
        return _money(int(value), currency)
    return f"{value:g}%" if kind == "pct" else f"{int(value)}"


def _split_weights(rng: random.Random) -> dict[str, str]:
    first, second = rng.choice((20, 25, 30, 40, 50)), rng.choice((15, 20, 25, 30))
    return {"w1": f"{first}%", "w2": f"{second}%", "w3": f"{100 - first - second}%"}


@dataclass(frozen=True)
class Slot:
    """One required input a prompt template deletes: the tool, the deleted input and the sentences that omit it."""

    department: str
    tool: str
    missing: str
    given: tuple[str, ...]
    cores: tuple[str, ...]
    asks: tuple[str, ...]
    replies: tuple[str, ...]
    draws: dict = field(default_factory=dict)
    currencies: tuple[str, ...] = ("USD",)
    third_holdings: tuple[str, ...] = ()
    weight: int = 1


_REGION_REPLIES = (
    "Do you live in England, Wales or Northern Ireland?",
    "Which part of the UK do you live in?",
    "I need your UK region to apply the right rates. Which region is it?",
)
ASK_SLOTS = (
    Slot(
        "personal_tax",
        "hra_exemption",
        "city",
        ("basic_annual", "hra_received_annual", "rent_paid_annual"),
        cores=(
            "My basic pay is {basic} a year, my employer gives me {hra} a year as house rent allowance and I pay "
            "{rent} a year in rent.",
            "Yearly figures for my HRA claim are basic salary {basic}, HRA received {hra} and rent paid {rent}.",
            "I receive {hra} of HRA annually on a basic of {basic}, and my rent for the year comes to {rent}.",
        ),
        asks=(
            "How much of the allowance is exempt from tax?",
            "Please work out my HRA exemption.",
            "What part of this HRA is taxable and what part is exempt?",
        ),
        replies=(
            "Which city do you rent in? The exemption percentage depends on it.",
            "I need the city you rent in to apply the right HRA percentage. Which city is it?",
            "What city is your rented home in?",
        ),
        draws={
            "basic": ("money", 300_000, 4_000_000, 10_000),
            "hra": ("money", 120_000, 1_500_000, 5_000),
            "rent": ("money", 120_000, 1_800_000, 5_000),
        },
        currencies=("INR",),
        weight=4,
    ),
    Slot(
        "personal_tax",
        "equity_capital_gains",
        "holding_months",
        ("buy_value", "sell_value"),
        cores=(
            "I purchased listed equity shares for {buy} and sold all of them for {sell}.",
            "My broker statement shows equity purchases of {buy} and sale proceeds of {sell}.",
            "Total buy value of my equity mutual fund units is {buy} and the sell value is {sell}.",
        ),
        asks=(
            "How much capital gains tax do I owe?",
            "Please calculate the tax on this gain.",
            "What tax applies to the profit?",
        ),
        replies=(
            "How long did you hold the shares before selling them?",
            "What was the holding period for the shares?",
            "I need the holding period to tell long-term from short-term gains. How long did you hold the investment?",
        ),
        draws={"buy": ("money", 100_000, 900_000, 5_000), "sell": ("money", 1_000_000, 2_500_000, 5_000)},
        currencies=("INR",),
        weight=4,
    ),
    Slot(
        "personal_tax",
        "us_income_tax",
        "filing_status",
        ("ordinary_income",),
        cores=(
            "I earned {inc} in wages during 2026.",
            "My ordinary income for tax year 2026 is {inc}.",
            "This year my salary was {inc} and I have no other income.",
        ),
        asks=(
            "How much US federal income tax will I owe?",
            "Estimate my federal tax bill.",
            "What would my federal income tax come to?",
        ),
        replies=(
            "What is your filing status?",
            "What filing status will you use on the return?",
            "I need your filing status to pick the right brackets. What is it?",
        ),
        draws={"inc": ("money", 40_000, 400_000, 1_000)},
        weight=2,
    ),
    Slot(
        "personal_tax",
        "us_standard_deduction",
        "filing_status",
        (),
        cores=(
            "I need my US standard deduction for tax year 2026.",
            "Tell me the standard deduction I get on my 2026 US federal return.",
            "I'm preparing my 2026 US return and want the standard deduction amount.",
        ),
        asks=("Can you work that out for me?", "Please calculate it.", "What is the figure?"),
        replies=(
            "What is your filing status?",
            "What filing status will you use on the return?",
            "I need your filing status to look up the deduction. What is it?",
        ),
        weight=2,
    ),
    Slot(
        "personal_tax",
        "uk_income_tax",
        "region",
        ("gross_income",),
        cores=(
            "My gross pay for 2026-27 is {inc}, all of it non-savings income.",
            "I will earn {inc} before tax in 2026-27 from employment.",
            "Salary of {inc} gross for the 2026-27 tax year.",
        ),
        asks=("How much UK income tax will I pay?", "Please estimate my income tax.", "What does HMRC take on that?"),
        replies=_REGION_REPLIES,
        draws={"inc": ("money", 20_000, 150_000, 500)},
        currencies=("GBP",),
        weight=2,
    ),
    Slot(
        "personal_tax",
        "uk_capital_gains_tax",
        "region",
        ("net_gains", "taxable_income"),
        cores=(
            "I made net capital gains of {gains} on top of taxable income of {ti} in 2026-27.",
            "My 2026-27 taxable income is {ti} and my net gains are {gains}.",
            "After allowances my taxable income is {ti}, and I have {gains} of net gains to report.",
        ),
        asks=(
            "How much capital gains tax will I owe?",
            "Please work out the capital gains tax.",
            "What is the tax on those gains?",
        ),
        replies=_REGION_REPLIES,
        draws={"gains": ("money", 5_000, 120_000, 500), "ti": ("money", 20_000, 150_000, 500)},
        currencies=("GBP",),
    ),
    Slot(
        "personal_tax",
        "uk_allowance",
        "region",
        ("allowance",),
        cores=(
            "I want the dividend allowance that applies for 2026-27.",
            "I need to know my ISA allowance for 2026-27.",
            "I'm checking the 2026-27 dividend allowance for my return.",
        ),
        asks=("Can you look it up?", "Please tell me the amount.", "What is the figure?"),
        replies=_REGION_REPLIES,
    ),
    Slot(
        "corporate_finance",
        "wacc",
        "cost_of_equity_pct",
        ("equity_value", "debt_value", "cost_of_debt_pct"),
        cores=(
            "The company is financed with {eq} of equity and {debt} of debt, and its pre-tax cost of debt is {kd}.",
            "Market value of equity is {eq}, debt is {debt}, and the debt costs {kd} before tax.",
            "Our balance sheet funds {eq} through shares and {debt} through loans at a pre-tax rate of {kd}.",
        ),
        asks=("What is our WACC?", "Compute the weighted average cost of capital.", "Please work out the WACC."),
        replies=(
            "What is the cost of equity?",
            "I need the cost of equity to compute WACC. What is it?",
            "What cost of equity should I use?",
        ),
        draws={
            "eq": ("money", 20_000_000, 900_000_000, 1_000_000),
            "debt": ("money", 5_000_000, 300_000_000, 1_000_000),
            "kd": ("pct", 3, 9, 0.25),
        },
        currencies=("USD", "EUR", "GBP"),
    ),
    Slot(
        "corporate_finance",
        "npv_irr",
        "rate_pct",
        ("cash_flows",),
        cores=(
            "A project costs {out} today and is expected to return {cf1}, {cf2} and {cf3} in the next three years.",
            "Initial outlay is {out}; the cash inflows are {cf1} in year one, {cf2} in year two and {cf3} in year three.",
            "We would spend {out} now and collect {cf1}, then {cf2}, then {cf3} over three years.",
        ),
        asks=(
            "What is the NPV?",
            "Please compute its net present value.",
            "What net present value does it have?",
        ),
        replies=(
            "What discount rate should I use?",
            "I need the discount rate to compute NPV. What rate does the firm require?",
            "What is the project discount rate?",
        ),
        draws={
            "out": ("money", 100_000, 5_000_000, 10_000),
            "cf1": ("money", 40_000, 2_500_000, 10_000),
            "cf2": ("money", 40_000, 2_500_000, 10_000),
            "cf3": ("money", 40_000, 2_500_000, 10_000),
        },
        currencies=("USD", "EUR", "GBP"),
    ),
    Slot(
        "corporate_finance",
        "tvm",
        "n",
        ("pv", "rate_pct"),
        cores=(
            "I put {pv} into an account that pays {rate} a year, compounded annually.",
            "A treasury account holds {pv} and earns {rate} per annum with annual compounding.",
            "We deposit {pv} today at an annual rate of {rate}, compounding once a year.",
        ),
        asks=(
            "What will the balance be at the end?",
            "How much will it have grown to?",
            "Calculate the future value.",
        ),
        replies=(
            "What time horizon should I use?",
            "I need the number of years to compound over. What is it?",
            "What is the number of periods?",
        ),
        draws={"pv": ("money", 10_000, 2_000_000, 5_000), "rate": ("pct", 2, 10, 0.25)},
        currencies=("USD", "EUR", "GBP"),
    ),
    Slot(
        "corporate_finance",
        "real_return",
        "inflation_pct",
        ("nominal_pct",),
        cores=(
            "Our investment pool earned {nom} nominal last year.",
            "My portfolio returned {nom} in nominal terms over the year.",
            "The fund's nominal return came to {nom}.",
        ),
        asks=("What was the real return?", "Convert that to a real return.", "What is the inflation-adjusted return?"),
        replies=(
            "What inflation rate should I use?",
            "I need the rate of inflation over the year. What was it?",
            "What was the inflation rate for that period?",
        ),
        draws={"nom": ("pct", 3, 15, 0.1)},
    ),
    Slot(
        "accounting",
        "gross_margin",
        "cogs",
        ("revenue",),
        cores=(
            "Net sales for the quarter came to {rev}.",
            "The business booked {rev} of revenue for the year.",
            "Our store chain brought in {rev} in sales last month.",
        ),
        asks=(
            "What is the gross margin?",
            "Please compute the gross margin percentage.",
            "Work out the gross margin for me.",
        ),
        replies=(
            "What was the cost of goods sold (COGS)?",
            "I need the cost of goods sold to compute gross margin. What is it?",
            "What were COGS for that period?",
        ),
        draws={"rev": ("money", 500_000, 90_000_000, 10_000)},
        currencies=("USD", "EUR", "GBP"),
    ),
    Slot(
        "accounting",
        "ratio",
        "denominator",
        ("numerator",),
        cores=(
            "Current assets on the balance sheet total {num}.",
            "At year end the company holds {num} in current assets.",
            "Our short-term assets add up to {num} at the reporting date.",
        ),
        asks=("What is the current ratio?", "Compute the current ratio for me.", "Please give me the current ratio."),
        replies=(
            "What are the current liabilities?",
            "I need the current liabilities to compute the current ratio. What are they?",
            "Could you tell me the current liabilities?",
        ),
        draws={"num": ("money", 200_000, 40_000_000, 10_000)},
        currencies=("USD", "EUR", "GBP"),
    ),
    Slot(
        "accounting",
        "ratio",
        "denominator",
        ("numerator",),
        cores=(
            "The firm carries {num} of total debt.",
            "Total borrowings on the balance sheet amount to {num}.",
            "We owe lenders {num} in total.",
        ),
        asks=(
            "What is the debt-to-equity ratio?",
            "Compute our debt-to-equity ratio.",
            "Please give me the debt to equity ratio.",
        ),
        replies=(
            "What is total equity?",
            "I need the total equity to compute debt-to-equity. What is it?",
            "What is the book equity?",
        ),
        draws={"num": ("money", 200_000, 60_000_000, 10_000)},
        currencies=("USD", "EUR", "GBP"),
    ),
    Slot(
        "banking_credit",
        "emi",
        "annual_rate_pct",
        ("principal", "tenure_months"),
        cores=(
            "I am borrowing {principal} on a loan that I will repay over {months} months.",
            "A bank offers me a {principal} loan with a repayment term of {months} months.",
            "The loan amount is {principal} and it runs for {months} months.",
        ),
        asks=(
            "What will my monthly EMI be?",
            "Calculate the monthly installment.",
            "How much is the monthly payment?",
        ),
        replies=(
            "What annual interest rate does the loan carry?",
            "I need the annual interest rate to compute the payment. What is it?",
            "What is the interest rate on the loan?",
        ),
        draws={"principal": ("money", 100_000, 9_000_000, 10_000), "months": ("int", 12, 360, 12)},
        currencies=("USD", "INR", "GBP"),
    ),
    Slot(
        "banking_credit",
        "emi",
        "tenure_months",
        ("principal", "annual_rate_pct"),
        cores=(
            "I am taking a {principal} loan, and the lender quotes {rate} a year.",
            "The lender quotes {rate} a year on a loan of {principal}.",
            "A {principal} loan carries an interest charge of {rate} per year.",
        ),
        asks=("What is the monthly installment?", "Please compute my EMI.", "How much will I pay each month?"),
        replies=(
            "What loan tenure should I use?",
            "Over how many months will you repay the loan?",
            "What is the loan term?",
        ),
        draws={"principal": ("money", 100_000, 9_000_000, 10_000), "rate": ("pct", 6, 14, 0.25)},
        currencies=("USD", "INR", "GBP"),
    ),
    Slot(
        "banking_credit",
        "ratio",
        "denominator",
        ("numerator",),
        cores=(
            "The bank is lending {num} against a property.",
            "A borrower wants a {num} mortgage on a house.",
            "We are asked to finance {num} of a real-estate purchase.",
        ),
        asks=(
            "What is the loan-to-value ratio?",
            "Please compute the loan to value percentage.",
            "What LTV does that give?",
        ),
        replies=(
            "What is the property value?",
            "I need the property value to compute the loan-to-value ratio. What is it?",
            "What is the actual property value?",
        ),
        draws={"num": ("money", 100_000, 9_000_000, 10_000)},
        currencies=("USD", "GBP", "EUR"),
    ),
    Slot(
        "banking_credit",
        "ratio",
        "denominator",
        ("numerator",),
        cores=(
            "The property earns {num} in annual net operating income.",
            "Net operating income for the year is {num}.",
            "Our building generated {num} of operating income net of expenses over the year.",
        ),
        asks=(
            "What is the debt service coverage ratio?",
            "Please compute the DSCR.",
            "What DSCR does that give?",
        ),
        replies=(
            "What is the debt service?",
            "I need the debt service to compute DSCR. What is it?",
            "What is the actual debt service?",
        ),
        draws={"num": ("money", 50_000, 5_000_000, 5_000)},
        currencies=("USD", "GBP", "EUR"),
    ),
    Slot(
        "banking_credit",
        "fd_maturity",
        "years",
        ("principal", "annual_rate_pct"),
        cores=(
            "I opened a fixed deposit with {principal}; the bank pays {rate} a year, compounded quarterly.",
            "We have placed {principal} in a deposit earning {rate} per annum.",
            "A term deposit of {principal} was booked at {rate} annual interest.",
        ),
        asks=(
            "What will it mature to?",
            "How much will the deposit be worth at maturity?",
            "Calculate the maturity amount.",
        ),
        replies=(
            "What is the deposit term?",
            "I need the deposit term to compute the maturity value. What is it?",
            "What is the deposit duration?",
        ),
        draws={"principal": ("money", 50_000, 5_000_000, 5_000), "rate": ("pct", 3, 9, 0.1)},
        currencies=("USD", "INR", "GBP"),
    ),
    Slot(
        "fixed_income",
        "bond_price",
        "coupon_rate_pct",
        ("face_value", "yield_pct", "years"),
        cores=(
            "Consider an annual-pay bond with {face} face value that matures in {yrs} years and is priced to yield "
            "{yld}.",
            "A {yrs}-year bond with a par value of {face} is discounted at a yield of {yld}.",
            "Value a bullet bond: par {face}, {yrs} years left, market yield {yld}.",
        ),
        asks=("What is its price?", "What should it be worth today?", "Please price the bond."),
        replies=(
            "What is the coupon rate?",
            "I need the coupon rate to price the bond. What is it?",
            "What annual coupon does the bond pay?",
        ),
        draws={"face": ("money", 1_000, 100_000, 1_000), "yld": ("pct", 3, 9, 0.1), "yrs": ("int", 3, 20, 1)},
        currencies=("USD", "EUR", "GBP"),
    ),
    Slot(
        "fixed_income",
        "bond_yield",
        "price",
        ("face_value", "coupon_rate_pct", "years"),
        cores=(
            "A {yrs}-year annual-pay bond has {face} par and a {cpn} coupon.",
            "We hold a bond with {face} face value, {cpn} coupon and {yrs} years to run.",
            "Par {face}, coupon {cpn} a year, {yrs} years remaining on this bullet bond.",
        ),
        asks=("What is its yield to maturity?", "Please compute the yield.", "What yield does it offer?"),
        replies=(
            "What is the market price of the bond?",
            "I need the bond price to solve for the yield. What is it?",
            "What is the purchase price of the bond?",
        ),
        draws={"face": ("money", 1_000, 100_000, 1_000), "cpn": ("pct", 2, 9, 0.25), "yrs": ("int", 3, 20, 1)},
        currencies=("USD", "EUR", "GBP"),
    ),
    Slot(
        "fixed_income",
        "bond_price",
        "years",
        ("face_value", "coupon_rate_pct", "yield_pct"),
        cores=(
            "A bullet bond with {face} face value pays a {cpn} annual coupon and the market yield is {yld}.",
            "Par {face}, coupon {cpn}, yield {yld}: that is the bond I am looking at.",
            "Our bond has a {cpn} coupon on {face} of par and currently yields {yld}.",
        ),
        asks=("What is its price?", "What should it be worth today?", "Please price the bond."),
        replies=(
            "How many years to maturity does the bond have?",
            "What is the time to maturity?",
            "I need the years until maturity to price the bond. How many are left?",
        ),
        draws={
            "face": ("money", 1_000, 100_000, 1_000),
            "cpn": ("pct", 2, 9, 0.25),
            "yld": ("pct", 3, 9, 0.1),
        },
        currencies=("USD", "EUR", "GBP"),
    ),
    Slot(
        "fixed_income",
        "macaulay_duration",
        "yield_pct",
        ("face_value", "coupon_rate_pct", "years"),
        cores=(
            "A bullet bond with {face} par, a {cpn} coupon and {yrs} years to maturity.",
            "Our {yrs}-year bond has {face} of par value and pays a {cpn} coupon each year.",
            "Look at a bond: face {face}, coupon {cpn}, {yrs} years until it is repaid.",
        ),
        asks=(
            "What is its Macaulay duration?",
            "Please compute the duration.",
            "How long is the bond's Macaulay duration?",
        ),
        replies=(
            "What is the yield to maturity?",
            "I need the yield to maturity to compute duration. What is it?",
            "What market yield should I use?",
        ),
        draws={"face": ("money", 1_000, 100_000, 1_000), "cpn": ("pct", 2, 9, 0.25), "yrs": ("int", 3, 20, 1)},
        currencies=("USD", "EUR", "GBP"),
    ),
    Slot(
        "investments_portfolio",
        "sip_future_value",
        "annual_return_pct",
        ("monthly_amount", "years"),
        cores=(
            "I invest {amt} every month for {yrs} years in an index fund.",
            "A monthly SIP of {amt} will run for {yrs} years.",
            "I plan to put {amt} aside each month over {yrs} years in a brokerage account.",
        ),
        asks=(
            "What will the corpus be at the end?",
            "How much money will I have at the end?",
            "Please project the future value.",
        ),
        replies=(
            "What annual return should I assume?",
            "What is the expected annual return on the investment?",
            "I need the expected annual return to project the value. What is it?",
        ),
        draws={"amt": ("money", 100, 50_000, 50), "yrs": ("int", 5, 35, 1)},
        currencies=("USD", "INR", "GBP"),
    ),
    Slot(
        "investments_portfolio",
        "portfolio_return",
        "returns_pct",
        ("weights",),
        cores=(
            "The portfolio holds {w1} in a bond fund, {w2} in an equity fund and {w3} in gold. The bond fund returned "
            "{r1} and the equity fund returned {r2}.",
            "Allocation is {w1} real estate, {w2} equities and {w3} commodities; real estate returned {r1} and "
            "equities returned {r2}.",
            "My money is split {w1} in a bond ETF, {w2} in a stock ETF and {w3} in cash; the bond ETF earned {r1} and "
            "the stock ETF earned {r2}.",
        ),
        asks=(
            "What is the portfolio's overall return?",
            "Work out the total portfolio return.",
            "What did the whole portfolio earn?",
        ),
        replies=(
            "What was the return on the third holding?",
            "I need the return on the third holding to compute the portfolio return. What was it?",
            "Could you tell me the return on the third holding?",
        ),
        draws={"r1": ("pct", 2, 14, 0.5), "r2": ("pct", 4, 20, 0.5)},
        third_holdings=("gold", "commodities", "cash"),
    ),
    Slot(
        "investments_portfolio",
        "inflation_adjust",
        "inflation_pct",
        ("amount", "years"),
        cores=(
            "My annual tuition bill is {amt} today and I want the equivalent in {yrs} years.",
            "A pension payout of {amt} a year today will be received {yrs} years from now.",
            "Today's cost of a basket of goods is {amt}; consider a horizon of {yrs} years.",
        ),
        asks=(
            "What will it be worth in prices of that time?",
            "What will it cost then?",
            "Please adjust it for the rise in prices.",
        ),
        replies=(
            "What inflation rate should I assume?",
            "I need the inflation rate for that period. What is it?",
            "What is the rate of inflation to use?",
        ),
        draws={"amt": ("money", 1_000, 500_000, 500), "yrs": ("int", 3, 30, 1)},
        currencies=("USD", "INR", "GBP"),
    ),
)


def validate_slots(slots: tuple[Slot, ...] = ASK_SLOTS) -> None:
    """Raise ValueError unless each slot's prompt gives every other required input of its tool and no more."""
    for slot in slots:
        properties = SCHEMA_BY_NAME[slot.tool]["function"]["parameters"]["properties"]
        required = set(SCHEMA_BY_NAME[slot.tool]["function"]["parameters"]["required"]) - {"solve_for"}
        if not {*slot.given, slot.missing} <= set(properties) or slot.missing not in eval_agent._CLARIFICATION_ALIASES:
            raise ValueError(f"{slot.tool}/{slot.missing}: unknown input")
        if required - set(slot.given) - {slot.missing}:
            raise ValueError(
                f"{slot.tool}/{slot.missing}: the prompt leaves {sorted(required - set(slot.given))} unsaid"
            )
        if slot.missing in slot.given:
            raise ValueError(f"{slot.tool}/{slot.missing}: the deleted input is also given")


def _declared_tools(slot: Slot, rng: random.Random) -> list[dict]:
    siblings = [name for name in DEPARTMENT_TOOLS[slot.department] if name != slot.tool]
    tools = [SCHEMA_BY_NAME[name] for name in [slot.tool, *rng.sample(siblings, min(3, len(siblings)))]]
    tools += rng.sample(SAFE_DISTRACTORS, 2)
    rng.shuffle(tools)
    return copy.deepcopy(tools)


def _third_holding_cue(third: str) -> str:
    return rf"\b(?:returned|earned|gained|lost)\b[^.?!;]*\b{third}\b|\b{third}\b[^.?!;]*\b(?:returned|earned|gained|lost|rose|fell)\b"


def synthetic_ask_rows(department: str, count: int, gates: Gates, seen: set[str], drops: Counter) -> list[Entry]:
    """count one-question rows for department: each prompt supplies every required input of its tool but one."""
    validate_slots()
    slots = [slot for slot in ASK_SLOTS if slot.department == department]
    quotas = _quota(count, {str(i): slot.weight for i, slot in enumerate(slots)})
    entries = []
    for index, slot in enumerate(slots):
        rng = random.Random(f"{SEED}:ask:{department}:{index}")
        combos = list(itertools.product(range(len(slot.cores)), slot.asks, LEADS, slot.currencies))
        rng.shuffle(combos)
        produced = 0
        for core_index, ask, lead, currency in combos:
            if produced == quotas[str(index)]:
                break
            core = slot.cores[core_index]
            values = {name: _draw(rng, spec, currency) for name, spec in slot.draws.items()}
            if "{w1}" in core:
                values.update(_split_weights(rng))
            prompt = f"{lead}{core.format(**values)} {ask}"
            key = re.sub(r"\d", "#", prompt.lower())
            if key in seen:
                continue
            reply = rng.choice(slot.replies)
            row = {
                "messages": [
                    {"role": "system", "content": DEPT_SYSTEM},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": reply},
                ],
                "tools": _declared_tools(slot, rng),
                "reasoning_effort": "none",
            }
            cues = (_third_holding_cue(slot.third_holdings[core_index]),) if slot.third_holdings else ()
            validate_ask_row(row, slot.missing, cues)
            if reason := gates.overlap(row):
                drops[f"ask_synthetic: {reason}"] += 1
                continue
            seen.add(key)
            produced += 1
            meta = {
                "slice": "ask_clarify",
                "source": "synthetic",
                "department": department,
                "tool": slot.tool,
                "missing_field": slot.missing,
                "extra_cues": list(cues),
            }
            entries.append(Entry("ask_clarify", row, meta))
        if produced < quotas[str(index)]:
            raise ValueError(
                f"{slot.tool}/{slot.missing}: only {produced} distinct prompts for a quota of {quotas[str(index)]}"
            )
    return entries


def ask_rows(b28_entries: list[Entry], gates: Gates, drops: Counter, *, per_department: int) -> list[Entry]:
    """per_department ask rows for each department: the B28 rows that pass, then synthetic rows for the rest."""
    entries = list(b28_entries)
    seen = {re.sub(r"\d", "#", e.row["messages"][1]["content"].lower()) for e in entries}
    for department in DEPARTMENTS:
        have = sum(1 for e in b28_entries if e.meta["department"] == department)
        entries += synthetic_ask_rows(department, per_department - have, gates, seen, drops)
    return entries


# ---------- audit ----------
PERSONAL_TAX_ASK_FIELDS = frozenset({"city", "holding_months", "filing_status", "region"})
V7_REPLAY_SLICES = ("convfinqa_replay", "finqa_replay", "bfcl_replay", "india_b28_replay")


def validate_entries(entries: list[Entry], targets: dict = V9_TARGETS) -> dict:
    """Raise ValueError on any breach of the v9 build contract; return the measured shares and counts."""
    counts = Counter(e.slice for e in entries)
    if {name: counts.get(name, 0) for name in {*targets, *counts}} != targets:
        raise ValueError(f"slice counts {dict(counts)} differ from the targets {targets}")
    repeats = max(Counter(b7._canonical_row(e.row) for e in entries).values())
    if repeats > b7.MAX_EXACT_ROW_REPEATS:
        raise ValueError(f"{repeats} exact row repeats, limit is {b7.MAX_EXACT_ROW_REPEATS}")
    for e in entries:
        for text in _assistant_texts(e.row):
            if BARE_PROGRAM.match(text.strip()):
                raise ValueError(f"{e.slice}: bare program reply {text[:60]!r}")
            if ADVICE_WORDING.search(text):
                raise ValueError(f"{e.slice}: advice wording {text[:60]!r}")
    for e in entries:
        if e.slice in FINANCE_NONE_SLICES:
            replies = [json.loads(text) for text in _assistant_texts(e.row)]
            if e.row["tools"] or not all(isinstance(r, dict) and set(r) == {"program"} for r in replies):
                raise ValueError(f"{e.slice}: not a tool-free {{'program': ...}} row")
        if e.slice in ("dept", "ask_clarify"):
            system = _system_text(e.row)
            if system not in (DEPT_SYSTEM, SEC_REPORT_SYSTEM):
                raise ValueError(f"{e.slice}: system-less or off-contract system prompt {system[:40]!r}")
            if (e.meta.get("source") == NEMOTRON_SOURCE) != (system == SEC_REPORT_SYSTEM):
                raise ValueError(f"{e.slice}: SEC_REPORT_SYSTEM belongs to Nemotron rows and only to them")
            if e.meta.get("source") == NEMOTRON_SOURCE and "const_100" in json.dumps(e.row["messages"]):
                raise ValueError("a Nemotron row multiplies by const_100")
    dept = Counter(e.meta.get("category") for e in entries if e.slice == "dept")
    if dept["nemotron"] > MAX_NEMOTRON_ROWS or dept["abstain"] > MAX_DEPT_ABSTAIN_ROWS:
        raise ValueError(
            f"department slice holds {dict(dept)}: limits are {MAX_NEMOTRON_ROWS} Nemotron, {MAX_DEPT_ABSTAIN_ROWS} abstain"
        )
    ask = [e for e in entries if e.slice == "ask_clarify"]
    per_department = Counter(e.meta["department"] for e in ask)
    if any(per_department[d] != targets["ask_clarify"] // len(DEPARTMENTS) for d in DEPARTMENTS):
        raise ValueError(f"ask rows per department {dict(per_department)}")
    if PERSONAL_TAX_ASK_FIELDS - {e.meta["missing_field"] for e in ask if e.meta["department"] == "personal_tax"}:
        raise ValueError("personal_tax ask rows must cover city, holding_months, filing_status and region")
    for e in ask:
        validate_ask_row(e.row, e.meta["missing_field"], tuple(e.meta.get("extra_cues", ())))
    total = sum(completion_chars(e.row) for e in entries)
    share = {
        "dept_plus_ask": sum(completion_chars(e.row) for e in entries if e.slice in ("dept", "ask_clarify")) / total,
        "ask": sum(completion_chars(e.row) for e in ask) / total,
        "bfcl": sum(completion_chars(e.row) for e in entries if e.slice == "bfcl_replay") / total,
    }
    abstain = sum(
        1
        for e in entries
        if e.meta.get("category") == "abstain" or (e.slice == "bfcl_replay" and _assistant_texts(e.row) == ["[]"])
    )
    with_calls = {
        "dept_plus_ask": sum(
            completion_chars_with_calls(e.row) for e in entries if e.slice in ("dept", "ask_clarify")
        ),
        "ask": sum(completion_chars_with_calls(e.row) for e in ask),
        "bfcl": sum(completion_chars_with_calls(e.row) for e in entries if e.slice == "bfcl_replay"),
    }
    total_with_calls = sum(completion_chars_with_calls(e.row) for e in entries)
    stats = {
        "completion_share": {name: round(value, 4) for name, value in share.items()},
        "completion_share_with_tool_calls": {name: round(v / total_with_calls, 4) for name, v in with_calls.items()},
        "abstain_row_share": round(abstain / len(entries), 4),
        "max_exact_row_repeats": repeats,
        "no_tool_json_prog": sum(counts[name] for name in FINANCE_NONE_SLICES),
    }
    if share["dept_plus_ask"] > MAX_DEPT_ASK_SHARE or share["ask"] > MAX_ASK_SHARE or share["bfcl"] < MIN_BFCL_SHARE:
        raise ValueError(f"completion shares {stats['completion_share']} break the dept/ask/BFCL limits")
    if abstain / len(entries) > MAX_ABSTAIN_ROW_SHARE:
        raise ValueError(f"abstain row share {stats['abstain_row_share']} exceeds {MAX_ABSTAIN_ROW_SHARE}")
    return stats


def audit_overlap(entries: list[Entry], gates: Gates) -> int:
    """Raise ValueError on the first row any held-out corpus names a reason for; return the rows audited."""
    for position, e in enumerate(entries):
        gate = gates.replay_overlap if e.slice in V7_REPLAY_SLICES else gates.overlap
        if reason := gate(e.row):
            raise ValueError(f"{e.slice} row {position}: {reason}")
    return len(entries)


def verify_v7_parity(entries: list[Entry], v7_canonical: set[str]) -> int:
    """Raise ValueError unless every replayed v7 row is byte-identical to a v7 continuation row; return the count."""
    replayed = [e for e in entries if e.slice in V7_REPLAY_SLICES]
    for e in replayed:
        if b7._canonical_row(e.row) not in v7_canonical:
            raise ValueError(f"{e.slice} row is not a row of the v7 continuation")
    return len(replayed)


def order_entries(entries: list[Entry]) -> list[Entry]:
    """The continuation order: a stable hash of each row's slice and position, so no input order leaks through."""
    seen = Counter()
    tagged = []
    for e in entries:
        tagged.append((f"{e.slice}:{seen[e.slice]}", e))
        seen[e.slice] += 1
    return [e for _, e in sorted(tagged, key=lambda pair: stable_key(pair[0]))]


# ---------- build ----------
def _load_pipeline() -> SimpleNamespace:
    """The v5 and v6 builders and the B28 gate modules, which import their siblings by bare name."""
    import assemble_b28  # noqa: PLC0415
    import build_v5 as v5  # noqa: PLC0415
    import build_v6 as v6  # noqa: PLC0415
    import gen_nocall  # noqa: PLC0415
    from datasets import Dataset  # noqa: PLC0415

    from halo.data.pipeline.coordinated_map import coordinated_pack  # noqa: PLC0415

    return SimpleNamespace(
        assemble_b28=assemble_b28,
        v5=v5,
        v6=v6,
        gen_nocall=gen_nocall,
        Dataset=Dataset,
        coordinated_pack=coordinated_pack,
    )


def build_gates(args, p: SimpleNamespace, test_rows: list[dict]) -> Gates:
    """Held-out overlap gates (v5 pool, BFCL, India-200, departments-240, fresh_99) and the tool-result replay."""
    holdout_inputs = {
        key: p.v5.read_pinned(args.inputs / filename, digest)
        for key, (filename, digest) in p.v5.FINPILOT_FILES.items()
        if key not in {"india_train", "india_test"}
    }
    holdout = p.v5.load_holdout(args.src, holdout_inputs, test_rows, with_sft_test=True)
    corpora, bfcl_names, _ = p.gen_nocall.build_corpora(
        args.inputs / "india_eval.jsonl", args.b48b / "test.jsonl", args.bfcl, args.candidates
    )
    fresh = p.assemble_b28.Corpus("fresh_99")
    for line in holdout_inputs["fresh"].decode().splitlines():
        if line.strip():
            fresh.add_item(json.loads(line))
    corpora.append(fresh)
    replay_corpora = [c for c in corpora if c.name in ("b27-candidates", "fresh_99")]

    def replay_overlap(row: dict) -> str | None:
        keys = p.assemble_b28.row_call_keys(row)
        for corpus in replay_corpora:
            if why := corpus.hit(_user_texts(row), keys):
                return f"{corpus.name}:{why}"
        return None

    return Gates(
        overlap=lambda row: holdout.hit([], [], p.v5.user_turns(row), ())
        or p.gen_nocall.gate_hit(row, corpora, bfcl_names),
        replay_overlap=replay_overlap,
        replays=p.assemble_b28.row_passes_replay,
    )


def _entries(name: str, rows: list[dict]) -> list[Entry]:
    return [Entry(name, row) for row in rows]


def build(args) -> dict:
    p = _load_pipeline()
    v5, v6 = p.v5, p.v6
    drops = Counter()
    v7_rows = v6.read_rows(args.v7 / "continuation.jsonl", V7_CONTINUATION_SHA256)
    test_rows = v6.read_rows(args.b48b / "test.jsonl", v5.EXPECTED_TEST_SHA256)
    if hashlib.sha256((args.candidates / "all_departments.jsonl").read_bytes()).hexdigest() != DEPARTMENTS_240_SHA256:
        raise ValueError("candidates/all_departments.jsonl is not the pinned departments-240 file")
    gates = build_gates(args, p, test_rows)
    v5_manifest = json.loads(v5.read_pinned(args.v5 / "manifest.json", v6.V5_MANIFEST_SHA256))
    b48b_manifest = json.loads(v5.read_pinned(args.b48b / "manifest.json", b7.B48B_MANIFEST_SHA256))
    b48b_rows = v6.read_rows(args.b48b / "train.jsonl", b7.B48B_TRAIN_SHA256)
    buckets = clean_pools(b7._classify_b48b_rows(b48b_rows, v5_manifest, b48b_manifest, india_system=v6.SYSTEM))
    scorers = load_finance_scorers(args.scorers)
    for name in ("tatqa_calculate", "tatqa_arithmetic", "tatqa_direct", "tatqa_scaled_answer"):
        buckets[name] = without_overlap(buckets[name], gates.overlap, drops, name)

    slices = {
        "finance_none_finqa": _entries(
            "finance_none_finqa",
            finance_none_slice(
                buckets["finqa"],
                "finqa",
                V9_TARGETS["finance_none_finqa"],
                "finance_none_finqa",
                scorers["finqa"],
                drops,
                gates.overlap,
            ),
        ),
        "finance_none_convfinqa": _entries(
            "finance_none_convfinqa",
            finance_none_slice(
                [*buckets["convfinqa"], *buckets["convfinqa_calculate"]],
                "convfinqa",
                V9_TARGETS["finance_none_convfinqa"],
                "finance_none_convfinqa",
                scorers["convfinqa"],
                drops,
                gates.overlap,
            ),
        ),
    }
    for name, rows in {**finance_replay_slices(buckets, V9_TARGETS), **tatqa_slices(buckets, V9_TARGETS)}.items():
        slices[name] = _entries(name, rows)
    bfcl, india = split_v7_rows(v7_rows)
    slices["bfcl_replay"] = _entries("bfcl_replay", bfcl)
    slices["india_b28_replay"] = _entries(
        "india_b28_replay", select_india_rows(india, V9_TARGETS["india_b28_replay"], gates, drops)
    )
    pool = v6.read_rows(args.dept / "continuation_v8_dept.jsonl", DEPT_POOL_SHA256)
    dept_manifest = json.loads((args.dept / "manifest.json").read_text())
    if dept_manifest["sha256"]["continuation_v8_dept"] != DEPT_POOL_SHA256:
        raise ValueError("The department manifest does not describe the pinned department pool")
    provenance = dept_manifest["row_provenance"]
    slices["dept"] = select_dept_rows(pool, provenance, gates, drops)
    b28_rows = v6.read_rows(args.b28 / "distill.jsonl", B28_DISTILL_SHA256)
    b28_manifest = json.loads((args.b28 / "manifest.json").read_text())
    if b28_manifest["sha256"] != B28_DISTILL_SHA256:
        raise ValueError("The B28 manifest does not describe the pinned B28 distill file")
    b28_ask = select_b28_ask_rows(
        b28_rows, b28_manifest["provenance"], gates, drops, per_department=ASK_B28_PER_DEPARTMENT
    )
    slices["ask_clarify"] = ask_rows(b28_ask, gates, drops, per_department=ASK_ROWS_PER_DEPARTMENT)

    entries = [e for name in V9_TARGETS for e in slices[name]]
    stats = validate_entries(entries)
    parity = verify_v7_parity(entries, {b7._canonical_row(r) for r in v7_rows})
    audited = audit_overlap(entries, gates)
    v7_replay_full_gate_hits = sum(1 for e in entries if e.slice in V7_REPLAY_SLICES and gates.overlap(e.row))
    ordered = order_entries(entries)

    measure = v6.row_tokens(args.src / "tokenizer")
    lengths = [measure(e.row) for e in ordered]
    if (longest := max(lengths)) >= v5.MAX_ROW_TOKENS:
        raise ValueError(f"A row has {longest} tokens, limit is {v5.MAX_ROW_TOKENS - 1}")
    packed = len(
        p.coordinated_pack(
            p.Dataset.from_dict({"input_ids": [[0] * n for n in lengths]}), v5.MAX_ROW_TOKENS, num_proc=1
        )
    )
    if packed > PACKED_LIMIT:
        raise ValueError(f"v9 continuation needs {packed} packed rows, limit is {PACKED_LIMIT}")

    args.out.mkdir(parents=True, exist_ok=True)
    hashes = {
        "continuation": v6.write_rows(args.out / "continuation.jsonl", [e.row for e in ordered]),
        "test": v6.write_rows(args.out / "test.jsonl", test_rows),
    }
    if hashes["test"] != v5.EXPECTED_TEST_SHA256:
        raise ValueError("Frozen test split digest changed")
    ask_entries = [e for e in ordered if e.slice == "ask_clarify"]
    manifest = {
        "sha256": hashes,
        "inputs": {
            "v7_continuation": V7_CONTINUATION_SHA256,
            "dept_pool": DEPT_POOL_SHA256,
            "b28_distill": B28_DISTILL_SHA256,
        },
        "slice_counts": {name: len(slices[name]) for name in V9_TARGETS},
        "continuation_rows": len(ordered),
        "continuation_packed_rows": packed,
        "max_train_row_tokens": longest,
        "completion_metric": "assistant content characters (N09); completion_share_with_tool_calls adds each call's JSON",
        **stats,
        "v7_replay_rows_verified": parity,
        "overlap_hits": 0,
        "overlap_rows_audited": audited,
        "v7_replay_rows_hitting_the_full_gate": v7_replay_full_gate_hits,
        "ask_by_department_and_source": {
            f"{d}:{s}": sum(1 for e in ask_entries if e.meta["department"] == d and e.meta["source"] == s)
            for d in DEPARTMENTS
            for s in ("b28", "synthetic")
        },
        "ask_by_field": dict(sorted(Counter(e.meta["missing_field"] for e in ask_entries).items())),
        "dept_by_department": dict(
            sorted(Counter(e.meta["department"] for e in ordered if e.slice == "dept").items())
        ),
        "dept_nemotron_rows": sum(1 for e in ordered if e.meta.get("category") == "nemotron"),
        "dept_abstain_rows": sum(1 for e in ordered if e.meta.get("category") == "abstain"),
        "rejected_candidates": dict(sorted(drops.items())),
        "row_provenance": [
            {"index": i, **e.meta} for i, e in enumerate(ordered) if e.slice in ("dept", "ask_clarify")
        ],
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v7", "v5", "b48b", "dept", "src", "inputs", "bfcl", "candidates", "scorers", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--b28", type=Path, default=Path(__file__).resolve().parent / "data" / "b28")
    manifest = build(parser.parse_args())
    print(json.dumps({k: v for k, v in manifest.items() if k != "row_provenance"}, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
