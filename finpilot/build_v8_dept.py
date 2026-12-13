"""Build FinPilot v8 department training data (continuation_v8_dept.jsonl) at scale.

Combines two tool-verified, permissively licensed sources across 6 finance departments
(corporate_finance, accounting, banking_credit, investments, personal_finance_us_eu, india_tax):

1. nvidia/Nemotron-SpecializedDomains-Finance-v1 (CC-BY-4.0): numeric SEC 10-K/10-Q rows
   rewritten as ``calculate`` tool-call turns; kept only when ``fincalc.calculate`` agrees with
   the dataset answer within production scorer tolerance and every operand appears verbatim in a
   compact excerpt of the SEC filing. Qualitative rows are excluded.
2. Teacher-generated department questions on partner credits (Nebius + Baseten, MIT/Apache-2.0
   teachers only): teacher authors realistic user prompts and tool arguments; ``fintools`` /
   ``calculate`` compute every numeric answer; every row passes ``gen_data.validate_tool_arguments``,
   byte-exact replay, jurisdiction checks, zero unsourced numbers, and the full B48b overlap audit.

All rows render in exact v6 / B48b format (``messages``, ``tools``, ``reasoning_effort: "none"``)
for ``finpilot/train_v6.py``, with full provenance and per-department metrics in ``manifest.json``.
"""

# CLI commands print structured summaries to stdout.
# ruff: noqa: T201

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from datasets import Dataset

from halo.data.pipeline.coordinated_map import coordinated_pack

if __package__:
    from . import assemble_b28, gen_data, gen_nocall, jurisdiction
    from . import build_v5 as v5
    from . import build_v6 as b6
    from .fintools import ALL_TOOL_SCHEMAS, ALL_TOOLS, TOOL_SCHEMAS, call_tool, format_money
    from .gen_abstain import DISTRACTOR_SCHEMAS
    from .gen_dept_eval import DEPT_SYSTEM
    from .sources import nemotron_finance as nemotron
    from .verify_distill import SYSTEM as DISTILL_SYSTEM
    from .verify_distill import numbers_in
else:
    import assemble_b28
    import build_v5 as v5
    import build_v6 as b6
    import gen_data
    import gen_nocall
    import jurisdiction
    from fintools import ALL_TOOL_SCHEMAS, ALL_TOOLS, TOOL_SCHEMAS, call_tool, format_money
    from gen_abstain import DISTRACTOR_SCHEMAS
    from gen_dept_eval import DEPT_SYSTEM
    from sources import nemotron_finance as nemotron
    from verify_distill import SYSTEM as DISTILL_SYSTEM
    from verify_distill import numbers_in

DEPARTMENTS = (
    "corporate_finance",
    "accounting",
    "banking_credit",
    "investments",
    "personal_finance_us_eu",
    "india_tax",
)

# Hard spend caps (USD) enforced before every API request.
HARD_NEBIUS_CAP_USD = 20.0
HARD_BASETEN_CAP_USD = 20.0
HARD_TOTAL_CAP_USD = 40.0

# Published partner API endpoints and per-token USD pricing for MIT / Apache-2.0 teachers only.
PROVIDERS = {
    "nebius": {
        "base_url": "https://api.tokenfactory.nebius.com/v1/chat/completions",
        "env_key": "NEBIUS_API_KEY",
        "models": {
            "Qwen/Qwen3-30B-A3B-Instruct-2507": {"in": 0.10 / 1e6, "out": 0.30 / 1e6, "license": "Apache-2.0"},
            "openai/gpt-oss-120b": {"in": 0.15 / 1e6, "out": 0.60 / 1e6, "license": "Apache-2.0"},
            "deepseek-ai/DeepSeek-V4.1-Flash-1017": {"in": 0.30 / 1e6, "out": 1.20 / 1e6, "license": "MIT"},
            "zai-org/GLM-5.3-Flash": {"in": 0.15 / 1e6, "out": 0.50 / 1e6, "license": "MIT"},
        },
        "default_model": "Qwen/Qwen3-30B-A3B-Instruct-2507",
    },
    "baseten": {
        "base_url": "https://inference.baseten.co/v1/chat/completions",
        "env_key": "BASETEN_API_KEY",
        "models": {
            "openai/gpt-oss-120b": {"in": 0.10 / 1e6, "out": 0.50 / 1e6, "license": "Apache-2.0"},
            "zai-org/GLM-5.3-Flash": {"in": 0.15 / 1e6, "out": 0.50 / 1e6, "license": "MIT"},
            "deepseek-ai/DeepSeek-V4.1-Flash-1017": {"in": 0.30 / 1e6, "out": 1.20 / 1e6, "license": "MIT"},
        },
        "default_model": "openai/gpt-oss-120b",
    },
}

SCHEMA_BY_NAME = {s["function"]["name"]: s for s in ALL_TOOL_SCHEMAS}
INDIA_NINE_NAMES = [s["function"]["name"] for s in TOOL_SCHEMAS]
# Exclude distractor names that collide with BFCL v4 function names so declared tool lists never trigger BFCL overlap.
_BFCL_COLLIDING_DISTRACTORS = frozenset({"get_weather_forecast", "send_email"})
SAFE_DISTRACTOR_SCHEMAS = [s for s in DISTRACTOR_SCHEMAS if s["function"]["name"] not in _BFCL_COLLIDING_DISTRACTORS]

# Department -> tool groups, currencies, and scenario contexts for teacher generation.
DEPT_TOOL_SPECS = {
    "corporate_finance": {
        "tools": ["wacc", "npv_irr", "tvm", "percent_change", "real_return"],
        "adjacent": ["ratio", "gross_margin", "bond_price", "bond_yield", "portfolio_return"],
        "currencies": ["USD", "EUR", "GBP"],
        "personas": [
            "CFO evaluating a factory expansion",
            "corporate development analyst pricing an acquisition",
            "FP&A manager building a 5-year capital budget",
            "treasury director reviewing cost of capital",
            "private equity associate modeling project IRR",
            "SaaS VP of Finance comparing YoY ARR growth",
            "manufacturing controller assessing equipment replacement",
            "energy project finance analyst discounting cash flows",
        ],
    },
    "accounting": {
        "tools": ["gross_margin", "ratio", "percent_change"],
        "adjacent": ["wacc", "npv_irr", "tvm", "real_return", "emi"],
        "currencies": ["USD", "EUR", "GBP"],
        "personas": [
            "staff accountant closing quarterly financials",
            "audit associate checking liquidity and solvency ratios",
            "retail controller analyzing product-line gross profit",
            "credit analyst reviewing working capital coverage",
            "financial reporting manager comparing operating margins",
            "industrial CFO tracking SG&A share of revenue",
            "ecommerce finance lead reviewing COGS and contribution margin",
            "CPA preparing common-size income statement ratios",
        ],
    },
    "banking_credit": {
        "tools": ["emi", "ratio", "tvm", "fd_maturity"],
        "adjacent": ["wacc", "gross_margin", "bond_yield", "bond_price", "inflation_adjust"],
        "currencies": ["USD", "INR"],
        "personas": [
            "commercial loan officer calculating DSCR and LTV",
            "mortgage underwriter checking monthly payment and total interest",
            "corporate banker evaluating debt-to-EBITDA and interest coverage",
            "treasury specialist pricing a term deposit maturity",
            "auto-loan desk analyst solving monthly loan amortization",
            "small-business borrower comparing loan tenures",
            "real-estate credit analyst sizing leverage ratios",
            "retail banking advisor quoting fixed deposit returns",
        ],
    },
    "investments": {
        "tools": [
            "bond_price",
            "bond_yield",
            "macaulay_duration",
            "portfolio_return",
            "sip_future_value",
            "fd_maturity",
            "inflation_adjust",
            "retirement_corpus",
            "real_return",
        ],
        "adjacent": ["wacc", "npv_irr", "tvm", "ratio", "goal_plan"],
        "currencies": ["USD", "INR"],
        "personas": [
            "fixed-income desk analyst pricing annual-pay corporate bonds",
            "bond portfolio manager computing Macaulay duration and YTM",
            "multi-asset allocator measuring weighted portfolio return",
            "wealth advisor projecting long-term SIP accumulation",
            "pension analyst adjusting future payouts for inflation",
            "institutional fixed-income researcher checking bullet bond yield",
            "endowment manager computing real return after inflation",
            "individual investor planning retirement corpus growth",
        ],
    },
    "personal_finance_us_eu": {
        "tools": [
            "us_income_tax",
            "us_standard_deduction",
            "us_retirement_limit",
            "uk_income_tax",
            "uk_capital_gains_tax",
            "uk_allowance",
            "emi",
            "goal_plan",
            "sip_future_value",
            "retirement_corpus",
            "inflation_adjust",
            "parse_money",
            "format_money",
            "round_money",
        ],
        "adjacent": ["tvm", "real_return", "percent_change", "portfolio_return"],
        "currencies": ["USD", "GBP", "EUR"],
        "personas": [
            "US software engineer estimating 2026 federal tax and 401(k) limit",
            "married US couple filing jointly with long-term capital gains",
            "US head-of-household taxpayer checking standard deduction and IRA catch-up",
            "London salaried professional computing 2026-27 UK income tax above £100k taper",
            "UK investor estimating capital gains tax on share disposals in England",
            "Wales household checking ISA and dividend allowances for 2026-27",
            "US homebuyer estimating 30-year USD mortgage payments and college goal plan",
            "European expat normalizing and formatting EUR and GBP financial amounts",
        ],
    },
    "india_tax": {
        "tools": [
            "income_tax",
            "equity_capital_gains",
            "hra_exemption",
            "emi",
            "sip_future_value",
            "fd_maturity",
            "goal_plan",
            "retirement_corpus",
            "inflation_adjust",
        ],
        "adjacent": ["ratio", "percent_change", "real_return"],
        "currencies": ["INR"],
        "personas": [
            "salaried software engineer in Bengaluru comparing FY 2026-27 old vs new regime",
            "Mumbai marketing manager computing HRA exemption under Rule 279",
            "Pune retail equity investor checking LTCG and STCG tax with loss set-off",
            "Hyderabad homebuyer planning a home loan EMI and goal SIP in rupees",
            "Chennai family estimating retirement corpus and inflation-adjusted expenses",
            "Delhi salaried employee near the ₹12 lakh rebate / marginal relief boundary",
            "Ahmedabad investor comparing FD maturity and step-up SIP returns",
            "Kolkata taxpayer checking deductions under old regime vs new regime",
        ],
    },
}

# Tools that only accept specific currencies.
USD_ONLY_TOOLS = frozenset({"us_income_tax", "us_standard_deduction", "us_retirement_limit"})
GBP_ONLY_TOOLS = frozenset({"uk_income_tax", "uk_capital_gains_tax", "uk_allowance"})
INR_ONLY_TOOLS = frozenset({"income_tax", "equity_capital_gains", "hra_exemption"})
UNIVERSAL_INR_USD_TOOLS = frozenset(
    {"emi", "sip_future_value", "fd_maturity", "inflation_adjust", "goal_plan", "retirement_corpus"}
)
LOCALE_TOOLS = frozenset({"parse_money", "format_money", "round_money"})
MAX_CALL_REPEATS = 4
NEMOTRON_ATTRIBUTION = "nvidia/Nemotron-SpecializedDomains-Finance-v1 (CC-BY-4.0); row_provenance source_id nemotron:<uuid> names each row"
MONEY_SYM = {"USD": "$", "GBP": "£", "EUR": "€", "INR": "₹"}


# ---------- Budget tracker & partner API client ----------


class BudgetExceededError(RuntimeError):
    """Raised before dispatching a call that would exceed a hard provider or total spend cap."""


class BudgetTracker:
    """Thread-safe hard-capped spend tracker with worst-case pre-reservation."""

    def __init__(
        self,
        nebius_cap: float = HARD_NEBIUS_CAP_USD,
        baseten_cap: float = HARD_BASETEN_CAP_USD,
        total_cap: float = HARD_TOTAL_CAP_USD,
        log_path: Path | None = None,
    ):
        if nebius_cap > HARD_NEBIUS_CAP_USD or baseten_cap > HARD_BASETEN_CAP_USD or total_cap > HARD_TOTAL_CAP_USD:
            raise ValueError("Spend caps cannot exceed hard brief ceilings ($20 Nebius, $20 Baseten, $40 total)")
        self.caps = {"nebius": float(nebius_cap), "baseten": float(baseten_cap)}
        self.total_cap = float(total_cap)
        self.spent = {"nebius": 0.0, "baseten": 0.0}
        self.reserved = {"nebius": 0.0, "baseten": 0.0}
        self.tokens = {
            "nebius": {"in": 0, "out": 0, "calls": 0},
            "baseten": {"in": 0, "out": 0, "calls": 0},
        }
        self.log_path = log_path
        self._lock = threading.Lock()

    def reserve(self, provider: str, max_cost_usd: float) -> None:
        with self._lock:
            p_proj = self.spent[provider] + self.reserved[provider] + max_cost_usd
            t_proj = sum(self.spent.values()) + sum(self.reserved.values()) + max_cost_usd
            if p_proj > self.caps[provider] or t_proj > self.total_cap:
                raise BudgetExceededError(
                    f"Budget cap hit for {provider}: spent=${self.spent[provider]:.4f}, "
                    f"reserved=${self.reserved[provider]:.4f}, next=${max_cost_usd:.4f}, "
                    f"cap=${self.caps[provider]:.2f} (total cap=${self.total_cap:.2f})"
                )
            self.reserved[provider] += max_cost_usd

    def settle(
        self,
        provider: str,
        model: str,
        reserved_usd: float,
        in_tokens: int,
        out_tokens: int,
        tag: str = "",
    ) -> float:
        rates = PROVIDERS[provider]["models"][model]
        actual = in_tokens * rates["in"] + out_tokens * rates["out"]
        with self._lock:
            self.reserved[provider] = max(0.0, self.reserved[provider] - reserved_usd)
            self.spent[provider] += actual
            self.tokens[provider]["in"] += in_tokens
            self.tokens[provider]["out"] += out_tokens
            self.tokens[provider]["calls"] += 1
            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                entry = {
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "provider": provider,
                    "model": model,
                    "tag": tag,
                    "in_tokens": in_tokens,
                    "out_tokens": out_tokens,
                    "usd": round(actual, 6),
                    "provider_total_usd": round(self.spent[provider], 6),
                }
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry) + "\n")
        return actual

    def summary(self) -> dict:
        with self._lock:
            return {
                "spent_usd": {k: round(v, 5) for k, v in self.spent.items()},
                "total_usd": round(sum(self.spent.values()), 5),
                "tokens": {k: dict(v) for k, v in self.tokens.items()},
                "caps_usd": dict(self.caps),
            }


def call_partner_chat(
    provider: str,
    model: str,
    messages: list[dict],
    budget: BudgetTracker,
    *,
    max_tokens: int = 2400,
    temperature: float = 0.7,
    tag: str = "",
    retries: int = 5,
) -> tuple[str, dict]:
    """Call an OpenAI-compatible partner chat endpoint with hard budget reservation and retries."""
    cfg = PROVIDERS[provider]
    if model not in cfg["models"]:
        raise ValueError(f"Unapproved or unpriced model {model!r} for {provider}")
    api_key = os.environ.get(cfg["env_key"])
    if not api_key:
        raise RuntimeError(f"Missing {cfg['env_key']} in environment (use ops/factory/withkeys)")

    rates = cfg["models"][model]
    est_in = max(500, sum(len(m.get("content", "")) for m in messages) // 3)
    worst_usd = est_in * rates["in"] * 1.5 + max_tokens * rates["out"] * 1.2
    budget.reserve(provider, worst_usd)

    body: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if "gpt-oss" in model:
        body["reasoning_effort"] = "low"
    payload = json.dumps(body).encode("utf-8")

    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            cfg["base_url"],
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "finpilot-n04-dept-data",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            usage = data.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens") or est_in)
            out_tok = int(usage.get("completion_tokens") or 0)
            budget.settle(provider, model, worst_usd, in_tok, out_tok, tag=tag)
            choice = (data.get("choices") or [{}])[0]
            content = (choice.get("message") or {}).get("content") or ""
            return content, {"in_tokens": in_tok, "out_tokens": out_tok}
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504, 529) and attempt + 1 < retries:
                time.sleep(min(30.0, 2.0 * (2**attempt) + random.random()))
                continue
            budget.settle(provider, model, worst_usd, 0, 0, tag=f"{tag}:http_{exc.code}")
            raise
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(min(15.0, 1.5 * (2**attempt)))
                continue
            budget.settle(provider, model, worst_usd, 0, 0, tag=f"{tag}:err")
            raise
    budget.settle(provider, model, worst_usd, 0, 0, tag=f"{tag}:failed")
    raise RuntimeError(f"API call failed after {retries} attempts: {last_err}")


def extract_json_payload(text: str):
    """Parse a JSON object or array from an LLM response (handling markdown code fences)."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except ValueError:
        pass
    for opener, closer in (("[", "]"), ("{", "}")):
        start = cleaned.find(opener)
        end = cleaned.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except ValueError:
                continue
    return None


# ---------- Source 1: Nemotron program extraction via partner teacher ----------

NEMOTRON_EXTRACT_SYSTEM = (
    "You convert SEC 10-K/10-Q numeric QA pairs into exact FinQA `calculate` programs. "
    "Return ONLY valid JSON with no markdown or commentary."
)


def _nemotron_extract_prompt(batch: list[dict]) -> str:
    items = [
        {
            "uuid": c["uuid"],
            "question": c["question"],
            "answer": c["answer"][:1400],
        }
        for c in batch
    ]
    return (
        "For each SEC QA item below, decide if the answer computes ONE clean numeric result from concrete "
        "filing figures (NOT a multi-company comparison with two separate answers, NOT qualitative commentary, and "
        "NOT missing data).\n"
        "If yes, write a valid FinQA `calculate` program:\n"
        "- Comma-space separated two-argument flat steps ONLY: `add(a, b)`, `subtract(a, b)`, `multiply(a, b)`, `divide(a, b)`, `exp(a, b)`.\n"
        "- NEVER nest functions (WRONG: `divide(10, add(2, 3))`; RIGHT: `add(2, 3), divide(10, #0)`).\n"
        "- NEVER use `#0` in step 0 or `#k` before step k exists (`#0` = result of step 0, `#1` = result of step 1, etc.).\n"
        "- NEVER prefix filing numbers with `const_` (WRONG: `divide(const_3343, const_3439)`; RIGHT: `divide(3343, 3439)`). Use `const_100` ONLY for the literal 100 and `const_m1` ONLY for -1.\n"
        "- ALWAYS use the RAW numbers from the SEC filing (NOT intermediate sums/averages computed in the answer text!)\n"
        "- NO `table_*` ops; NO `%` signs inside numbers.\n"
        "- If the question asks for a percentage/margin/rate/ratio/ROE/ROA, end with `divide(...)` (decimal ratio) OR `multiply(#k, const_100)` and set `answer_is_percent: true`.\n"
        "- `dataset_answer` MUST be the exact numeric value written in `answer` (e.g. `31.0` or `0.972` or `4.26`).\n"
        "- `department`: one of `corporate_finance`, `accounting`, `banking_credit`, `investments`.\n"
        "- `keywords`: 2-4 exact line-item phrases from the filing.\n\n"
        "Examples:\n"
        '1) Answer says "Net earnings $3,343M, equity $3,127M and $3,751M, avg $3,439M, ROE = 3343/3439 = 97.2%":\n'
        '   {"uuid":"ex1","is_single_numeric":true,"department":"corporate_finance","program":"add(3127, 3751), divide(#0, 2), divide(3343, #1)","dataset_answer":97.2,"answer_is_percent":true,"keywords":["Net earnings","Stockholders equity"]}\n'
        '2) Answer says "Operating income $14,219M + D&A $1,897M = EBITDA $16,116M; revenue $51,904M; margin = 31.05%":\n'
        '   {"uuid":"ex2","is_single_numeric":true,"department":"accounting","program":"add(14219, 1897), divide(#0, 51904)","dataset_answer":31.05,"answer_is_percent":true,"keywords":["Operating income","Depreciation","Revenue"]}\n'
        '3) Answer says "Pre-tax income $8,033M + interest $1,977M = EBIT $10,010M; interest expense $2,352M; coverage = 4.26x":\n'
        '   {"uuid":"ex3","is_single_numeric":true,"department":"banking_credit","program":"add(8033, 1977), divide(#0, 2352)","dataset_answer":4.26,"answer_is_percent":false,"keywords":["Income before tax","Interest expense"]}\n\n'
        "Return ONLY a JSON array with one object per input item in order.\n\n"
        f"Items:\n{json.dumps(items, ensure_ascii=False)}"
    )


def extract_nemotron_batch(
    candidates: list[dict],
    out_path: Path,
    budget: BudgetTracker,
    *,
    provider: str = "nebius",
    model: str | None = None,
    batch_size: int = 8,
    workers: int = 4,
) -> dict:
    """Extract FinQA calculate programs for Nemotron candidates and verify each deterministically."""
    model = model or PROVIDERS[provider]["default_model"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_uuids: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_uuids.add(json.loads(line)["uuid"])

    todo = [c for c in candidates if c["uuid"] not in done_uuids]
    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    write_lock = threading.Lock()
    stats = Counter()

    def process_batch(b_idx: int, batch: list[dict]) -> None:
        msgs = [
            {"role": "system", "content": NEMOTRON_EXTRACT_SYSTEM},
            {"role": "user", "content": _nemotron_extract_prompt(batch)},
        ]
        try:
            reply, _ = call_partner_chat(
                provider,
                model,
                msgs,
                budget,
                max_tokens=4096,
                temperature=0.0,
                tag=f"nemotron_b{b_idx}",
            )
        except BudgetExceededError:
            with write_lock:
                stats["budget_stopped"] += len(batch)
            return
        except Exception as exc:
            with write_lock:
                stats[f"api_error:{type(exc).__name__}"] += len(batch)
            return

        parsed = extract_json_payload(reply)
        if not isinstance(parsed, list):
            with write_lock:
                stats["json_parse_fail"] += len(batch)
            return
        by_uid = {str(item.get("uuid") or ""): item for item in parsed if isinstance(item, dict)}
        records = []
        for cand in batch:
            ext = by_uid.get(cand["uuid"])
            if ext is None:
                stats["missing_in_batch_reply"] += 1
                continue
            row, err, meta = nemotron.verify_and_build_row(cand, ext)
            rec = {
                "uuid": cand["uuid"],
                "extraction": ext,
                "provider": provider,
                "model": model,
                "passed": row is not None,
                "error": err,
                "meta": meta,
            }
            records.append(rec)
        with write_lock, out_path.open("a", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if rec["passed"]:
                    stats["passed"] += 1
                else:
                    stats[f"reject:{rec['error']}"] += 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(process_batch, idx, b) for idx, b in enumerate(batches)]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    attempted = stats["passed"] + sum(v for k, v in stats.items() if k.startswith("reject:"))
    pass_rate = (stats["passed"] / attempted) if attempted else 0.0
    return {
        "provider": provider,
        "model": model,
        "already_done": len(done_uuids),
        "attempted": attempted,
        "passed": stats["passed"],
        "pass_rate": round(pass_rate, 4),
        "breakdown": dict(stats),
        "budget": budget.summary(),
    }


# ---------- Source 2: Teacher-generated department questions + tool-computed answers ----------


def _fmt_num(x: float | int, places: int = 2) -> str:
    if isinstance(x, int) or (isinstance(x, float) and x.is_integer()):
        return f"{int(round(x)):,}"
    text = f"{x:,.{places}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _fmt_pct(x: float | int, places: int = 2) -> str:
    text = f"{float(x):.{places}f}".rstrip("0").rstrip(".")
    if text == "-0":
        text = "0"
    return f"{text}%"


def _fmt_cur(amount: float | int, currency: str, places: int = 2) -> str:
    if currency == "EUR":
        return format_money(float(amount), "EUR", locale="en-US", places=places)["formatted"]
    return format_money(float(amount), currency, places=places)["formatted"]


def render_tool_answer(name: str, args: dict, output: dict, currency: str, variant: int = 0) -> str:
    """Deterministically render a concise, accurate final reply strictly from tool output."""
    cur = output.get("currency") or args.get("currency") or currency
    if cur not in MONEY_SYM:
        cur = "USD"
    places = 0 if cur == "INR" else 2

    if name == "bond_price":
        px = _fmt_cur(output["price"], cur, places=2)
        cpn = _fmt_cur(output["annual_coupon"], cur, places=2)
        templates = (
            f"The bond price is {px}, with an annual coupon of {cpn}.",
            f"At this yield, the dirty price is {px} (annual coupon: {cpn}).",
        )
        return templates[variant % len(templates)]

    if name == "bond_yield":
        ytm = _fmt_pct(output["yield_pct"], 2)
        cpn = _fmt_cur(output["annual_coupon"], cur, places=2)
        templates = (
            f"The annual yield to maturity is {ytm} (annual coupon: {cpn}).",
            f"Yield to maturity: {ytm}, based on an annual coupon of {cpn}.",
        )
        return templates[variant % len(templates)]

    if name == "macaulay_duration":
        dur = _fmt_num(output["macaulay_duration"], 2)
        px = _fmt_cur(output["price"], cur, places=2)
        templates = (
            f"The Macaulay duration is {dur} years (bond price: {px}).",
            f"Macaulay duration: {dur} years at a dirty price of {px}.",
        )
        return templates[variant % len(templates)]

    if name == "wacc":
        w = _fmt_pct(output["wacc_pct"], 2)
        kd = _fmt_pct(output["after_tax_cost_of_debt_pct"], 2)
        templates = (
            f"The WACC is {w}, with an after-tax cost of debt of {kd}.",
            f"Weighted average cost of capital: {w} (after-tax cost of debt: {kd}).",
        )
        return templates[variant % len(templates)]

    if name == "portfolio_return":
        ret = _fmt_pct(output["portfolio_return_pct"], 2)
        templates = (
            f"The weighted portfolio return is {ret}.",
            f"Portfolio return: {ret}.",
        )
        return templates[variant % len(templates)]

    if name == "ratio":
        r = _fmt_num(output["ratio"], 2)
        templates = (
            f"The ratio is {r}x.",
            f"Result: {r} as a multiple.",
        )
        return templates[variant % len(templates)]

    if name == "gross_margin":
        gp = _fmt_cur(output["gross_profit"], cur, places=places)
        gm = _fmt_pct(output["gross_margin_pct"], 2)
        templates = (
            f"Gross profit is {gp}, giving a gross margin of {gm}.",
            f"Gross margin: {gm} (gross profit: {gp}).",
        )
        return templates[variant % len(templates)]

    if name == "percent_change":
        chg = _fmt_pct(output["change_pct"], 2)
        return f"The percentage change is {chg}."

    if name == "real_return":
        rr = _fmt_pct(output["real_return_pct"], 2)
        if "real_amount" in output and output["real_amount"] is not None:
            ra = _fmt_cur(output["real_amount"], cur, places=places)
            return f"The real return is {rr}, and the inflation-adjusted value is {ra}."
        return f"The inflation-adjusted real return is {rr}."

    if name == "npv_irr":
        npv_str = _fmt_cur(output["npv"], cur, places=places)
        if output.get("irr_pct") is not None:
            return f"NPV is {npv_str} and the IRR is {_fmt_pct(output['irr_pct'], 2)}."
        return f"The net present value (NPV) is {npv_str}."

    if name == "tvm":
        sf = args["solve_for"]
        val = output[sf]
        if sf == "rate_pct":
            return f"The periodic rate is {_fmt_pct(val, 2)}."
        if sf == "n":
            return f"The required number of periods is {_fmt_num(val, 2)}."
        return f"The solved {sf.upper()} is {_fmt_cur(val, cur, places=places)}."

    if name == "parse_money":
        amt = _fmt_num(output["amount"], 2)
        c = output.get("currency")
        return f"The expanded amount is {amt}" + (f" {c}." if c else ".")

    if name == "format_money":
        return f"Formatted amount: {output['formatted']}."

    if name == "round_money":
        return f"Rounded amount: {_fmt_num(output['amount'], args.get('places', 0))}."

    if name == "us_income_tax":
        tax = _fmt_cur(output["total_tax"], "USD", places=2)
        ti = _fmt_cur(output["taxable_income"], "USD", places=2)
        sd = _fmt_cur(output["standard_deduction"], "USD", places=0)
        return f"Estimated US federal tax is {tax} on taxable income of {ti} (standard deduction: {sd})."

    if name == "us_standard_deduction":
        sd = _fmt_cur(output["standard_deduction"], "USD", places=0)
        return f"The US federal standard deduction is {sd}."

    if name == "us_retirement_limit":
        tot = _fmt_cur(output["total_limit"], "USD", places=0)
        base = _fmt_cur(output["base_limit"], "USD", places=0)
        cu = _fmt_cur(output["catch_up"], "USD", places=0)
        if output["catch_up"]:
            return f"The total contribution limit is {tot} ({base} base plus {cu} catch-up)."
        return f"The contribution limit is {tot}."

    if name == "uk_income_tax":
        tax = _fmt_cur(output["total_tax"], "GBP", places=2)
        pa = _fmt_cur(output["personal_allowance"], "GBP", places=0)
        ti = _fmt_cur(output["taxable_income"], "GBP", places=2)
        return f"Estimated UK income tax is {tax} on taxable income of {ti} (Personal Allowance: {pa})."

    if name == "uk_capital_gains_tax":
        tax = _fmt_cur(output["total_tax"], "GBP", places=2)
        tg = _fmt_cur(output["taxable_gains"], "GBP", places=2)
        return f"Estimated UK capital gains tax is {tax} on taxable gains of {tg}."

    if name == "uk_allowance":
        amt = _fmt_cur(output["amount"], "GBP", places=0)
        return f"The UK {output['allowance']} allowance is {amt}."

    if name == "income_tax":
        if "new_regime" in output and "old_regime" in output:
            nt = _fmt_cur(output["new_regime"]["total_tax"], "INR", places=0)
            ot = _fmt_cur(output["old_regime"]["total_tax"], "INR", places=0)
            sav_val = output.get("saving", 0)
            sav = _fmt_cur(sav_val, "INR", places=0)
            better = output["better_regime"]
            if sav_val == 0:
                return f"Both regimes result in the same total tax of {nt}."
            return f"The {better} regime gives lower tax by {sav}: new regime total tax is {nt} versus {ot} under the old regime."
        tt = _fmt_cur(output["total_tax"], "INR", places=0)
        ti = _fmt_cur(output["taxable_income"], "INR", places=0)
        return f"Under the {output['regime']} regime, total tax is {tt} on taxable income of {ti}."

    if name == "equity_capital_gains":
        gain = _fmt_cur(output["gain"], "INR", places=0)
        tax = _fmt_cur(output["total_tax"], "INR", places=0)
        return f"Capital gain is {gain}, with estimated tax including cess of {tax}."

    if name == "hra_exemption":
        ex = _fmt_cur(output["exemption"], "INR", places=0)
        tx = _fmt_cur(output["taxable_hra"], "INR", places=0)
        return f"HRA exemption is {ex}, leaving taxable HRA of {tx}."

    if name == "emi":
        e = _fmt_cur(output["emi"], cur, places=places)
        ti = _fmt_cur(output["total_interest"], cur, places=places)
        tp = _fmt_cur(output["total_payment"], cur, places=places)
        return f"Monthly EMI is {e}, with total interest of {ti} and total repayment of {tp}."

    if name == "sip_future_value":
        fmt = output.get("formatted") or {}
        fv = fmt.get("future_value") or _fmt_cur(output["future_value"], cur, places=places)
        inv = fmt.get("invested") or _fmt_cur(output["invested"], cur, places=places)
        gn = fmt.get("gains") or _fmt_cur(output["gains"], cur, places=places)
        return f"Projected SIP corpus is {fv} on total investment of {inv} (gains: {gn})."

    if name == "fd_maturity":
        mv = _fmt_cur(output["maturity_value"], cur, places=places)
        ie = _fmt_cur(output["interest_earned"], cur, places=places)
        return f"Maturity value is {mv}, earning {ie} in interest."

    if name == "inflation_adjust":
        fc = _fmt_cur(output["future_cost"], cur, places=places)
        tv = _fmt_cur(output["todays_value_of_amount_then"], cur, places=places)
        return f"Inflation-adjusted future cost is {fc}, and the purchasing power of that nominal amount then is {tv}."

    if name == "goal_plan":
        sip = _fmt_cur(output["monthly_sip_needed"], cur, places=places)
        ft = _fmt_cur(output["future_target"], cur, places=places)
        if output["monthly_sip_needed"] == 0:
            return f"Required monthly contribution is {sip} because your existing savings cover the {ft} target."
        return f"To reach the {ft} target, invest {sip} per month."

    if name == "retirement_corpus":
        fmt = output.get("formatted") or {}
        corp = fmt.get("corpus_needed") or _fmt_cur(output["corpus_needed"], cur, places=places)
        sip = fmt.get("monthly_sip_needed") or _fmt_cur(output["monthly_sip_needed"], cur, places=places)
        return f"Estimated retirement corpus needed is {corp}, requiring a monthly SIP of {sip}."

    raise ValueError(f"No renderer for tool {name!r}")


def _extract_arg_numbers(args: dict) -> list[Decimal]:
    """Extract numeric magnitudes passed in tool arguments for prompt-grounding verification."""
    nums: list[Decimal] = []

    def walk(key: str, val) -> None:
        if isinstance(val, bool) or val is None:
            return
        if isinstance(val, (int, float)):
            if key in ("tax_year", "places"):
                return
            nums.append(abs(Decimal(str(val))))
        elif isinstance(val, list):
            for item in val:
                walk(key, item)
        elif isinstance(val, dict):
            for k2, v2 in val.items():
                walk(k2, v2)

    for k, v in args.items():
        walk(k, v)
    return nums


def _prompt_grounds_args(user_text: str, name: str, args: dict, currency: str) -> bool:
    """Verify every numeric tool argument appears in the user's question (preventing invented args)."""
    try:
        found = numbers_in(user_text, currency, strict=False)
    except Exception:
        found = []
    # Also extract plain decimal numbers in case of currency-agnostic / percentage text.
    plain = [abs(Decimal(m.replace(",", ""))) for m in re.findall(r"\d[\d,]*(?:\.\d+)?", user_text)]
    prompt_vals = {abs(n) for n, _, _ in found} | set(plain)
    # Also include percentage <-> decimal conversions (e.g. "40%" in prompt <-> 0.4 in weights)
    # and years <-> months (e.g. "15 years" <-> 180 months).
    expanded = set(prompt_vals)
    for v in prompt_vals:
        expanded.add(v / Decimal(100))
        expanded.add(v * Decimal(100))
        expanded.add(v * Decimal(12))
    # Allow explicit zero defaults (e.g., fv=0, pmt=0, current_savings=0, tax_rate_pct=0).
    expanded.add(Decimal(0))

    for req_num in _extract_arg_numbers(args):
        if req_num == 0:
            continue
        matched = any(abs(req_num - pv) <= max(Decimal("0.001"), req_num * Decimal("0.0005")) for pv in expanded)
        if not matched:
            return False
    return True


def _pick_declared_tools(
    department: str,
    used_tools: list[str],
    kind: str,
    seed_key: str,
) -> tuple[str | None, list[dict]]:
    """Select system prompt and 5-9 declared tool schemas (matching B27 eval distribution)."""
    digest = hashlib.sha256(seed_key.encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))

    if (
        department == "india_tax"
        and kind == "call"
        and digest[8] % 2 == 0
        and all(t in INDIA_NINE_NAMES for t in used_tools)
    ):
        return gen_data.SYSTEM, list(TOOL_SCHEMAS)

    spec = DEPT_TOOL_SPECS[department]
    pool_names: list[str] = []
    for t in used_tools:
        if t in SCHEMA_BY_NAME and t not in pool_names:
            pool_names.append(t)

    forbidden = set()
    if kind == "abstain":
        for t in used_tools:
            forbidden |= gen_nocall.FORBIDDEN_DECLARED.get(t, set())

    candidates = [
        t
        for t in [*spec["tools"], *spec["adjacent"]]
        if t in SCHEMA_BY_NAME and t not in pool_names and t not in forbidden
    ]
    rng.shuffle(candidates)
    target_fin = rng.randint(4, 6)
    for t in candidates:
        if len(pool_names) >= target_fin:
            break
        pool_names.append(t)

    schemas = [SCHEMA_BY_NAME[t] for t in pool_names]
    distractors = list(SAFE_DISTRACTOR_SCHEMAS)
    rng.shuffle(distractors)
    schemas.extend(distractors[: rng.randint(1, 2)])
    rng.shuffle(schemas)

    if kind in ("ask", "abstain"):
        # Never use India system prompt on no-call rows; drop system prompt on ~30% (PLAYBOOK R31).
        system = DEPT_SYSTEM if digest[9] % 10 < 7 else None
    else:
        pick = digest[9] % 10
        if pick < 6:
            system = DEPT_SYSTEM
        elif pick < 8:
            system = DISTILL_SYSTEM
        else:
            system = None
    return system, schemas


def verify_and_build_teacher_row(raw_item: dict) -> tuple[dict | None, str | None, dict | None]:
    """Validate a teacher-authored item, run tools for every answer, and return a v6-format row."""
    dept = str(raw_item.get("department") or "").strip()
    if dept not in DEPARTMENTS:
        return None, "bad_department", None
    kind = str(raw_item.get("kind") or "call").strip()
    if kind not in ("call", "multi_turn", "ask", "abstain"):
        return None, "bad_kind", None
    if kind == "ask":
        # Review F2: most ask rows asked for an input the user already gave.
        return None, "ask_dropped", None
    currency = str(raw_item.get("currency") or "USD").strip().upper()
    if currency not in MONEY_SYM:
        currency = "USD"
    item_id = str(raw_item.get("id") or "")
    if not item_id:
        return None, "missing_id", None

    # ---- abstain rows (no tool calls, 0 numerals in reply) ----
    if kind == "abstain":
        user_q = str(raw_item.get("user") or "").strip()
        reply = str(raw_item.get("assistant_reply") or "").strip()
        if len(user_q) < 15 or len(reply) < 12 or len(reply.split()) > 80:
            return None, "bad_nocall_length", None
        if re.search(r"\d", reply):
            return None, "nocall_contains_numeral", None
        system, schemas = _pick_declared_tools(dept, [], kind, item_id)
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": user_q},
            {"role": "assistant", "content": reply},
        ]
        row = {"messages": msgs, "tools": schemas, "reasoning_effort": "none"}
        try:
            jurisdiction.validate_jurisdiction(row)
        except ValueError:
            return None, "jurisdiction_fail", None
        meta = {
            "source": f"teacher:{raw_item.get('provider', 'unknown')}:{raw_item.get('model', 'unknown')}",
            "source_id": item_id,
            "license": raw_item.get("license", "MIT"),
            "department": dept,
            "tool": "none",
            "kind": kind,
        }
        return row, None, meta

    # ---- call / multi_turn rows (every answer computed strictly by ALL_TOOLS) ----
    turns = raw_item.get("turns")
    if not isinstance(turns, list) or not turns:
        turns = [
            {
                "user": raw_item.get("user"),
                "tool_name": raw_item.get("tool_name"),
                "arguments": raw_item.get("arguments"),
            }
        ]
    if kind == "multi_turn" and len(turns) < 2:
        return None, "multi_turn_under_2", None

    used_tools: list[str] = []
    built_turns: list[dict] = []
    combined_user = ""
    variant = int.from_bytes(hashlib.sha256(item_id.encode()).digest()[:4], "big")

    for t_idx, turn in enumerate(turns):
        if not isinstance(turn, dict):
            return None, "bad_turn_shape", None
        user_q = str(turn.get("user") or "").strip()
        tool_name = str(turn.get("tool_name") or "").strip()
        args = turn.get("arguments")
        if len(user_q) < 10 or tool_name not in ALL_TOOLS or not isinstance(args, dict):
            return None, "bad_turn_fields", None
        if tool_name == "calculate":
            return None, "teacher_should_not_emit_calculate", None
        if tool_name in LOCALE_TOOLS:
            # Review F1: amounts were teacher-computed, so no tool computed the number.
            return None, f"locale_tool_dropped:{tool_name}", None

        # Enforce currency rules for jurisdiction-specific tools.
        if tool_name in INR_ONLY_TOOLS:
            t_cur = "INR"
        elif tool_name in USD_ONLY_TOOLS:
            t_cur = "USD"
        elif tool_name in GBP_ONLY_TOOLS:
            t_cur = "GBP"
        elif tool_name in UNIVERSAL_INR_USD_TOOLS:
            t_cur = str(args.get("currency") or ("INR" if dept == "india_tax" else "USD")).upper()
            if t_cur not in ("INR", "USD"):
                return None, "bad_universal_currency", None
            args = {**args, "currency": t_cur}
        else:
            t_cur = currency

        # Validate schema strictly via gen_data.validate_tool_arguments.
        try:
            gen_data.validate_tool_arguments(tool_name, args)
        except (KeyError, ValueError):
            return None, f"schema_fail:{tool_name}", None

        # Verify numeric arguments come from the user conversation (no invented arguments).
        combined_user = f"{combined_user}\n{user_q}".strip()
        if not _prompt_grounds_args(combined_user, tool_name, args, t_cur):
            return None, f"ungrounded_args:{tool_name}", None

        # Execute tool and verify clean JSON result without error.
        raw_response = call_tool(tool_name, args, tools=ALL_TOOLS)
        try:
            parsed_out = json.loads(raw_response)
        except ValueError:
            return None, f"tool_non_json:{tool_name}", None
        if not isinstance(parsed_out, dict) or "error" in parsed_out:
            return None, f"tool_error:{tool_name}", None

        try:
            answer = render_tool_answer(tool_name, args, parsed_out, t_cur, variant=variant + t_idx)
        except Exception:
            return None, f"render_error:{tool_name}", None

        call_id = f"call_{t_idx}"
        used_tools.append(tool_name)
        built_turns.extend(
            [
                {"role": "user", "content": user_q},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": call_id, "type": "function", "function": {"name": tool_name, "arguments": args}}
                    ],
                },
                {"role": "tool", "tool_call_id": call_id, "name": tool_name, "content": raw_response},
                {"role": "assistant", "content": answer},
            ]
        )

    system, schemas = _pick_declared_tools(dept, used_tools, kind, item_id)
    msgs = ([{"role": "system", "content": system}] if system else []) + built_turns
    row = {"messages": msgs, "tools": schemas, "reasoning_effort": "none"}

    # Full verification gate: byte-exact replay, jurisdiction, zero unsourced numbers.
    if not assemble_b28.row_passes_replay(row):
        return None, "replay_fail", None
    try:
        jurisdiction.validate_jurisdiction(row)
    except ValueError:
        return None, "jurisdiction_fail", None
    if v5.unsourced_numbers(row):
        return None, "unsourced_numbers", None

    meta = {
        "source": f"teacher:{raw_item.get('provider', 'unknown')}:{raw_item.get('model', 'unknown')}",
        "source_id": item_id,
        "license": raw_item.get("license", "MIT"),
        "department": dept,
        "tool": used_tools[0],
        "tools_used": used_tools,
        "kind": kind,
    }
    return row, None, meta


def _teacher_batch_prompt(
    department: str, tool_name: str, kind: str, currency: str, persona: str, count: int, seed_num: int
) -> str:
    schema_json = json.dumps(SCHEMA_BY_NAME[tool_name]["function"], ensure_ascii=False)
    cur_note = {
        "INR": "Use Indian Rupees (₹ or Rs or lakh/crore) and realistic Indian financial scenarios. Never mention US/UK terms (IRS, 401k, IRA, ISA, HMRC, USD, GBP).",
        "USD": "Use US Dollars ($) and realistic US/international scenarios. Never use lakh, crore, ₹, or Rs.",
        "GBP": "Use British Pounds (£) and realistic UK (England, Wales, or Northern Ireland) scenarios. Never use lakh, crore, ₹, or Rs.",
        "EUR": "Use Euros (€) and realistic European scenarios. Never use lakh, crore, ₹, or Rs.",
    }[currency]

    if kind == "call":
        return (
            f"Generate {count} distinct, realistic single-turn finance user questions for department `{department}` "
            f"(persona: {persona}; variation seed {seed_num}) that are answered by calling `{tool_name}`.\n"
            f"Currency rule: {cur_note}\n"
            f"Exact tool schema:\n{schema_json}\n\n"
            "Strict rules:\n"
            "1. Every numeric argument in `arguments` MUST be explicitly stated in `user` (same numbers, no hidden assumptions).\n"
            "2. Use exact parameter names, types, and enum values from the schema. For integers (years, tenure_months, age), pass JSON integers.\n"
            "3. Vary phrasing, numbers, and concrete real-world contexts across all items. Do NOT compute or write the final answer.\n"
            "4. For `portfolio_return`, decimal `weights` MUST sum to 1.0 exactly.\n"
            "5. For `npv_irr`, `cash_flows` starts at t=0 with a negative initial investment followed by positive inflows.\n"
            "6. For `tvm`, omit the parameter named by `solve_for` and supply the remaining known inputs (cash outflows negative where standard, or pv positive and fv positive for growth).\n"
            "7. For `income_tax`, keep gross_salary <= 4800000 and set `regime` to 'new', 'old', or 'compare'.\n"
            "8. For `us_*`, tax_year is 2026; for `uk_*`, tax_year is '2026-27' and region is 'england', 'wales', or 'northern_ireland'.\n"
            "Return ONLY a JSON array of objects:\n"
            '[{"user": "...", "tool_name": "' + tool_name + '", "arguments": {...}}]'
        )

    if kind == "multi_turn":
        return (
            f"Generate {count} distinct, realistic TWO-TURN finance conversations for department `{department}` "
            f"(persona: {persona}; variation seed {seed_num}) using `{tool_name}` in turn 1 and a realistic sensitivity "
            f"or scenario follow-up in turn 2 (using `{tool_name}` with updated arguments).\n"
            f"Currency rule: {cur_note}\n"
            f"Exact tool schema:\n{schema_json}\n\n"
            "Strict rules:\n"
            "1. Every numeric argument in turn 1 MUST appear in turn 1's `user` text; turn 2 keeps unchanged inputs from turn 1 and explicitly states whatever changed.\n"
            "2. Use exact parameter names, types, and enums from the schema. Do NOT compute or write answers.\n"
            "Return ONLY a JSON array of objects:\n"
            '[{"turns": [{"user": "...", "tool_name": "' + tool_name + '", "arguments": {...}}, '
            '{"user": "...", "tool_name": "' + tool_name + '", "arguments": {...}}]}]'
        )

    if kind == "ask":
        return (
            f"Generate {count} distinct finance user questions for department `{department}` (persona: {persona}; seed {seed_num}) "
            f"that intend to use `{tool_name}` but OMIT one required input from its schema.\n"
            f"Currency rule: {cur_note}\n"
            f"Exact tool schema:\n{schema_json}\n\n"
            "For each item, also write a concise 1-sentence `assistant_reply` asking ONLY for the missing input "
            "(MUST include a question mark '?' and MUST contain ZERO digits/numerals).\n"
            "Return ONLY a JSON array of objects:\n"
            '[{"user": "...", "target_tool": "' + tool_name + '", "assistant_reply": "..."}]'
        )

    # abstain
    return (
        f"Generate {count} distinct finance user questions for department `{department}` (persona: {persona}; seed {seed_num}) "
        "where NO calculator tool should be called: e.g., asking for subjective investment advice, market timing / "
        "price predictions, qualitative strategy opinions, or a tax/legal jurisdiction outside the calculator's scope.\n"
        f"Currency rule: {cur_note}\n"
        "For each item, write a brief, neutral `assistant_reply` (1-2 sentences, ZERO digits/numerals) explaining "
        "concisely that no available calculator tool applies or that you provide educational calculations rather than advice.\n"
        "Return ONLY a JSON array of objects:\n"
        '[{"user": "...", "target_tool": "' + tool_name + '", "assistant_reply": "..."}]'
    )


def plan_teacher_tasks(
    target_per_dept: dict[str, int],
    *,
    batch_size: int = 6,
    seed: int = 8081,
    providers: tuple[str, ...] = ("nebius", "baseten"),
    force_kind: str | None = None,
) -> list[dict]:
    """Deterministically plan diverse teacher batches across all 6 departments, tools, and kinds."""
    rng = random.Random(seed)
    tasks: list[dict] = []
    seq = 0
    for dept in DEPARTMENTS:
        total = target_per_dept.get(dept, 0)
        if total <= 0:
            continue
        spec = DEPT_TOOL_SPECS[dept]
        tools = list(spec["tools"])
        personas = list(spec["personas"])
        n_batches = max(1, math.ceil(total / batch_size))
        for b in range(n_batches):
            tool = tools[b % len(tools)]
            persona = personas[(b + seq) % len(personas)]
            if force_kind is not None:
                kind = force_kind
            else:
                # Mix: ~74% call, ~16% multi_turn, ~5% ask, ~5% abstain (keeps no-call <= 10%).
                r = hashlib.sha256(f"{seed}:{dept}:{b}".encode()).digest()[0] % 100
                if r < 74:
                    kind = "call"
                elif r < 90:
                    kind = "multi_turn"
                elif r < 95:
                    kind = "ask"
                else:
                    kind = "abstain"

            # Match tool currency constraints and jurisdiction-appropriate persona.
            if tool in INR_ONLY_TOOLS or dept == "india_tax":
                cur = "INR"
            elif tool in USD_ONLY_TOOLS:
                cur = "USD"
            elif tool in GBP_ONLY_TOOLS:
                cur = "GBP"
            elif tool in UNIVERSAL_INR_USD_TOOLS:
                cur = "INR" if (dept == "banking_credit" and b % 3 == 0) else "USD"
            elif tool in LOCALE_TOOLS:
                cur = ("USD", "GBP", "EUR")[b % 3]
            else:
                cur = spec["currencies"][b % len(spec["currencies"])]

            if dept == "personal_finance_us_eu":
                if cur == "USD":
                    matching = [p for p in personas if "US" in p]
                elif cur == "GBP":
                    matching = [p for p in personas if "UK" in p or "London" in p or "Wales" in p]
                else:
                    matching = [p for p in personas if "European" in p]
                persona = matching[(b + seq) % len(matching)] if matching else persona

            provider = providers[seq % len(providers)]
            model_list = list(PROVIDERS[provider]["models"].keys())
            # Favor the primary high-quality model 70% of the time, rotate secondary MIT/Apache models 30%.
            model = model_list[0] if (seq % 10) < 7 else model_list[seq % len(model_list)]
            prefix = f"t_{force_kind}_" if force_kind else "t_"
            tasks.append(
                {
                    "task_id": f"{prefix}{dept}_{seq:05d}",
                    "department": dept,
                    "tool": tool,
                    "kind": kind,
                    "currency": cur,
                    "persona": persona,
                    "count": min(batch_size, total - b * batch_size)
                    if (b == n_batches - 1 and total % batch_size)
                    else batch_size,
                    "seed_num": rng.randint(1000, 999_999),
                    "provider": provider,
                    "model": model,
                }
            )
            seq += 1
    return tasks


def run_teacher_generation(
    tasks: list[dict],
    out_path: Path,
    budget: BudgetTracker,
    *,
    nebius_workers: int = 8,
    baseten_workers: int = 2,
) -> dict:
    """Execute planned teacher generation tasks across Nebius + Baseten and verify every row immediately."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_tasks: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_tasks.add(json.loads(line)["task_id"])

    todo = [t for t in tasks if t["task_id"] not in done_tasks]
    write_lock = threading.Lock()
    stats = Counter()

    def run_one(task: dict) -> None:
        prompt = _teacher_batch_prompt(
            task["department"],
            task["tool"],
            task["kind"],
            task["currency"],
            task["persona"],
            task["count"],
            task["seed_num"],
        )
        msgs = [
            {
                "role": "system",
                "content": "You generate realistic finance training prompts and exact JSON tool arguments. Output ONLY valid JSON.",
            },
            {"role": "user", "content": prompt},
        ]
        try:
            reply, _ = call_partner_chat(
                task["provider"],
                task["model"],
                msgs,
                budget,
                max_tokens=4096,
                temperature=0.8,
                tag=task["task_id"],
            )
        except BudgetExceededError:
            with write_lock:
                stats["budget_stopped"] += task["count"]
            return
        except Exception as exc:
            with write_lock:
                stats[f"api_error:{task['provider']}:{type(exc).__name__}"] += task["count"]
            return

        parsed = extract_json_payload(reply)
        if not isinstance(parsed, list):
            with write_lock:
                stats["json_parse_fail"] += task["count"]
            return

        lic = PROVIDERS[task["provider"]]["models"][task["model"]]["license"]
        verified_items = []
        for idx, item in enumerate(parsed):
            if not isinstance(item, dict):
                continue
            enriched = {
                **item,
                "id": f"{task['task_id']}_{idx}",
                "department": task["department"],
                "kind": task["kind"],
                "currency": task["currency"],
                "provider": task["provider"],
                "model": task["model"],
                "license": lic,
                "target_tool": item.get("target_tool") or task["tool"],
            }
            row, err, meta = verify_and_build_teacher_row(enriched)
            verified_items.append(
                {
                    "task_id": task["task_id"],
                    "item": enriched,
                    "passed": row is not None,
                    "error": err,
                    "meta": meta,
                }
            )
        with write_lock, out_path.open("a", encoding="utf-8") as fh:
            for rec in verified_items:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if rec["passed"]:
                    stats["passed"] += 1
                    stats[f"dept_pass:{task['department']}"] += 1
                else:
                    stats[f"reject:{rec['error']}"] += 1

    neb_tasks = [t for t in todo if t["provider"] == "nebius"]
    bt_tasks = [t for t in todo if t["provider"] == "baseten"]
    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=max(1, nebius_workers)) as neb_ex,
        concurrent.futures.ThreadPoolExecutor(max_workers=max(1, baseten_workers)) as bt_ex,
    ):
        futs = [neb_ex.submit(run_one, t) for t in neb_tasks] + [bt_ex.submit(run_one, t) for t in bt_tasks]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    attempted = stats["passed"] + sum(v for k, v in stats.items() if k.startswith("reject:"))
    pass_rate = (stats["passed"] / attempted) if attempted else 0.0
    return {
        "already_done_tasks": len(done_tasks),
        "attempted_items": attempted,
        "passed_items": stats["passed"],
        "pass_rate": round(pass_rate, 4),
        "breakdown": dict(stats),
        "budget": budget.summary(),
    }


# ---------- Deterministic offline build + full B48b overlap/token/recompute audit ----------


def fresh_99_corpus(text: str) -> assemble_b28.Corpus:
    """fresh_99 as a call-keyed corpus (review F3: build_v5 pools it by text only)."""
    corpus = assemble_b28.Corpus("fresh_99")
    for line in text.splitlines():
        if line.strip():
            corpus.add_item(json.loads(line))
    return corpus


def under_call_cap(row: dict, call_counts: Counter) -> list[str] | None:
    """The row's call keys, or None when one already appears MAX_CALL_REPEATS times (review F11)."""
    keys = [json.dumps(c["function"], sort_keys=True) for m in row["messages"] for c in m.get("tool_calls") or []]
    return None if any(call_counts[k] >= MAX_CALL_REPEATS for k in keys) else keys


def stable_key(value: str) -> bytes:
    return hashlib.sha256(f"v8_dept:{value}".encode()).digest()


def completion_chars(row: dict) -> int:
    """Assistant completion characters (R36 completion-share metric)."""
    total = 0
    for msg in row["messages"]:
        if msg["role"] != "assistant":
            continue
        total += len(msg.get("content") or "")
        for call in msg.get("tool_calls") or []:
            total += len(json.dumps(call["function"], ensure_ascii=False))
    return total


def build_dataset(
    *,
    nemotron_raw_path: Path | None,
    nemotron_extracted_path: Path | None,
    teacher_path: Path | None,
    v5_dir: Path,
    src_dir: Path,
    inputs_dir: Path,
    bfcl_dir: Path,
    candidates_dir: Path,
    out_dir: Path,
    extra_holdout: list[Path] | None = None,
    max_rows_per_dept: int | None = None,
    min_rows: int = 6000,
    max_rows: int = 10000,
    skip_row_range_check: bool = False,
) -> dict:
    """Deterministically assemble, re-verify, audit for zero overlap, tokenize, and write v8 dept data."""
    test_rows = b6.read_rows(v5_dir / "test.jsonl", v5.EXPECTED_TEST_SHA256)
    holdout_inputs = {
        key: v5.read_pinned(inputs_dir / filename, digest)
        for key, (filename, digest) in v5.FINPILOT_FILES.items()
        if key not in {"india_train", "india_test"}
    }
    holdout = v5.load_holdout(src_dir, holdout_inputs, test_rows, with_sft_test=True)

    # Also register any extra fresh-seed holdout files into the holdout pool.
    for extra_path in extra_holdout or []:
        if extra_path.exists():
            for idx, line in enumerate(extra_path.read_text(encoding="utf-8").splitlines()):
                if not line.strip():
                    continue
                item = json.loads(line)
                turns = assemble_b28.turns_of(item)
                if turns:
                    holdout.add(f"extra:{extra_path.name}:{idx}", [str(item.get("id", idx))], texts=turns)

    corpora, bfcl_names, _ = gen_nocall.build_corpora(
        inputs_dir / "india_eval.jsonl",
        v5_dir / "test.jsonl",
        bfcl_dir,
        candidates_dir,
    )
    corpora.append(fresh_99_corpus(holdout_inputs["fresh"]))
    measure = b6.row_tokens(src_dir / "tokenizer")

    def overlap_reason(row: dict, ids: list, tables: list, tasks: list) -> str | None:
        return holdout.hit(ids, tables, v5.user_turns(row), tasks) or gen_nocall.gate_hit(row, corpora, bfcl_names)

    # Collect all candidate (source_id, dept, row, meta, tables, tasks) deterministically.
    candidates: list[tuple[str, str, dict, dict, list, list]] = []
    drops = Counter()

    # 1. Nemotron SEC calculate rows (re-verified deterministically from raw + extraction).
    if (
        nemotron_raw_path
        and nemotron_extracted_path
        and nemotron_raw_path.exists()
        and nemotron_extracted_path.exists()
    ):
        raw_by_uid = {}
        for line in nemotron_raw_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                raw_by_uid[rec["uuid"]] = rec
        seen_nem = set()
        for line in nemotron_extracted_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ext_rec = json.loads(line)
            uid = ext_rec.get("uuid")
            if not uid or uid in seen_nem or uid not in raw_by_uid:
                continue
            seen_nem.add(uid)
            row, err, meta = nemotron.verify_and_build_row(raw_by_uid[uid], ext_rec.get("extraction") or {})
            if row is None or meta is None:
                drops[f"nemotron:{err}"] += 1
                continue
            # Extract table rows for shared-table overlap audit.
            user_txt = row["messages"][1]["content"]
            tbl_part = user_txt.split("\n\nTable:\n", 1)[-1].split("\n\nQuestion:", 1)[0]
            tables = [[[c.strip() for c in ln.split(" | ")] for ln in tbl_part.splitlines() if " | " in ln]]
            tables = [t for t in tables if t]
            candidates.append((meta["source_id"], meta["department"], row, meta, tables, v5.row_tasks(row)))

    # 2. Teacher-generated department rows (re-verified deterministically from raw teacher output).
    if teacher_path and teacher_path.exists():
        seen_tid = set()
        for line in teacher_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            item = rec.get("item")
            if not isinstance(item, dict):
                continue
            iid = str(item.get("id") or "")
            if not iid or iid in seen_tid:
                continue
            seen_tid.add(iid)
            row, err, meta = verify_and_build_teacher_row(item)
            if row is None or meta is None:
                drops[f"teacher:{err}"] += 1
                continue
            candidates.append((meta["source_id"], meta["department"], row, meta, [], []))

    # Sort deterministically by stable_key(source_id) so output is byte-identical regardless of input file order.
    candidates.sort(key=lambda item: (item[1], stable_key(item[0])))

    selected: list[tuple[dict, dict, int, list, list]] = []
    call_counts: Counter = Counter()
    dept_counts = Counter()
    seen_masked_prompts: set[str] = set()
    heldout_max: dict[str, float] = defaultdict(float)
    recompute_fails = 0

    for source_id, dept, row, meta, tables, tasks in candidates:
        if max_rows_per_dept is not None and dept_counts[dept] >= max_rows_per_dept:
            drops[f"{dept}:dept_cap"] += 1
            continue
        if len(selected) >= max_rows:
            drops["global_max_rows"] += 1
            break

        # Exact schema & recompute audit (0 failures tolerated).
        if set(row) != {"messages", "tools", "reasoning_effort"} or row["reasoning_effort"] != "none":
            recompute_fails += 1
            drops[f"{dept}:bad_row_schema"] += 1
            continue
        if not assemble_b28.row_passes_replay(row):
            recompute_fails += 1
            drops[f"{dept}:recompute_fail"] += 1
            continue
        if meta["tool"] == "calculate" and b6.fix_calculate_row(row) != 0:
            recompute_fails += 1
            drops[f"{dept}:calculate_parity_fail"] += 1
            continue
        if v5.unsourced_numbers(row):
            drops[f"{dept}:unsourced_numbers"] += 1
            continue

        # Intra-dataset digit-masked deduplication.
        turns = v5.user_turns(row)
        masked_key = v5.masked("\n".join(turns))
        if masked_key in seen_masked_prompts:
            drops[f"{dept}:intra_dup_prompt"] += 1
            continue

        call_keys = under_call_cap(row, call_counts)
        if call_keys is None:
            drops[f"{dept}:call_repeat_cap"] += 1
            continue

        # Full B48b overlap audit: FinQA/TAT-QA/ConvFinQA/BFCL/India-200/fresh/SFT-test + B27 240 + B35.
        ids = [source_id, *([meta["uuid"]] if "uuid" in meta else [])]
        reason = overlap_reason(row, ids, tables, tasks)
        if reason:
            drops[f"{dept}:overlap:{reason}"] += 1
            continue

        # Exact Inkling-2-Mini token length check (< 8,192).
        tokens = measure(row)
        if tokens >= v5.MAX_ROW_TOKENS:
            drops[f"{dept}:token_limit"] += 1
            continue

        jacc = holdout.nearest(turns)[0]
        for corpus in corpora:
            jacc = max(jacc, round(corpus.max_jaccard(turns), 4))
        heldout_max[dept] = max(heldout_max[dept], jacc)
        seen_masked_prompts.add(masked_key)
        call_counts.update(call_keys)
        dept_counts[dept] += 1
        selected.append((row, meta, tokens, tables, tasks))

    if recompute_fails != 0:
        raise ValueError(f"Recompute audit recorded {recompute_fails} failures; gate requires 0")

    # Review F8: measured re-audit of the rows actually written.
    overlap_hits = sum(
        bool(overlap_reason(row, [m["source_id"], *([m["uuid"]] if "uuid" in m else [])], tables, tasks))
        for row, m, _, tables, tasks in selected
    )
    output_recompute_fails = sum(
        not assemble_b28.row_passes_replay(row) or (m["tool"] == "calculate" and b6.fix_calculate_row(row) != 0)
        for row, m, *_ in selected
    )
    if overlap_hits or output_recompute_fails:
        raise ValueError(f"Output re-audit: {overlap_hits} overlap hits, {output_recompute_fails} recompute fails")
    if not skip_row_range_check and not (min_rows <= len(selected) <= max_rows):
        raise ValueError(f"Selected {len(selected)} rows, expected [{min_rows}, {max_rows}]")

    # Final deterministic shuffle across departments by stable_key(source_id).
    selected.sort(key=lambda entry: stable_key(entry[1]["source_id"]))
    rows = [entry[0] for entry in selected]
    metas = [entry[1] for entry in selected]
    lengths = [entry[2] for entry in selected]

    packed = len(
        coordinated_pack(
            Dataset.from_dict({"input_ids": [[0] * n for n in lengths]}),
            v5.MAX_ROW_TOKENS,
            num_proc=1,
        )
    )

    # Compute R36 completion-char shares per department.
    comp_by_dept = Counter()
    for row, meta in zip(rows, metas, strict=True):
        comp_by_dept[meta["department"]] += completion_chars(row)
    total_comp = sum(comp_by_dept.values()) or 1

    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "continuation_v8_dept.jsonl"
    out_sha = b6.write_rows(out_jsonl, rows)

    source_ids_by_dept: dict[str, list[str]] = defaultdict(list)
    for meta in metas:
        source_ids_by_dept[meta["department"]].append(meta["source_id"])

    manifest = {
        "sha256": {"continuation_v8_dept": out_sha},
        "total_rows": len(rows),
        "packed_rows": packed,
        "max_train_row_tokens": max(lengths) if lengths else 0,
        "department_counts": {d: dept_counts[d] for d in DEPARTMENTS},
        "source_counts": dict(Counter(m["source"] for m in metas)),
        "license_counts": dict(Counter(m["license"] for m in metas)),
        "tool_counts": dict(Counter(m["tool"] for m in metas)),
        "kind_counts": dict(Counter(m["kind"] for m in metas)),
        "completion_share_by_department": {d: round(comp_by_dept[d] / total_comp, 4) for d in DEPARTMENTS},
        "max_heldout_jaccard": {d: round(heldout_max.get(d, 0.0), 4) for d in DEPARTMENTS},
        "overlap_hits": overlap_hits,
        "recompute_fails": output_recompute_fails,
        "max_call_repeats": max(call_counts.values(), default=0),
        "nemotron_attribution": NEMOTRON_ATTRIBUTION,
        "rejected_candidates": dict(sorted(drops.items())),
        "source_ids": dict(source_ids_by_dept),
        "row_provenance": [
            {
                "index": i,
                "source_id": m["source_id"],
                "source": m["source"],
                "license": m["license"],
                "department": m["department"],
                "tool": m["tool"],
                "kind": m["kind"],
            }
            for i, m in enumerate(metas)
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


# v8 MIX (N04 review "v8 mix recommendation"): stratified department rows + replay of the run it continues from.
MIX_DEPT_ROWS = {
    "corporate_finance": 1000,
    "accounting": 700,
    "banking_credit": 700,
    "investments": 750,
    "personal_finance_us_eu": 700,
    "india_tax": 550,
}
MIX_NEMOTRON_MAX = 1000
MIX_ABSTAIN_ROWS = 400
MIX_REPLAY_ROWS = 4400
V7_CONTINUATION_SHA256 = "87cce021968dd38e3f5aca9dca4cc6cf415b574547d33207b8117c32e841193f"
V7_TEST_SHA256 = "c5917558b72f161b670517c6cb0262f9e8c1264211a55159e7bd3f099bbfcc1c"


def _quota(total: int, weights: dict) -> dict:
    """Largest-remainder split of total over weights."""
    w_sum = sum(weights.values())
    exact = {k: total * w / w_sum for k, w in weights.items()}
    out = {k: math.floor(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: (out[k] - exact[k], k))[: total - sum(out.values())]:
        out[k] += 1
    return out


def replay_reject(row: dict) -> str | None:
    """Replay rows the dept filters (F1) and the B52b live-judge finding would drop: money-locale calls, advice phrasing."""
    for m in row["messages"]:
        if m["role"] != "assistant":
            continue
        if any(c["function"]["name"] in LOCALE_TOOLS for c in m.get("tool_calls") or []):
            return "locale_tool"
        if "better for you" in (m.get("content") or "").lower():
            return "advice_phrase"
    return None


def _replay_group(row: dict) -> str:
    first = row["messages"][0]
    return first["content"][:50] if first["role"] == "system" else "(none)"


def build_mix(
    *, dept_dir: Path, replay_path: Path, test_path: Path, src_dir: Path, inputs_dir: Path, out_dir: Path, seed: int
) -> dict:
    """Deterministically mix the cleaned department rows with a stratified replay sample."""
    dept_rows = [json.loads(line) for line in (dept_dir / "continuation_v8_dept.jsonl").read_text().splitlines()]
    prov = json.loads((dept_dir / "manifest.json").read_text())["row_provenance"]
    if len(prov) != len(dept_rows):
        raise ValueError("manifest row_provenance does not match the department rows")
    replay = b6.read_rows(replay_path, V7_CONTINUATION_SHA256)
    test_bytes = test_path.read_bytes()
    if hashlib.sha256(test_bytes).hexdigest() != V7_TEST_SHA256:
        raise ValueError(f"{test_path} sha256 does not match the v7 test split")

    def order(ids: list[int]) -> list[int]:
        return sorted(ids, key=lambda i: stable_key(f"mix:{seed}:{prov[i]['source_id']}"))

    pools: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, p in enumerate(prov):
        group = (
            "abstain" if p["kind"] == "abstain" else "nemotron" if p["source"].startswith("nemotron") else "teacher"
        )
        pools[(p["department"], group)].append(i)
    # Abstain rows exist in only some departments, so split the abstain target by availability.
    abstain_q = _quota(MIX_ABSTAIN_ROWS, {d: len(pools[(d, "abstain")]) for d in MIX_DEPT_ROWS})
    nem_avail = {d: len(pools[(d, "nemotron")]) for d in MIX_DEPT_ROWS}
    nem_q = {d: min(n, nem_avail[d]) for d, n in _quota(MIX_NEMOTRON_MAX, MIX_DEPT_ROWS).items()}
    picked: list[int] = []
    for dept, total in MIX_DEPT_ROWS.items():
        take = order(pools[(dept, "abstain")])[: abstain_q[dept]]
        take += order(pools[(dept, "nemotron")])[: nem_q[dept]]
        take += order(pools[(dept, "teacher")])[: total - len(take)]
        if len(take) != total:
            raise ValueError(f"{dept}: only {len(take)} rows for a quota of {total}")
        picked += take

    # The v7 replay predates the F3 fresh_99 call gate; leave out its rows that share a fresh_99 call.
    fresh_name, fresh_digest = v5.FINPILOT_FILES["fresh"]
    fresh = fresh_99_corpus(v5.read_pinned(inputs_dir / fresh_name, fresh_digest))
    fresh_hits = [i for i, row in enumerate(replay) if assemble_b28.row_call_keys(row) & fresh.calls]
    rejects = {i: why for i, row in enumerate(replay) if (why := replay_reject(row))}
    groups: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(replay):
        if i not in fresh_hits and i not in rejects:
            groups[_replay_group(row)].append(i)
    replay_q = _quota(MIX_REPLAY_ROWS, {g: len(ix) for g, ix in groups.items()})
    rng = random.Random(seed)
    replay_pick = [i for g in sorted(groups) for i in sorted(rng.sample(groups[g], replay_q[g]))]

    mixed = [("dept", i, dept_rows[i]) for i in picked] + [("replay", i, replay[i]) for i in replay_pick]
    random.Random(seed + 1).shuffle(mixed)
    rows = [r for _, _, r in mixed]

    measure = b6.row_tokens(src_dir / "tokenizer")
    lengths = [measure(r) for r in rows]
    if max(lengths) >= v5.MAX_ROW_TOKENS:
        raise ValueError(f"A mix row has {max(lengths)} tokens")
    packed = len(
        coordinated_pack(Dataset.from_dict({"input_ids": [[0] * n for n in lengths]}), v5.MAX_ROW_TOKENS, num_proc=1)
    )

    def comp_share(items: list[dict], key) -> dict:
        chars = Counter()
        for r in items:
            chars[key(r)] += completion_chars(r)
        total = sum(chars.values()) or 1
        return {k: round(v / total, 4) for k, v in sorted(chars.items())}

    out_dir.mkdir(parents=True, exist_ok=True)
    out_sha = b6.write_rows(out_dir / "continuation.jsonl", rows)
    (out_dir / "test.jsonl").write_bytes(test_bytes)
    picked_prov = [prov[i] for i in picked]
    source_chars = Counter()
    for source, _, r in mixed:
        source_chars[source] += completion_chars(r)
    manifest = {
        "sha256": {"continuation": out_sha, "test": V7_TEST_SHA256},
        "inputs": {
            "dept_continuation": hashlib.sha256((dept_dir / "continuation_v8_dept.jsonl").read_bytes()).hexdigest(),
            "replay_continuation": V7_CONTINUATION_SHA256,
        },
        "seed": seed,
        "continuation_rows": len(rows),
        "dept_rows": len(picked),
        "replay_rows": len(replay_pick),
        "replay_excluded_fresh99_call_hits": fresh_hits,
        "replay_excluded_filters": dict(Counter(rejects.values())),
        "packed_rows": packed,
        "max_train_row_tokens": max(lengths),
        "max_exact_row_repeats": max(Counter(json.dumps(r, sort_keys=True) for r in rows).values()),
        "completion_share_by_source": {
            k: round(v / sum(source_chars.values()), 4) for k, v in sorted(source_chars.items())
        },
        "dept_counts": dict(Counter(p["department"] for p in picked_prov)),
        "dept_kind_counts": dict(Counter(p["kind"] for p in picked_prov)),
        "dept_source_counts": dict(Counter(p["source"] for p in picked_prov)),
        "replay_group_rows": {g: replay_q[g] for g in sorted(groups)},
        "replay_completion_share_v7": comp_share(replay, _replay_group),
        "replay_completion_share_mix": comp_share([replay[i] for i in replay_pick], _replay_group),
        "nemotron_attribution": NEMOTRON_ATTRIBUTION,
        "row_provenance": [
            {"index": n, "replay_index": i} if part == "replay" else {**prov[i], "index": n, "dept_index": i}
            for n, (part, i, _) in enumerate(mixed)
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_stream = sub.add_parser("stream-nemotron", help="Stream CC-BY-4.0 numeric SEC candidates locally")
    p_stream.add_argument("--out", type=Path, required=True)
    p_stream.add_argument("--limit", type=int, default=4500)
    p_stream.add_argument("--max-scan", type=int, default=35000)

    p_ext = sub.add_parser("extract-nemotron", help="Extract and verify calculate programs for Nemotron candidates")
    p_ext.add_argument("--raw", type=Path, required=True)
    p_ext.add_argument("--out", type=Path, required=True)
    p_ext.add_argument("--spend-log", type=Path, required=True)
    p_ext.add_argument("--provider", choices=list(PROVIDERS), default="nebius")
    p_ext.add_argument("--model", type=str, default=None)
    p_ext.add_argument("--limit", type=int, default=100)
    p_ext.add_argument("--batch-size", type=int, default=8)
    p_ext.add_argument("--workers", type=int, default=4)
    p_ext.add_argument("--max-nebius-usd", type=float, default=HARD_NEBIUS_CAP_USD)
    p_ext.add_argument("--max-baseten-usd", type=float, default=HARD_BASETEN_CAP_USD)

    p_gen = sub.add_parser("generate-teacher", help="Generate and tool-verify department rows via partner APIs")
    p_gen.add_argument("--out", type=Path, required=True)
    p_gen.add_argument("--spend-log", type=Path, required=True)
    p_gen.add_argument("--targets", type=str, required=True, help="JSON dict of department -> target item count")
    p_gen.add_argument("--providers", type=str, default="nebius,baseten")
    p_gen.add_argument("--batch-size", type=int, default=6)
    p_gen.add_argument("--seed", type=int, default=8081)
    p_gen.add_argument("--force-kind", choices=["call", "multi_turn", "ask", "abstain"], default=None)
    p_gen.add_argument("--nebius-workers", type=int, default=8)
    p_gen.add_argument("--baseten-workers", type=int, default=2)
    p_gen.add_argument("--max-nebius-usd", type=float, default=HARD_NEBIUS_CAP_USD)
    p_gen.add_argument("--max-baseten-usd", type=float, default=HARD_BASETEN_CAP_USD)

    p_bld = sub.add_parser("build", help="Deterministically build continuation_v8_dept.jsonl and manifest.json")
    p_bld.add_argument("--nemotron-raw", type=Path, default=None)
    p_bld.add_argument("--nemotron-extracted", type=Path, default=None)
    p_bld.add_argument("--teacher", type=Path, default=None)
    for name in ("v5", "src", "inputs", "bfcl", "candidates", "out"):
        p_bld.add_argument(f"--{name}", type=Path, required=True)
    p_bld.add_argument("--extra-holdout", type=Path, nargs="*", default=[])
    p_bld.add_argument("--max-rows-per-dept", type=int, default=None)
    p_bld.add_argument("--min-rows", type=int, default=6000)
    p_bld.add_argument("--max-rows", type=int, default=10000)
    p_bld.add_argument("--skip-row-range-check", action="store_true")

    p_mix = sub.add_parser("mix", help="Mix the cleaned department rows with a stratified v7 replay sample")
    p_mix.add_argument("--dept", type=Path, required=True, help="build output dir")
    p_mix.add_argument("--replay", type=Path, required=True, help="v7 continuation.jsonl")
    p_mix.add_argument("--test", type=Path, required=True, help="v7 test.jsonl")
    p_mix.add_argument("--src", type=Path, required=True)
    p_mix.add_argument("--inputs", type=Path, required=True, help="dir holding fresh_99.jsonl")
    p_mix.add_argument("--out", type=Path, required=True)
    p_mix.add_argument("--seed", type=int, default=8808)

    args = parser.parse_args()

    if args.cmd == "stream-nemotron":
        res = nemotron.stream_numeric_candidates(args.out, limit=args.limit, max_scan=args.max_scan)
        print(json.dumps(res, indent=2))
    elif args.cmd == "extract-nemotron":
        cands = [json.loads(ln) for ln in args.raw.read_text(encoding="utf-8").splitlines() if ln.strip()][
            : args.limit
        ]
        budget = BudgetTracker(args.max_nebius_usd, args.max_baseten_usd, log_path=args.spend_log)
        res = extract_nemotron_batch(
            cands,
            args.out,
            budget,
            provider=args.provider,
            model=args.model,
            batch_size=args.batch_size,
            workers=args.workers,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "generate-teacher":
        targets = json.loads(args.targets)
        provs = tuple(p.strip() for p in args.providers.split(",") if p.strip())
        tasks = plan_teacher_tasks(
            targets,
            batch_size=args.batch_size,
            seed=args.seed,
            providers=provs,
            force_kind=args.force_kind,
        )
        budget = BudgetTracker(args.max_nebius_usd, args.max_baseten_usd, log_path=args.spend_log)
        res = run_teacher_generation(
            tasks,
            args.out,
            budget,
            nebius_workers=args.nebius_workers,
            baseten_workers=args.baseten_workers,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "build":
        manifest = build_dataset(
            nemotron_raw_path=args.nemotron_raw,
            nemotron_extracted_path=args.nemotron_extracted,
            teacher_path=args.teacher,
            v5_dir=args.v5,
            src_dir=args.src,
            inputs_dir=args.inputs,
            bfcl_dir=args.bfcl,
            candidates_dir=args.candidates,
            out_dir=args.out,
            extra_holdout=args.extra_holdout,
            max_rows_per_dept=args.max_rows_per_dept,
            min_rows=args.min_rows,
            max_rows=args.max_rows,
            skip_row_range_check=args.skip_row_range_check,
        )
        summary = {k: v for k, v in manifest.items() if k not in ("source_ids", "row_provenance")}
        print(json.dumps(summary, indent=2))
    elif args.cmd == "mix":
        manifest = build_mix(
            dept_dir=args.dept,
            replay_path=args.replay,
            test_path=args.test,
            src_dir=args.src,
            inputs_dir=args.inputs,
            out_dir=args.out,
            seed=args.seed,
        )
        print(json.dumps({k: v for k, v in manifest.items() if k != "row_provenance"}, indent=2))


if __name__ == "__main__":
    main()
