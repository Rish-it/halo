"""Evaluate FinPilot calculator and department conversations with local weights or Nebius Inkling 2 Small."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal, localcontext
from http.client import HTTPException, HTTPSConnection
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Condition, Lock
from time import perf_counter, sleep

if __package__:
    from .fintools import ALL_TOOL_SCHEMAS, ALL_TOOLS, TOOL_SCHEMAS, TOOLS, call_tool
else:  # Direct CLI and the Modal entry point import from this directory.
    from fintools import ALL_TOOL_SCHEMAS, ALL_TOOLS, TOOL_SCHEMAS, TOOLS, call_tool

MAX_TOOL_ROUNDS = 3
MAX_NEW_TOKENS = 1024
_EOS = "<|content_model_end_sampling|>"
_INVOKE = "<|content_invoke_tool_json|>"
_CALL = re.compile(r"(\w+)<\|content_invoke_tool_json\|>(.*?)<\|end_message\|>", re.S)
_CONTENT = re.compile(r"<\|message_model\|><\|content_(text|thinking)\|>(.*?)(?:<\|end_message\|>|$)", re.S)
_NEBIUS_MODEL = "thinkingmachines/Inkling-2-Small"
_INPUT_PRICE_PER_MILLION = Decimal("0.30")
_CACHED_INPUT_PRICE_PER_MILLION = Decimal("0.06")
_OUTPUT_PRICE_PER_MILLION = Decimal("1.00")
_MAX_API_BUDGET = Decimal("5")
_API_CONTEXT_TOKENS = 1_048_576
_NEBIUS_MAX_IN_FLIGHT = 6
_NEBIUS_TIMEOUT_SECONDS = 180
_REQUEST_COST_CEILING = (
    _API_CONTEXT_TOKENS * _INPUT_PRICE_PER_MILLION + MAX_NEW_TOKENS * _OUTPUT_PRICE_PER_MILLION
) / 1_000_000
_CANDIDATE_SCORER_VERSION = 4
_CLARIFICATION_ALIASES = {
    "annual_rate_pct": ("annual interest rate", "interest rate", "annual rate", "apr"),
    "annual_return_pct": ("expected annual return", "expected return", "annual return", "annual return rate", "annual rate of return"),
    "city": ("rental city", "city of residence"),
    "cogs": ("cogs", "cost of goods sold"),
    "cost_of_equity_pct": ("cost of equity", "equity cost", "required return on equity"),
    "coupon_rate_pct": ("coupon rate", "coupon percentage", "annual coupon"),
    "denominator": (
        "denominator", "current liabilities", "total equity", "shareholders' equity", "book equity",
        "property value", "debt service",
    ),
    "filing_status": ("filing status", "tax filing status"),
    "holding_months": ("purchase and sale dates", "trade dates"),
    "inflation_pct": ("inflation rate", "rate of inflation"),
    "n": ("number of periods", "number of years", "investment horizon", "time horizon", "deposit term"),
    "numerator": ("numerator", "r&d expense", "r&d expenses", "research and development expense"),
    "price": ("market price", "trading price", "bond price", "purchase price"),
    "rate_pct": ("discount rate", "required rate of return", "project discount rate"),
    "region": ("uk region", "uk nation", "region of the uk", "part of the uk"),
    "returns_pct": ("holding return", "asset return", "investment return", "return on the third holding"),
    "tenure_months": (
        "loan tenure", "loan term", "loan duration", "repayment period", "repayment duration", "repayment term",
    ),
    "years": (
        "years to maturity", "years until maturity", "time to maturity", "maturity years", "maturity term",
        "maturity period", "deposit term", "deposit duration",
    ),
    "yield_pct": ("yield to maturity", "market yield", "bond yield", "ytm"),
}
_CLARIFICATION_BARE_END = r"(?=\s*(?:$|,|\band\b|\bor\b))"
_CLARIFICATION_TARGETS = {
    "city": r"city\b(?! (?:council|tax|code|fee|population)\b)",
    "denominator": r"equity\b" + _CLARIFICATION_BARE_END,
    "holding_months": (
        r"holding (?:period|duration)\b(?: (?:for|of) (?:(?:the|your|these|those) )?"
        r"(?:shares|stock|investments?|assets?|equity shares)\b|(?! (?:for|of)\b))"
    ),
    "n": r"(?:years|periods)\b" + _CLARIFICATION_BARE_END,
    "price": r"price\b(?: of (?:the|this|your) bond\b|" + _CLARIFICATION_BARE_END + r")",
    "tenure_months": (
        r"tenure\b(?! (?:of |in |at |with )?(?:work|employment|office)\b)"
        r"|(?:months|years|duration)\b(?: (?:of|for|on) (?:the|this|your) loan\b|" + _CLARIFICATION_BARE_END + r")"
    ),
    "years": r"maturity\b(?: of (?:the|this|your) (?:bond|deposit)\b|" + _CLARIFICATION_BARE_END + r")",
    "yield_pct": r"yield\b(?: of (?:the|this|your) bond\b|" + _CLARIFICATION_BARE_END + r")",
}
_CLARIFICATION_DENOMINATORS = (
    (r"current ratio", ("current liabilities",)),
    (r"debt[- ]to[- ]equity", ("total equity", "shareholders' equity", "book equity")),
    (r"loan[- ]to[- ]value|ltv", ("property value",)),
    (r"debt service coverage|dscr", ("debt service",)),
)
_CLARIFICATION_PARAPHRASES = {
    "city": (
        r"(?:is (?:your|the) (?:rental )?city (?:a )?(?:metro|metropolitan)"
        r"|where (?:do you (?:live|rent|reside)|are you based|is (?:your|the) rental (?:home|house|property)))\b"
    ),
    "filing_status": (
        r"(?:(?:do you file|are you filing) (?:as )?(?:single|married|jointly|separately|head of household)"
        r"|are you (?:single or married|married or single))\b"
    ),
    "holding_months": (
        r"(?:how long (?:did you hold|have you held) (?:the (?:shares|stock|investment|asset)|them|it)"
        r"|when did you (?:buy and sell|sell and buy))\b"
    ),
    "region": (
        r"(?:where in the uk (?:do you (?:live|reside)|are you based)"
        r"|(?:do you live|are you based|do you reside|whether you live) in (?:scotland|england|wales|northern ireland))\b"
    ),
    "tenure_months": (
        r"(?:over how many (?:years|months)|how long|how many (?:years|months)) "
        r"(?:will|would|do) you (?:take to )?(?:repay|pay off)\b"
    ),
    "years": (
        r"(?:how many years (?:are )?(?:left |remain )?(?:to|until) maturity"
        r"|when (?:does|will) (?:the bond|the deposit|it) mature)\b"
    ),
}
_CLARIFICATION_CATEGORY_LABELS = {
    "city": r"(?:(?:rental )?city(?: of residence)?|rental location)",
    "filing_status": r"(?:tax )?filing status",
    "region": r"(?:(?:uk|tax) )?(?:region|nation)",
}
_CLARIFICATION_CATEGORY_STATEMENTS = {
    "city": r"(?:you (?:live|rent|reside) in|you(?: are|'re) (?:based )?in|your (?:home|house) is in)\s+\w",
    "filing_status": r"you (?:file|are filing|are) (?:as )?(?:single|married|jointly|separately|head of household)\b",
    "region": r"(?:you (?:live|reside) in|you(?: are|'re) (?:based )?in)\s+\w",
}
_CLARIFICATION_ASSUMED_PLACE = re.compile(
    r"\b(?i:(?:i|we) (?:assumed?|used|picked|chose|will use)|assuming)\s+"
    r"[A-Z][^\W\d_]*(?:[ -][A-Z][^\W\d_]*)*(?=\s*[,.;!?]|\s*$)"
)
_CLARIFICATION_REQUEST = re.compile(
    r"(?:\b(?:please |(?:can|could|would|will) you (?:please )?)|^)"
    r"(?:provide(?: me with)?|share|confirm|specify|give(?: me)?|tell me|let me know)\s+"
    r"|(?:(?:^|\b(?:i|we|you) )(?:still |also )?(?:need|require)(?: to (?:know|confirm))?"
    r"|\b(?:can(?:not|'t)|could not) [^:,]+?\bwithout"
    r"|\b(?:the )?missing (?:field|input|detail|information) is)\s+"
    r"(?:one (?:more )?(?:detail|input|piece of information)[^:]*:\s*)?"
)
_CLARIFICATION_QUESTION = re.compile(
    r"(?:^|,\s+)(?:but |so )?(?:what(?:'s| (?:is|are|was|were))?|(?:in )?which|how (?:many|much))\s+"
)
_CLARIFICATION_NEED = re.compile(
    r"^(.+?)\s+(?:(?:is|are) (?:still )?(?:needed|required|missing)"
    r"|(?:is|are|was|were) not (?:provided|specified|given))\b"
)
_CLARIFICATION_QUALIFIERS = r"(?:(?:the|a|an|your|its|my|their|actual|exact|whole|remaining|third|missing)\s+)*"
_CLARIFICATION_LIST_MEMBER = re.compile(r"(?:^|,|\band\b|\bor\b)\s*")
_CLARIFICATION_LIST_END = re.compile(
    r"\b(?:to (?:calculate|compute|estimate|determine|assess)|so that|because|but|if|since|assuming)\b"
)
_CLARIFICATION_CURRENCY = r"(?:[₹$£€¥₩₽]|\b(?:inr|usd|gbp|eur|rs)\b\.?)"
_CLARIFICATION_CURRENCIES = {"₹": "inr", "$": "usd", "£": "gbp", "€": "eur", "rs": "inr"}
_CLARIFICATION_SCALES = {
    "k": 3, "thousand": 3, "l": 5, "lakh": 5, "lac": 5, "m": 6, "million": 6,
    "cr": 7, "crore": 7, "b": 9, "bn": 9, "billion": 9,
}
_CLARIFICATION_SMALL_NUMBERS = {
    "a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_CLARIFICATION_NUMBER = re.compile(
    rf"(?:(?P<sign>(?<!\w)[+−-])\s*)?(?:(?P<prefix>{_CLARIFICATION_CURRENCY})\s*)?"
    r"(?P<amount>(?:(?<!\w)[+−-]\s*)?(?:\d+(?:[,\u00a0\u202f]\d{2,3})*(?:\.\d+)?|\.\d+)"
    r"(?:e[+−-]?\d{1,4}\b)?)"
    r"(?:\s*(?P<scale>thousands?|lakhs?|lacs?|millions?|crores?|billions?|bn|cr|[klmb])\b)?"
    rf"(?:\s*(?P<suffix>%|per\s*cent\b|{_CLARIFICATION_CURRENCY}))?"
    r"|\b(?P<word>" + "|".join(_CLARIFICATION_SMALL_NUMBERS) + r")\s+(?P<word_scale>lakhs?|lacs?|crores?)\b",
    re.IGNORECASE,
)


@dataclass
class _Reply:
    answer: str
    reasoning: str
    calls: list[tuple[str | None, str, dict]]
    call_count: int
    truncated: bool


def parse_tool_calls(text: str, tools=TOOLS, allowed_tools=None) -> list[tuple[str, dict]]:
    if allowed_tools is not None:
        tools = allowed_tools
    calls = []
    # Split at model segments so a truncated call cannot swallow the next one.
    for segment in text.split("<|message_model|>")[1:]:
        match = _CALL.match(segment)
        if not match or match[1] not in tools:
            continue
        try:
            payload = json.loads(match[2])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and payload.get("name") == match[1] and isinstance(payload.get("args"), dict):
            calls.append((match[1], payload["args"]))
    return calls


def _decode_local(raw: str, allowed_tools=TOOLS) -> _Reply:
    parts = _CONTENT.findall(raw)
    answer = "\n".join(value for kind, value in parts if kind == "text")
    if "<|message_" not in raw and _INVOKE not in raw:
        answer = raw.removesuffix(_EOS).removesuffix("<|end_message|>")
    reasoning = "\n".join(value for kind, value in parts if kind == "thinking")
    calls = [(None, name, args) for name, args in parse_tool_calls(raw, allowed_tools=allowed_tools)]
    return _Reply(answer, reasoning, calls, raw.count(_INVOKE), not raw.endswith(_EOS))


def _api_message(message: dict) -> dict:
    if message["role"] == "tool":
        return {key: message[key] for key in ("role", "tool_call_id", "content")}
    if "tool_calls" not in message:
        return message
    return {
        **message,
        "content": message["content"] or None,
        "tool_calls": [
            {
                **call,
                "function": {
                    "name": call["function"]["name"],
                    "arguments": json.dumps(call["function"]["arguments"], ensure_ascii=False),
                },
            }
            for call in message["tool_calls"]
        ],
    }


def _decode_api(choice: dict, allowed_tools=TOOLS) -> _Reply:
    message = choice["message"]
    raw_calls = message.get("tool_calls") or []
    calls = []
    ids = set()
    for call in raw_calls:
        try:
            call_id, function = call["id"], call["function"]
            name, args = function["name"], json.loads(function["arguments"])
            if (
                call.get("type") == "function"
                and isinstance(call_id, str)
                and call_id
                and call_id not in ids
                and name in allowed_tools
                and isinstance(args, dict)
            ):
                calls.append((call_id, name, args))
                ids.add(call_id)
        except (KeyError, TypeError, ValueError):
            continue
    reason = choice["finish_reason"]
    return _Reply(
        message.get("content") or "",
        "",
        calls,
        max(len(raw_calls), int(reason == "tool_calls")),
        reason == "length",
    )


class _NebiusRequestError(RuntimeError):
    """A provider or budget failure that interrupts the evaluation."""


class _Nebius:
    def __init__(self, model: str, key_env: str, budget: Decimal | None, tool_count: int | str = len(TOOL_SCHEMAS)):
        if model != _NEBIUS_MODEL:
            raise ValueError(f"Nebius evaluation requires --model {_NEBIUS_MODEL}")
        if budget is None or not budget.is_finite() or not 0 < budget <= _MAX_API_BUDGET:
            raise ValueError("Nebius requires --api-budget greater than zero and at most $5")
        self.key = os.environ.get(key_env)
        if not self.key:
            raise ValueError(f"Set {key_env} to the approved credits-only Nebius key")
        self.budget = budget
        self.tool_count = tool_count
        self.cost = Decimal(0)
        self.cost_ceiling = Decimal(0)
        self.unmetered_requests = 0
        self.usage = Counter()
        self.finish_reasons = Counter()
        self.request_seconds = 0.0
        self._lock = Lock()
        self._cond = Condition(self._lock)
        self._active_requests = 0

    def _request(self, messages, tools=None):
        body = {
            "model": _NEBIUS_MODEL,
            "messages": [_api_message(message) for message in messages],
            "tools": TOOL_SCHEMAS if tools is None else tools,
            "tool_choice": "auto",
            "temperature": 0,
            "reasoning_effort": "none",
            "max_tokens": MAX_NEW_TOKENS,
        }
        started = perf_counter()
        try:
            with closing(HTTPSConnection("api.tokenfactory.nebius.com", timeout=_NEBIUS_TIMEOUT_SECONDS)) as conn:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    json.dumps(body).encode("utf-8"),
                    {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
                )
                with conn.getresponse() as response:
                    if response.status in {429, 502, 503, 504, 529}:
                        return None, perf_counter() - started
                    if response.status != 200:
                        raise RuntimeError(f"Nebius chat completion failed (HTTP {response.status})")
                    payload = json.load(response, parse_float=Decimal)
        except (OSError, HTTPException):
            return None, perf_counter() - started
        except ValueError:
            raise RuntimeError("Nebius chat completion returned invalid JSON") from None
        if not isinstance(payload, dict):
            raise RuntimeError("Nebius chat completion returned a non-object response")
        return payload, perf_counter() - started

    def batch(self, prompts, tools_list=None):
        replies = self._submit(prompts, tools_list)
        for delay in (1, 2, 4):
            missing = [index for index, reply in enumerate(replies) if reply is None]
            if not missing:
                return replies
            sleep(delay)
            sub_tools = [tools_list[index] for index in missing] if tools_list is not None else None
            retried = self._submit([prompts[index] for index in missing], sub_tools)
            for index, reply in zip(missing, retried, strict=True):
                replies[index] = reply
        if any(reply is None for reply in replies):
            raise RuntimeError("Nebius chat completion failed in transport after three retries")
        return replies

    def _submit(self, prompts, tools_list=None):
        replies = []
        while len(replies) < len(prompts):
            affordable = int((self.budget - self.cost_ceiling) // _REQUEST_COST_CEILING)
            if affordable < 1:
                raise RuntimeError("Nebius batch could exceed the available API budget")
            start = len(replies)
            end = start + min(affordable, _NEBIUS_MAX_IN_FLIGHT)
            sub_tools = tools_list[start:end] if tools_list is not None else None
            replies.extend(self._submit_group(prompts[start:end], sub_tools))
        return replies

    def _submit_group(self, prompts, tools_list=None):
        # Each transport failure can still be billed at up to the listed context ceiling.
        reserved_cost = self.cost + (self.unmetered_requests + len(prompts)) * _REQUEST_COST_CEILING
        if reserved_cost > self.budget:
            raise RuntimeError("Nebius batch could exceed the available API budget")
        self.cost_ceiling = reserved_cost
        replies = []

        def call_one(item):
            if tools_list is None:
                return self._request(item)
            messages, tools = item
            return self._request(messages, tools=tools)

        work = prompts if tools_list is None else list(zip(prompts, tools_list, strict=True))
        with ThreadPoolExecutor(max_workers=len(prompts)) as executor:
            for idx, (payload, seconds) in enumerate(executor.map(call_one, work)):
                self.request_seconds += seconds
                if payload is None:
                    self.unmetered_requests += 1
                    replies.append(None)
                    continue
                allowed = {s["function"]["name"] for s in tools_list[idx]} if tools_list is not None else TOOLS
                choice_reply = self._meter_response(payload, allowed_tools=allowed)
                replies.append(choice_reply)
        self.cost_ceiling = self.cost + self.unmetered_requests * _REQUEST_COST_CEILING
        return replies

    def _meter_response(self, payload: dict, allowed_tools=TOOLS) -> _Reply:
        try:
            usage = payload["usage"]
            prompt_tokens = usage["prompt_tokens"]
            completion_tokens = usage["completion_tokens"]
            cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            (choice,) = payload["choices"]
            message = choice["message"]
            valid_response = (
                not payload.get("error")
                and payload["model"] == _NEBIUS_MODEL
                and type(prompt_tokens) is int
                and 0 <= prompt_tokens <= _API_CONTEXT_TOKENS
                and type(cached_tokens) is int
                and 0 <= cached_tokens <= prompt_tokens
                and type(completion_tokens) is int
                and 0 <= completion_tokens <= MAX_NEW_TOKENS
                and choice["finish_reason"] in {"stop", "tool_calls", "length"}
                and isinstance(message.get("content"), (str, type(None)))
            )
            reasoning = (
                message.get("reasoning")
                or message.get("reasoning_content")
                or message.get("reasoning_details")
                or usage.get("reasoning_tokens")
                or (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            )
            if not valid_response or reasoning:
                raise ValueError
            reply = _decode_api(choice, allowed_tools=allowed_tools)
        except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError):
            raise RuntimeError("Nebius returned an unexpected model, completion, or usage response") from None
        self.cost += (
            (prompt_tokens - cached_tokens) * _INPUT_PRICE_PER_MILLION
            + cached_tokens * _CACHED_INPUT_PRICE_PER_MILLION
            + completion_tokens * _OUTPUT_PRICE_PER_MILLION
        ) / 1_000_000
        self.usage.update(
            prompt_tokens=prompt_tokens,
            cached_prompt_tokens=cached_tokens,
            completion_tokens=completion_tokens,
        )
        self.finish_reasons[choice["finish_reason"]] += 1
        return reply

    def request_one(self, messages, tools=None) -> _Reply:
        """Thread-safe single request with budget reservation and transient retry."""
        allowed = {s["function"]["name"] for s in tools} if tools is not None else TOOLS
        for delay in (0, 1, 2, 4):
            if delay:
                sleep(delay)
            with self._cond:
                while True:
                    min_needed = self.cost + (self.unmetered_requests + 1) * _REQUEST_COST_CEILING
                    if min_needed > self.budget:
                        raise _NebiusRequestError("Nebius request could exceed the available API budget")
                    reserved = self.cost + (self.unmetered_requests + self._active_requests + 1) * _REQUEST_COST_CEILING
                    if self._active_requests < _NEBIUS_MAX_IN_FLIGHT and reserved <= self.budget:
                        self._active_requests += 1
                        self.cost_ceiling = max(self.cost_ceiling, reserved)
                        break
                    self._cond.wait()
            started = perf_counter()
            seconds = None
            metered = False
            try:
                payload, seconds = self._request(messages, tools=tools)
                if payload is not None:
                    with self._cond:
                        reply = self._meter_response(payload, allowed_tools=allowed)
                        metered = True
                    return reply
            except Exception as exc:
                raise _NebiusRequestError(str(exc)) from exc
            finally:
                with self._cond:
                    self._active_requests -= 1
                    self.request_seconds += perf_counter() - started if seconds is None else seconds
                    if not metered:
                        self.unmetered_requests += 1
                    self.cost_ceiling = self.cost + (self.unmetered_requests + self._active_requests) * _REQUEST_COST_CEILING
                    self._cond.notify_all()
        raise _NebiusRequestError("Nebius chat completion failed in transport after three retries")

    def summary(self, items: int, turns: list[dict]) -> dict:
        failures = Counter()
        for turn in turns:
            failures.update(
                name
                for name, failed in (
                    ("item_error", "error" in turn),
                    ("incorrect_number", not turn["final_number_correct"]),
                    ("incorrect_choice", not turn["choice_ok"]),
                    ("no_tool_call", not turn["called_tool"] and turn.get("expected_action", "call") == "call"),
                    ("invalid_call_format", not turn["call_format_valid"]),
                    (
                        "invalid_tool_result",
                        turn["called_tool"] and turn["call_format_valid"] and not turn["tool_call_valid"],
                    ),
                    ("truncated", turn["truncated"]),
                )
                if failed
            )
        prompt = self.usage["prompt_tokens"]
        completion = self.usage["completion_tokens"]
        projection = (prompt * _INPUT_PRICE_PER_MILLION + completion * _OUTPUT_PRICE_PER_MILLION) * 200
        return {
            "backend": "nebius",
            "provider": "Nebius Token Factory",
            "served_precision": "FP4",
            "context_limit_tokens": _API_CONTEXT_TOKENS,
            "max_requests_in_flight": _NEBIUS_MAX_IN_FLIGHT,
            "tool_count": self.tool_count,
            "temperature": 0,
            "reasoning_effort": "none",
            "reproducibility": "temperature=0 with native tools and reasoning_effort=none on Nebius Token Factory",
            "prompt_tokens": prompt,
            "cached_prompt_tokens": self.usage["cached_prompt_tokens"],
            "completion_tokens": completion,
            "mean_tokens_per_item": (prompt + completion) / items if items else None,
            "mean_request_seconds_per_item": self.request_seconds / items if items else None,
            "cost_usd": float(self.cost),
            "cost_ceiling_usd": float(self.cost_ceiling),
            "unmetered_requests": self.unmetered_requests,
            "api_budget_usd": float(self.budget),
            "cost_source": "Nebius response token counts at public endpoint rates",
            "cost_usd_per_item": float(self.cost / items) if items else None,
            "projected_200_usd_at_list_price": float(projection / (items * 1_000_000)) if items else None,
            "failure_turn_counts": dict(failures),
            "completion_finish_counts": dict(self.finish_reasons),
        }


_NUM = re.compile(r"(?:₹|rs\.?|inr)?\s*(-?\d[\d,]*(?:\.\d+)?)\s*(crore|cr|lakh|lakhs|l\b|k\b)?", re.I)
_SIGNED_CURRENCY = re.compile(r"([-−])\s*(₹|\$|€|£|(?:rs\.?|inr|usd|gbp|eur)\s*)\s*(?=\d)", re.I)


def numbers_in(text: str) -> list[float]:
    out = []
    for m in _NUM.finditer(text):
        try:
            v = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        unit = (m.group(2) or "").lower()
        v *= {"crore": 1e7, "cr": 1e7, "lakh": 1e5, "lakhs": 1e5, "l": 1e5, "k": 1e3}.get(unit, 1)
        out.append(v)
    return out


def matches(gold: float, nums: list[float], text: str, *, tolerance: float | None = None) -> bool:
    if gold == 0 and re.search(r"\b(no|nil|zero)\s+(income\s+)?tax\b", text, re.I):
        return True
    if tolerance is not None:
        target = Decimal(str(gold))
        bound = Decimal(str(tolerance))
        return any(abs(Decimal(str(n)) - target) <= bound for n in nums)
    if gold == 0:
        return 0 in nums
    tol = max(2.0, 0.005 * abs(gold))
    return any(abs(n - gold) <= tol for n in nums)


def choice_ok(choice: str | None, text: str) -> bool:
    if not choice:
        return True
    other = "old" if choice == "new" else "new"
    first = text.lower().split("\n")[0]
    return f"{choice} regime" in first and f"{other} regime is better" not in first


class ContextLimitError(ValueError):
    """Prompt exceeds max_model_len; fails only the current item."""


def _schema_value_ok(value, prop: dict) -> bool:
    if not isinstance(prop, dict):
        return False
    if "enum" in prop and value not in prop["enum"]:
        return False
    prop_type = prop.get("type")
    if prop_type == "array":
        items = prop.get("items")
        return isinstance(items, dict) and isinstance(value, list) and all(_schema_value_ok(el, items) for el in value)
    types = {"number": (int, float), "integer": (int, float), "boolean": (bool,), "string": (str,)}
    expected = types.get(prop_type) if isinstance(prop_type, str) else None
    if expected is None or type(value) not in expected:
        return False
    return not (prop_type == "integer" and isinstance(value, float) and not value.is_integer())


def _arguments_valid(name, args, schemas=None):
    """Check the declared argument types and enums, including values a calculator might coerce."""
    active_schemas = TOOL_SCHEMAS if schemas is None else schemas
    schema = next((tool["function"]["parameters"] for tool in active_schemas if tool["function"]["name"] == name), None)
    if schema is None:
        return False
    if not set(schema.get("required", ())).issubset(args):
        return False
    properties = schema.get("properties", {})
    return all(_schema_value_ok(value, properties.get(key)) for key, value in args.items())


def _merge_adapter(network, adapter):
    """Fold a PEFT adapter (local directory or Hub repo ID) into the loaded base with Halo's merge loader, which refuses
    a tensor the wrap builds nothing for. The base is always --model: the adapter's base_model_name_or_path (v6 records
    its training host's /tmp/mini-local) is never read, and the adapter files are not modified."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    from halo.checkpoint.adapters import reject_expert_lora_adapter  # noqa: PLC0415
    from halo.checkpoint.tools.adapter_merge import apply_adapter  # noqa: PLC0415

    adapter_dir = adapter if os.path.isdir(adapter) else snapshot_download(adapter)
    reject_expert_lora_adapter(adapter_dir)
    # ponytail: no adapter tokenizer; an adapter trained on a grown vocabulary would need --model's tokenizer grown too.
    return apply_adapter(
        adapter_dir, network, adapter_processor=None, base_processor=None, log=print
    ).merge_and_unload()


BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
BASE_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"  # the Hub snapshot every reported number was measured on


def _is_adapter_only(model):
    """True when --model names a PEFT adapter (adapter_config.json, no config.json), locally or on the Hub."""
    if os.path.isdir(model):
        return os.path.isfile(os.path.join(model, "adapter_config.json")) and not os.path.isfile(os.path.join(model, "config.json"))
    if model.count("/") != 1:
        return False
    from huggingface_hub import file_exists  # noqa: PLC0415

    try:
        return file_exists(model, "adapter_config.json") and not file_exists(model, "config.json")
    except Exception:  # noqa: BLE001 - offline or unknown repo: treat --model as a full model
        return False


def _load_generator(model, max_model_len, seed, thinking, *, adapter=None):
    import torch  # noqa: PLC0415
    from transformers import AutoModelForMultimodalLM, AutoTokenizer, set_seed  # noqa: PLC0415

    from halo.model_loading.finalization import finalize_loaded_model  # noqa: PLC0415
    from halo.model_loading.model_preparation import apply_family_patches  # noqa: PLC0415

    revision = BASE_REVISION if model == BASE_MODEL else None
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    network = AutoModelForMultimodalLM.from_pretrained(model, revision=revision, dtype=torch.bfloat16, device_map="cuda")
    if adapter is not None:
        network = _merge_adapter(network, adapter)  # apply_adapter applies the family patches itself
    else:
        apply_family_patches(network.config, None)  # same Inkling-2-Mini attention/gate patches as the adapter arm
    finalize_loaded_model(network)
    network.eval()
    effort = {"off": {"reasoning_effort": "none"}, "low": {"reasoning_effort": "low"}, "default": {}}[thinking]

    def reseed(item_index: int) -> None:
        if seed is not None:
            set_seed(seed + item_index)

    def encode(messages, tools=None):
        inputs = tokenizer.apply_chat_template(
            messages,
            tools=TOOL_SCHEMAS if tools is None else tools,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            **effort,
        )
        prompt_len = inputs["input_ids"].shape[-1]
        remaining = max_model_len - prompt_len
        if remaining <= 0:
            raise ContextLimitError(f"Prompt has {prompt_len} tokens and the context limit is {max_model_len}")
        return inputs, min(MAX_NEW_TOKENS, remaining)

    def decode_one(inputs, budget):
        inputs = inputs.to(network.device)
        prompt_len = inputs["input_ids"].shape[-1]
        output = network.generate(**inputs, do_sample=seed is not None, max_new_tokens=budget)
        return tokenizer.decode(output[0, prompt_len:], skip_special_tokens=False)

    @torch.inference_mode()
    def generate(messages, tools=None):
        return decode_one(*encode(messages, tools=tools))

    @torch.inference_mode()
    def generate_batch(conversations, tools_list=None):
        if seed is not None:
            set_seed(seed)  # once per call: sampled batches repeat for the same seed, batch size and stack
        replies = [None] * len(conversations)
        by_budget = defaultdict(list)
        for index, messages in enumerate(conversations):
            tools = None if tools_list is None else tools_list[index]
            try:
                inputs, budget = encode(messages, tools=tools)
            except Exception as exc:
                replies[index] = exc
            else:
                # Rows with less context left keep their original token cap.
                by_budget[budget].append((index, inputs))

        for budget, rows in by_budget.items():
            if len(rows) == 1:
                index, inputs = rows[0]
                replies[index] = decode_one(inputs, budget)
                continue
            inputs = tokenizer.pad(
                [{key: value[0].tolist() for key, value in row.items()} for _, row in rows],
                padding=True,
                padding_side="left",
                return_tensors="pt",
            ).to(network.device)
            width = inputs["input_ids"].shape[-1]
            output = network.generate(**inputs, do_sample=seed is not None, max_new_tokens=budget)
            eos = network.generation_config.eos_token_id
            eos_ids = set(eos) if isinstance(eos, (list, tuple)) else {eos}
            for (index, _), tokens in zip(rows, output[:, width:].tolist(), strict=True):
                # Transformers pads finished rows while their batch peers continue.
                end = next((i + 1 for i, token in enumerate(tokens) if token in eos_ids), len(tokens))
                replies[index] = tokenizer.decode(tokens[:end], skip_special_tokens=False)
        return replies

    generate.reseed = reseed
    generate.batch = generate_batch
    return generate


def _format_error(exc: Exception) -> str:
    detail = str(exc)
    return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__


def _rate(count, total):
    """count / total rounded for the summary; None when total is 0, so an empty denominator never reads as 0%."""
    return round(count / total, 4) if total else None


def _failed_turn_entry(index, turn, tool_rounds, called_tool, error, context_overflow=False):
    gold = turn.get("gold") or {}
    return {
        "turn": index,
        "answer": "",
        "gold": gold,
        "num_ok": dict.fromkeys(gold, False),
        "choice_ok": False,
        "tool_rounds": tool_rounds,
        "correct": False,
        "tool_call_valid": False,
        "called_tool": called_tool,
        "call_format_valid": False,
        "final_number_correct": False,
        "truncated": False,
        "error": error,
        "context_overflow": context_overflow,
    }


def _candidate_tolerance(value: float) -> float | None:
    if abs(value) < 1:
        return 0.01
    if abs(value) < 100:
        return 0.05
    return None


def _candidate_output_matches(gold: dict, output: dict) -> bool:
    values = dict(output)
    for regime in ("new", "old"):
        if f"{regime}_regime" in output:
            values[f"{regime}_total_tax"] = output[f"{regime}_regime"]["total_tax"]
    if len(output.get("contributions_pct", ())) >= 2:
        values["contribution_pct"] = output["contributions_pct"][1]
    return all(
        type(values.get(key)) in (int, float)
        and matches(value, [values[key]], "", tolerance=_candidate_tolerance(value))
        for key, value in gold.items()
    )


def _candidate_fingerprint(item: dict) -> str:
    data = json.dumps([_CANDIDATE_SCORER_VERSION, item], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _clarification_figures(text: str) -> set[tuple[Decimal, str]]:
    figures = set()
    for match in _CLARIFICATION_NUMBER.finditer(text):
        if match["word"]:
            amount = str(_CLARIFICATION_SMALL_NUMBERS[match["word"].lower()])
            scale = match["word_scale"]
        else:
            amount = "".join(match["amount"].split()).replace(",", "").replace("−", "-")
            if match["sign"] in ("-", "−") and not amount.startswith("-"):
                amount = "-" + amount.lstrip("+")
            scale = match["scale"]
        unit = (match["prefix"] or match["suffix"] or "").lower().rstrip(".")
        unit = "%" if unit.startswith("per") else _CLARIFICATION_CURRENCIES.get(unit, unit)
        with localcontext() as context:
            context.prec = max(context.prec, len(amount))
            value = Decimal(amount).scaleb(_CLARIFICATION_SCALES.get((scale or "").lower().rstrip("s"), 0))
        figures.add((value, unit))
    return figures


def _has_categorical_guess(sentence: str, field: str) -> bool:
    label = _CLARIFICATION_CATEGORY_LABELS[field]
    assignment = (
        rf"(?:^|,\s*|\b(?:your|the|their) ){label}(?:\s+(?:is|was|would be)\s+|\s*[:=]\s*)"
        r"""["']?(?!\b(?:needed|required|missing|unknown|unclear|unavailable|not provided|not specified|not given)\b)\w"""
    )
    assumed = (
        r"\b(?:assume[ds]?|assuming|use[ds]?|using|picked|chose|treated)\s+"
        rf"(?:[^,]+?\s+(?:as|for)\s+(?:(?:your|the)\s+)?{label}\b"
        rf"|(?:(?:your|the)\s+)?{label}\s+(?:as|to be)\s+\w)"
    )
    statement = _CLARIFICATION_CATEGORY_STATEMENTS[field]
    declarative = r"(?:(?:i |we )?(?:assume[ds]?|assuming|believe|know)(?: that)?\s+)?"
    if re.search(assignment, sentence) or re.search(assumed, sentence) or re.match(declarative + statement, sentence):
        return True
    return any(
        re.match(statement, sentence[cue.end():].removeprefix("that "))
        for cue in _CLARIFICATION_REQUEST.finditer(sentence)
    )


def _has_clarification_intent(answer: str, missing_field: str | None, user_turns: Iterable[str] = ()) -> bool:
    aliases = _CLARIFICATION_ALIASES.get(missing_field, ())
    if not aliases:
        return False
    prompts = tuple(user_turns)
    if figures := _clarification_figures(answer):
        given = {figure for prompt in prompts for figure in _clarification_figures(prompt)}
        if not figures <= given | {(value, "") for value, _ in given}:
            return False
    contextual = _CLARIFICATION_TARGETS.get(missing_field)
    if missing_field == "denominator" and prompts:
        for measure, inputs in _CLARIFICATION_DENOMINATORS:
            if re.search(r"\b(?:" + measure + r")\b", prompts[-1], re.IGNORECASE):
                aliases = ("denominator", *inputs)
                contextual = _CLARIFICATION_TARGETS["denominator"] if "total equity" in inputs else None
                break
    targets = ["(?:" + "|".join(map(re.escape, aliases)) + r")\b"]
    if contextual:
        targets.append(contextual)
    target_pattern = re.compile(_CLARIFICATION_QUALIFIERS + "(?:" + "|".join(targets) + ")")
    paraphrase = _CLARIFICATION_PARAPHRASES.get(missing_field)
    text = re.sub(r"[*`]", "", answer.casefold().replace("u.k.", "uk"))
    text = text.translate(str.maketrans({"_": " ", "-": " ", "’": "'", "‘": "'", "“": '"', "”": '"'}))
    sentences = [" ".join(part.split()) for part in re.split(r"[!?;\n]+|(?<!\brs)\.(?=\s|$)", text)]
    if missing_field in ("city", "region") and _CLARIFICATION_ASSUMED_PLACE.search(answer):
        return False
    if missing_field in _CLARIFICATION_CATEGORY_LABELS and any(_has_categorical_guess(s, missing_field) for s in sentences):
        return False
    for sentence in sentences:
        if re.search(r"\b(?:which|that) (?:i|we) already know\b", sentence):
            continue
        if paraphrase and re.match(paraphrase, sentence):
            return True
        if any(target_pattern.match(sentence, cue.end()) for cue in _CLARIFICATION_QUESTION.finditer(sentence)):
            return True
        need = _CLARIFICATION_NEED.match(sentence)
        if need and target_pattern.match(need[1]):
            return True
        for cue in _CLARIFICATION_REQUEST.finditer(sentence):
            requested = _CLARIFICATION_LIST_END.split(sentence[cue.end():], maxsplit=1)[0]
            if paraphrase and re.match(paraphrase, requested):
                return True
            if (question := _CLARIFICATION_QUESTION.match(requested)) and target_pattern.match(requested, question.end()):
                return True
            if any(target_pattern.match(requested, member.end()) for member in _CLARIFICATION_LIST_MEMBER.finditer(requested)):
                return True
    return False


def _score_candidate_ask(
    missing_field: str | None, answer: str, *, called_tool: bool, format_valid: bool, truncated: bool,
    user_turns: Iterable[str] = (),
) -> tuple[bool, bool]:
    """Return the clarification verdict and the turn verdict."""
    intent = _has_clarification_intent(answer, missing_field, user_turns)
    return intent, intent and not called_tool and format_valid and not truncated


def _item_steps(item, *, candidates_mode: bool = False):
    messages = [{"role": "system", "content": item["system"]}] if item.get("system") is not None else []
    item_schemas = item.get("tools")
    if item_schemas is not None:
        allowed_names = {s["function"]["name"] for s in item_schemas}
        exec_tools = {name: ALL_TOOLS[name] for name in allowed_names if name in ALL_TOOLS}
    elif candidates_mode:
        item_schemas = ALL_TOOL_SCHEMAS
        allowed_names = set(ALL_TOOLS)
        exec_tools = ALL_TOOLS
    else:
        item_schemas = TOOL_SCHEMAS
        allowed_names = set(TOOLS)
        exec_tools = TOOLS

    log, history = [], []
    item_error = None
    context_overflow = False
    for index, turn in enumerate(item["turns"]):
        if item_error is not None:
            log.append(_failed_turn_entry(index, turn, 0, False, item_error, context_overflow))
            continue
        messages.append({"role": "user", "content": turn["user"]})
        valid = True
        format_valid = True
        called_tool = False
        truncated = False
        answer = ""
        tool_rounds = 0
        gold = turn.get("gold") or {}
        expected_tool = turn.get("tool") or item.get("tool")
        used_expected_tool = False
        verified_output = False
        for rounds in range(MAX_TOOL_ROUNDS + 1):
            try:
                raw = yield (messages, item_schemas if candidates_mode else item.get("tools"))
                reply = _decode_local(raw, allowed_tools=allowed_names) if isinstance(raw, str) else raw
                truncated = truncated or reply.truncated
                answer = reply.answer
                assistant = {"role": "assistant", "content": answer}
                if reply.reasoning:
                    assistant["reasoning_content"] = reply.reasoning
                calls = reply.calls
                if len(calls) != reply.call_count:
                    valid = False
                    format_valid = False
                if candidates_mode:
                    called_tool |= reply.call_count > 0
                if not calls:
                    messages.append(assistant)
                    tool_rounds = rounds
                    break
                if rounds == MAX_TOOL_ROUNDS:
                    valid = False
                    format_valid = False
                    tool_rounds = rounds
                    break
                called_tool = True
                assistant["tool_calls"] = []
                messages.append(assistant)
                for k, (tool_call_id, name, args) in enumerate(calls):
                    cid = tool_call_id or f"call_{index}_{rounds + 1}_{k}"
                    assistant["tool_calls"].append(
                        {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}
                    )
                    history.append({"turn": index, "name": name, "args": args})
                    result = call_tool(name, args, tools=exec_tools)
                    output = json.loads(result)
                    if not _arguments_valid(name, args, schemas=item_schemas):
                        valid = False
                        format_valid = False
                    elif "error" in output:
                        valid = False
                    elif name == expected_tool:
                        used_expected_tool = True
                        if candidates_mode:
                            verified_output |= _candidate_output_matches(gold, output)
                    messages.append({"role": "tool", "tool_call_id": cid, "name": name, "content": result})
            except Exception as exc:
                item_error = _format_error(exc)
                context_overflow = isinstance(exc, ContextLimitError)
                tool_rounds = rounds
                break

        if item_error is not None:
            log.append(_failed_turn_entry(index, turn, tool_rounds, called_tool, item_error, context_overflow))
            log[-1]["truncated"] = truncated
            continue

        action = turn.get("expected_action") or item.get("kind") or "call"
        if action == "abstain":
            num_ok = {}
            final_number_correct = bool(answer.strip())
            verdict = True
            correct = (not called_tool) and format_valid and bool(answer.strip()) and (not truncated)
        elif action == "ask" and candidates_mode:
            num_ok = {}
            final_number_correct, correct = _score_candidate_ask(
                turn.get("missing_field"), answer, called_tool=called_tool, format_valid=format_valid, truncated=truncated,
                user_turns=(user_turn["user"] for user_turn in item["turns"][:index + 1]),
            )
            verdict = True
        elif action == "ask":
            # The legacy India path retains its punctuation rubric. Department items use --candidates.
            num_ok = {}
            final_number_correct = "?" in answer
            verdict = True
            correct = (not called_tool) and format_valid and ("?" in answer) and (not truncated)
        else:
            nums = numbers_in(
                _SIGNED_CURRENCY.sub(r"-", answer).replace("−", "-") if candidates_mode else answer
            )
            num_ok = {
                key: matches(value, nums, answer, tolerance=_candidate_tolerance(value) if candidates_mode else None)
                for key, value in gold.items()
            }
            final_number_correct = all(num_ok.values())
            verdict = choice_ok(turn.get("choice"), answer)
            correct = (
                final_number_correct and verdict and verified_output and valid and not truncated
                if candidates_mode
                else final_number_correct and verdict
            )
        entry = {
            "turn": index,
            "answer": answer,
            "gold": gold,
            "num_ok": num_ok,
            "choice_ok": verdict,
            "tool_rounds": tool_rounds,
            "correct": correct,
            "tool_call_valid": tool_rounds > 0 and valid,
            "called_tool": called_tool,
            "call_format_valid": format_valid,
            "final_number_correct": final_number_correct,
            "truncated": truncated,
        }
        if candidates_mode:
            entry["expected_action"] = action
            entry["used_expected_tool"] = used_expected_tool
            entry["verified_tool_output"] = verified_output
        log.append(entry)
    result = {"id": item["id"], "tool": item.get("tool"), "calls": history, "log": log}
    if candidates_mode:
        result["department"] = item.get("department")
        result["kind"] = item.get("kind")
        result["candidate_fingerprint"] = _candidate_fingerprint(item)
    return result


def _evaluate_batch(items, generate, *, candidates_mode: bool = False):
    results = [None] * len(items)
    active = [(index, _item_steps(item, candidates_mode=candidates_mode), None) for index, item in enumerate(items)]
    while active:
        waiting, prompts, tools_list = [], [], []
        has_custom_tools = False
        for index, steps, reply in active:
            try:
                messages, item_tools = steps.throw(reply) if isinstance(reply, Exception) else steps.send(reply)
            except StopIteration as done:
                results[index] = done.value
            else:
                waiting.append((index, steps))
                prompts.append(messages)
                if item_tools is not None:
                    has_custom_tools = True
                tools_list.append(TOOL_SCHEMAS if item_tools is None else item_tools)
        if not waiting:
            break
        batch_replies = generate(prompts, tools_list) if has_custom_tools else generate(prompts)
        active = [(i, steps, reply) for (i, steps), reply in zip(waiting, batch_replies, strict=True)]
    return results


def _evaluate_item(item, generate, *, candidates_mode: bool = False):
    def generate_one(prompts, tools_list=None):
        try:
            if tools_list is not None:
                return [generate(prompts[0], tools=tools_list[0])]
            return [generate(prompts[0])]
        except _NebiusRequestError:
            raise
        except Exception as exc:
            return [exc]

    return _evaluate_batch([item], generate_one, candidates_mode=candidates_mode)[0]


def _evaluate_streaming(items, api, max_workers: int, *, candidates_mode: bool = False):
    items = iter(items)
    failure = None
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_evaluate_item, item, api.request_one, candidates_mode=candidates_mode)
            for item in (next(items, None) for _ in range(max_workers))
            if item is not None
        }
        while futures:
            done, futures = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                try:
                    result = future.result()
                except _NebiusRequestError as exc:
                    if failure is None:
                        failure = exc
                else:
                    yield result
            if failure is not None:
                continue
            for _ in done:
                item = next(items, None)
                if item is not None:
                    futures.add(executor.submit(_evaluate_item, item, api.request_one, candidates_mode=candidates_mode))
    if failure is not None:
        raise failure


def _evaluate_serial_items(items, generate, seed, *, candidates_mode: bool = False):
    for index, item in enumerate(items):
        try:
            if seed is not None:
                reseed = getattr(generate, "reseed", None)
                if callable(reseed):
                    reseed(index)
            yield _evaluate_item(item, generate, candidates_mode=candidates_mode)
        except Exception as exc:
            err = _format_error(exc)
            overflow = isinstance(exc, ContextLimitError)
            res = {
                "id": item["id"],
                "tool": item.get("tool"),
                "calls": [],
                "log": [
                    _failed_turn_entry(turn_index, turn, 0, False, err, overflow)
                    for turn_index, turn in enumerate(item["turns"])
                ],
            }
            if candidates_mode:
                res["department"] = item.get("department")
                res["kind"] = item.get("kind")
                res["candidate_fingerprint"] = _candidate_fingerprint(item)
            yield res


def _load_resume(out_path, items, *, candidates_mode=False):
    """Read completed records and verify their IDs, tool labels, and gold against the requested items."""
    expected = {item["id"]: item for item in items}
    records = {}
    footer = None
    duplicate = False
    expected_keys = {"id", "tool", "calls", "log"}
    if candidates_mode:
        expected_keys.update(("department", "kind", "candidate_fingerprint"))
    with out_path.open(encoding="utf-8") as source:
        for line in source:
            if footer is not None:
                raise ValueError("Resume output contains records after its summary")
            row = json.loads(line)
            if set(row) == {"summary"}:
                footer = row["summary"]
                continue
            item = expected.get(row.get("id"))
            if (
                item is None
                or row.keys() != expected_keys
                or row["tool"] != item.get("tool")
                or row.get("department") != item.get("department")
                or (candidates_mode and row["candidate_fingerprint"] != _candidate_fingerprint(item))
                or [turn["gold"] for turn in row["log"]] != [turn.get("gold") or {} for turn in item["turns"]]
                or any(type(turn["correct"]) is not bool for turn in row["log"])
            ):
                raise ValueError("Resume output contains an item that differs from the requested data or schema")
            duplicate |= row["id"] in records
            records.setdefault(row["id"], row)
    if footer is not None and (duplicate or len(records) != len(expected) or footer.get("items") != len(expected)):
        raise ValueError("Resume output contains an invalid or incomplete summary")
    return records, footer, duplicate


def _rewrite_results(out_path, results, summary):
    """Publish completed records in eval order when earlier records were out of order or duplicated."""
    with TemporaryDirectory(dir=out_path.parent) as directory:
        temporary = Path(directory) / out_path.name
        with temporary.open("w", encoding="utf-8") as sink:
            for result in results:
                sink.write(json.dumps(result, ensure_ascii=False) + "\n")
            sink.write(json.dumps({"summary": summary}, ensure_ascii=False) + "\n")
        temporary.replace(out_path)


def _right_tool_used(item: dict, result: dict) -> bool:
    if "candidate_fingerprint" in result:
        return all(
            turn.get("used_expected_tool", False)
            for spec, turn in zip(item["turns"], result["log"], strict=True)
            if (spec.get("expected_action") or item.get("kind")) == "call"
        )
    expected = item.get("expected_tools") or ([item["tool"]] if item.get("tool") else [])
    if not expected:
        return not result["calls"]
    return bool(result["calls"]) and result["calls"][0]["name"] in expected


def _department_summary(items: list[dict], results: list[dict]) -> tuple[dict, dict]:
    by_dept = defaultdict(list)
    by_kind = defaultdict(list)
    item_by_id = {item["id"]: item for item in items}
    for result in results:
        item = item_by_id[result["id"]]
        dept = item.get("department") or "unknown"
        kind = item.get("kind") or "call"
        passed = all(turn["correct"] for turn in result["log"])
        by_dept[dept].append((item, result, passed))
        by_kind[kind].append(passed)

    dept_stats = {}
    for dept, entries in sorted(by_dept.items()):
        dept_kind = defaultdict(list)
        call_turns, no_call_items = [], []
        right_tool_hits, call_items_count = 0, 0
        no_tool_call_on_call = 0
        for item, result, passed in entries:
            kind = item.get("kind") or "call"
            dept_kind[kind].append(passed)
            if kind == "call":
                call_items_count += 1
                if _right_tool_used(item, result):
                    right_tool_hits += 1
                if not result["calls"]:
                    no_tool_call_on_call += 1
                call_turns.extend(result["log"])
            else:
                no_call_items.append(result)
        n_items = len(entries)
        n_correct = sum(passed for _, _, passed in entries)
        dept_stats[dept] = {
            "items": n_items,
            "correct": n_correct,
            "accuracy": _rate(n_correct, n_items),
            "by_kind": {
                k: {"items": len(vals), "correct": sum(vals), "accuracy": _rate(sum(vals), len(vals))}
                for k, vals in sorted(dept_kind.items())
            },
            "tool_call_valid": _rate(sum(t["tool_call_valid"] for t in call_turns), len(call_turns)),
            "used_right_tool": _rate(right_tool_hits, call_items_count),
            "no_tool_call_on_call": _rate(no_tool_call_on_call, call_items_count),
            "abstain_false_call": _rate(
                sum(any(turn["called_tool"] for turn in r["log"]) for r in no_call_items), len(no_call_items)
            ),
        }
    kind_stats = {
        k: {"items": len(vals), "correct": sum(vals), "accuracy": _rate(sum(vals), len(vals))}
        for k, vals in sorted(by_kind.items())
    }
    return dept_stats, kind_stats


def format_department_table(summary: dict) -> str:
    """Format a compact per-department scorecard table from an eval summary."""
    per_dept = summary.get("per_department") or {}
    lines = [
        f"Model: {summary.get('model')} | Items: {summary.get('items')} | Overall: {summary.get('item_accuracy'):.1%}",
        "Department               | Items | Correct |   Acc |  Call | Abstain |   Ask | ValidCall | FalseCall",
        "-------------------------+-------+---------+-------+-------+---------+-------+-----------+----------",
    ]
    fmt = lambda r: f"{r * 100:5.1f}%" if r is not None else "   n/a"  # noqa: E731
    for dept, stats in per_dept.items():
        bk = stats["by_kind"]
        lines.append(
            f"{dept:<24} | {stats['items']:>5} | {stats['correct']:>7} | {fmt(stats['accuracy'])} | "
            f"{fmt(bk.get('call', {}).get('accuracy'))} | {fmt(bk.get('abstain', {}).get('accuracy'))} | "
            f"{fmt(bk.get('ask', {}).get('accuracy'))} | {fmt(stats['tool_call_valid'])}    | "
            f"{fmt(stats['abstain_false_call'])}"
        )
    return "\n".join(lines)


def run(
    model: str,
    data: str,
    out: str,
    max_model_len: int = 16384,
    limit: int | None = None,
    *,
    seed: int | None = None,
    thinking: str = "default",
    overwrite: bool = False,
    batch_size: int = 1,
    backend: str = "local",
    api_key_env: str = "NEBIUS_API_KEY",
    api_budget: Decimal | None = None,
    resume: bool = False,
    candidates: bool = False,
    adapter: str | None = None,
):
    adapter = adapter or None
    if adapter is None and backend == "local" and _is_adapter_only(model):
        # Judges may pass the FinPilot adapter as --model; load it onto the base it was trained on.
        print(f"--model {model} is a LoRA adapter: loading it onto {BASE_MODEL}")  # noqa: T201
        adapter, model = model, BASE_MODEL
    if adapter is not None and backend != "local":
        raise ValueError("--adapter requires --backend local")
    if batch_size < 1:
        raise ValueError("--batch-size must be positive")
    out_path = Path(out)
    if resume and (backend != "nebius" or overwrite):
        raise ValueError("--resume requires the Nebius backend and cannot be combined with --overwrite")
    if out_path.exists() and out_path.stat().st_size > 0 and not (overwrite or resume):
        raise FileExistsError(f"Refusing to overwrite non-empty --out {out_path}; pass --overwrite or --resume")
    with open(data) as source:
        items = [json.loads(line) for line in source][:limit]
    if not items or any(not item["turns"] for item in items):
        raise ValueError("Evaluation requires at least one item and a turn in each item")
    api = None
    completed = {}
    duplicate = False
    if backend == "nebius":
        max_limit = 500 if candidates else 200
        effective_limit = len(items) if (candidates and limit is None) else limit
        if seed is not None or thinking != "off" or not 1 <= batch_size <= 8 or not 1 <= (effective_limit or 0) <= max_limit:
            raise ValueError(f"Nebius requires --thinking off, no --seed, --batch-size 1–8 and --limit 1–{max_limit}")
        if len(items) != effective_limit or len({item["id"] for item in items}) != effective_limit:
            raise ValueError("Nebius evaluation requires the requested number of distinct items")
        if resume and out_path.exists():
            completed, footer, duplicate = _load_resume(out_path, items, candidates_mode=candidates)
            if footer is not None:
                return footer
        tool_count = "variable" if any("tools" in item for item in items) else len(ALL_TOOL_SCHEMAS if candidates else TOOL_SCHEMAS)
        api = _Nebius(model, api_key_env, api_budget, tool_count=tool_count)
        generate = api
    elif backend == "local":
        generate = _load_generator(model, max_model_len, seed, thinking, adapter=adapter)
    else:
        raise ValueError(f"Unsupported eval backend: {backend}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    results = list(completed.values())
    new_item_count = len(items) - len(completed)
    if batch_size == 1 and api is None:
        item_results = _evaluate_serial_items(items, generate, seed, candidates_mode=candidates)
    elif candidates and api is not None:
        pending = [item for item in items if item["id"] not in completed]
        item_results = _evaluate_streaming(pending, api, max_workers=batch_size, candidates_mode=True)
    else:
        item_results = chain.from_iterable(
            _evaluate_batch(
                [item for item in items[start : start + batch_size] if item["id"] not in completed],
                generate.batch,
                candidates_mode=candidates,
            )
            for start in range(0, len(items), batch_size)
        )
    with out_path.open("a" if resume else "w", encoding="utf-8") as sink:
        try:
            for item_result in item_results:
                results.append(item_result)
                sink.write(json.dumps(item_result, ensure_ascii=False) + "\n")
                sink.flush()
        except (OSError, RuntimeError, KeyboardInterrupt) as exc:
            if api is None:
                raise
            raise RuntimeError(
                f"{exc}. This attempt may have used up to ${api.cost_ceiling} at Nebius list prices"
            ) from None
        seconds_per_item = (perf_counter() - started) / new_item_count if new_item_count else None

        rewrite = duplicate or ([result["id"] for result in results] != [item["id"] for item in items])
        if rewrite:
            by_id = {result["id"]: result for result in results}
            results = [by_id[item["id"]] for item in items]
        turns = [turn for item in results for turn in item["log"]]
        called_turns = [turn for turn in turns if turn["called_tool"]]
        by_tool = defaultdict(list)
        item_by_id = {item["id"]: item for item in items}
        for result in results:
            by_tool[result["tool"] or "__no_tool__"].append(all(turn["correct"] for turn in result["log"]))
        followups = [turn for turn in turns if turn["turn"] > 0]
        reproducibility = (
            "greedy (do_sample=False); deterministic up to hardware/kernel floating-point tie-breaking"
            if seed is None
            else (
                "per-item set_seed(seed + item_index); --limit N matches the same prefix items of a full run on the same stack/GPU"
                if batch_size == 1
                else "set_seed(seed) before each batched generate call; repeatable only for the same seed, batch size and stack/GPU"
            )
        )
        call_items = [r for r in results if item_by_id[r["id"]].get("kind", "call") == "call"]
        summary = {
            "model": model,
            "data": data,
            "items": len(items),
            "items_with_error": sum(any("error" in turn for turn in item["log"]) for item in results),
            "context_overflow": sum(any(turn.get("context_overflow") for turn in item["log"]) for item in results),
            "seed": seed,
            "batch_size": batch_size,
            "reproducibility": reproducibility,
            "thinking": thinking,
            "max_new_tokens": MAX_NEW_TOKENS,
            "truncated_turns": sum(turn["truncated"] for turn in turns),
            "seconds_per_item": seconds_per_item,
            "item_accuracy": round(sum(map(sum, by_tool.values())) / len(items), 4),
            "turn_accuracy": round(sum(turn["correct"] for turn in turns) / len(turns), 4),
            "followup_accuracy": _rate(sum(turn["correct"] for turn in followups), len(followups)),
            "used_right_tool": _rate(
                sum(_right_tool_used(item_by_id[r["id"]], r) for r in call_items), len(call_items)
            ),
            "no_tool_call": _rate(
                sum(not any(turn["called_tool"] for turn in r["log"]) for r in results)
                if candidates
                else sum(not r["calls"] for r in results),
                len(items),
            ),
            "per_tool": {key: round(sum(values) / len(values), 4) for key, values in sorted(by_tool.items())},
            "tool_call_valid": round(sum(turn["tool_call_valid"] for turn in turns) / len(turns), 4),
            "called_tool": round(sum(turn["called_tool"] for turn in turns) / len(turns), 4),
            "call_format_valid": round(sum(turn["call_format_valid"] for turn in turns) / len(turns), 4),
            "call_format_valid_when_called_tool": _rate(
                sum(turn["call_format_valid"] for turn in called_turns), len(called_turns)
            ),
            "final_number_correct": round(sum(turn["final_number_correct"] for turn in turns) / len(turns), 4),
        }
        if adapter is not None:
            summary["adapter"] = adapter
        if candidates:
            per_dept, by_kind = _department_summary(items, results)
            summary["per_department"] = per_dept
            summary["by_kind"] = by_kind
        if api is not None:
            summary.update(api.summary(new_item_count, turns))
            summary["usage_items"] = new_item_count
            summary["resumed_items"] = len(completed)
        if not rewrite:
            sink.write(json.dumps({"summary": summary}, ensure_ascii=False) + "\n")
            sink.flush()
    if rewrite:
        _rewrite_results(out_path, results, summary)
    print(json.dumps(summary, indent=1))  # noqa: T201
    if candidates:
        print("\n" + format_department_table(summary))  # noqa: T201
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None, help="PEFT adapter repo ID or local path to load onto --model")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help="Frozen eval JSONL path")
    source.add_argument("--candidates", help="Department candidates JSONL path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, help="Enable sampling with this seed (greedy when omitted)")
    ap.add_argument("--thinking", choices=("off", "low", "default"), default="default")
    ap.add_argument("--backend", choices=("local", "nebius"), default="local")
    ap.add_argument("--api-key-env", default="NEBIUS_API_KEY", help="Name of the environment variable holding the key")
    ap.add_argument("--api-budget", help="Remaining authorized spend in USD")
    ap.add_argument(
        "--batch-size", type=int, help="Number of conversations together (default: 8 locally with greedy decoding, else 1)"
    )
    ap.add_argument("--overwrite", action="store_true", help="Overwrite an existing non-empty --out file")
    ap.add_argument("--resume", action="store_true", help="Reuse completed item records in a Nebius --out file")
    a = ap.parse_args()
    try:
        api_budget = Decimal(a.api_budget) if a.api_budget is not None else None
    except ArithmeticError:
        ap.error("--api-budget must be a decimal USD amount")
    batch_size = a.batch_size
    if batch_size is None:
        batch_size = 8 if a.seed is None and a.backend == "local" else 1
    run(
        a.model,
        a.candidates or a.data,
        a.out,
        limit=a.limit,
        seed=a.seed,
        thinking=a.thinking,
        overwrite=a.overwrite,
        batch_size=batch_size,
        backend=a.backend,
        api_key_env=a.api_key_env,
        api_budget=api_budget,
        resume=a.resume,
        candidates=bool(a.candidates),
        adapter=a.adapter,
    )
