"""OpenAI-compatible transport for public evaluations."""

import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

OPENROUTER = "https://openrouter.ai/api/v1"
NEBIUS = "https://api.tokenfactory.nebius.com/v1"
BASETEN = "https://inference.baseten.co/v1"
DEFAULT_CONCURRENCY = 8
BASETEN_CONCURRENCY = 2
MAX_429_RETRIES = 3

API_ROUTES = {
    "qwen/qwen3.5-35b-a3b": (OPENROUTER, "OPENROUTER_API_KEY", "darkbloom", "none", 256),
    "openai/gpt-oss-20b": (OPENROUTER, "OPENROUTER_API_KEY", "darkbloom", "low", 512),
    "google/gemma-4-31b-it": (OPENROUTER, "OPENROUTER_API_KEY", "kt", "none", 256),
    "thinkingmachines/Inkling-2-Small": (NEBIUS, "NEBIUS_API_KEY", None, "none", 256),
    "Qwen/Qwen3-30B-A3B-Instruct-2507": (NEBIUS, "NEBIUS_API_KEY", None, "none", 256),
    "Qwen/Qwen3.8-27B": (NEBIUS, "NEBIUS_API_KEY", None, "none", 256),
    "zai-org/GLM-5.3-Flash": (BASETEN, "BASETEN_API_KEY", None, "none", 256),
    "openai/gpt-oss-120b": (BASETEN, "BASETEN_API_KEY", None, "low", 512),
}

FULL_INPUT_TOKEN_LIMIT = 3_200_000
# Public list prices per million tokens on the pinned routes.
ROUTE_PRICES = {
    "qwen/qwen3.5-35b-a3b": (0.065, 0.75),
    "openai/gpt-oss-20b": (0.017, 0.085),
    "google/gemma-4-31b-it": (0.10, 0.34),
    "thinkingmachines/Inkling-2-Small": (0.30, 1.00),
    "Qwen/Qwen3-30B-A3B-Instruct-2507": (0.10, 0.30),
    "Qwen/Qwen3.8-27B": (0.45, 3.00),
    "zai-org/GLM-5.3-Flash": (0.15, 0.50),
    "openai/gpt-oss-120b": (0.10, 0.50),
}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def post_completion(endpoint, headers, body, timeout):
    request = Request(endpoint, json.dumps(body).encode(), headers, method="POST")
    try:
        with build_opener(_NoRedirect()).open(request, timeout=timeout) as response:
            return json.load(response), None
    except HTTPError as exc:
        status = exc.code
        exc.close()
        if status in (401, 403):
            raise RuntimeError(f"Completion endpoint returned HTTP {status}") from None
        return None, f"HTTP {status}"
    except (URLError, HTTPException, OSError, ValueError):
        return None, "request failed or invalid JSON"


def transport_error(error, reply=""):
    return {"reply": reply, "finish_reason": "transport_error", "error": error}


def _api_message(message):
    if message.get("role") == "tool":
        return {key: message[key] for key in ("role", "tool_call_id", "content")}
    if "tool_calls" not in message:
        return message
    return {
        **message,
        "content": message.get("content") or None,
        "tool_calls": [
            {
                **call,
                "function": {
                    "name": call["function"]["name"],
                    "arguments": (
                        call["function"]["arguments"]
                        if isinstance(call["function"]["arguments"], str)
                        else json.dumps(call["function"]["arguments"], ensure_ascii=False)
                    ),
                },
            }
            for call in message["tool_calls"]
        ],
    }


def _tool_calls_to_raw(raw_calls):
    """Convert OpenAI tool_calls into Inkling's native invoke wire format read by public_eval_calculate._call."""
    segments = []
    for call in raw_calls:
        if not isinstance(call, dict) or call.get("type", "function") != "function":
            segments.append("<|message_model|>invalid<|content_invoke_tool_json|>invalid<|end_message|>")
            continue
        function = call.get("function")
        name = function.get("name") if isinstance(function, dict) else None
        if not isinstance(name, str) or not name:
            segments.append("<|message_model|>invalid<|content_invoke_tool_json|>invalid<|end_message|>")
            continue
        raw_args = function.get("arguments")
        args = None
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
            except (ValueError, RecursionError):
                parsed = None
            if isinstance(parsed, dict):
                args = parsed
        elif isinstance(raw_args, dict):
            args = raw_args
        if args is None:
            segments.append(f"<|message_model|>{name}<|content_invoke_tool_json|>invalid<|end_message|>")
        else:
            payload = json.dumps({"name": name, "args": args}, ensure_ascii=False)
            segments.append(f"<|message_model|>{name}<|content_invoke_tool_json|>{payload}<|end_message|>")
    return "".join(segments)


def _input_reserve(messages, tools=None):
    # Reserve one token per UTF-8 byte plus room for the provider's chat template and framing.
    total = 1024
    for message in messages:
        total += 128 + len((message.get("content") or "").encode())
        if tool_calls := message.get("tool_calls"):
            total += len(json.dumps(tool_calls, ensure_ascii=False).encode())
    if tools:
        total += len(json.dumps(tools, ensure_ascii=False).encode())
    return total


class ApiGenerator:
    def __init__(
        self,
        model,
        base_url,
        key_env,
        max_tokens,
        *,
        full=False,
        max_usd=None,
        concurrency=None,
        max_retries=MAX_429_RETRIES,
        retry_backoff_seconds=1.0,
    ):
        if base_url is None and model not in API_ROUTES:
            raise ValueError("Supply --api-base and --api-key-env for a custom API model")
        if max_usd is not None and (
            isinstance(max_usd, bool)
            or not isinstance(max_usd, (int, float))
            or not math.isfinite(max_usd)
            or max_usd < 0
        ):
            raise ValueError("--max-usd must be a non-negative finite number")
        if concurrency is not None and (
            isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency <= 0
        ):
            raise ValueError("--concurrency must be a positive integer")
        pinned_route = base_url is None
        if pinned_route:
            base_url, key_env, provider, effort, route_max_tokens = API_ROUTES[model]
            max_tokens = max(route_max_tokens, max_tokens)
        else:
            provider, effort = None, "endpoint default"
        url = urlparse(base_url)
        if url.scheme != "https" or not url.hostname or url.username is not None or url.query or url.fragment:
            raise ValueError("--api-base must be an HTTPS URL without credentials, a query or a fragment")
        if not key_env or not (key := os.environ.get(key_env)):
            raise ValueError(f"Export the API key in {key_env or '--api-key-env'}")
        self._prices = ROUTE_PRICES.get(model)
        if max_usd is not None and self._prices is None:
            raise ValueError(f"--max-usd requires a priced model in ROUTE_PRICES, got {model!r}")
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        self.options = {"model": model, "temperature": 0, "max_tokens": max_tokens}
        if provider:
            prompt_price, completion_price = ROUTE_PRICES[model]
            self.options["provider"] = {
                "only": [provider],
                "allow_fallbacks": False,
                "require_parameters": True,
                "max_price": {"prompt": prompt_price, "completion": completion_price},
            }
            self.options["reasoning"] = {"effort": effort}
        elif base_url == NEBIUS:
            self.options["reasoning_effort"] = effort if pinned_route else "none"
            effort = self.options["reasoning_effort"]
        elif base_url == BASETEN and pinned_route:
            self.options["reasoning_effort"] = effort
        self.concurrency = (
            concurrency
            if concurrency is not None
            else (BASETEN_CONCURRENCY if base_url == BASETEN else DEFAULT_CONCURRENCY)
        )
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.remaining_input = FULL_INPUT_TOKEN_LIMIT if full and pinned_route else None
        self.remaining_usd = float(max_usd) if max_usd is not None else None
        self.spent_usd = 0.0
        self.retry_429_count = 0
        self._budget_lock = threading.Lock()
        self.settings = {
            "endpoint": base_url,
            "provider": provider,
            "thinking": effort,
            "max_new_tokens": max_tokens,
            "input_token_limit": self.remaining_input,
            "max_usd": self.remaining_usd,
            "spent_usd": 0.0,
            "concurrency": self.concurrency,
            "retry_429_count": 0,
        }

    def _generate(self, messages, *, tools=None):
        body = {**self.options, "messages": [_api_message(message) for message in messages]}
        if tools:
            body["tools"] = tools
            body["parallel_tool_calls"] = False
        payload, error = post_completion(self.endpoint, self.headers, body, 90)
        if error:
            return transport_error(error)
        try:
            choice = payload["choices"][0]
            message = choice["message"]
            content = message.get("content")
            text = "" if content is None else content
            if not isinstance(text, str):
                raise TypeError
            finish_reason = choice["finish_reason"]
            allowed = ("stop", "length", "tool_calls") if tools else ("stop", "length")
            if finish_reason not in allowed:
                return transport_error("unexpected completion finish reason", text)
            raw_calls = message.get("tool_calls") if tools else None
            if raw_calls is not None and not isinstance(raw_calls, list):
                raise TypeError
            if finish_reason == "tool_calls" and not raw_calls:
                return transport_error("missing tool calls in completion response", text)
            result = {
                "reply": text,
                "finish_reason": "stop" if finish_reason == "tool_calls" else finish_reason,
                "usage": payload.get("usage"),
                "served_model": payload["model"],
                "served_provider": payload.get("provider"),
            }
            if tools:
                result["raw"] = _tool_calls_to_raw(raw_calls) if raw_calls else text
            return result
        except (KeyError, IndexError, TypeError, AttributeError):
            return transport_error("missing completion response fields")

    def _call_with_retry(self, messages, *, tools=None, reserve_usd=None):
        extra_retry_usd = 0.0
        for attempt in range(self.max_retries + 1):
            reply = self._generate(messages) if tools is None else self._generate(messages, tools=tools)
            if reply.get("finish_reason") != "transport_error" or reply.get("error") != "HTTP 429":
                return reply, extra_retry_usd
            if attempt >= self.max_retries:
                return reply, extra_retry_usd
            # Retries count against the USD cap: reserve another attempt before sleeping and retrying.
            if reserve_usd is not None:
                with self._budget_lock:
                    if self.remaining_usd < reserve_usd:
                        return transport_error("budget cap exhausted"), extra_retry_usd
                    self.remaining_usd -= reserve_usd
                    self.spent_usd += reserve_usd
                    self.retry_429_count += 1
                    extra_retry_usd += reserve_usd
            else:
                with self._budget_lock:
                    self.retry_429_count += 1
            if self.retry_backoff_seconds > 0:
                time.sleep(self.retry_backoff_seconds * (2**attempt))
        return transport_error("HTTP 429"), extra_retry_usd

    def __call__(self, batch, *, tools=None):
        if not batch:
            return []
        reserves = (
            [_input_reserve(messages, tools) for messages in batch]
            if self.remaining_input is not None or self.remaining_usd is not None
            else None
        )
        if self.remaining_input is not None and sum(reserves) > self.remaining_input:
            return [transport_error("input-token allowance exhausted") for _ in batch]
        usd_reserves = None
        if self.remaining_usd is not None:
            prompt_price, completion_price = self._prices
            max_tokens = self.options["max_tokens"]
            usd_reserves = [
                (reserve * prompt_price + max_tokens * completion_price) / 1_000_000 for reserve in reserves
            ]
            with self._budget_lock:
                if self.remaining_usd < 0 or sum(usd_reserves) > self.remaining_usd:
                    return [transport_error("budget cap exhausted") for _ in batch]
                # Pre-deduct batch reserve so concurrent 429 retries see the true remaining headroom.
                self.remaining_usd -= sum(usd_reserves)

        def run_one(pair):
            messages, reserve_usd = pair
            reply, _ = self._call_with_retry(messages, tools=tools, reserve_usd=reserve_usd)
            return reply

        items = list(zip(batch, usd_reserves if usd_reserves is not None else [None] * len(batch), strict=True))
        with ThreadPoolExecutor(max_workers=min(self.concurrency, len(batch))) as pool:
            replies = list(pool.map(run_one, items))

        if self.remaining_input is not None:
            for reply, reserve in zip(replies, reserves, strict=True):
                usage = reply.get("usage")
                used = usage.get("prompt_tokens") if isinstance(usage, dict) else None
                if type(used) is int and 0 < used <= reserve:
                    self.remaining_input -= used
                else:
                    self.remaining_input -= max(used, reserve) if type(used) is int else reserve
                    if reply["finish_reason"] != "transport_error":
                        reply.update(transport_error("missing or unexpected prompt-token usage", reply["reply"]))

        if usd_reserves is not None:
            prompt_price, completion_price = self._prices
            max_tokens = self.options["max_tokens"]
            with self._budget_lock:
                for reply, reserve_usd in zip(replies, usd_reserves, strict=True):
                    usage = reply.get("usage")
                    prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
                    completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
                    if (
                        type(prompt_tokens) is int
                        and prompt_tokens >= 0
                        and type(completion_tokens) is int
                        and completion_tokens >= 0
                    ):
                        charged = (prompt_tokens * prompt_price + completion_tokens * completion_price) / 1_000_000
                        if completion_tokens > max_tokens and reply["finish_reason"] != "transport_error":
                            reply.update(transport_error("completion_tokens exceeded max_tokens", reply["reply"]))
                    else:
                        charged = reserve_usd
                    self.spent_usd += charged
                    # Reconcile pre-deducted batch reserve against actual charged cost.
                    self.remaining_usd += reserve_usd - charged
                self.settings["spent_usd"] = round(self.spent_usd, 6)
        self.settings["retry_429_count"] = self.retry_429_count
        return replies
