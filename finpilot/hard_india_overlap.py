"""Check R30 prompts and calculator arguments against the supplied held-out references."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .fintools import RULES, TOOLS
else:
    from fintools import RULES, TOOLS

NUMBER = r"-?\d[\d,]*(?:\.\d+)?"
TOKEN = re.compile(rf"{NUMBER}|[^\W\d_]+")
LIMIT = 0.30
SIGNATURES = {name: inspect.signature(tool) for name, tool in TOOLS.items()}
METRO_NAMES = frozenset(city.casefold() for city in RULES["hra"]["metro_cities"])
CITY_ALIASES = {
    "bombay": "mumbai",
    "calcutta": "kolkata",
    "madras": "chennai",
    "new delhi": "delhi",
    "bangalore": "bengaluru",
    "ahmadabad": "ahmedabad",
}


def tokens(text, *, mask=False):
    words = TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())
    return tuple(
        ("#" if mask else word.replace(",", "").rstrip(",")) if re.fullmatch(NUMBER, word) else word for word in words
    )


def shingles(words):
    return set(zip(words, words[1:], words[2:], words[3:], words[4:], strict=False))


def call_key(call):
    name = call["name"]
    if name not in SIGNATURES:
        return None
    args = call.get("arguments", call.get("args"))
    args = json.loads(args) if isinstance(args, str) else dict(args)
    if args.pop("currency", "INR") != "INR":
        return None
    metro = None
    if name == "hra_exemption" and "city" in args:
        city = args["city"].strip().casefold()
        args["city"] = CITY_ALIASES.get(city, city)
        metro = args["city"] in METRO_NAMES
    elif name == "hra_exemption" and "metro" in args:
        metro = bool(args.pop("metro"))
        args["city"] = next(iter(sorted(METRO_NAMES))) if metro else ""
    bound = SIGNATURES[name].bind(**args)
    bound.apply_defaults()
    frozen = tuple(
        (key, json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value)
        for key, value in bound.arguments.items()
        if not (metro is not None and key == "city")
    )
    if metro is not None:
        frozen += (("metro", metro),)
    return name, frozen


def reference_parts(row, kind):
    if kind == "india-200":
        return (
            [turn["user"] for turn in row["turns"]],
            [{"name": row["tool"], "args": turn["args"]} for turn in row["turns"] if "args" in turn],
        )
    prompts, calls = [], []
    for message in row["messages"]:
        if message["role"] == "user":
            prompts.append(message["content"])
        calls.extend(call["function"] for call in message.get("tool_calls") or ())
    return prompts, calls


def audit_corpus(items, path: Path, *, kind):
    exact, masked, reference_ids, calls = set(), set(), set(), set()
    reference_grams = []
    inverted = defaultdict(list)
    digest = hashlib.sha256()
    rows = user_turns = 0
    with path.open("rb") as source:
        for line in source:
            digest.update(line)
            row = json.loads(line)
            rows += 1
            if row.get("id") is not None:
                reference_ids.add(row["id"])
            prompts, tool_calls = reference_parts(row, kind)
            if not prompts:
                raise ValueError(f"{path}, line {rows} has no user prompts")
            user_turns += len(prompts)
            for call in tool_calls:
                key = call_key(call)
                if key is not None:
                    calls.add(key)
            variants = prompts if len(prompts) == 1 else [*prompts, " ".join(prompts)]
            for prompt in prompts:
                if "\n\nQuestion: " in prompt:
                    variants.append(prompt.rsplit("\n\nQuestion: ", 1)[1])
            for prompt in variants:
                exact.add(tokens(prompt))
                key = tokens(prompt, mask=True)
                if key in masked:
                    continue
                masked.add(key)
                grams = shingles(key)
                position = len(reference_grams)
                for gram in grams:
                    inverted[gram].append(position)
                reference_grams.append((len(grams), rows))

    if not rows or (kind == "india-200" and rows != 200):
        raise ValueError(f"Expected a nonempty train corpus or 200 India-200 rows at {path}, found {rows}")
    counts = dict.fromkeys(
        (
            "shared_id_items",
            "shared_template_and_numbers_items",
            "masked_exact_items",
            "shared_call_items",
            "jaccard_threshold_items",
        ),
        0,
    )
    failures = []
    maximum = 0.0
    nearest = None
    for item in items:
        prompts = [turn["user"] for turn in item["turns"]]
        variants = prompts if len(prompts) == 1 else [*prompts, " ".join(prompts)]
        same = any(tokens(prompt) in exact for prompt in variants)
        same_mask = any(tokens(prompt, mask=True) in masked for prompt in variants)
        same_call = any(
            call_key(call) in calls
            for turn in item["turns"]
            for call in [*turn["calls"], *([turn["optional_call"]] if "optional_call" in turn else ())]
        )
        best = 0.0
        for prompt in variants:
            grams = shingles(tokens(prompt, mask=True))
            shared = Counter(position for gram in grams for position in inverted.get(gram, ()))
            for position, intersection in shared.items():
                length, row_number = reference_grams[position]
                score = intersection / (len(grams) + length - intersection)
                best = max(best, score)
                if score > maximum or (
                    score == maximum
                    and nearest is not None
                    and (item["id"], row_number) < (nearest["item_id"], nearest["reference_line"])
                ):
                    maximum = score
                    nearest = {"item_id": item["id"], "reference_line": row_number}
        violations = {
            "shared_id_items": item["id"] in reference_ids,
            "shared_template_and_numbers_items": same,
            "masked_exact_items": same_mask,
            "shared_call_items": same_call,
            "jaccard_threshold_items": best >= LIMIT,
        }
        for check, failed in violations.items():
            counts[check] += failed
        failed_checks = [check for check, failed in violations.items() if failed]
        if failed_checks:
            failures.append({"id": item["id"], "checks": failed_checks, "max_jaccard": best})
    return {
        "path": str(path.resolve()),
        "kind": kind,
        "sha256": digest.hexdigest(),
        "rows": rows,
        "user_turns": user_turns,
        **counts,
        "max_number_masked_word_5gram_jaccard": maximum,
        "nearest": nearest,
        "passed": not failures,
        "failures": failures,
    }
