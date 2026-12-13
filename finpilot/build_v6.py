"""Build the v6 training mix and budgeted continuation from the frozen v5 release."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import build_v5 as v5
import gen_nocall
from datasets import Dataset
from fintools import ALL_TOOLS, TOOL_SCHEMAS, call_tool, format_money
from gen_data import SYSTEM
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from finpilot.public_eval_calculate import _answer_text, _numeric_answer, _tatqa_answer
from finpilot.public_eval_finance import _same_value
from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.text_rows import tokenize_training_row
from halo.data.turn_markers import resolve_eos_token_ids

V5_TRAIN_SHA256 = "742aadb0bc1f301388fa5bd93c22bfa90a99b4e7c4b4eadb85f02c5b74c664df"
V5_MANIFEST_SHA256 = "af929460a0ae0ef2edcadfff3338088f3b0ccbdb13da81380a151ca2a6e1de97"
DISPLAY_TOOLS = {"sip_future_value", "retirement_corpus"}
BFCL_SOURCES = {"abstention", "b37_nocall"}
BFCL_GROUPS = {"bfcl_exclusion", "bfcl_near_miss", "bfcl_call"}
EXCLUDED_TATQA_DIRECT_UID = "b4f619c3-8fd8-4a36-82f8-8a0022971c56"
TARGETS = {"tatqa_scaled_answer": 600, "tatqa_calculate": 400, "finqa_calculate": 200, "convfinqa_calculate": 80}
REPLAY_FRACTION = 0.37
PACKED_LIMIT = 1600


def read_rows(path: Path, digest: str) -> list[dict]:
    return [json.loads(line) for line in v5.read_pinned(path, digest).splitlines()]


def refresh_outputs(row: dict) -> int:
    """Replay INR display replies and verify the old numeric values within v5's tolerance."""
    pending = {}
    changed = 0
    for message in row["messages"]:
        if message["role"] == "assistant":
            pending = {
                call["id"]: call["function"]
                for call in message.get("tool_calls") or []
                if call["function"]["name"] in DISPLAY_TOOLS
            }
        elif message["role"] == "tool" and (function := pending.pop(message.get("tool_call_id"), None)):
            previous = json.loads(message["content"])
            if previous.get("currency") != "INR":
                continue
            response = call_tool(function["name"], function["arguments"], tools=ALL_TOOLS)
            refreshed = json.loads(response)
            formatted = refreshed.pop("formatted")
            if not v5._close_values(previous, refreshed):
                raise ValueError(f"Tool replay changed existing values for {function['name']}")
            if any(
                text != format_money(refreshed[field], "INR", places=0)["formatted"]
                for field, text in formatted.items()
            ):
                raise ValueError(f"Inconsistent INR display for {function['name']}")
            message["content"] = response
            changed += 1
    return changed


def _call_list(calls) -> str:
    return json.dumps(
        [{"name": call["function"]["name"], "arguments": call["function"]["arguments"]} for call in calls],
        ensure_ascii=False,
    )


def fix_bfcl_row(row: dict) -> int:
    """Normalize replies under the JSON-list system to name/arguments calls or an empty list."""
    if gen_nocall.system_of(row) != "json_list":
        return 0
    calls = [call for message in row["messages"] for call in message.get("tool_calls") or []]
    if calls:
        cut = next(i for i, message in enumerate(row["messages"]) if message.get("tool_calls"))
        rendered = [*row["messages"][:cut], {"role": "assistant", "content": _call_list(calls)}]
        if rendered != row["messages"]:
            row["messages"] = rendered
            return 1
        return 0
    last = row["messages"][-1]
    content = last["content"].strip()
    if content.startswith("["):
        try:
            parsed = json.loads(content)
        except ValueError:
            parsed = None
        if isinstance(parsed, list) and parsed:
            normalized = []
            for entry in parsed:
                if isinstance(entry, dict) and set(entry) == {"name", "arguments"}:
                    normalized.append(entry)
                elif isinstance(entry, dict) and len(entry) == 1:
                    ((name, arguments),) = entry.items()
                    normalized.append({"name": name, "arguments": arguments})
                else:
                    normalized.append(entry)
            expected = json.dumps(normalized, ensure_ascii=False)
            if expected != last["content"]:
                last["content"] = expected
                return 1
            return 0
    if last["content"] != "[]":
        last["content"] = "[]"
        return 1
    return 0


def fix_tatqa_row(row: dict, question: dict) -> int:
    """Restore the scale suffix on a TAT-QA arithmetic answer that matches the source gold."""
    if question["answer_type"] != "arithmetic":
        return 0
    value = next(json.loads(message["content"])["result"] for message in row["messages"] if message["role"] == "tool")
    expected = f"The answer is {v5.say(value)}{v5.SCALE_SUFFIX[question['scale']]}."
    if row["messages"][-1]["content"] != expected:
        parsed = _tatqa_answer(_answer_text(expected))
        (span,) = parsed["answer"]
        answer, _ = _numeric_answer(span)
        if answer is None or not v5.tatqa_matches(answer, question["answer"]) or parsed["scale"] != question["scale"]:
            raise ValueError(f"TAT-QA render does not round-trip to gold: {expected!r}")
        row["messages"][-1]["content"] = expected
        return 1
    return 0


def scaled_expected(question: dict) -> str:
    """The no-tool TAT-QA render: the full gold answer and its scale as separate JSON fields."""
    value = question["answer"]
    answer = [str(item) for item in value] if isinstance(value, list) else str(value)
    return json.dumps({"answer": answer, "scale": question["scale"]}, ensure_ascii=False)


def fix_scaled_row(row: dict, question: dict) -> int:
    expected = scaled_expected(question)
    if row["messages"][-1]["content"] != expected:
        row["messages"][-1]["content"] = expected
        return 1
    return 0


def fix_calculate_row(row: dict) -> int:
    """Byte-compare each FinQA/ConvFinQA calculate turn's final answer with the render the scorer parses
    (build_v5.program_answer); rewrite it when it differs. Returns the number of turns rewritten."""
    changed = 0
    for index, message in enumerate(row["messages"]):
        if message["role"] != "assistant" or not message.get("tool_calls"):
            continue
        call = message["tool_calls"][0]["function"]
        if call["name"] != "calculate":
            continue
        value = json.loads(row["messages"][index + 1]["content"])["result"]
        question = next(m["content"] for m in reversed(row["messages"][:index]) if m["role"] == "user")
        question = question.rsplit("\n\nQuestion: ", 1)[-1]
        expected = v5.program_answer(question, call["arguments"]["program"], value)
        if row["messages"][index + 2]["content"] != expected:
            answer, percent = _numeric_answer(_answer_text(expected))
            if not (_same_value(answer, value) or (percent and _same_value(answer / 100, value))):
                raise ValueError(f"Calculate render does not round-trip to the verified tool result: {expected!r}")
            row["messages"][index + 2]["content"] = expected
            changed += 1
    return changed


def india_rows():
    """Teach exact conversion of decimal lakhs and explicit zero recurring payments."""
    for i in range(120):
        sale_lakh = 814 + 27 * i
        sale = sale_lakh * 1000
        cost = sale + (-1 if i % 2 else 1) * (175_000 + 500 * i)
        months = 7 + i % 26
        asks = (
            f"I've held listed shares for {months} months. If I sell them for ₹{sale_lakh / 100:.2f} lakh after "
            f"buying them for ₹{cost:,}, what gain or loss and tax should I plan for?",
            f"What is the capital gain and tax if I redeem my equity fund for {sale_lakh / 100:.2f} lakh rupees? "
            f"My purchase price was Rs {cost:,} and I've held it for {months} months.",
            f"Can you estimate the gain and tax on equity fund units held {months} months? They cost me "
            f"₹{cost:,} and I expect proceeds of Rs {sale_lakh / 100:.2f} lakh.",
        )
        yield (
            "india_lakh",
            asks[i % len(asks)],
            "equity_capital_gains",
            {"buy_value": cost, "sell_value": sale, "holding_months": months},
        )
        target = 180_000 + i * 17_500
        saved = target + 70_000 + i * 4310 if i % 4 else target // 3
        years = 2 + i % 9
        rate = 5 + (i % 10) / 2
        currency = "USD" if i % 3 == 1 else "INR"
        if currency == "USD":
            target, saved = target // 40, saved // 40
        target_text = format_money(target, currency, places=0)["formatted"]
        saved_text = format_money(saved, currency, places=0)["formatted"]
        questions = (
            f"For a purchase priced at {target_text} in {years} years, can my {saved_text} invested savings cover it "
            f"at {rate:g}% a year? What monthly contribution should I budget?",
            f"I set aside {saved_text} for new equipment. With a {rate:g}% yearly return and a deadline "
            f"{years} years away, what should I add each month to reach {target_text}?",
            f"My target budget is {target_text} in {years} years. Assume {rate:g}% growth per year and "
            f"{saved_text} already invested. Please give the monthly amount I should set aside.",
        )
        yield (
            "india_monthly_total",
            questions[i % len(questions)],
            "goal_plan",
            {
                "target_today": target,
                "years": years,
                "annual_return_pct": rate,
                "current_savings": saved,
                "currency": currency,
            },
        )


def india_row(ask, name, arguments) -> dict:
    response = call_tool(name, arguments, tools=ALL_TOOLS)
    result = json.loads(response)
    if "error" in result:
        raise ValueError(response)

    def money(field):
        return format_money(result[field], result.get("currency", "INR"), places=0)["formatted"]

    if name == "goal_plan":
        answer = f"Set aside {money('monthly_sip_needed')} a month."
        if result["monthly_sip_needed"] == 0:
            answer = f"Required monthly contribution: {money('monthly_sip_needed')}. Your savings cover the goal."
    else:
        answer = f"Capital gain: {money('gain')}. Estimated tax including cess: {money('total_tax')}."
    row = {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": ask},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_0", "type": "function", "function": {"name": name, "arguments": arguments}}
                ],
            },
            {"role": "tool", "content": response, "tool_call_id": "call_0"},
            {"role": "assistant", "content": answer},
        ],
        "tools": TOOL_SCHEMAS,
        "reasoning_effort": "none",
    }
    if unsourced := v5.unsourced_numbers(row):
        raise ValueError(f"{name}: unsourced numbers {unsourced}")
    return row


def report_candidates(src: Path):
    candidates = defaultdict(list)
    for name, items in v5.public_candidates(src).items():
        if name in {"finqa", "convfinqa", "tatqa_arithmetic"}:
            for key, ids, tables, row in items:
                if not isinstance(row, v5.Rejected):
                    if name == "tatqa_arithmetic":
                        candidates["tatqa_calculate"].append((key, ids, tables, row, v5.row_tasks(row)))
                    else:
                        candidates[f"{name}_calculate"].append((key, ids, tables, row, v5.row_tasks(row)))

    name = "tatqa-train.json"
    for group in json.loads(v5.read_pinned(src / name, v5.PUBLIC_FILES[name][2])):
        for question in group["questions"]:
            scale = question["scale"]
            kind = question["answer_type"]
            if kind != "arithmetic" and (not scale or kind not in {"span", "multi-span"}):
                continue
            if kind == "arithmetic":
                try:
                    v5.tatqa_row(group, question)
                except v5.Rejected:
                    continue
            else:
                spans = question["answer"] if isinstance(question["answer"], list) else [question["answer"]]
                if not all(v5.NUMBER.search(str(span)) for span in spans):
                    continue
            paragraphs, table = v5.tatqa_context(group)
            key = question["uid"]
            ids = [key, group["table"]["uid"]]
            tasks = (
                [(question["question"], v5.numbers(question["derivation"]), question["answer"])]
                if kind == "arithmetic"
                else []
            )
            contract = (
                "Read the financial report and give the requested value. Return JSON with answer and scale so an "
                "application can use each separately. Use thousand, million, billion, percent, or an empty string "
                "for the scale. Keep the sign and preserve separate values in a list."
            )
            value = question["answer"]
            answer = [str(item) for item in value] if isinstance(value, list) else str(value)
            row = {
                "messages": [
                    {"role": "system", "content": contract},
                    {"role": "user", "content": v5.render_report(paragraphs, table, question["question"])},
                    {
                        "role": "assistant",
                        "content": json.dumps({"answer": answer, "scale": scale}, ensure_ascii=False),
                    },
                ],
                "tools": [],
                "reasoning_effort": "none",
            }
            candidates["tatqa_scaled_answer"].append((key, ids, [table], row, tasks))
    return candidates


def row_tokens(tokenizer_path: Path):
    for name, digest in v5.TOKENIZER_FILES.items():
        v5.read_pinned(tokenizer_path / name, digest)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    eos_ids = resolve_eos_token_ids(
        tokenizer,
        AutoConfig.from_pretrained(tokenizer_path, local_files_only=True),
        GenerationConfig.from_pretrained(tokenizer_path, local_files_only=True),
    )

    def measure(row: dict) -> int:
        return len(
            tokenize_training_row(
                row,
                tokenizer,
                eos_ids,
                conversation_field="messages",
                tools_field="tools",
                reasoning_effort_field="reasoning_effort",
            )["input_ids"]
        )

    return measure


def stable_key(value: str) -> bytes:
    return hashlib.sha256(f"v6:{value}".encode()).digest()


def write_rows(path: Path, rows: list[dict]) -> str:
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(args):
    v5_manifest = json.loads(v5.read_pinned(args.v5 / "manifest.json", V5_MANIFEST_SHA256))
    baseline = read_rows(args.v5 / "train.jsonl", V5_TRAIN_SHA256)
    test = read_rows(args.v5 / "test.jsonl", v5.EXPECTED_TEST_SHA256)
    holdout_inputs = {
        key: v5.read_pinned(args.inputs / filename, digest)
        for key, (filename, digest) in v5.FINPILOT_FILES.items()
        if key not in {"india_train", "india_test"}
    }
    holdout = v5.load_holdout(args.src, holdout_inputs, test, with_sft_test=True)
    tatqa_questions = {
        question["uid"]: question
        for group in json.loads(v5.read_pinned(args.src / "tatqa-train.json", v5.PUBLIC_FILES["tatqa-train.json"][2]))
        for question in group["questions"]
    }
    corpora, bfcl_names, _ = gen_nocall.build_corpora(
        args.inputs / "india_eval.jsonl",
        args.v5 / "test.jsonl",
        args.bfcl,
        args.candidates,
    )
    measure = row_tokens(args.src / "tokenizer")

    baseline_ids = {key for ids in v5_manifest["ids"]["train"].values() for key in ids}
    selected_ids = set()
    drops = Counter()
    additions = defaultdict(list)
    added_tokens = defaultdict(list)
    source_ids = defaultdict(list)
    heldout_max = defaultdict(float)

    def include(group, key, ids, tables, row, tasks=(), *, synthetic=False):
        turns = v5.user_turns(row)
        reason = holdout.hit(ids, tables, turns, tasks)
        if synthetic and not reason:
            reason = gen_nocall.gate_hit(row, corpora, bfcl_names)
        if reason:
            drops[f"{group}: {reason}"] += 1
            return
        tokens = measure(row)
        if tokens >= v5.MAX_ROW_TOKENS:
            drops[f"{group}: token limit"] += 1
            return
        heldout_max[group] = max(heldout_max[group], holdout.nearest(turns)[0])
        additions[group].append(row)
        added_tokens[group].append(tokens)
        source_ids[group].append(key)
        selected_ids.add(key)

    for group, items in report_candidates(args.src).items():
        for key, ids, tables, row, tasks in sorted(items, key=lambda item: stable_key(item[0])):
            if len(additions[group]) >= TARGETS[group]:
                break
            if key not in baseline_ids and key not in selected_ids and key not in v5.EXCLUDED:
                include(group, key, ids, tables, row, tasks)
        if not additions[group]:
            raise ValueError(f"No rows passed for {group}")

    generated = gen_nocall.build_all(
        seed=7441,
        corpora=corpora,
        bfcl_names=bfcl_names,
        counts={"near_miss": 260, "exclusion": 240, "call": 500},
    )
    for i, (row, labels) in enumerate(zip(generated["train"], generated["meta"], strict=True)):
        include(f"bfcl_{labels['recipe']}", f"synthetic_tool_{i}", [], [], row, synthetic=True)
    for i, (group, ask, name, arguments) in enumerate(india_rows()):
        include(group, f"synthetic_india_{i}", [], [], india_row(ask, name, arguments), synthetic=True)
    if sum(map(len, additions.values())) > 3000:
        raise ValueError("v6 additions exceed 3,000 rows")
    for group in ("bfcl_near_miss", "bfcl_exclusion", "bfcl_call", "india_lakh", "india_monthly_total"):
        if not additions[group]:
            raise ValueError(f"No rows passed for {group}")
    if (
        abs(sum(len(additions[f"bfcl_{kind}"]) for kind in ("exclusion", "near_miss")) - len(additions["bfcl_call"]))
        > 50
    ):
        raise ValueError("The BFCL training slice lost the matched call/no-call balance")

    parity_jobs = []
    aligned = [(source, key) for source, keys in v5_manifest["ids"]["train"].items() for key in keys]
    if len(aligned) != len(baseline):
        raise ValueError("The manifest does not cover every v5 training row")
    excluded_index = aligned.index(("tatqa_direct", EXCLUDED_TATQA_DIRECT_UID))
    for (source, key), row in zip(aligned, baseline, strict=True):
        if source in BFCL_SOURCES:
            parity_jobs.append(("bfcl", row, None))
        elif source == "tatqa_arithmetic":
            parity_jobs.append(("tatqa", row, tatqa_questions[key]))
        elif source in {"finqa", "convfinqa"}:
            parity_jobs.append(("calculate", row, None))
    for group, rows in additions.items():
        for row, key in zip(rows, source_ids[group], strict=True):
            if group in BFCL_GROUPS:
                parity_jobs.append(("bfcl", row, None))
            elif group == "tatqa_calculate":
                parity_jobs.append(("tatqa", row, tatqa_questions[key]))
            elif group == "tatqa_scaled_answer":
                parity_jobs.append(("scaled", row, tatqa_questions[key]))
            elif group in {"finqa_calculate", "convfinqa_calculate"}:
                parity_jobs.append(("calculate", row, None))

    def parity_pass() -> Counter:
        found = Counter()
        for kind, row, question in parity_jobs:
            if kind == "bfcl":
                found[kind] += fix_bfcl_row(row)
            elif kind == "tatqa":
                found[kind] += fix_tatqa_row(row, question)
            elif kind == "scaled":
                found[kind] += fix_scaled_row(row, question)
            else:
                found[kind] += fix_calculate_row(row)
        return found

    parity_fixed = parity_pass()
    if sum((remaining := parity_pass()).values()):
        raise ValueError(
            f"Training rows still render differently from the eval/serve path after fixing: {dict(remaining)}"
        )
    for group in BFCL_GROUPS:
        if additions[group]:
            added_tokens[group] = [measure(row) for row in additions[group]]

    changed = sum(refresh_outputs(row) for row in baseline)
    if not changed:
        raise ValueError("Frozen v5 training rows contain no INR results to refresh")
    lengths = [measure(row) for row in baseline]
    if max(lengths) >= v5.MAX_ROW_TOKENS:
        raise ValueError("Refreshed v5 training row reaches the token limit")
    fresh = [
        (row, tokens)
        for group, rows in additions.items()
        for row, tokens in zip(rows, added_tokens[group], strict=True)
    ]
    # Stratify on the v5 source instead of using a prefix of the source-grouped export.
    replay = []
    start = 0
    for source, ids in v5_manifest["ids"]["train"].items():
        order = sorted(range(len(ids)), key=lambda i: stable_key(f"{source}:{ids[i]}"))
        replay.extend(start + i for i in order[: round(len(ids) * REPLAY_FRACTION)])
        start += len(ids)
    if start != len(baseline):
        raise ValueError("The manifest does not cover every v5 training row")

    # Keep the original shuffle positions when omitting a row from the frozen replay.
    indexed_continuation = list(enumerate(fresh))
    indexed_continuation.extend(
        (position, (baseline[index], lengths[index]))
        for position, index in enumerate(replay, start=len(fresh))
        if index != excluded_index
    )
    indexed_continuation.sort(key=lambda pair: stable_key(str(pair[0])))
    continuation = [entry for _, entry in indexed_continuation]
    del baseline[excluded_index]
    # BFD packing uses sequence lengths alone, as in the v5 builder's count.
    packed = len(
        coordinated_pack(
            Dataset.from_dict({"input_ids": [[0] * n for _, n in continuation]}),
            v5.MAX_ROW_TOKENS,
            num_proc=1,
        )
    )
    if packed > PACKED_LIMIT:
        raise ValueError(f"Continuation needs {packed} packs, budget allows {PACKED_LIMIT}")

    args.out.mkdir(parents=True, exist_ok=True)
    hashes = {
        "train": write_rows(args.out / "train.jsonl", baseline + [row for row, _ in fresh]),
        "continuation": write_rows(args.out / "continuation.jsonl", [row for row, _ in continuation]),
        "test": write_rows(args.out / "test.jsonl", test),
    }
    if hashes["test"] != v5.EXPECTED_TEST_SHA256:
        raise ValueError("Frozen v5 test split changed")
    manifest = {
        "sha256": hashes,
        "v5_rows": len(baseline),
        "dropped_baseline_source_ids": {"tatqa_direct": [EXCLUDED_TATQA_DIRECT_UID]},
        "refreshed_tool_replies": changed,
        "render_parity_fixed": dict(parity_fixed),
        "added_rows": {group: len(rows) for group, rows in additions.items()},
        "continuation_rows": len(continuation),
        "continuation_packed_rows": packed,
        "max_train_row_tokens": max(max(lengths), max(tokens for _, tokens in fresh)),
        "max_heldout_jaccard": heldout_max,
        "overlap_hits": 0,
        "rejected_candidates": dict(drops),
        "source_ids": source_ids,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v5", "src", "inputs", "bfcl", "candidates", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    manifest = build(args)
    print(json.dumps({key: value for key, value in manifest.items() if key != "source_ids"}, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
