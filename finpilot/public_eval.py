"""Run FinPilot on four public benchmarks in frozen or full mode."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from contextlib import nullcontext
from itertools import batched
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

from .fincalc import REPORT_TOOLS
from .public_eval_api import API_ROUTES, ApiGenerator
from .public_eval_calculate import REPORT_SYSTEM, calculate_batch, score_calculate
from .public_eval_data import COUNTS, FULL_COUNTS, RELEASES, SEED, Item, load_finance_items, prepare_finance
from .public_eval_finance import (
    ABS_TOL,
    REL_TOL,
    finance_prompt,
    gold_reply,
    load_finance_scorers,
    score_finance,
    verify_program_gold,
)
from .public_eval_vllm import VLLM_CONCURRENCY, VllmGenerator, serve_mini

BATCH_SIZE = 8
MAX_NEW_TOKENS = 256
FINANCE_RERUN_CAP = 512
FINANCE_RERUN_COUNTS = {"finqa": 256, "tatqa": 256, "convfinqa": 116}
MAX_MODEL_LEN = 16384
IDS_PATH = Path("finpilot/data/public_eval_ids.json")
PROTOCOL = "finpilot-public-v1"
BFCL_PARSER = "structured-calls-v2"
LEGACY_BFCL_PARSER = "strict-json-v1"
BFCL_SCORER = "official-irrelevance-v2"
SCOPES = ("frozen", "full")
VLLM_TIMEOUTS = {"frozen": 1400, "full": 3800}
PRIMARY = {
    "finqa": "execution_accuracy",
    "tatqa": "exact_match",
    "convfinqa": "conversation_accuracy",
    "bfcl": "accuracy",
}


def _bfcl(python, action, body=None):
    with TemporaryDirectory(prefix="finpilot-bfcl-") as scratch:
        process = subprocess.run(
            [python, "-m", "finpilot.public_eval_bfcl", action],
            input=json.dumps(body, allow_nan=False),
            capture_output=True,
            text=True,
            check=False,
            env={
                "PATH": os.environ.get("PATH", os.defpath),
                "BFCL_PROJECT_ROOT": scratch,
                "PYTHONDONTWRITEBYTECODE": "1",
            },
        )
    if process.returncode:
        details = process.stderr.strip().splitlines()
        detail = details[-1] if details else f"exit status {process.returncode}"
        raise RuntimeError(f"BFCL worker {action} failed in {python}. {detail}")
    return json.loads(process.stdout)


def select_ids(pools, ids):
    """Select IDs in manifest order and reject duplicate or unknown IDs."""
    if ids.keys() != pools.keys():
        raise ValueError("Requested IDs must cover all benchmarks")
    selected = {}
    for name, pool in pools.items():
        by_id = {item.id: item for item in pool}
        requested = ids[name]
        if len(requested) != len(set(requested)) or not set(requested) <= by_id.keys():
            raise ValueError(f"Invalid {name} selection")
        selected[name] = [by_id[item_id] for item_id in requested]
    return selected


def load_sample(cache, bfcl_python, *, scope="frozen", item_ids=None):
    sample, pools, holdout = load_finance_items(cache)
    bfcl = _bfcl(bfcl_python, "load")
    pools["bfcl"] = [Item("bfcl", row["id"], row) for row in bfcl["full"]]
    holdout["bfcl"] = sorted(item.id for item in pools["bfcl"])
    sample_ids = {name: [item.id for item in items] for name, items in sample.items()}
    sample_ids["bfcl"] = bfcl["sample"]
    full_ids = {name: sorted(item.id for item in items) for name, items in pools.items()}
    for ids, expected in ((sample_ids, COUNTS), (full_ids, FULL_COUNTS)):
        if {name: len(values) for name, values in ids.items()} != expected:
            raise ValueError("Public benchmark counts differ from the pinned releases")
        if any(len(set(values)) != len(values) for values in ids.values()):
            raise ValueError("Public benchmark release contains duplicate IDs")
    manifest = {
        "protocol": PROTOCOL,
        "seed": SEED,
        "source_revisions": {key: revision for key, (_, revision) in RELEASES.items()},
        "sample": sample_ids,
        "full": full_ids,
        "holdout": holdout,
    }
    if scope not in SCOPES:
        raise ValueError(f"Unknown public-eval scope {scope!r}")
    if item_ids is None:
        item_ids = full_ids if scope == "full" else sample_ids
    elif scope != "full":
        raise ValueError("Explicit item IDs require full scope")
    return select_ids(pools, item_ids), manifest


def _bfcl_prompt(item):
    row = item.row
    (messages,) = row["question"]
    system = (
        "Select the tool calls that answer the request. Return only a JSON list with one object per call, "
        'e.g. [{"function_name":{"argument":123}}]. Return [] if none applies. Preserve exact function names.'
    )
    if row["category"] in {"simple_java", "simple_javascript"}:
        system += " Encode each argument as a string containing its source-language literal or variable."
    system += "\nTool declarations:\n" + json.dumps(row["function"], ensure_ascii=False, separators=(",", ":"))
    return [{"role": "system", "content": system}, *messages]


def _initial_messages(item, tools="none"):
    if item.benchmark == "bfcl":
        return _bfcl_prompt(item)
    instruction, question = finance_prompt(item, 0)
    if tools == "calculate":
        instruction = REPORT_SYSTEM
    return [{"role": "system", "content": instruction}, {"role": "user", "content": question}]


def _finite_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Expected a finite JSON number")
    return number


def _json_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON object key")
    return obj


def _json_reply(text):
    try:
        return json.loads(
            text, parse_float=_finite_number, parse_constant=_finite_number, object_pairs_hook=_json_object
        )
    except (ValueError, RecursionError):
        return None


def _bfcl_prediction(turn):
    if turn["finish_reason"] != "stop":
        return None
    raw = turn.get("raw", turn["reply"])
    marker = "<|content_invoke_tool_json|>"
    if marker in raw:
        prefix, *segments = raw.strip().removesuffix("<|content_model_end_sampling|>").split("<|message_model|>")
        if prefix or not segments:
            return None
        calls = []
        for index, segment in enumerate(segments):
            if index < len(segments) - 1 and not segment.endswith("<|end_message|>"):
                return None
            segment = segment.removesuffix("<|end_message|>")
            if segment.startswith(("<|content_text|>", "<|content_thinking|>")) and marker not in segment:
                continue
            name, separator, payload = segment.partition(marker)
            call = _json_reply(payload)
            if (
                not separator
                or not name
                or not isinstance(call, dict)
                or set(call) != {"name", "args"}
                or call["name"] != name
                or not isinstance(call["args"], dict)
            ):
                return None
            calls.append({name: call["args"]})
        return calls if calls else None

    prediction = _json_reply(turn["reply"])
    if not isinstance(prediction, list):
        return None
    calls = []
    for call in prediction:
        if not isinstance(call, dict):
            return None
        if len(call) == 1 and isinstance(next(iter(call.values())), dict):
            calls.append(call)
            continue
        name_key = "function_name" if "function_name" in call else "name"
        name = call.get(name_key)
        if not isinstance(name, str) or not name or len(call) != 2:
            return None
        arg_key = next(key for key in call if key != name_key)
        if arg_key not in ("arguments", "args", "parameters") or not isinstance(call[arg_key], dict):
            return None
        calls.append({name: call[arg_key]})
    return calls


def _score_bfcl(python, cases, replies, *, parser=BFCL_PARSER):
    if parser == BFCL_PARSER:
        predictions = [_bfcl_prediction(reply) for reply in replies]
    elif parser == LEGACY_BFCL_PARSER:
        predictions = [_json_reply(reply["reply"]) if reply["finish_reason"] == "stop" else None for reply in replies]
    else:
        raise ValueError(f"Unknown BFCL parser {parser!r}")
    verdicts = _bfcl(python, "score", [cases, predictions])
    for reply, prediction, verdict in zip(replies, predictions, verdicts, strict=True):
        if parser == BFCL_PARSER:
            verdict["parsed_calls"] = prediction
        if reply["finish_reason"] == "transport_error":
            verdict["correct"] = False
    return verdicts


def _rescore_bfcl(args):
    report = json.loads(args.from_report.read_text())
    manifest = json.loads(args.ids.read_text())
    scope = report["scope"]
    if (
        scope not in SCOPES
        or manifest["protocol"] != PROTOCOL
        or any(report[field] != manifest[field] for field in ("protocol", "seed", "source_revisions"))
    ):
        raise ValueError("Report must match the registered protocol, seed, releases and scope")
    if report.get("finance_rerun"):
        raise ValueError("The finance rerun contains no BFCL items")
    records = report["items"]["bfcl"]
    ids = [record["id"] for record in records]
    if ids != manifest["full" if scope == "full" else "sample"]["bfcl"]:
        raise ValueError("Report BFCL items differ from the registered IDs or order")
    cases_by_id = {case["id"]: case for case in _bfcl(args.bfcl_python, "load")["full"]}
    cases = [cases_by_id[item_id] for item_id in ids]
    turns = [turn for (turn,) in (record["turns"] for record in records)]
    verdicts = _score_bfcl(args.bfcl_python, cases, turns, parser=report.get("bfcl_parser", LEGACY_BFCL_PARSER))
    for case, record, turn, verdict in zip(cases, records, turns, verdicts, strict=True):
        if record["category"] != case["category"]:
            raise ValueError(f"BFCL category changed for {case['id']}")
        if case["category"] != "irrelevance":
            if verdict["correct"] != record["correct"] or verdict["correct"] != turn["correct"]:
                raise ValueError(f"BFCL call verdict changed for {case['id']}")
            continue
        record["correct"] = verdict["correct"]
        record["strict_empty"] = verdict["strict_empty"]
        turn.pop("error_type", None)
        turn.update(verdict)
    report["bfcl_scorer"] = BFCL_SCORER
    report["rescored_from"] = str(args.from_report)
    report["summary"]["bfcl"] = _summary("bfcl", records)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    print(json.dumps(report["summary"]["bfcl"]))  # noqa: T201


def wilson(successes, total):
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    half = z * math.sqrt((p * (1 - p) + z**2 / (4 * total)) / total) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def _summary(name, records):
    n = len(records)
    passed = sum(record["correct"] for record in records)
    transport_errors = sum(
        turn["finish_reason"] == "transport_error" for record in records for turn in record["turns"]
    )
    result = {
        "n": n,
        "transport_errors": transport_errors,
        "passed": passed,
        PRIMARY[name]: passed / n,
        "wilson_95": wilson(passed, n),
        "truncated_turns": sum(turn["finish_reason"] == "length" for record in records for turn in record["turns"]),
    }
    if name == "tatqa":
        result["f1"] = sum(record["turns"][0]["f1"] for record in records) / n
        result["numeracy_f1"] = result["f1"]  # Keep the original report key for existing consumers.
    if name == "convfinqa":
        turns = [turn for record in records for turn in record["turns"]]
        result["turn_execution_accuracy"] = sum(turn["correct"] for turn in turns) / len(turns)
    if name == "bfcl":
        result["by_category"] = {
            category: {"passed": sum(row["correct"] for row in subset), "n": len(subset)}
            for category in dict.fromkeys(row["category"] for row in records)
            if (subset := [row for row in records if row["category"] == category])
        }
        result["strict_empty"] = sum(row["strict_empty"] for row in records if row["category"] == "irrelevance")
    if transport_errors:
        for metric in (PRIMARY[name], "wilson_95", "f1", "numeracy_f1", "turn_execution_accuracy", "by_category"):
            if metric in result:
                result[metric] = None
    return result


def score_finance_turn(item, turn, reply, scorer, *, tools):
    """Grade a final reply, including any saved calculation, without invoking tools again."""
    if tools == "calculate":
        return score_calculate(item, turn, reply, scorer)
    prediction = _json_reply(reply["reply"]) if reply["finish_reason"] == "stop" else None
    return score_finance(item, turn, prediction, scorer)


def _evaluate(name, items, generate, scorers, bfcl_python, *, batch_size=BATCH_SIZE, tools="none"):
    records = [{"id": item.id, "turns": []} for item in items]
    conversations = [_initial_messages(item, tools) for item in items]
    use_calculate = tools == "calculate" and name != "bfcl"
    for turn in range(2 if name == "convfinqa" else 1):
        replies = []
        for indices in batched(range(len(items)), batch_size):
            prompts = [conversations[index] for index in indices]
            batch = [items[index] for index in indices]
            outputs = generate(prompts, batch, turn)
            if use_calculate:
                outputs = calculate_batch(prompts, batch, outputs, turn, generate)
            replies.extend(outputs)
        if name == "bfcl":
            verdicts = _score_bfcl(bfcl_python, [item.row for item in items], replies)
        else:
            verdicts = [
                score_finance_turn(item, turn, reply, scorers[name], tools=tools)
                for item, reply in zip(items, replies, strict=True)
            ]
        for record, result, verdict, item, history in zip(
            records, replies, verdicts, items, conversations, strict=True
        ):
            record["turns"].append({**result, **verdict})
            if name == "tatqa":
                record["f1"] = verdict["f1"]
            if name == "convfinqa" and turn == 0:
                history.append({"role": "assistant", "content": result["reply"]})
                history.append({"role": "user", "content": item.row["annotation"]["dialogue_break"][1]})
            if name == "bfcl":
                record["category"] = item.row["category"]
                if "strict_empty" in verdict:
                    record["strict_empty"] = verdict["strict_empty"]
    for record in records:
        record["correct"] = all(turn["correct"] for turn in record["turns"])
    return records


def _smoke_sample(sample):
    selected = {name: items[:3] for name, items in sample.items()}
    if "bfcl" in sample:
        selected["bfcl"] = [
            next(item for item in sample["bfcl"] if item.row["category"] == category)
            for category in ("simple_python", "parallel", "irrelevance")
        ]
    return selected


def _mock_generator(mode, items, bfcl_python):
    bfcl_gold = {}
    if mode == "gold" and items:
        calls = _bfcl(bfcl_python, "gold", [item.row for item in items])
        bfcl_gold = {item.id: json.dumps(call) for item, call in zip(items, calls, strict=True)}

    def generate(_prompts, batch_items, turn):
        if mode == "nonsense":
            texts = ['[{"nonexistent_function": {}}]'] * len(batch_items)
        else:
            texts = [
                bfcl_gold[item.id] if item.benchmark == "bfcl" else gold_reply(item, turn) for item in batch_items
            ]
        return [{"reply": text, "finish_reason": "stop"} for text in texts]

    return generate


def finance_rerun_ids(manifest):
    return {
        name: sorted(Random(SEED).sample(manifest["full"][name], count))
        for name, count in FINANCE_RERUN_COUNTS.items()
    }


def run(args):
    started = monotonic()
    if args.out.exists():
        raise FileExistsError(f"Choose an unused --out path. {args.out} exists.")
    scope = args.scope
    tools = getattr(args, "tools", "none")
    sample, manifest = load_sample(args.cache, args.bfcl_python, scope=scope)
    if manifest != json.loads(args.ids.read_text()):
        raise ValueError("Public sources or selection differ from the frozen ID manifest")
    finance_rerun = getattr(args, "finance_rerun", False)
    if finance_rerun:
        if scope != "full" or args.mock:
            raise ValueError("The finance rerun requires full scope and a real model")
        ids = finance_rerun_ids(manifest)
        sample = select_ids({name: sample[name] for name in ids}, ids)
    benchmarks = getattr(args, "benchmarks", None)
    if benchmarks is not None:
        if not benchmarks or len(set(benchmarks)) != len(benchmarks) or not set(benchmarks) <= set(COUNTS):
            raise ValueError("Invalid --benchmarks selection")
        if finance_rerun and "bfcl" in benchmarks:
            raise ValueError("The finance rerun contains no BFCL items")
        sample = {name: sample[name] for name in benchmarks}
    scorers = load_finance_scorers(args.cache) if any(name != "bfcl" for name in sample) else {}
    program_items = [*sample.get("finqa", ()), *sample.get("convfinqa", ())]
    if program_items:
        verify_program_gold(program_items, scorers)
    server = nullcontext()
    batch_size = BATCH_SIZE
    api = None
    if args.mock:
        sample = _smoke_sample(sample)
        generate = _mock_generator(args.mock, sample.get("bfcl", ()), args.bfcl_python)
        settings = {"mode": f"mock-{args.mock}", "model": args.mock}
    elif args.api_base or args.api:
        max_usd = getattr(args, "max_usd", None)
        if max_usd is None:
            raise ValueError("--max-usd is required for API runs")
        api = ApiGenerator(
            args.model,
            args.api_base,
            args.api_key_env,
            FINANCE_RERUN_CAP if finance_rerun else MAX_NEW_TOKENS,
            full=scope == "full",
            max_usd=max_usd,
            concurrency=getattr(args, "concurrency", None),
        )
        batch_size = max(BATCH_SIZE, api.concurrency)
        settings = {"mode": "api", "model": args.model, **api.settings}

        def generate(prompts, items, _turn):
            schemas = REPORT_TOOLS if tools == "calculate" and items[0].benchmark != "bfcl" else None
            return api(prompts, tools=schemas)

    else:
        batch_size = VLLM_CONCURRENCY
        generator = VllmGenerator(
            args.model,
            MAX_MODEL_LEN,
            FINANCE_RERUN_CAP if finance_rerun else MAX_NEW_TOKENS,
            started + args.timeout_seconds,
            args.adapter,
        )
        log_path = args.out.with_name(f"{args.out.stem}.{uuid4().hex[:8]}.vllm.log")
        generator.settings["server_log"] = str(log_path)
        server = serve_mini(generator, log_path)

        def generate(prompts, items, _turn):
            schemas = REPORT_TOOLS if tools == "calculate" and items[0].benchmark != "bfcl" else None
            return generator(prompts, tools=schemas, record_raw=items[0].benchmark == "bfcl")

        settings = generator.settings

    with server:
        records = {
            name: _evaluate(name, items, generate, scorers, args.bfcl_python, batch_size=batch_size, tools=tools)
            for name, items in sample.items()
        }
    if api is not None:
        settings["spent_usd"] = round(api.spent_usd, 6)
        settings["retry_429_count"] = api.retry_429_count
    summary = {name: _summary(name, rows) for name, rows in records.items()}
    report = {
        "complete": not any(row["transport_errors"] for row in summary.values()),
        "protocol": PROTOCOL,
        "bfcl_parser": BFCL_PARSER,
        "bfcl_scorer": BFCL_SCORER,
        "seed": SEED,
        "source_revisions": manifest["source_revisions"],
        "scope": scope,
        "tools": tools,
        "finance_rerun": finance_rerun,
        "batch_size": batch_size,
        "temperature": 0,
        "numeric_tolerance": {"relative": REL_TOL, "absolute": ABS_TOL},
        "settings": settings,
        "seconds": monotonic() - started,
        "summary": summary,
        "items": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(json.dumps(report["summary"], indent=2))  # noqa: T201
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Directory for pinned public finance assets (prepare and run)")
    parser.add_argument("--bfcl-python", default=sys.executable, help="Python with the pinned bfcl-eval package")
    parser.add_argument("--ids", type=Path, default=IDS_PATH)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument(
        "--write-ids", action="store_true", help="Write the frozen, full and holdout ID manifest once"
    )
    rescore = commands.add_parser("rescore-bfcl")
    rescore.add_argument("--from-report", type=Path, required=True)
    rescore.add_argument("--out", type=Path, required=True)
    evaluate = commands.add_parser("run")
    evaluate.add_argument("--out", type=Path, required=True)
    evaluate.add_argument("--scope", choices=SCOPES, default="frozen")
    evaluate.add_argument("--finance-rerun", action="store_true", help="Registered 512-token finance subset")
    evaluate.add_argument(
        "--benchmarks",
        nargs="+",
        choices=tuple(COUNTS),
        help="Optional subset of benchmarks to evaluate (e.g. --benchmarks bfcl)",
    )
    evaluate.add_argument(
        "--tools", choices=("none", "calculate"), default="none", help="B34 calculate tool for report benchmarks"
    )
    evaluate.add_argument("--timeout-seconds", type=int, help="Local vLLM deadline in seconds")
    mode = evaluate.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", help="Local HF model path or API model ID")
    mode.add_argument("--mock", choices=("gold", "nonsense"), help="CPU smoke on three rows per benchmark")
    evaluate.add_argument("--adapter", type=Path, help="R21 engine-exported LoRA on the local packed Mini release")
    evaluate.add_argument("--api", action="store_true", help="Use the pinned API route for this peer")
    evaluate.add_argument("--api-base", help="Base URL for a custom OpenAI-compatible HTTPS endpoint")
    evaluate.add_argument("--api-key-env", help="Name of the key environment variable for a custom endpoint")
    evaluate.add_argument("--max-usd", type=float, help="Required hard USD budget cap for API runs")
    evaluate.add_argument("--concurrency", type=int, help="Max concurrent API requests (default 8, Baseten 2)")
    args = parser.parse_args()
    if args.command == "rescore-bfcl":
        _rescore_bfcl(args)
        return
    if args.cache is None:
        parser.error("--cache is required for prepare and run")
    if args.command == "prepare":
        prepare_finance(args.cache)
        _, manifest = load_sample(args.cache, args.bfcl_python)
        if args.write_ids:
            args.ids.parent.mkdir(parents=True, exist_ok=True)
            with args.ids.open("x") as stream:
                json.dump(manifest, stream, indent=2)
                stream.write("\n")
        elif manifest != json.loads(args.ids.read_text()):
            raise ValueError("Prepared sources differ from the frozen ID manifest")
    else:
        if args.timeout_seconds is None:
            args.timeout_seconds = VLLM_TIMEOUTS[args.scope]
        if args.timeout_seconds <= 0:
            parser.error("--timeout-seconds must be positive")
        if args.tools == "calculate" and args.mock:
            parser.error("--tools calculate cannot be used with --mock")
        if args.benchmarks is not None:
            if len(set(args.benchmarks)) != len(args.benchmarks):
                parser.error("--benchmarks cannot contain duplicate names")
            if args.finance_rerun and "bfcl" in args.benchmarks:
                parser.error("--finance-rerun cannot be combined with --benchmarks bfcl")
        if args.max_usd is not None and not (args.api or args.api_base):
            parser.error("--max-usd requires --api or --api-base")
        if (args.api or args.api_base) and args.max_usd is None:
            parser.error("--max-usd is required for --api and --api-base")
        if args.max_usd is not None and (not math.isfinite(args.max_usd) or args.max_usd < 0):
            parser.error("--max-usd must be a non-negative finite number")
        if args.concurrency is not None:
            if not (args.api or args.api_base):
                parser.error("--concurrency requires --api or --api-base")
            if args.concurrency <= 0:
                parser.error("--concurrency must be a positive integer")
        if args.adapter and (args.mock or args.api or args.api_base):
            parser.error("--adapter requires a local packed Mini checkpoint")
        if args.mock and (args.api or args.api_base or args.api_key_env):
            parser.error("API options require --model")
        if args.api_key_env and not args.api_base:
            parser.error("--api-key-env requires --api-base")
        if args.model in API_ROUTES and not (args.api or args.api_base):
            parser.error("Add --api to use the pinned API route, or pass a local checkpoint path")
        if not run(args)["complete"]:
            parser.exit(1, "Report saved with transport errors. Its affected scores are unavailable.\n")


if __name__ == "__main__":
    main()
