"""Run the paired v5 lanes on a single packed Mini server."""

import argparse
import hashlib
import json
import logging
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import batched, repeat
from pathlib import Path
from time import monotonic

from . import eval_agent, public_eval
from .fincalc import REPORT_TOOLS
from .public_eval_data import FULL_COUNTS, SEED
from .public_eval_finance import load_finance_scorers, verify_program_gold
from .public_eval_vllm import VLLM_CONCURRENCY, VllmGenerator, serve_mini

logger = logging.getLogger(__name__)

INDIA_SETS = {
    "india-200": (200, "84e00f46bb0a8a42d7ffbf7e421955801ea623679b64ad6b612ada746e7b492e"),
    "departments": (60, "2e1557e359432b10923a0061e8b43a998a13d2c3a42d36d51a3ec84f65f69601"),
}
PACKED_LANES = (
    ("v5", "finance-none", public_eval.FINANCE_RERUN_CAP),
    ("v5", "bfcl", public_eval.MAX_NEW_TOKENS),
    ("base", "departments", eval_agent.MAX_NEW_TOKENS),
    ("v5", "departments", eval_agent.MAX_NEW_TOKENS),
    ("base", "finance-calculate", public_eval.FINANCE_RERUN_CAP),
    ("v5", "finance-calculate", public_eval.FINANCE_RERUN_CAP),
)
DEPARTMENT_REQUEST_TIMEOUT = 150


def load_india(path, lane):
    count, expected = INDIA_SETS[lane]
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"{lane} does not match its frozen SHA-256")
    items = [json.loads(line) for line in path.read_text().splitlines()]
    if len(items) != count or len({item["id"] for item in items}) != count:
        raise ValueError(f"{lane} requires {count} unique items")
    return items


def load_public(data, bfcl_python):
    cache = data / "public-eval"
    full, manifest = public_eval.load_sample(cache, bfcl_python, scope="full")
    if manifest != json.loads((data / "public_eval_ids.json").read_text()):
        raise ValueError("Public sources differ from the frozen manifest")
    ids = public_eval.finance_rerun_ids(manifest)
    finance = public_eval.select_ids({name: full[name] for name in ids}, ids)
    scorers = load_finance_scorers(cache)
    verify_program_gold([*finance["finqa"], *finance["convfinqa"]], scorers)
    return {"bfcl": {"bfcl": full["bfcl"]}, "finance-none": finance, "finance-calculate": finance}, manifest, scorers


def evaluate_india(items, generate, settings, *, candidates, batch_size=VLLM_CONCURRENCY):
    started = monotonic()
    results = []
    for batch in batched(items, batch_size):
        results.extend(eval_agent._evaluate_batch(batch, generate, candidates_mode=candidates))
    passed = sum(all(turn["correct"] for turn in item["log"]) for item in results)
    errors = sum(any("error" in turn for turn in item["log"]) for item in results)
    summary = {"n": len(results), "passed": passed, "items_with_error": errors}
    if candidates:
        summary["per_department"], summary["by_kind"] = eval_agent._department_summary(items, results)
    return {
        "complete": not errors,
        "settings": settings,
        "batch_size": batch_size,
        "seconds": monotonic() - started,
        "summary": summary,
        "items": results,
    }


def evaluate_public(lane, sample, manifest, scorers, generate, bfcl_python, settings):
    started = monotonic()
    tools = "calculate" if lane == "finance-calculate" else "none"
    records = {
        name: public_eval._evaluate(
            name, items, generate, scorers, bfcl_python, batch_size=VLLM_CONCURRENCY, tools=tools
        )
        for name, items in sample.items()
    }
    summary = {name: public_eval._summary(name, rows) for name, rows in records.items()}
    return {
        "complete": not any(row["transport_errors"] for row in summary.values()),
        "protocol": public_eval.PROTOCOL,
        "bfcl_parser": public_eval.BFCL_PARSER,
        "bfcl_scorer": public_eval.BFCL_SCORER,
        "seed": SEED,
        "source_revisions": manifest["source_revisions"],
        "scope": "full",
        "tools": tools,
        "finance_rerun": lane != "bfcl",
        "batch_size": VLLM_CONCURRENCY,
        "temperature": 0,
        "numeric_tolerance": {"relative": public_eval.REL_TOL, "absolute": public_eval.ABS_TOL},
        "settings": settings,
        "seconds": monotonic() - started,
        "summary": summary,
        "items": records,
    }


def write_report(path, report):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    logger.info("%s: %.1fs, complete=%s", path.name, report["seconds"], report["complete"])


def india_generator(generator):
    """Send each conversation with the schema eval_agent selected for the item."""

    def generate(conversations, tools_list=None):
        schemas = [eval_agent.TOOL_SCHEMAS] * len(conversations) if tools_list is None else tools_list
        ids = [
            generator.tokenizer.apply_chat_template(
                messages,
                tools=tools,
                reasoning_effort="none",
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
            )["input_ids"]
            for messages, tools in zip(conversations, schemas, strict=True)
        ]
        with ThreadPoolExecutor(max_workers=len(ids)) as pool:
            replies = list(pool.map(generator._generate, ids, repeat(True), repeat(DEPARTMENT_REQUEST_TIMEOUT)))
        decoded = []
        for reply in replies:
            if reply["finish_reason"] == "transport_error":
                decoded.append(RuntimeError(reply["error"]))
                continue
            # Let eval_agent apply the item's allowlist and retain malformed-call accounting.
            raw = reply["raw"].removesuffix(eval_agent._EOS)
            decoded.append(raw + eval_agent._EOS if reply["finish_reason"] == "stop" else raw)
        return decoded

    return generate


def run_packed(args):
    deadline = monotonic() + args.seconds
    public_sets, manifest, scorers = load_public(args.data, args.bfcl_python)
    departments = load_india(args.data / "departments.jsonl", "departments")
    log = args.out / "packed.vllm.log"
    generator = VllmGenerator(
        args.model, public_eval.MAX_MODEL_LEN, public_eval.MAX_NEW_TOKENS, deadline, args.adapter
    )
    candidate_name = generator.served_model
    incomplete = []
    with serve_mini(generator, log):
        for checkpoint, lane, cap in PACKED_LANES:
            if generator.remaining() <= 0:
                raise TimeoutError(f"Packed job deadline reached before {checkpoint}/{lane}")
            logger.info("Starting %s/%s with %.0fs remaining", checkpoint, lane, generator.remaining())
            generator.served_model = candidate_name if checkpoint == "v5" else "mini-base"
            generator.max_new_tokens = cap
            settings = {
                **generator.settings,
                "max_new_tokens": generator.max_new_tokens,
                "max_model_len": generator.max_model_len,
                "server_log": str(log),
                "checkpoint": checkpoint,
            }
            if checkpoint == "base":
                del settings["adapter"], settings["adapter_sha256"]
            if lane == "departments":
                report = evaluate_india(departments, india_generator(generator), settings, candidates=True)
            else:

                def generate(prompts, items, _turn, tools=REPORT_TOOLS if lane == "finance-calculate" else None):
                    return generator(
                        prompts,
                        tools=tools,
                        record_raw=items[0].benchmark == "bfcl",
                    )

                report = evaluate_public(
                    lane, public_sets[lane], manifest, scorers, generate, args.bfcl_python, settings
                )
                if lane == "bfcl" and len(report["items"]["bfcl"]) != FULL_COUNTS["bfcl"]:
                    raise ValueError("BFCL report is missing registered items")
            write_report(args.out / f"{lane}-{checkpoint}.json", report)
            if not report["complete"]:
                incomplete.append(f"{checkpoint}/{lane}")
    if incomplete:
        raise RuntimeError(f"Incomplete model runs: {', '.join(incomplete)}")


def run_india(args):
    load_india(args.data / "india-200.jsonl", "india-200")
    subprocess.run(
        [
            args.python,
            "-m",
            "finpilot.eval_agent",
            "--model",
            str(args.model),
            "--data",
            str(args.data / "india-200.jsonl"),
            "--out",
            str(args.out / "india-v5.jsonl"),
            "--thinking",
            "off",
            "--batch-size",
            "8",
        ],
        check=True,
        timeout=args.seconds,
    )
    rows = (args.out / "india-v5.jsonl").read_text().splitlines()
    summary = json.loads(rows[-1])["summary"]
    if len(rows) != 201 or summary["items"] != 200 or summary["items_with_error"]:
        raise RuntimeError("India-200 report is incomplete")


def run_smoke(args):
    from .v5_eval_smoke import mini_item_fixture, public_fixture  # noqa: PLC0415 - CPU smoke fixtures only

    public_sets, manifest, scorers = load_public(args.data, args.bfcl_python)
    india_sets = {name: load_india(args.data / f"{name}.jsonl", name) for name in INDIA_SETS}
    for mode in ("gold", "nonsense"):
        settings = {"mode": f"mock-{mode}"}
        for lane, items in india_sets.items():
            candidates = lane == "departments"
            selected, generate = mini_item_fixture(items, mode, candidates=candidates)
            report = evaluate_india(selected, generate, settings, candidates=candidates, batch_size=8)
            check_smoke(lane, mode, report["complete"], [report["summary"]])
        for lane, sample in public_sets.items():
            selected, generate = public_fixture(lane, sample, mode, args.bfcl_python)
            report = evaluate_public(lane, selected, manifest, scorers, generate, args.bfcl_python, settings)
            check_smoke(lane, mode, report["complete"], report["summary"].values())


def check_smoke(lane, mode, complete, summaries):
    if not complete or not all(row["n"] and row["passed"] == (row["n"] if mode == "gold" else 0) for row in summaries):
        raise RuntimeError(f"{lane} {mode} scorer smoke failed: {list(summaries)}")
    scores = ", ".join(f"{row['passed']}/{row['n']}" for row in summaries)
    logger.info("%s %s: %s", lane, mode, scores)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("packed", "india", "smoke"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--python", default="python")
    parser.add_argument("--bfcl-python")
    parser.add_argument("--seconds", type=int)
    args = parser.parse_args()
    if args.mode != "smoke" and (not args.model or not args.seconds or args.seconds < 1):
        parser.error("Live jobs require a local model and a positive deadline")
    if args.mode == "packed" and not args.adapter:
        parser.error("The packed job requires the v5 engine adapter")
    if args.mode in ("packed", "smoke") and not args.bfcl_python:
        parser.error("Supply the pinned BFCL interpreter")
    args.out.mkdir(parents=True, exist_ok=True)
    {"packed": run_packed, "india": run_india, "smoke": run_smoke}[args.mode](args)


if __name__ == "__main__":
    main()
