"""Pair the completed B40 evaluations with their registered controls."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from itertools import groupby
from math import comb
from pathlib import Path

from .compare_public_eval import compare as compare_finance
from .eval_agent import MAX_NEW_TOKENS as TOOL_MAX_NEW_TOKENS
from .eval_agent import _candidate_fingerprint
from .public_eval import BFCL_PARSER, BFCL_SCORER, FINANCE_RERUN_CAP, MAX_MODEL_LEN, MAX_NEW_TOKENS
from .public_eval_data import FULL_COUNTS
from .public_eval_vllm import VLLM_CONCURRENCY, VLLM_IMAGE
from .v5_eval import load_india as load_staged_india

# Match historical v5/v6 image tags exactly. B46 could not verify the digest used by those runs.
LEGACY_VLLM_IMAGE_ALIASES = frozenset({"public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133"})
# Registered B40 and B44 India-200 artifacts predate batch metadata in local eval_agent
# output. Their exact bytes are tied to the batch-8 launch records.
LEGACY_INDIA_BATCH_8 = frozenset({
    "c106835a20d03a9b7a441ee75fd5ca0b1d0275866b80057f2d2a9a30ffa41645",
    "1a766146dfb3626afb589f9725c99f0df57477a90547caef500ae52c488e2851",
    "bca160d970a1d90596eae66ed5fa9eb144c86720f2eb5201b38d09ea6d845fd1",
    "a2a33381d1dd43897728331deacfcda50f99dc8d58284fd10f0f758fac1be675",
    "9eeda057a77a2fe08a178a7de877c34efe70fbebed21e9370812f285cd5c24a5",
    "5834c580a530b5027fd071e32ae0c630ad497c7546c6a2144f47092bebd9943d",
})


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_ids(rows, expected, label):
    actual = [row["id"] for row in rows]
    if len(actual) != len(set(actual)) or len(actual) != len(expected) or set(actual) != set(expected):
        raise ValueError(f"{label} has missing, duplicate, or unexpected item IDs")


def paired(left, right):
    """Count score flips and calculate a two-sided exact McNemar p-value."""
    fixed = sum(not left[key] and right[key] for key in left)
    broken = sum(left[key] and not right[key] for key in left)
    discordant = fixed + broken
    return {
        "n": len(left),
        "base_passed": sum(left.values()),
        "candidate_passed": sum(right.values()),
        "fixed": fixed,
        "broken": broken,
        "paired_delta": (fixed - broken) / len(left),
        "mcnemar_exact_p": min(
            1.0, 2 * sum(comb(discordant, i) for i in range(min(fixed, broken) + 1)) / 2**discordant
        ),
    }


def validate_tool_rows(rows, dataset, label):
    validate_ids(rows, dataset, label)
    verdicts = {}
    for row in rows:
        item = dataset[row["id"]]
        turns = row["log"]
        if (
            row["tool"] != item.get("tool")
            or [turn["gold"] for turn in turns] != [turn.get("gold") or {} for turn in item["turns"]]
            or [turn["turn"] for turn in turns] != list(range(len(item["turns"])))
            or any(type(turn["correct"]) is not bool or "error" in turn for turn in turns)
            or (
                "department" in item
                and (
                    row["department"] != item["department"]
                    or row["kind"] != item["kind"]
                    or row["candidate_fingerprint"] != _candidate_fingerprint(item)
                )
            )
        ):
            raise ValueError(f"{label} record {row['id']} differs from the staged input or has an evaluation error")
        verdicts[row["id"]] = all(turn["correct"] for turn in turns)
    return verdicts


def validate_india_mode(summary, path):
    batch_size = summary.get("batch_size")
    if "batch_size" not in summary:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() in LEGACY_INDIA_BATCH_8:
                batch_size = 8
    if (
        type(batch_size) is not int
        or batch_size != 8
        or summary["seed"] is not None
        or summary["thinking"] != "off"
        or summary["max_new_tokens"] != TOOL_MAX_NEW_TOKENS
    ):
        raise ValueError(f"{path}: rerun with greedy decoding, --thinking off and --batch-size 8 "
                         f"using eval_agent that records batch_size")


def load_india(path, dataset):
    rows = read_jsonl(path)
    if not rows or set(rows[-1]) != {"summary"}:
        raise ValueError(f"{path} has no final eval_agent summary")
    summary = rows[-1]["summary"]
    validate_india_mode(summary, path)
    if summary["items"] != len(dataset) or summary["items_with_error"] != 0:
        raise ValueError(f"{path} has missing items or errors; rerun the full registered India eval")
    verdicts = validate_tool_rows(rows[:-1], dataset, path)
    if summary["item_accuracy"] != round(sum(verdicts.values()) / len(verdicts), 4):
        raise ValueError(f"{path} summary differs from its item verdicts")
    return verdicts, summary


def validate_packed(report, cap, label, checkpoint=None):
    settings = report["settings"]
    if (
        report["complete"] is not True
        or report["batch_size"] != VLLM_CONCURRENCY
        or settings["mode"] != "vllm"
        or settings["image"] not in (VLLM_IMAGE, *LEGACY_VLLM_IMAGE_ALIASES)
        or settings["thinking"] != "off"
        or settings["max_new_tokens"] != cap
        or settings.get("max_model_len", MAX_MODEL_LEN) != MAX_MODEL_LEN
        or (
            checkpoint is not None
            and (settings.get("checkpoint"), settings.get("max_model_len")) != (checkpoint, MAX_MODEL_LEN)
        )
    ):
        raise ValueError(f"{label} is incomplete or differs from the registered vLLM settings")


def validate_image_pair(left, right):
    if left != right:
        raise ValueError("Cannot pair vLLM records with different image references")


def validate_public_turns(rows, turn_count, label):
    for row in rows:
        turns = row["turns"]
        if (
            len(turns) != turn_count
            or any(
                type(turn["correct"]) is not bool or turn["finish_reason"] not in ("stop", "length") for turn in turns
            )
            or row["correct"] is not all(turn["correct"] for turn in turns)
        ):
            raise ValueError(f"{label} record {row['id']} has missing turns, invalid verdicts, or a transport error")


def load_bfcl(path, manifest, checkpoint=None):
    report = read_json(path)
    validate_packed(report, MAX_NEW_TOKENS, path, checkpoint)
    expected = manifest["full"]["bfcl"]
    rows = report["items"]["bfcl"]
    if (
        len(expected) != FULL_COUNTS["bfcl"]
        or any(report[field] != manifest[field] for field in ("protocol", "seed", "source_revisions"))
        or report["scope"] != "full"
        or report.get("finance_rerun", False)
        or report.get("tools", "none") != "none"
        or report["temperature"] != 0
        or report["bfcl_parser"] != BFCL_PARSER
        or report["bfcl_scorer"] != BFCL_SCORER
    ):
        raise ValueError(f"{path} differs from the registered full BFCL protocol")
    validate_ids(rows, expected, path)
    validate_public_turns(rows, 1, path)
    verdicts = {row["id"]: row["correct"] for row in rows}
    categories = {row["id"]: row["category"] for row in rows}
    if any(category != key.rsplit("_", 1)[0] for key, category in categories.items()):
        raise ValueError(f"{path} contains a BFCL category inconsistent with its ID")
    strict = {row["id"]: row["strict_empty"] for row in rows if row["category"] == "irrelevance"}
    if len(strict) != 240 or any(
        type(value) is not bool or (value and not verdicts[key]) for key, value in strict.items()
    ):
        raise ValueError(f"{path} has invalid BFCL strict-empty verdicts")
    return verdicts, categories, strict, report["settings"]["image"]


def pair_groups(left, right, groups):
    grouped = groupby(sorted(groups, key=groups.__getitem__), key=groups.__getitem__)
    output = {}
    for name, keys in grouped:
        ids = list(keys)
        output[name] = paired({key: left[key] for key in ids}, {key: right[key] for key in ids})
    return output


def load_finance(path, tools, checkpoint=None):
    report = read_json(path)
    validate_packed(report, FINANCE_RERUN_CAP, path, checkpoint)
    if report["finance_rerun"] is not True or report.get("tools", "none") != tools or report["temperature"] != 0:
        raise ValueError(f"{path} differs from the registered finance subset or tool mode")
    for name, rows in report["items"].items():
        validate_public_turns(rows, 2 if name == "convfinqa" else 1, path)
    return report


def compare_suite(kit_data, controls, india, packed):
    """Report valid pairs and identify the inputs that prevented other comparisons."""
    unavailable = {}
    provenance = {}
    result = {"unavailable": unavailable, "provenance": provenance}

    def source(path, name=None):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        provenance[name or path.name] = {"path": str(path), "sha256": digest}
        return path

    def dataset(name):
        rows = load_staged_india(source(kit_data / f"{name}.jsonl"), name)
        return {row["id"]: row for row in rows}

    @contextmanager
    def compare_lane(name):
        try:
            yield
        except (OSError, ValueError, LookupError, TypeError, AttributeError) as exc:
            unavailable[name] = f"{type(exc).__name__}: {exc}"

    with compare_lane("india_200"):
        india_data = dataset("india-200")
        india_v5, india_summary = load_india(source(india, "india-v5.jsonl"), india_data)
        result["india_200"] = {"v5_summary": india_summary}
        for arm in ("base", "sft-v2"):
            with compare_lane(f"india_200.{arm}"):
                verdicts, summary = load_india(source(controls / f"india-{arm}.jsonl"), india_data)
                result["india_200"][arm] = {"paired": paired(verdicts, india_v5), "summary": summary}

    with compare_lane("bfcl"):
        manifest = read_json(source(kit_data / "public_eval_ids.json"))
        bfcl_v5, categories, strict_v5, image_v5 = load_bfcl(source(packed / "bfcl-v5.json"), manifest, "v5")
        result["bfcl"] = {}
        for arm in ("base", "sft-v2"):
            with compare_lane(f"bfcl.{arm}"):
                verdicts, control_categories, strict, control_image = load_bfcl(
                    source(controls / f"bfcl-{arm}.json"), manifest
                )
                validate_image_pair(control_image, image_v5)
                if control_categories != categories:
                    raise ValueError(f"BFCL category assignments differ in {arm} and v5")
                result["bfcl"][arm] = {
                    "official": paired(verdicts, bfcl_v5),
                    "by_category": pair_groups(verdicts, bfcl_v5, categories),
                    "strict_empty": paired(strict, strict_v5),
                }

    for mode, directory, arms in (("none", controls, ("base", "sft-v2")), ("calculate", packed, ("base",))):
        lane = "finance_no_tool" if mode == "none" else "finance_calculate"
        with compare_lane(lane):
            manifest = read_json(source(kit_data / "public_eval_ids.json"))
            v5 = load_finance(source(packed / f"finance-{mode}-v5.json"), mode, "v5")
            result[lane] = {"v5_summary": v5["summary"]}
            for arm in arms:
                with compare_lane(f"{lane}.{arm}"):
                    control = load_finance(
                        source(directory / f"finance-{mode}-{arm}.json"), mode, arm if mode == "calculate" else None
                    )
                    validate_image_pair(control["settings"]["image"], v5["settings"]["image"])
                    result[lane][arm] = {
                        "paired": compare_finance(control, v5, manifest),
                        "summary": control["summary"],
                    }

    with compare_lane("departments"):
        items = dataset("departments")
        records, summaries = {}, {}
        for arm in ("base", "v5"):
            path = source(packed / f"departments-{arm}.json")
            report = read_json(path)
            validate_packed(report, TOOL_MAX_NEW_TOKENS, path, arm)
            summaries[arm] = {"settings": report["settings"], "summary": report["summary"]}
            records[arm] = validate_tool_rows(report["items"], items, path)
        validate_image_pair(summaries["base"]["settings"]["image"], summaries["v5"]["settings"]["image"])
        left, right = records["base"], records["v5"]
        result["departments"] = {
            "paired": paired(left, right),
            "lanes": summaries,
            "by_department": pair_groups(left, right, {key: row["department"] for key, row in items.items()}),
            "by_kind": pair_groups(left, right, {key: row["kind"] for key, row in items.items()}),
        }

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit-data", required=True, type=Path)
    parser.add_argument("--controls", required=True, type=Path)
    parser.add_argument("--india", required=True, type=Path)
    parser.add_argument("--packed", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare_suite(args.kit_data, args.controls, args.india, args.packed), indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
