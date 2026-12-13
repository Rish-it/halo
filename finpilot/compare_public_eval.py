"""Compare per-item public eval results with exact two-sided McNemar tests."""

import argparse
import json
from math import comb
from pathlib import Path

from .public_eval import (
    FINANCE_RERUN_CAP,
    FINANCE_RERUN_COUNTS,
    IDS_PATH,
    LEGACY_BFCL_PARSER,
    PROTOCOL,
    SCOPES,
    finance_rerun_ids,
)
from .public_eval_data import COUNTS, FULL_COUNTS


def _paired_verdicts(records):
    verdicts = {row["id"]: row["correct"] for row in records}
    if not records or len(verdicts) != len(records) or any(type(value) is not bool for value in verdicts.values()):
        raise ValueError("Paired rows must have unique IDs and boolean verdicts")
    return verdicts


def compare(base, candidate, manifest):
    if any(report["settings"]["mode"].startswith("mock-") or not report["complete"] for report in (base, candidate)):
        raise ValueError("Both reports must be complete model runs")
    for field in ("protocol", "seed", "source_revisions"):
        if base[field] != manifest[field]:
            raise ValueError(f"Report differs from the frozen manifest in {field}")
    if manifest["protocol"] != PROTOCOL:
        raise ValueError("Unknown evaluation protocol")
    for field in ("protocol", "seed", "source_revisions", "scope", "temperature", "numeric_tolerance"):
        if base[field] != candidate[field]:
            raise ValueError(f"Cannot pair reports with different {field}")
    if base.get("tools", "none") != candidate.get("tools", "none"):
        raise ValueError("Cannot pair reports with different tool modes")
    scope = base["scope"]
    if scope not in SCOPES:
        raise ValueError("Unknown result scope")
    if base["settings"]["mode"] == candidate["settings"]["mode"] and base["batch_size"] != candidate["batch_size"]:
        raise ValueError("Cannot pair reports of the same backend with different batch_size")
    finance_rerun = base.get("finance_rerun", False)
    if finance_rerun != candidate.get("finance_rerun", False):
        raise ValueError("Cannot pair the finance rerun with a standard report")
    if finance_rerun:
        if scope != "full" or any(
            (settings["mode"], settings["max_new_tokens"], settings["thinking"]) != ("vllm", FINANCE_RERUN_CAP, "off")
            for settings in (base["settings"], candidate["settings"])
        ):
            raise ValueError("Finance rerun requires the registered Mini decoding settings")
        counts, expected_ids = FINANCE_RERUN_COUNTS, finance_rerun_ids(manifest)
    else:
        if base.get("bfcl_scorer") != candidate.get("bfcl_scorer"):
            raise ValueError("Cannot pair reports with different BFCL scorers")
        if base.get("bfcl_parser", LEGACY_BFCL_PARSER) != candidate.get("bfcl_parser", LEGACY_BFCL_PARSER):
            raise ValueError("Cannot pair reports with different BFCL parsers")
        counts = FULL_COUNTS if scope == "full" else COUNTS
        expected_ids = manifest["full" if scope == "full" else "sample"]
    if set(base["items"]) != counts.keys() or set(candidate["items"]) != counts.keys():
        raise ValueError("Both reports must contain the registered benchmarks")

    output = {}
    for benchmark in counts:
        left = _paired_verdicts(base["items"][benchmark])
        right = _paired_verdicts(candidate["items"][benchmark])
        if left.keys() != right.keys():
            raise ValueError(f"{benchmark} reports have different item IDs")
        if len(left) != counts[benchmark] or left.keys() != set(expected_ids[benchmark]):
            raise ValueError(f"{benchmark} reports differ from the registered item IDs")
        fixed = sum(not left[key] and right[key] for key in left)
        broken = sum(left[key] and not right[key] for key in left)
        discordant = fixed + broken
        p = min(1.0, 2 * sum(comb(discordant, i) for i in range(min(fixed, broken) + 1)) / (2**discordant))
        output[benchmark] = {
            "n": len(left),
            "base_passed": sum(left.values()),
            "candidate_passed": sum(right.values()),
            "fixed": fixed,
            "broken": broken,
            "paired_delta": (fixed - broken) / len(left),
            "mcnemar_exact_p": p,
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--ids", type=Path, default=IDS_PATH)
    args = parser.parse_args()
    verdicts = compare(
        json.loads(args.base.read_text()), json.loads(args.candidate.read_text()), json.loads(args.ids.read_text())
    )
    print(json.dumps(verdicts, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
