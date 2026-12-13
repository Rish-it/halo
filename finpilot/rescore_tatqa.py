"""Replay saved FinPilot finance lanes and compare official TAT-QA F1 by question ID."""

import argparse
import json
from pathlib import Path

from scipy.stats import ttest_rel

from .public_eval import IDS_PATH, _summary, finance_rerun_ids, score_finance_turn
from .public_eval_data import RELEASES, SEED, load_finance_items
from .public_eval_finance import load_finance_scorers


def load_rerun_items(cache):
    ids = finance_rerun_ids(json.loads(IDS_PATH.read_text()))["tatqa"]
    _, pools, _ = load_finance_items(cache)
    by_id = {item.id: item for item in pools["tatqa"]}
    return {uid: by_id[uid] for uid in ids}


def rescore(report, tools, items, scorer):
    """Require a complete matched lane and byte-identical EM decisions before reporting F1."""
    # The original no-tool base report predates the tools field.
    if (
        report.get("tools", "none") != tools
        or report["source_revisions"]["tatqa"] != RELEASES["tatqa"][1]
        or report["seed"] != SEED
        or not report["complete"]
    ):
        raise ValueError("Wrong lane, release, seed or incomplete report")
    rows = report["items"]["tatqa"]
    if len(rows) != len(items) or {row["id"] for row in rows} != items.keys():
        raise ValueError("Expected the registered TAT-QA IDs exactly once")
    records = []
    for row in rows:
        item = items[row["id"]]
        (turn,) = row["turns"]
        verdict = score_finance_turn(item, 0, turn, scorer, tools=tools)
        before = [turn["em"], turn["correct"], row["correct"]]
        after = [verdict["em"], verdict["correct"], verdict["correct"]]
        if json.dumps(before) != json.dumps(after):
            raise ValueError(f"EM changed for {item.id}: {before} -> {after}")
        if "f1" in turn and turn["f1"] != verdict["f1"]:
            raise ValueError(f"Official F1 changed for {item.id}")
        records.append({"id": item.id, "correct": verdict["correct"], "turns": [{**turn, **verdict}]})
    summary = _summary("tatqa", records)
    saved = report["summary"]["tatqa"]
    for key in ("n", "passed", "exact_match", "transport_errors", "truncated_turns"):
        if json.dumps(summary[key]) != json.dumps(saved[key]):
            raise ValueError(f"Changed TAT-QA {key}")
    scores = {row["id"]: row["turns"][0]["f1"] for row in records}
    return summary, [scores[uid] for uid in items]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Prepared public_eval assets")
    parser.add_argument("--arm", nargs=3, action="append", required=True, metavar=("NAME", "CALCULATE", "NONE"))
    args = parser.parse_args()
    if not any(name == "v7" for name, _, _ in args.arm):
        parser.error("Include --arm v7 CALCULATE NONE as the reference")
    items = load_rerun_items(args.cache)
    scorer = load_finance_scorers(args.cache)["tatqa"]
    for tools, column in (("calculate", 1), ("none", 2)):
        results = {}
        for arm in args.arm:
            name = arm[0]
            if name in results:
                parser.error(f"Repeated arm {name}")
            results[name] = rescore(json.loads(Path(arm[column]).read_bytes()), tools, items, scorer)
        reference, baseline = results["v7"]
        for name, (summary, values) in results.items():
            delta = summary["f1"] - reference["f1"]
            p = "n/a" if values == baseline else f"{ttest_rel(values, baseline).pvalue:.5g}"
            print(  # noqa: T201
                f"{tools} {name} {summary['passed']}/{summary['n']} EM={summary['exact_match']:.4%} "
                f"F1={summary['f1']:.4%} delta={delta:+.4%} p={p} "
                f"truncated={summary['truncated_turns']} errors={summary['transport_errors']} EM_diffs=0"
            )


if __name__ == "__main__":
    main()
