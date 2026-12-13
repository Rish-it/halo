"""Audit saved N11 subsets and N03 API traces against v7 without running inference."""

import argparse
import csv
import hashlib
from functools import cache
from math import comb
from pathlib import Path
from random import Random

from .compare_v5_eval import paired, read_json, read_jsonl, validate_ids, validate_tool_rows
from .public_eval import IDS_PATH, finance_rerun_ids, wilson
from .public_eval_data import load_finance_items
from .public_eval_finance import _same_value, finance_gold
from .v5_eval import load_india

N11 = ("dianjin-r1-7b", "fin-r1", "fino1-14b")
N03 = ("qwen3-30b", "inkling-2-small", "glm-5.3-flash")
SIZES = {"finqa": 32, "tatqa": 32, "convfinqa": 24, "india-200": 40}
INDIA_SHA = "3019359b5cbd2e3720650c2ee30499dff42a8c328d21f4a5d0b55c09da272ed1"
DRAWS = 20000


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def subset(ids, name):
    def rank(key):
        return hashlib.sha256(f"33:{name}:{key}".encode()).digest(), key

    return sorted(ids, key=rank)[: SIZES[name]]


def holm(rows, field):
    high = 0
    for rank, row in enumerate(sorted(rows, key=lambda r: r["p"])):
        high = max(high, (len(rows) - rank) * row["p"])
        row[field] = min(1.0, high)


@cache
def bootstrap(n, b, c):
    """Resample paired differences by their multinomial counts (+1, -1, 0)."""
    rng = Random(33)
    samples = []
    for _ in range(DRAWS):
        flips = rng.binomialvariate(n, (b + c) / n)
        wins = rng.binomialvariate(flips, b / (b + c)) if flips else 0
        samples.append(100 * (2 * wins - flips) / n)
    samples.sort()
    return samples[DRAWS // 40 - 1], samples[39 * DRAWS // 40 - 1]


@cache
def mde(n, m, family):
    """Invert conditional exact two-sided McNemar power at fixed discordant count m."""
    tail = 0
    for k in range(m // 2 + 1):
        tail += comb(m, k)
        if 40 * family * tail > 2**m:
            break
    if k == 0:
        return None
    coefficients = [comb(m, i) for i in range(k)]
    low, high = 0.5, 1.0
    for _ in range(40):
        q = (low + high) / 2
        power = sum(a * (q**i * (1 - q) ** (m - i) + (1 - q) ** i * q ** (m - i)) for i, a in enumerate(coefficients))
        if power >= 0.8:
            high = q
        else:
            low = q
    return 100 * m * (2 * high - 1) / n


def comparison(peer, lane, metric, left, right, full, sources, family):
    if left.keys() != right.keys():
        raise ValueError(f"Unpaired IDs in {lane}")
    stats = paired(right, left)
    n, b, c = stats["n"], stats["fixed"], stats["broken"]
    lo, hi = bootstrap(n, b, c)
    row = {"peer": peer, "lane": lane, "metric": metric, "n": n}
    for label, scores in (("v7", left), ("peer", right)):
        count = sum(scores.values())
        row[f"{label}_passed"] = count
        row[f"{label}_low_pct"], row[f"{label}_high_pct"] = [100 * x for x in wilson(count, n)]
    delta = 100 * stats["paired_delta"]
    row.update(b=b, c=c, delta_pp=delta, low_pp=lo, high_pp=hi, p=stats["mcnemar_exact_p"])
    for prefix, size in (("now", n), ("full", full)):
        flips = round(size * (b + c) / n)
        threshold = mde(size, flips, 28 if prefix == "full" and peer in N11 else family)
        row[f"{prefix}_n"] = size
        row[f"{prefix}_mde_pp"] = threshold
        row[f"{prefix}_powered"] = threshold is not None and abs(delta) >= threshold
    row.update(sources=sources)
    return row


def public(path, manifest, mode, peer=None):
    report = read_json(path)
    if (
        report["tools"] != mode
        or report["temperature"] != 0
        or any(report[k] != manifest[k] for k in ("seed", "protocol", "source_revisions"))
    ):
        raise ValueError(f"Unexpected evaluation protocol in {path}")
    settings = report["settings"]
    if peer not in N03 and not report["complete"]:
        raise ValueError(f"Incomplete run in {path}")
    if (
        peer in N03
        and settings["model"]
        != {
            "qwen3-30b": "Qwen/Qwen3-30B-A3B-Instruct-2507",
            "inkling-2-small": "thinkingmachines/Inkling-2-Small",
            "glm-5.3-flash": "zai-org/GLM-5.3-Flash",
        }[peer]
    ):
        raise ValueError(f"Unexpected API model in {path}")
    if peer in N11 and settings["peer_key"] != peer:
        raise ValueError(f"Wrong peer in {path}")
    if (
        peer is None
        and settings["adapter_sha256"] != "08ff1b309e21a33f94189c03a8be63ac6e7c4966b3e64242af68d3bad0eb9af1"
    ):
        raise ValueError(f"Wrong v7 adapter in {path}")
    return report


def records(report, name, ids, metric="correct"):
    rows = report["items"][name]
    validate_ids(rows, ids, name)
    for row in rows:
        turns = row["turns"]
        if (
            len(turns) != (2 if name == "convfinqa" else 1)
            or any(
                type(t[metric]) is not bool or t["finish_reason"] not in ("stop", "length", "transport_error")
                for t in turns
            )
            or row[metric] is not all(t[metric] for t in turns)
        ):
            raise ValueError(f"Invalid {metric} in {row['id']}")
    return {r["id"]: {**r, metric: r[metric] and all(t["finish_reason"] == "stop" for t in r["turns"])} for r in rows}


def tool_pass(row, item):
    for i, turn in enumerate(row["turns"]):
        gold = finance_gold(item, i)
        target = float(gold["answer"]) if item.benchmark == "tatqa" else gold["value"]
        result = turn.get("calculation", {}).get("output", {}).get("result")
        if turn["finish_reason"] != "stop" or result is None or not _same_value(result, target):
            return False
    return True


def events(rows):
    turns = [t for r in rows for t in r["turns"]]
    return [sum(t["finish_reason"] == reason for t in turns) for reason in ("length", "transport_error")]


def india(args, add):
    gold = args.data / "india-200.jsonl"
    dataset = {r["id"]: r for r in load_india(gold, "india-200")}
    if digest(args.india) != INDIA_SHA:
        raise ValueError("Expected the archived v7 India job 6b1bd82e")
    saved = read_jsonl(args.india)
    scores = validate_tool_rows(saved[:-1], dataset, args.india)
    selected = {i: dataset[i] for i in subset(dataset, "india-200")}
    for peer in N11:
        path = args.n11 / peer / f"india-{peer}.json"
        report = read_json(path)
        if not report["complete"] or report["settings"]["peer_key"] != peer:
            raise ValueError(f"Wrong or incomplete India arm in {path}")
        rows = report["items"]
        right = validate_tool_rows(rows, selected, path)
        if any(t["correct"] and t["truncated"] for r in rows for t in r["log"]):
            raise ValueError(f"Truncated India success in {path}")
        cuts = sum(t["truncated"] for r in rows for t in r["log"])
        base_cuts = sum(t["truncated"] for r in saved[:-1] if r["id"] in selected for t in r["log"])
        add(
            peer,
            "india",
            "strict",
            {i: scores[i] for i in selected},
            right,
            len(dataset),
            [args.india, path, gold],
            [base_cuts, 0, cuts, 0],
            report,
        )


def comparisons(args):
    manifest = read_json(IDS_PATH)
    ids = finance_rerun_ids(manifest)
    ids["bfcl"] = manifest["full"]["bfcl"]
    cache_dir = args.data / "public-eval"
    _, pools, _ = load_finance_items(cache_dir)
    assets = {"finqa": "finqa-test.json", "tatqa": "tatqa-test.json", "convfinqa": "convfinqa.zip"}
    rows, files = [], {}

    def add(peer, lane, metric, left, right, full, paths, counts, report):
        for path in paths:
            if path not in files:
                files[path] = (f"S{len(files) + 1:02}", digest(path))
        refs = " ".join(files[path][0] for path in paths)
        row = comparison(peer, lane, metric, left, right, full, refs, 21)
        row["v7_cuts"], row["v7_errors"], row["peer_cuts"], row["peer_errors"] = counts
        settings = report["settings"]
        if lane == "bfcl":
            row["peer_saved_passed"] = sum(r["correct"] for r in report["items"]["bfcl"])
        row["model"] = settings.get("repo_id") or settings["model"]
        row["revision"] = settings.get("revision", "API")
        row["cap"] = settings["max_new_tokens"]
        row["license"] = settings.get("license", "API-only")
        for i, path in enumerate(paths):
            row[f"file_{i}"] = str(path)
            row[f"sha256_{i}"] = files[path][1]
        rows.append(row)

    for mode, bfcl, peers in (("none", False, N11), ("calculate", False, N11 + N03), ("none", True, N03)):
        names = ["bfcl"] if bfcl else list(assets)
        stem = "bfcl" if bfcl else f"finance-{mode}"
        base_path = args.v7 / f"{stem}-v5.json"
        base = public(base_path, manifest, mode)
        for peer in peers:
            if peer in N11:
                path = args.n11 / peer / f"{stem}-{peer}.json"
            else:
                path = args.n03 / f"{peer}-{'bfcl1390' if bfcl else 'finance628'}.json"
            report = public(path, manifest, mode, peer)
            for name in names:
                lane = name if bfcl else f"{name}-{mode}"
                keys = subset(ids[name], name) if peer in N11 else ids[name]
                base_rows = records(base, name, ids[name])
                peer_rows = records(report, name, keys)
                paths = [base_path, path, IDS_PATH]
                left = {i: base_rows[i]["correct"] for i in keys}
                counts = events(base_rows[i] for i in keys) + events(peer_rows.values())
                add(
                    peer,
                    lane,
                    "strict",
                    left,
                    {i: peer_rows[i]["correct"] for i in keys},
                    len(ids[name]),
                    paths,
                    counts,
                    report,
                )
                if peer in N11:
                    extracted = records(report, name, keys, "extracted_correct")
                    add(
                        peer,
                        lane,
                        "extracted",
                        left,
                        {i: extracted[i]["extracted_correct"] for i in keys},
                        len(ids[name]),
                        paths,
                        counts,
                        report,
                    )
                elif not bfcl:
                    gold = {
                        x.id: x for x in pools[name] if name != "tatqa" or x.row["qa"]["answer_type"] == "arithmetic"
                    }
                    eligible = [i for i in keys if i in gold]
                    if len(eligible) != (105 if name == "tatqa" else len(keys)):
                        raise ValueError(f"Unexpected gold coverage for {name}")
                    arms = (base_rows, peer_rows)
                    scores = [{i: tool_pass(arm[i], gold[i]) for i in eligible} for arm in arms]
                    counts = [v for arm in arms for v in events(arm[i] for i in eligible)]
                    add(peer, lane, "tool", *scores, len(eligible), [*paths, cache_dir / assets[name]], counts, report)
    india(args, add)
    for peer in N11:
        metadata = {(r["model"], r["revision"], r["cap"]) for r in rows if r["peer"] == peer}
        if len(metadata) != 1:
            raise ValueError(f"Inconsistent N11 model settings for {peer}")
    primary = [r for r in rows if r["peer"] in N11 and r["metric"] == "strict"]
    secondary = [r for r in rows if r["metric"] == "extracted" or r["lane"] == "india"]
    api = [r for r in rows if r["peer"] in N03]
    for family, field in ((primary, "holm_strict"), (secondary, "holm_extracted"), (api, "holm_api")):
        if len(family) != 21:
            raise ValueError(f"Incomplete family {field}")
        holm(family, field)
    holm(rows, "holm_all")
    other = {(r["peer"], r["lane"]): r for r in secondary}
    for s in primary:
        e = other[s["peer"], s["lane"]]
        s["supported_win"] = (
            min(s["delta_pp"], e["delta_pp"]) > 0
            and max(s["holm_strict"], e["holm_extracted"], s["holm_all"], e["holm_all"]) <= 0.05
        )
        if s["supported_win"]:
            s["d4"] = "Subset claim supported"
        elif s["full_powered"] and e["full_powered"]:
            s["d4"] = "Could resolve"
        else:
            s["d4"] = "Still below MDE"
    return rows, files


def interval(row, arm):
    return f"{row[arm + '_passed']} [{row[arm + '_low_pct']:.1f}, {row[arm + '_high_pct']:.1f}]"


def planning(row, prefix):
    value = row[prefix + "_mde_pp"]
    if value is None:
        return "unattainable · no"
    return f"{value:.2f} · {'yes' if row[prefix + '_powered'] else 'no'}"


def render(rows, files):
    strict = [r for r in rows if "holm_strict" in r]
    other = {(r["peer"], r["lane"]): r for r in rows if "holm_extracted" in r}
    lines = [
        "# N25 paired peer audit",
        "",
        "## Headline on the saved subsets",
        "",
        "A supported win requires a positive v7 difference under both readings, both 21-test Holm "
        "checks and the joint Holm check across all 60 distinct comparisons at 5%. "
        "India has one score. A dash means no supported win. The claim that v7 beats every peer "
        "on every lane is withdrawn.",
        "",
        "| Peer | Lane | n | v7 | Strict peer | Extracted peer | Strict Holm | Extracted Holm | Supported win | D4 outlook | Sources |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for s in strict:
        e = other[s["peer"], s["lane"]]
        extracted = e["peer_passed"] if s is not e else "same"
        lines.append(
            f"| {s['peer']} | {s['lane']} | {s['n']} | {s['v7_passed']} | {s['peer_passed']} | "
            f"{extracted} | {s['holm_strict']:.5g} | {e['holm_extracted']:.5g} | {'yes' if s['supported_win'] else '—'} | {s['d4']} | {s['sources']} |"
        )
    lines += [
        "",
        "## Reading the estimates",
        "",
        "This audit uses R58’s lane family as 3 N11 peers × 7 protocol lanes. A secondary family replaces "
        "the 18 finance scores with the saved peer-only extractor (70b856c3), which allows percent "
        "conversion. v7 stays strict. Both families include the same three India tests. The exploratory "
        "API family has 12 protocol and 9 tool tests. Joint Holm counts the shared India tests once. "
        "No pooled endpoint was tested. These are single-run item comparisons.",
        "",
        "Counts have marginal Wilson 95% intervals in percent. b/c counts v7-only and peer-only successes. "
        "Δ is v7 minus peer in percentage points with a paired percentile 95% interval from 20,000 "
        "resamples of whole items, seed 33, nearest ranks. Intervals are unadjusted. p is two-sided "
        "exact McNemar. Cuts/errors count truncated turns and transport failures, v7 then peer. "
        "The seed-33 ranking uses the frozen IDs. Every turn must pass for a conversation to pass.",
        "",
        "### Power and D4",
        "",
        "MDE is the gap in points for 80% conditional power at the conservative first Holm step "
        "(0.05/21 now, 0.05/28 for four peers at full size). Given m discordances, invert the exact "
        "two-tailed binomial rejection probability for the v7 win share q, then use 100 m(2q−1)/n. "
        "Full size retains the observed discordance rate rounded to whole pairs. Yes means the observed "
        "absolute gap reaches this planning threshold. Unattainable means even all flips one way cannot "
        "reject at that step. Holm can still reject later. These scenarios assume stable effects and "
        "discordance. They do not predict new outcomes. For comparison, R58’s unadjusted normal "
        "approximation at 20% discordance is 280√(0.2/n) points.",
        "",
        "D4 could extend evidence to full lanes, test the missing generalist control and resolve open "
        "comparisons where the full-size threshold is reached. A supported subset result needs no rerun "
        "for that narrow claim. No N11 BFCL or packed 2,018 result exists here.",
        "",
    ]
    for title, family in (
        ("N11 protocol", "holm_strict"),
        ("N11 peer extraction", "holm_extracted"),
        ("N03 API diagnostics", "holm_api"),
    ):
        lines += [f"## {title}", ""]
        if family == "holm_api":
            for r in rows:
                if "peer_saved_passed" in r and r["peer_saved_passed"] != r["peer_passed"]:
                    lines.append(
                        f"BFCL {r['peer']} saved {r['peer_saved_passed']} passes. Excluding "
                        f"{r['peer_saved_passed'] - r['peer_passed']} truncated successes leaves "
                        f"{r['peer_passed']} passes ({r['sources']})."
                    )
                    lines.append("")
            lines += [
                "These are existing full API traces. D4 does not rerun these models. GLM and Small "
                "include transport failures. Denominators retain every ID. Tool scores compare the saved "
                "final calculation result on each turn to numeric gold at absolute tolerance 1e-5, "
                "without unit or percent conversion. Truncations and transport failures fail the item. TAT uses only arithmetic questions and the displayed "
                "gold magnitude. This diagnostic ignores answer wording and scale labels. It does not "
                "reproduce the higher historical N03 tool totals. No API comparison enters the headline.",
                "",
            ]
        lines += [
            "| Peer | Lane | Score | n | v7 [95%] | Peer [95%] | b/c | Δ [95%] | p | Holm | Joint | "
            "Cuts/errors | MDE · powered | Full n | Full MDE · powered | Sources |",
            "|---|---|---|---:|---|---|---|---|---:|---:|---:|---|---|---:|---|---|",
        ]
        for r in rows:
            if family not in r:
                continue
            lines.append(
                f"| {r['peer']} | {r['lane']} | {r['metric']} | {r['n']} | {interval(r, 'v7')} | "
                f"{interval(r, 'peer')} | {r['b']}/{r['c']} | {r['delta_pp']:+.2f} "
                f"[{r['low_pp']:.2f}, {r['high_pp']:.2f}] | {r['p']:.6g} | {r[family]:.6g} | "
                f"{r['holm_all']:.6g} | {r['v7_cuts']}/{r['v7_errors']} · {r['peer_cuts']}/{r['peer_errors']} | "
                f"{planning(r, 'now')} | {r['full_n']} | {planning(r, 'full')} | {r['sources']} |"
            )
        lines.append("")
    lines += [
        "## Provenance",
        "",
        "Each row lists v7, peer, frozen ID or India gold file and any additional "
        "tool gold asset in order. CSV carries paths, full hashes and unrounded statistics. "
        "India job 6b1bd82e is pinned by hash. Its legacy summary lacks batch size. The ledger records "
        "HF batch 8 versus N11 vLLM batch 64. Comparisons include serving and format differences.",
        "",
    ]
    for peer in N11 + N03:
        r = next(r for r in rows if r["peer"] == peer)
        lines.append(f"- {r['model']} · {r['revision']} · finance cap {r['cap']} tokens · {r['license']}")
    lines += ["", "| ID | File | SHA-256 |", "|---|---|---|"]
    lines.extend(f"| {ref} | `{path}` | `{sha}` |" for path, (ref, sha) in files.items())
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("n11", "v7", "india", "n03", "data", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    rows, files = comparisons(args)
    markdown = render(rows, files)
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "N25-peer-table"
    path.with_suffix(".md").write_text(markdown, encoding="utf-8")
    with path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
