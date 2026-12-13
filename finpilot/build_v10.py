"""Build a private v10 continuation from pinned v7 replay and eight synthetic error classes.

Run with PYTHONPATH=.:finpilot plus the N12 build_v9 and RL-6 build_rft modules.
The continuation and test contain restricted report tables and are train-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from finpilot import build_rft as rft
from finpilot import build_v7 as v7
from finpilot import build_v9 as v9
from finpilot.public_eval_calculate import _tatqa_answer, score_calculate
from finpilot.public_eval_finance import finance_prompt, load_finance_scorers, score_finance

SEED = 10071
TARGETS = {
    "typed": 108,
    "irrelevance": 72,
    "false_empty": 48,
    "cartesian": 48,
    "calculate_name": 48,
    "scale": 180,
    "span": 72,
    "finqa": 96,
}


def _function(name, description, **params):
    properties = {}
    for field, spec in params.items():
        kind, _, item = spec.partition("/")
        properties[field] = {"type": kind}
        if item:
            properties[field]["items"] = {"type": item}
    return {
        "name": name,
        "description": description,
        "parameters": {"type": "dict", "properties": properties, "required": list(params)},
    }


def typed_calls(rng):
    """Yield signatures, requests, literal arguments and independent native values for checker tests."""
    for _ in range(TARGETS["typed"] // 6):
        run = rng.randrange(10_000, 900_000)
        ids = rng.sample(range(10, 990), rng.randint(2, 5))
        flag = rng.choice([True, False])
        switch = "on" if flag else "off"
        region, tier = rng.choice(("west", "central", "east")), rng.choice(("oak", "ash", "elm"))
        labels = [f"{region}Label{n}" for n in ids]
        rate = rng.randint(11, 98) / 10
        yield (
            _function(
                "ProofDesk.release", "Release a print run with optional notification.", runId="long", notify="boolean"
            ),
            f"Release print run {run} with notifications {switch}.",
            {"runId": f"{run}L", "notify": json.dumps(flag)},
            {"runId": run, "notify": flag},
        )
        yield (
            _function(
                "Stockroom.pullBins",
                "Retrieve bins in order from a section.",
                bins="ArrayList/integer",
                section="String",
            ),
            f"From the {region} section pull bins {', '.join(map(str, ids))}, in that order.",
            {"bins": f"new ArrayList<>(Arrays.asList({', '.join(map(str, ids))}))", "section": region},
            {"bins": ids, "section": region},
        )
        yield (
            _function("Ledger.tagBatch", "Attach attributes to one batch.", batch="long", attributes="HashMap"),
            f"Tag batch {run} with region '{region}' and tier '{tier}'.",
            {
                "batch": f"{run}L",
                "attributes": f'new HashMap<String, String>() {{{{ put("region", "{region}"); put("tier", "{tier}"); }}}}',
            },
            {"batch": run, "attributes": {"region": region, "tier": tier}},
        )
        yield (
            _function(
                "BadgeRack.setLabels", "Install label variables in order.", labels="Array/String", overwrite="boolean"
            ),
            f"Install the label variables {', '.join(labels)}. Set overwrite to {switch}.",
            {"labels": f"new String[]{{{', '.join(labels)}}}", "overwrite": json.dumps(flag)},
            {"labels": labels, "overwrite": flag},
        )
        yield (
            _function("TrackMix.adjust", "Set gain on the listed tracks.", tracks="ArrayList/long", gain="float"),
            f"Give tracks {ids} a gain of {rate}.",
            {"tracks": f"new ArrayList<>(Arrays.asList({', '.join(f'{n}L' for n in ids)}))", "gain": f"{rate}f"},
            {"tracks": ids, "gain": rate},
        )
        yield (
            _function(
                "plotTrialSeries", "Graph readings with a grid option.", samples="array/integer", showGrid="Boolean"
            ),
            f"Plot these readings {ids} with the grid turned {switch}.",
            {"samples": json.dumps(ids), "showGrid": json.dumps(flag)},
            {"samples": ids, "showGrid": flag},
        )


# The same request can be answered or unsupported depending on which operation is registered.
OPERATIONS = (
    ("parcel", "reroute", "trace", "cancel", "Where is parcel {} now?"),
    ("permit", "renew", "inspect", "revoke", "Look up the current status of permit {}."),
    ("invoice", "void", "retrieve", "approve", "Can I see a copy of invoice {}?"),
    ("booking", "cancel", "confirm", "extend", "Please confirm booking {} for me."),
    ("ticket", "close", "reopen", "assign", "Put ticket {} back in the open queue."),
    ("listing", "publish", "archive", "preview", "Move listing {} to the archive."),
)
GRIDS = (
    ("freight_rate", "depot", "route"),
    ("studio_hours", "room", "weekday"),
    ("orchard_yield", "cultivar", "plot"),
    ("fare_index", "zone", "month"),
    ("shelf_stock", "branch", "title"),
    ("transit_delay", "line", "stop"),
)
CALCULATIONS = (
    ("tile_surplus", "spare tiles", "ordered", "laid"),
    ("event_margin", "event margin", "receipts", "expenses"),
    ("tank_headroom", "remaining tank capacity", "capacity", "filled"),
    ("unread_pages", "pages left to read", "pages", "read"),
    ("crate_shortfall", "missing crates", "expected", "received"),
    ("unused_seats", "empty seats", "seats", "occupied"),
)


def bfcl_entries(rng):
    for fn, request, args, _ in typed_calls(rng):
        yield v9.Entry("typed", v7._make_bfcl_row([fn], request, [{fn["name"]: args}], java_js=True))
    for i in range(TARGETS["irrelevance"]):
        noun, first, wanted, other, prompt = OPERATIONS[i % len(OPERATIONS)]
        ref = f"{noun[:2].upper()}-{rng.randrange(10000, 99999)}"
        options = [
            _function(f"{noun}.{op}", f"{op.capitalize()} one {noun} by reference.", reference="string")
            for op in (first, wanted, other)
        ]
        request = (
            prompt.format(ref),
            f"I need to {wanted} {noun} {ref}.",
            f"Could you {wanted} the {noun} with reference {ref}?",
            f"The reference is {ref}. " + prompt.format("with that reference"),
        )[i // len(OPERATIONS) % 4]
        yield v9.Entry("irrelevance", v7._make_bfcl_row([options[0], options[2]], request, []))
        if i < TARGETS["false_empty"]:
            calls = [{options[1]["name"]: {"reference": ref}}]
            choices = [options[1], options[rng.choice((0, 2))]]
            rng.shuffle(choices)
            yield v9.Entry("false_empty", v7._make_bfcl_row(choices, request, calls))
    for i in range(TARGETS["cartesian"]):
        name, a, b = GRIDS[i % len(GRIDS)]
        fn = _function(
            name, f"Return {name.replace('_', ' ')} for a single {a} and {b}.", **{a: "string", b: "string"}
        )
        xs = rng.sample(("Cedar", "Maple", "Iris", "Laurel", "Lime"), rng.randint(2, 3))
        ys = rng.sample(
            {
                "weekday": ["Monday", "Tuesday", "Friday", "Saturday"],
                "month": ["June", "May", "August", "March"],
            }.get(b, [f"B{n}" for n in range(1, 20)]),
            rng.randint(2, 3),
        )
        request = (
            f"For each {a} in {', '.join(xs)}, get the {name.replace('_', ' ')} for every {b} in {', '.join(ys)}."
        )
        calls = [{name: {a: x, b: y}} for x, y in product(xs, ys)]
        yield v9.Entry("cartesian", v7._make_bfcl_row([fn], request, calls))
    for i in range(TARGETS["calculate_name"]):
        stem, quantity, a, b = CALCULATIONS[i % len(CALCULATIONS)]
        name = f"calculate_{stem}"
        fn = _function(name, f"Find {quantity} by subtracting {b} from {a}.", **{a: "integer", b: "integer"})
        y, x = sorted(rng.sample(range(12, 999), 2))
        request = (
            f"Calculate {quantity} given {a} = {x} and {b} = {y}.",
            f"Find {quantity} from these figures ({b} {y}, {a} {x}).",
            f"I need the {quantity}. The figures are {x} ({a}) and {y} ({b}).",
        )[i // len(CALCULATIONS) % 3]
        yield v9.Entry("calculate_name", v7._make_bfcl_row([fn], request, [{name: {a: x, b: y}}]))


METRICS = ("lease income", "freight costs", "deferred revenue", "payroll", "service fees", "export sales")
REGIONS = ("Alpine", "Western", "Northern", "Coastal", "Lake", "Valley", "Central", "Eastern")
ACTIVITIES = ("battery leasing", "freight brokerage", "hotel management", "grain storage", "equipment servicing")


def _report(p, scorers, benchmark, table, note, question, *, spans=None, scale="", program=None, no_tool=False):
    """Execute arithmetic, render the selected eval protocol and check the answer against its pinned scorer."""
    qa = {"question": question, "scale": scale}
    data = {"table": table, "paragraphs": [{"order": 1, "text": note}], "qa": qa}
    item = SimpleNamespace(benchmark=benchmark, row=data)
    user = {"role": "user", "content": p.v5.render_report([note], table, question)}
    turns = []
    reply = {"finish_reason": "stop"}
    if program:
        turns, value = p.v5.calculate_turn(program, {}, "call_0")
        qa.update(answer_type="arithmetic", answer=p.v5.say(value), program=program, exe_ans=value)
        answer = qa["answer"] + p.v5.SCALE_SUFFIX[scale]
        reply["calculation"] = {"arguments": {"program": program}, "output": json.loads(turns[1]["content"])}
    else:
        qa.update(answer_type="span" if len(spans) == 1 else "multi-span", answer=spans)
        answer = "; ".join(spans) + p.v5.SCALE_SUFFIX[scale]
    row = p.v5.report_row([user, *turns, {"role": "assistant", "content": answer}])
    if no_tool:
        if benchmark == "finqa":
            row, golds = v9.finance_none_row(row, benchmark)
            v9.validate_program_row(row, benchmark, golds, scorers[benchmark], program)
            return row
        system, text = finance_prompt(item, 0)
        row["messages"] = [
            {"role": "system", "content": system},
            {"role": "user", "content": text},
            {"role": "assistant", "content": p.v6.scaled_expected(qa)},
        ]
        row["tools"] = []
        verdict = score_finance(item, 0, json.loads(row["messages"][-1]["content"]), scorers[benchmark])
    else:
        if benchmark == "tatqa" and _tatqa_answer(answer)["scale"] != scale:
            raise ValueError(f"Scale lost in {answer!r}")
        verdict = score_calculate(item, 0, {**reply, "reply": answer}, scorers[benchmark])
    if not verdict["correct"]:
        raise ValueError(f"Generated {benchmark} answer failed verification: {qa}")
    return row


def finance_entries(rng, p, scorers):
    for i in range(TARGETS["scale"]):
        scale = ("thousand", "million", "percent")[i % 3]
        metric = rng.choice(METRICS)
        region, other = rng.sample(REGIONS, 2)
        x, y, z, w = rng.sample(range(110, 9800), 4)
        calc = i // 3 % 3 == 0
        program = None
        if scale == "percent" and calc:
            table = [["Division", "Fulfilled", "Orders"], [region, str(min(x, y)), str(max(x, y))]]
            note = "The order book includes all accepted orders."
            q = f"What percentage of orders did the {region} division fulfill?"
            program = f"divide({min(x, y)}, {max(x, y)}), multiply(#0, const_100)"
        else:
            if scale == "percent":
                metric = rng.choice(("renewal rate", "operating margin", "utilization"))
                x, y, z, w = (n / 100 for n in (x, y, z, w))
            unit = "percent" if scale == "percent" else f"{scale} dollars"
            note = f"The schedule presents {metric} by division in {unit}."
            table = [["Division", "Q1", "Q2"], [region, str(x), str(y)], [other, str(z), str(w)]]
            if calc:
                q = f"How much did {metric} change from Q1 to Q2 in {region}?"
                program = f"subtract({y}, {x})"
            else:
                q = f"Give the {region} division's {metric} for Q1 and Q2, in order."
        row = _report(
            p,
            scorers,
            "tatqa",
            table,
            note,
            q,
            spans=[str(x), str(y)],
            scale=scale,
            program=program,
            no_tool=i // 3 % 3 == 1,
        )
        yield v9.Entry("scale", row)

    for i in range(TARGETS["span"]):
        region, other = rng.sample(REGIONS, 2)
        primary, secondary = rng.sample(ACTIVITIES, 2)
        label = f"{region} {rng.choice(('Holdings', 'Partners', 'Group', 'Enterprises'))}"
        table = [["Entity", "Main activity"], [label, primary], [f"{other} Group", secondary]]
        activity = i % 2 == 0
        q = f"What is the main activity of {label}?" if activity else f"Which entity operates in {primary}?"
        row = _report(
            p,
            scorers,
            "tatqa",
            table,
            "The entities below are consolidated subsidiaries.",
            q,
            spans=[primary if activity else label],
        )
        yield v9.Entry("span", row)

    for i in range(TARGETS["finqa"]):
        x, y = rng.sample(range(120, 9200), 2)
        metric = rng.choice(METRICS)
        unit = rng.choice(("thousands", "millions"))
        note = f"Amounts are stated in {unit} of dollars."
        table = [["Item", "2022", "2023"], [metric, str(x), str(y)]]
        if i % 3 == 0:
            q = f"By what percentage did {metric} change in 2023 compared to 2022?"
            program = f"subtract({y}, {x}), divide(#0, {x})"
        elif i % 3 == 1:
            q = f"What is the two-year total for {metric} in {unit} of dollars?"
            program = f"add({x}, {y})"
        else:
            q = f"What was the ratio of 2023 {metric} to 2022 {metric}?"
            program = f"divide({y}, {x})"
        yield v9.Entry("finqa", _report(p, scorers, "finqa", table, note, q, program=program, no_tool=i % 4 == 0))


def shares(rows):
    """Count no-call answers separately from BFCL, which encodes calls as assistant text."""
    bfcl = [r for r in rows if rft.lane(r) == "bfcl"]
    direct = [r for r in rows if rft.lane(r) != "bfcl" and not v9._has_tool_calls(r)]
    groups = {
        "bfcl": bfcl,
        "no_tool_answer": direct,
        "finance_direct": [r for r in direct if rft._turns(r)[0].startswith("Report excerpts:")],
        "finance_no_tools": [r for r in direct if not r["tools"] and rft._turns(r)[0].startswith("Report excerpts:")],
    }
    total = sum(map(rft.chars, rows))
    return {
        name: {"rows": len(group) / len(rows), "content": sum(map(rft.chars, group)) / total}
        for name, group in groups.items()
    }


def validate_mix(rows, baseline, targeted, packed, longest):
    if targeted * 100 > 15 * len(rows):
        raise ValueError("Targeted share exceeds 15%")
    if packed * 13 < 10 * rft.STEPS * rft.GRAD_ACCUM or longest >= 8192:
        raise ValueError(f"Packing outside budget: {packed} sequences, longest row {longest}")
    if any(rft.BANNED in rft._dump(row).lower() for row in rows):
        raise ValueError("Banned phrase in continuation")
    measured = shares(rows)
    for name, metrics in baseline.items():
        for metric, floor in metrics.items():
            if measured[name][metric] < floor:
                raise ValueError(f"{name} {metric} share below v7: {measured[name][metric]} < {floor}")
    return measured


def check_names(rows, held_out):
    """N12 checks native tools. BFCL embeds its declarations in the system text instead."""
    names = set()
    for row in rows:
        if rft.lane(row) == "bfcl":
            functions = json.loads(rft._system(row).split("\nTool declarations:\n", 1)[1])
            names.update(fn["name"] for fn in functions)
    if collisions := names & held_out:
        raise ValueError(f"BFCL function name overlap: {sorted(collisions)}")
    return len(names)


def build(args):
    p = v9._load_pipeline()
    test = p.v6.read_rows(args.v7 / "test.jsonl", rft.V7_TEST_SHA256)
    p.v5.read_pinned(args.candidates / "all_departments.jsonl", v9.DEPARTMENTS_240_SHA256)
    gates = v9.build_gates(SimpleNamespace(**vars(args), b48b=args.v7), p, test)
    _, held_out, _ = p.gen_nocall.bfcl_items(args.bfcl)
    scorers = load_finance_scorers(args.scorers)
    rng = random.Random(SEED)
    targets = [*bfcl_entries(rng), *finance_entries(rng, p, scorers)]
    if Counter(e.slice for e in targets) != TARGETS:
        raise ValueError("Incomplete targeted slice")
    new = [e.row for e in targets]
    clean = set(rft._read(args.gate_clean, rft.GATE_CLEAN_SHA256))
    source = rft._read(args.v7 / "continuation.jsonl", rft.V7_CONTINUATION_SHA256)
    if len({rft._dump(r) for r in new} - set(source)) != len(new):
        raise ValueError("Duplicate target or target already in v7")
    strata = defaultdict(list)
    for line in sorted(source, key=rft._key):
        if line in clean and rft.BANNED not in line.lower():
            row = json.loads(line)
            strata[rft.stratum(row)].append((line, row))
    available = sum(map(len, strata.values()))
    if args.replay_rows is not None and not 0 < args.replay_rows <= available:
        raise ValueError(f"Choose between 1 and {available} gate-clean v7 replay rows")
    selected = rft.pick_replay(
        strata,
        args.replay_rows or available,
        sum(rft.chars(r) for r in new if rft.lane(r) == "bfcl"),
        sum(map(rft.chars, new)),
    )
    replay = [v9.Entry("v7", row) for pairs in selected.values() for _, row in pairs]
    entries = v9.order_entries(targets + replay)
    rows = [e.row for e in entries]
    names = check_names(rows, held_out)
    audited = v9.audit_overlap(entries, gates)
    baseline = shares(list(map(json.loads, source)))
    packed, longest = rft.packed_rows(rows, args.src / "tokenizer")
    measured = validate_mix(rows, baseline, len(new), packed, longest)
    args.out.mkdir(parents=True, exist_ok=True)
    digest = p.v6.write_rows(args.out / "continuation.jsonl", rows)
    frozen = shutil.copyfile(args.v7 / "test.jsonl", args.out / "test.jsonl")
    if hashlib.sha256(frozen.read_bytes()).hexdigest() != rft.V7_TEST_SHA256:
        raise ValueError("Frozen test output differs from v7")
    manifest = {
        "seed": SEED,
        "rows": len(rows),
        "targeted": TARGETS,
        "targeted_share": len(new) / len(rows),
        "target_indices": {name: [i for i, e in enumerate(entries) if e.slice == name] for name in TARGETS},
        "replay": {key: len(value) for key, value in selected.items()},
        "v7_shares": baseline,
        "shares": measured,
        "packed_rows": packed,
        "max_row_tokens": longest,
        "epochs_at_125_steps": rft.STEPS * rft.GRAD_ACCUM / packed,
        "audited": audited,
        "overlap_hits": 0,
        "bfcl_names_checked": names,
        "v7_sha256": rft.V7_CONTINUATION_SHA256,
        "gate_clean_sha256": rft.GATE_CLEAN_SHA256,
        "sha256": {"continuation": digest, "test": rft.V7_TEST_SHA256},
        "sources": {
            "FinPilot": "Own synthetic v10, v7 BFCL, India and B28 replay",
            "FinQA": "MIT",
            "ConvFinQA": "MIT",
            "TAT-QA": "CC-BY-4.0",
            "FinTabNet": "Train only. Do not redistribute report tables or these splits.",
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v7", "gate-clean", "src", "inputs", "bfcl", "candidates", "scorers", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--replay-rows", type=int, help="Default: retain all gate-clean v7 occurrences")
    args = parser.parse_args()
    if (
        args.out.resolve() == args.v7.resolve()
        or (args.out / "continuation.jsonl").resolve() == args.gate_clean.resolve()
    ):
        parser.error("Use a separate v10 output directory")
    build(args)


if __name__ == "__main__":
    main()
