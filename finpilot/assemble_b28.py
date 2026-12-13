"""Assemble the B28 teacher-distilled shard from gen_distill-verified samples.

Gate (fixed before selection): every candidate row must replay byte-exactly through this
checkout's registry (fintools.call_tool over ALL_TOOLS, the B36b registry), pass
verify_distill.verify_sample again (vendored from gen_distill, with the bool fix in
_same; calls, answer numbers, schema, jurisdiction), and show zero held-out overlap:
exact or digit-masked user text, masked 5-gram Jaccard >= 0.3
(hard_india_overlap.LIMIT / build_v5.JACCARD_DROP), or an exact calculator call, against
the pinned India-200 (build_v5.FINPILOT_FILES), the B27 department candidates, B35
hard-India seeds 3501/3502, the B33 public id lists and the B34 test split. Selection
then keeps at most two rows per prompt, DeepSeek-V4-Pro first, then Qwen, then
DeepSeek-V4.1-Flash, with the second row from a different teacher when one survives.

Usage (from the repo root, finpilot on the path):
    python finpilot/assemble_b28.py --inputs b28-inputs --india-eval b28-inputs/india_eval.jsonl
"""

# The CLI reports its counts on stdout.
# ruff: noqa: T201

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from collections import Counter, defaultdict
from pathlib import Path

import fintools
from gen_hard_india import build_items
from hard_india_overlap import LIMIT, shingles, tokens
from hard_india_overlap import call_key as india_call_key
from verify_distill import verify_sample

HERE = Path(__file__).resolve().parent

TEACHER_PRIORITY = {"deepseek_pro": 0, "qwen": 1, "deepseek": 2}
TEACHER_MODEL = {
    "deepseek_pro": {"model": "deepseek-ai/DeepSeek-V4-Pro-0813", "provider": "baseten", "licence": "MIT"},
    "qwen": {"model": "Qwen/Qwen3.8-27B", "provider": "nebius", "licence": "Apache-2.0"},
    "deepseek": {"model": "deepseek-v4-1-flash-1017", "provider": "mistral", "licence": "MIT"},
}
SIGNATURES = {name: inspect.signature(fn) for name, fn in fintools.ALL_TOOLS.items()}
PINNED_INDIA_SHA256 = "84e00f46bb0a8a42d7ffbf7e421955801ea623679b64ad6b612ada746e7b492e"
PINNED_B34_SHA256 = "c5917558b72f161b670517c6cb0262f9e8c1264211a55159e7bd3f099bbfcc1c"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def items_sha256(items) -> str:
    """Sha256 of the canonical JSON lines of generated items (no file on disk)."""
    digest = hashlib.sha256()
    for item in items:
        digest.update(json.dumps(item, ensure_ascii=False, sort_keys=True).encode() + b"\n")
    return digest.hexdigest()


def gen_call_key(name: str, args) -> tuple | None:
    """Exact calculator call with defaults bound, over the whole registry (hard_india
    call_key covers only the nine India tools; this is the same idea for all tools)."""
    if name not in SIGNATURES or not isinstance(args, dict):
        return None
    try:
        bound = SIGNATURES[name].bind(**args)
    except TypeError:
        return None
    bound.apply_defaults()
    return (
        name,
        tuple(
            (k, json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v)
            for k, v in bound.arguments.items()
        ),
    )


def replay_row(row: dict) -> Counter:
    """Byte-exact replay of every tool result through this checkout's registry."""
    counts = Counter()
    declared = {t["function"]["name"] for t in row["tools"]}
    pending = {}
    for msg in row["messages"]:
        for call in msg.get("tool_calls") or []:
            pending[call["id"]] = call["function"]
            counts["calls"] += 1
            if call["function"]["name"] not in declared:
                counts["undeclared_call"] += 1
            if not isinstance(call["function"]["arguments"], dict):
                counts["nondict_args"] += 1
        if msg["role"] != "tool":
            continue
        fn = pending.pop(msg["tool_call_id"])
        counts["tool_results"] += 1
        try:
            candidate = fintools.call_tool(fn["name"], fn["arguments"], tools=fintools.ALL_TOOLS)
        except Exception:  # a call the registry refuses cannot replay
            candidate = None
        counts["bytes_exact"] += candidate == msg["content"]
    counts["pending_left"] = len(pending)
    return counts


def row_passes_replay(row: dict) -> bool:
    if set(row) != {"messages", "tools", "reasoning_effort"} or row.get("reasoning_effort") != "none":
        return False
    c = replay_row(row)
    return c["bytes_exact"] == c["tool_results"] and not c["undeclared_call"] and not c["nondict_args"] and not c["pending_left"]


def user_texts_of(row: dict) -> list[str]:
    return [m["content"] for m in row["messages"] if m["role"] == "user"]


def row_call_keys(row: dict) -> set:
    keys = set()
    for m in row["messages"]:
        for call in m.get("tool_calls") or []:
            fn = call["function"]
            key = gen_call_key(fn["name"], fn["arguments"])
            if key:
                keys.add(key)
            ikey = india_call_key({"name": fn["name"], "arguments": fn["arguments"]})
            if ikey:
                keys.add(("india",) + ikey)
    return keys


def turns_of(item: dict) -> list[str]:
    """User turns of a held-out item, in any of the shapes the held-out files use."""
    if "turns" in item:
        return [t["user"] for t in item["turns"]]
    if "messages" in item:
        return [m["content"] for m in item["messages"] if m["role"] == "user"]
    if "prompt" in item:
        return [item["prompt"]]
    return []


def calls_of(item: dict) -> list[tuple[str, dict]]:
    calls = []
    for turn in item.get("turns") or []:
        for call in turn.get("calls") or ([turn["optional_call"]] if turn.get("optional_call") else []):
            calls.append((call["name"], call["args"]))
        if turn.get("args"):
            name = turn.get("tool") or item.get("tool")
            if name:
                calls.append((name, turn["args"]))
    for m in item.get("messages") or []:
        for call in m.get("tool_calls") or []:
            fn = call["function"]
            calls.append((fn["name"], fn["arguments"] if isinstance(fn["arguments"], dict) else {}))
    return calls


class Corpus:
    """Held-out texts, calls and ids, indexed for exact, masked and 5-gram checks."""

    def __init__(self, name: str):
        self.name = name
        self.tokens, self.shingles = tokens, shingles
        self.exact, self.masked, self.calls, self.ids = set(), set(), set(), set()
        self.grams, self.inverted = [], defaultdict(list)
        self.rows = 0

    def add_item(self, item: dict) -> None:
        self.rows += 1
        if item.get("id") is not None:
            self.ids.add(item["id"])
        texts = turns_of(item)
        variants = texts if len(texts) == 1 else [*texts, " ".join(texts)]
        for text in variants:
            self.exact.add(self.tokens(text))
            key = self.tokens(text, mask=True)
            if key in self.masked:
                continue
            self.masked.add(key)
            grams = self.shingles(key)
            pos = len(self.grams)
            for g in grams:
                self.inverted[g].append(pos)
            self.grams.append(grams)
        for name, args in calls_of(item):
            key = gen_call_key(name, args)
            if key:
                self.calls.add(key)
            ikey = india_call_key({"name": name, "args": args})
            if ikey:
                self.calls.add(("india",) + ikey)

    def add_file(self, path: Path) -> None:
        with path.open() as f:
            for line in f:
                if line.strip():
                    self.add_item(json.loads(line))

    def max_jaccard(self, texts: list[str]) -> float:
        best = 0.0
        variants = texts if len(texts) == 1 else [*texts, " ".join(texts)]
        for text in variants:
            grams = self.shingles(self.tokens(text, mask=True))
            if not grams:
                continue
            shared = Counter(p for g in grams for p in self.inverted.get(g, ()))
            for pos, n in shared.items():
                best = max(best, n / (len(grams) + len(self.grams[pos]) - n))
        return best

    def hit(self, texts: list[str], call_keys: set, item_id: str | None = None) -> str | None:
        if item_id is not None and item_id in self.ids:
            return "shared_id"
        variants = texts if len(texts) == 1 else [*texts, " ".join(texts)]
        if any(self.tokens(t) in self.exact for t in variants):
            return "exact_text"
        if any(self.tokens(t, mask=True) in self.masked for t in variants):
            return "masked_text"
        if call_keys & self.calls:
            return "exact_call"
        if self.max_jaccard(texts) >= LIMIT:
            return "jaccard>=0.3"
        return None


def select(candidates: list[dict]) -> list[dict]:
    """At most two per prompt: best teacher first, second from another teacher if possible.

    Each candidate carries prompt_id, teacher, sample and row. Order inside a teacher is
    by sample index, so the choice is deterministic."""
    by_prompt = defaultdict(list)
    for c in candidates:
        by_prompt[c["prompt_id"]].append(c)
    kept = []
    for prompt_id in sorted(by_prompt):
        pool = sorted(by_prompt[prompt_id], key=lambda c: (TEACHER_PRIORITY[c["teacher"]], c["sample"]))
        first = pool[0]
        kept.append(first)
        rest = [c for c in pool[1:] if c["teacher"] != first["teacher"]] or pool[1:]
        if rest:
            kept.append(rest[0])
    return kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=Path("b28-inputs"))
    ap.add_argument("--out-dir", type=Path, default=Path("finpilot/data/b28"))
    ap.add_argument("--india-eval", type=Path, required=True, help="pinned India-200 file (build_v5.FINPILOT_FILES)")
    ap.add_argument("--b34-test", type=Path, default=None, help="B34 test.jsonl; skipped when absent")
    ap.add_argument("--min-rows", type=int, default=1200)
    args = ap.parse_args()

    prompts = {p["id"]: p for p in map(json.loads, args.inputs.joinpath("prompts.jsonl").open())}
    prompt_sha = sha256(args.inputs / "prompts.jsonl")

    # ---- held-out corpora (built before any selection) ----
    corpora: list[Corpus] = []
    corpus_sha: dict[str, dict] = {}
    india_sha = sha256(args.india_eval)
    if india_sha != PINNED_INDIA_SHA256:
        raise SystemExit(f"India-200 sha256 {india_sha} != pinned {PINNED_INDIA_SHA256}")
    india = Corpus("india-200")
    india.add_file(args.india_eval)
    if india.rows != 200:
        raise SystemExit(f"India-200 must have 200 rows, found {india.rows}")
    corpora.append(india)
    corpus_sha[india.name] = {"sha256": india_sha}

    for seed in (3501, 3502):
        c = Corpus(f"b35-seed-{seed}")
        items = list(build_items(seed))
        for item in items:
            c.add_item(item)
        corpora.append(c)
        corpus_sha[c.name] = {"sha256": items_sha256(items), "sha256_of": f"canonical JSON lines of build_items({seed})"}

    b27 = Corpus("b27-candidates")
    cand_dir = HERE / "candidates"
    b27_files = {}
    for path in sorted(cand_dir.glob("*.jsonl")):
        b27.add_file(path)
        b27_files[path.name] = sha256(path)
    corpora.append(b27)
    corpus_sha[b27.name] = {"files": b27_files}

    if args.b34_test and args.b34_test.exists():
        b34_sha = sha256(args.b34_test)
        if b34_sha != PINNED_B34_SHA256:
            raise SystemExit(f"B34 test sha256 {b34_sha} != pinned {PINNED_B34_SHA256}")
        b34 = Corpus("b34-test")
        b34.add_file(args.b34_test)
        corpora.append(b34)
        corpus_sha[b34.name] = {"sha256": b34_sha}

    public_ids = Corpus("b33-public-ids")
    ids_path = HERE / "data" / "public_eval_ids.json"
    ids_doc = json.loads(ids_path.read_text())
    for group in ("holdout", "sample", "full"):
        for values in ids_doc.get(group, {}).values():
            public_ids.ids.update(values)
    corpora.append(public_ids)
    corpus_sha[public_ids.name] = {"sha256": sha256(ids_path)}

    # ---- candidates: teacher-verified rows only, then replay + re-verify + overlap ----
    files = {
        "deepseek_pro": args.inputs / "fv-deepseek_pro-baseten.jsonl",
        "qwen": args.inputs / "fv-qwen-nebius.jsonl",
        "deepseek": args.inputs / "fv-deepseek-mistral.jsonl",
    }
    reasons = Counter()
    survivors = []
    for teacher, path in files.items():
        for record in map(json.loads, path.open()):
            reasons[f"input:{teacher}"] += 1
            if record["failure"] is not None or not record.get("row"):
                reasons[f"teacher_failure:{teacher}"] += 1
                continue
            row = record["row"]
            if not row_passes_replay(row):
                reasons["replay"] += 1
                continue
            prompt = prompts[record["prompt_id"]]
            messages = row["messages"][1:] if prompt["system"] else row["messages"]
            sample = {"failure": None, "messages": messages}
            rechecked, failure = verify_sample(prompt, sample)
            if failure is not None or rechecked != row:
                reasons[f"reverify:{failure}"] += 1
                continue
            key = (user_texts_of(row), row_call_keys(row), record["prompt_id"])
            hit = next((f"{c.name}:{why}" for c in corpora if (why := c.hit(*key))), None)
            if hit:
                reasons[f"overlap:{hit}"] += 1
                continue
            survivors.append(
                {"prompt_id": record["prompt_id"], "teacher": teacher, "sample": record["sample"], "row": row,
                 "department": record["department"], "kind": record["kind"]}
            )
    reasons["survivors_before_selection"] = len(survivors)

    kept = select(survivors)
    if len(kept) < args.min_rows:
        print(json.dumps({"blocked": True, "kept": len(kept), "min_rows": args.min_rows,
                          "reasons": dict(reasons.most_common())}, indent=1, sort_keys=True))
        raise SystemExit(2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "distill.jsonl"
    with out_path.open("w") as f:
        for c in kept:
            f.write(json.dumps(c["row"], ensure_ascii=False) + "\n")

    manifest = {
        "shard": "finpilot/data/b28/distill.jsonl",
        "rows": len(kept),
        "sha256": sha256(out_path),
        "prompts_file": {"path": "b28-inputs/prompts.jsonl", "sha256": prompt_sha, "rows": len(prompts)},
        "input_files": {t: {"path": p.name, "sha256": sha256(p)} for t, p in files.items()},
        "teachers": TEACHER_MODEL,
        "selection": "at most 2 per prompt; deepseek_pro, then qwen, then deepseek; second row from a "
                     "different teacher when one survives the gate; sample index order inside a teacher",
        "gate": {
            "replay": "byte-exact fintools.call_tool(ALL_TOOLS) on every tool result, this checkout's registry",
            "numbers": "verify_distill.verify_sample (vendored from gen_distill, bool fix in _same) "
                       "re-run per row against prompts.jsonl",
            "overlap_corpora": {
                c.name: {
                    "rows_or_ids": c.rows if c.name != "b33-public-ids" else len(c.ids),
                    **corpus_sha.get(c.name, {}),
                }
                for c in corpora
            },
            "overlap_rule": "0 hits: shared id, exact or digit-masked user text, masked 5-gram "
                            f"Jaccard >= {LIMIT}, or exact calculator call (bound args, whole registry)",
            "india_eval_file": {"path": str(args.india_eval), "sha256": india_sha, "pinned_sha256": PINNED_INDIA_SHA256},
        },
        "counts_per_department": dict(Counter(c["department"] for c in kept)),
        "counts_per_kind": dict(Counter(c["kind"] for c in kept)),
        "counts_per_teacher": dict(Counter(c["teacher"] for c in kept)),
        "rejection_reasons": dict(reasons.most_common()),
        "provenance": [
            {"prompt_id": c["prompt_id"], "teacher": c["teacher"], "sample": c["sample"]} for c in kept
        ],
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: manifest[k] for k in ("rows", "sha256", "counts_per_department",
                                                "counts_per_teacher", "counts_per_kind")}, indent=1))


if __name__ == "__main__":
    main()
