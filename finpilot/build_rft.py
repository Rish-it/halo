"""Build the RFT continuation set: rl_filter rft.jsonl rows plus a gate-clean, lane-stratified v7 replay (RL-design section 5)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from finpilot.build_v7 import BFCL_JSON_SYSTEM
from finpilot.public_eval_calculate import REPORT_SYSTEM

SEED = 20261212
V7_CONTINUATION_SHA256 = "87cce021968dd38e3f5aca9dca4cc6cf415b574547d33207b8117c32e841193f"
V7_TEST_SHA256 = "c5917558b72f161b670517c6cb0262f9e8c1264211a55159e7bd3f099bbfcc1c"
# N12-v9-data fix1 continuation (overlap_hits 0 over every row, full held-out gate): its v7 rows are the gate-clean replay pool.
GATE_CLEAN_SHA256 = "08b03398dc23566b0a8aef66cbed9ea603d70d8f8c06ad35eef86c88f4de9ee9"
MIN_BFCL_SHARE = 0.28
BANNED = "better for you"
SCALED_JSON_PREFIX = "Read the financial report and give the requested value."
KEYS = {"messages", "tools", "reasoning_effort"}
PROMPTS_SHA256 = (
    "087078fbf205cbe0d6dc4c9888b3d9d72232195bb60c3a785081335de9f63e4c"  # RL-1 prompts1600 (overlap_hits 0)
)
REPLAY_ROWS = (
    3600  # RL-design section 5: ~2,600-2,800 audited replay, raised so 125 steps is ~1 epoch (RL-6 review H1)
)
STEPS, GRAD_ACCUM = 125, 8


def _read(path: Path, digest: str | None = None) -> list[str]:
    data = path.read_bytes()
    if digest and hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path} does not match its pinned sha256")
    return data.decode().splitlines()


def _system(row: dict) -> str:
    return next((m["content"] for m in row["messages"] if m["role"] == "system"), "")


def _turns(row: dict) -> tuple:
    return tuple(m["content"] for m in row["messages"] if m["role"] == "user")


def lane(row: dict) -> str:
    system = _system(row)
    if system.startswith(BFCL_JSON_SYSTEM):
        return "bfcl"
    if system == REPORT_SYSTEM:
        return "finance"
    return "scaled_json" if system.startswith(SCALED_JSON_PREFIX) else "india_dept"


def stratum(row: dict) -> str:
    """Replay stratum: lane, with finance split so 2-turn and no-tool rows keep their v7 share."""
    kind = lane(row)
    if kind != "finance":
        return kind
    if len(_turns(row)) > 1:
        return "convfinqa_2turn"
    return "finance_calc" if any(m.get("tool_calls") for m in row["messages"]) else "fin_1turn_direct"


def chars_with_calls(row: dict) -> int:
    calls = (c["function"] for m in row["messages"] for c in m.get("tool_calls") or [])
    return chars(row) + sum(len(json.dumps(c, ensure_ascii=False)) for c in calls)


def chars(row: dict) -> int:
    """Assistant content characters, the N09 completion-share metric."""
    return sum(len(m.get("content") or "") for m in row["messages"] if m["role"] == "assistant")


def _key(line: str) -> bytes:
    return hashlib.sha256(f"rft:{SEED}:{line}".encode()).digest()


def _dump(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False)


def _quotas(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Largest-remainder proportional quotas, capped by each stratum's size."""
    pool = sum(sizes.values())
    raw = {k: total * v / pool for k, v in sizes.items()}
    quota = {k: min(int(r), sizes[k]) for k, r in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - int(raw[k])), k)):
        if sum(quota.values()) < total and quota[k] < sizes[k]:
            quota[k] += 1
    return quota


def pick_replay(strata: dict[str, list[tuple[str, dict]]], total: int, rft_bfcl: int, rft_all: int) -> dict[str, list]:
    """Proportional by lane; if BFCL content share falls under MIN_BFCL_SHARE, move quota from the largest other lane."""
    quota = _quotas({k: len(v) for k, v in strata.items()}, total)
    prefix = {k: [0] for k in strata}
    for k, rows in strata.items():
        for _, row in rows:
            prefix[k].append(prefix[k][-1] + chars(row))

    def share() -> float:
        total_chars = rft_all + sum(prefix[k][q] for k, q in quota.items())
        return (rft_bfcl + prefix["bfcl"][quota["bfcl"]]) / total_chars

    while share() < MIN_BFCL_SHARE:
        donors = [k for k in quota if k != "bfcl" and quota[k] > 0]
        if quota["bfcl"] >= len(strata["bfcl"]) or not donors:
            raise ValueError(f"BFCL completion share {share():.4f} cannot reach {MIN_BFCL_SHARE}")
        quota[max(donors, key=lambda k: quota[k])] -= 1
        quota["bfcl"] += 1
    return {k: strata[k][: quota[k]] for k in strata}


def packed_rows(rows: list[dict], tokenizer: Path) -> tuple[int, int]:
    """Real-token packed sequence count (Halo coordinated_pack at 8192) and the longest row; needs the Halo image."""
    from datasets import Dataset  # noqa: PLC0415

    from finpilot import build_v6  # noqa: PLC0415
    from halo.data.pipeline.coordinated_map import coordinated_pack  # noqa: PLC0415

    measure = build_v6.row_tokens(tokenizer)
    lengths = [measure(r) for r in rows]
    packed = coordinated_pack(Dataset.from_dict({"input_ids": [[0] * n for n in lengths]}), 8192, num_proc=1)
    return len(packed), max(lengths)


def build(
    filter_dir: Path,
    v7: Path,
    gate_clean: Path,
    prompts: Path,
    out: Path,
    replay_rows: int = REPLAY_ROWS,
    tokenizer: Path | None = None,
) -> dict:
    rft, seen = [], set()
    for line in _read(filter_dir / "rft.jsonl"):
        row = json.loads(line)
        if set(row) != KEYS or row["reasoning_effort"] != "none":
            raise ValueError("rft row differs from the v7 continuation format")
        if BANNED in line.lower() or line in seen:
            continue
        seen.add(line)
        rft.append(row)
    allowed = {
        tuple(json.loads(x)["turns"]) for x in _read(prompts, PROMPTS_SHA256)
    }  # RL-1 pool: held-out gated at build
    if misses := sum(_turns(r) not in allowed for r in rft):
        raise ValueError(f"{misses} rft rows are not RL-1 gated prompts")

    clean = set(_read(gate_clean, GATE_CLEAN_SHA256))
    v7_unique = sorted(set(_read(v7, V7_CONTINUATION_SHA256)), key=_key)
    pool = [x for x in v7_unique if x in clean and BANNED not in x.lower()]
    strata: dict[str, list] = {}
    for line in pool:
        row = json.loads(line)
        strata.setdefault(stratum(row), []).append((line, row))
    rft_bfcl = sum(chars(r) for r in rft if lane(r) == "bfcl")
    replay = pick_replay(strata, min(replay_rows, len(pool)), rft_bfcl, sum(chars(r) for r in rft))

    replay_lines = [line for rows in replay.values() for line, _ in rows]
    if not clean.issuperset(replay_lines):
        raise ValueError("replay row outside the gate-clean set")
    lines = [_dump(r) for r in rft] + replay_lines
    lines.sort(key=_key)
    out.mkdir(parents=True, exist_ok=True)
    (out / "continuation.jsonl").write_text("".join(x + "\n" for x in lines), encoding="utf-8")
    shutil.copyfile(v7.with_name("test.jsonl"), out / "test.jsonl")
    if hashlib.sha256((out / "test.jsonl").read_bytes()).hexdigest() != V7_TEST_SHA256:
        raise ValueError("test.jsonl is not the pinned v7 test file")

    rows = [json.loads(x) for x in lines]
    if hits := sum(BANNED in x.lower() for x in lines):
        raise ValueError(f"{hits} rows contain a banned phrase")
    total_chars = sum(chars(r) for r in rows)
    total_calls = sum(chars_with_calls(r) for r in rows)
    lanes = sorted({lane(r) for r in rows})
    packed = max_tokens = 0
    if tokenizer:
        packed, max_tokens = packed_rows(rows, tokenizer)
    manifest = {
        "rows": len(rows),
        "packed_rows": packed or None,
        "max_row_tokens": max_tokens or None,
        "epochs_at_125_steps": round(STEPS * GRAD_ACCUM / packed, 2) if packed else None,
        "prompts_sha256": PROMPTS_SHA256,
        "rft_rows_by_lane": dict(Counter(lane(r) for r in rft)),
        "replay_rows_by_lane": {k: len(v) for k, v in replay.items()},
        "replay_pool_by_lane": {k: len(v) for k, v in strata.items()},
        "v7_unique_rows": len(v7_unique),
        "v7_rows_excluded_by_full_gate_or_phrase": len(v7_unique) - len(pool),
        "completion_share": {k: round(sum(chars(r) for r in rows if lane(r) == k) / total_chars, 4) for k in lanes},
        "completion_share_with_tool_calls": {
            k: round(sum(chars_with_calls(r) for r in rows if lane(r) == k) / total_calls, 4) for k in lanes
        },
        "gate_provenance_violations": 0,  # rft rows are RL-1 prompts (checked above), replay rows are in the gate-clean file
        "seed": SEED,
        "sha256": {
            "continuation": hashlib.sha256((out / "continuation.jsonl").read_bytes()).hexdigest(),
            "test": V7_TEST_SHA256,
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("filter", "v7", "gate-clean", "prompts", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--replay-rows", type=int, default=REPLAY_ROWS)
    parser.add_argument(
        "--tokenizer", type=Path, help="Inkling-2-Mini tokenizer dir; adds packed_rows (Halo image only)"
    )
    a = parser.parse_args()
    manifest = build(a.filter, a.v7, a.gate_clean, a.prompts, a.out, a.replay_rows, a.tokenizer)
    print(json.dumps(manifest, indent=2, sort_keys=True))  # noqa: T201


if __name__ == "__main__":
    main()
