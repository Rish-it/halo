"""Assemble checked FinPilot SFT shards and holdout fingerprints."""

import argparse
import hashlib
import json
import math
import random
from itertools import chain
from pathlib import Path

from datasets import Dataset, DatasetDict, Features, Json, Value
from gen_abstain import build_rows as build_abstention_rows
from gen_abstain import masked_wording, scored_calculations
from gen_data import _calls, validate_sft_row
from gen_us_uk import build_rows as build_country_rows
from jurisdiction import validate_jurisdiction
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.text_rows import tokenize_training_row
from halo.data.turn_markers import resolve_eos_token_ids

INDIA_TRAIN_SHA256 = "1bd1ccee456509f53f24ed3ca78c0b10a05e85de1eeaf6b0d15f4a6accd6f83a"
SFT_TEST_SHA256 = "f86590a271fb22e418621cb0eb108bdb6ad3e011b956d8c8794b31c388c0447e"
INDIA_EVAL_SHA256 = "84e00f46bb0a8a42d7ffbf7e421955801ea623679b64ad6b612ada746e7b492e"
FRESH_SHA256 = "3cbf7c210453adec6f530d78300b00bc23bd1abe15e46546e5b32a21273397c6"
REGRESSION_SHA256 = "daac79336c6fd3b5fa293a0bafbb5c11d6c88ba05a232f55ca9f47fb3b6069d6"
MIN_REPLAY_ROWS = 1500
MAX_ROW_TOKENS = 8192
REPLAY_SEED = 26
ROW_FEATURES = Features({"messages": Json(), "tools": Json(), "reasoning_effort": Value("string")})


def verify_sha256(path, expected):
    """Return the bytes of an input after checking its fingerprint."""
    content = path.read_bytes()
    actual = hashlib.sha256(content).hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: expected sha256 {expected}, got {actual}")
    return content


def select_replay_rows(rows, keep):
    """Take a reproducible subset and preserve the original order."""
    if not MIN_REPLAY_ROWS <= keep <= len(rows):
        raise ValueError(f"Replay rows must be between {MIN_REPLAY_ROWS} and {len(rows)}")
    indices = sorted(random.Random(REPLAY_SEED).sample(range(len(rows)), keep))
    return [rows[index] for index in indices]


def validate_disjoint(rows, holdout):
    """Reject exact or digit-masked user turn overlap with a scored holdout."""
    exact = set(holdout)
    masked = {masked_wording(text) for text in exact}
    for index, row in enumerate(rows, 1):
        for message in row["messages"]:
            if message["role"] == "user":
                text = message["content"]
                if text in exact or masked_wording(text) in masked:
                    raise ValueError(f"Train row {index} repeats a scored holdout prompt")


def user_turns(row):
    """Return the ordered user prompts in one conversation."""
    return tuple(message["content"] for message in row["messages"] if message["role"] == "user")


def assemble(args):
    """Validate the source rows and write the assembled JSONL and its fingerprint."""
    india = [json.loads(line) for line in verify_sha256(args.india, INDIA_TRAIN_SHA256).splitlines()]
    test = [json.loads(line) for line in verify_sha256(args.test, SFT_TEST_SHA256).splitlines()]
    india_eval = verify_sha256(args.india_eval, INDIA_EVAL_SHA256)
    verify_sha256(args.fresh, FRESH_SHA256)
    regression = json.loads(verify_sha256(args.regression, REGRESSION_SHA256))
    holdout = [turn["user"] for line in india_eval.splitlines() for turn in json.loads(line)["turns"]]
    holdout.extend(item["prompt"] for item in regression["items"])
    shards = {}
    for name, expected in (("common-core", 1000), ("money-copy", 200), ("us", 600), ("uk", 400), ("abstention", 500)):
        rows = [json.loads(line) for line in (args.shards / f"{name}.jsonl").read_bytes().splitlines()]
        if len(rows) != expected:
            raise ValueError(f"{name}: expected {expected} rows, got {len(rows)}")
        if name in ("us", "uk") and rows != build_country_rows(name):
            raise ValueError(f"{name} rows differ from the deterministic calculator traces")
        shards[name] = rows
    excluded = frozenset(
        key
        for call in chain(_calls(args.india_eval), _calls(args.fresh))
        for key in scored_calculations(*json.loads(call))
    )
    if shards["abstention"] != build_abstention_rows(exclude_calls=excluded):
        raise ValueError("B25 rows differ from the deterministic abstention, clarification and call traces")
    b25 = shards.pop("abstention")
    shards.update(abstention=b25[:300], clarification=b25[300:400], call=b25[400:])
    sft_test_prompts = {user_turns(row) for row in test}
    for name, rows in shards.items():
        if any(user_turns(row) in sft_test_prompts for row in rows):
            raise ValueError(f"{name} repeats a complete frozen SFT test conversation")
    shards["india-replay"] = select_replay_rows(india, args.india_rows)
    validate_disjoint((row for rows in shards.values() for row in rows), holdout)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    eos_ids = resolve_eos_token_ids(
        tokenizer,
        AutoConfig.from_pretrained(args.tokenizer, local_files_only=True),
        GenerationConfig.from_pretrained(args.tokenizer, local_files_only=True),
    )
    counts = {}
    maxima = {}
    packed_counts = {}
    train_tokens = []
    for name, rows in (*shards.items(), ("test", test)):
        tokenized = []
        for index, row in enumerate(rows, 1):
            try:
                validate_jurisdiction(row)
                if name in ("common-core", "money-copy", "india-replay", "test"):
                    validate_sft_row(row)
                if row["reasoning_effort"] != "none":
                    raise ValueError("Expected reasoning_effort='none'")
                tokens = tokenize_training_row(
                    row,
                    tokenizer,
                    eos_ids,
                    conversation_field="messages",
                    tools_field="tools",
                    reasoning_effort_field="reasoning_effort",
                )
                length = len(tokens["input_ids"])
                if length >= MAX_ROW_TOKENS:
                    raise ValueError(f"{length} tokens exceed the strict row limit")
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{name} row {index}: {exc}") from exc
            tokenized.append(tokens["input_ids"])
        counts[name], maxima[name] = len(rows), max(map(len, tokenized))
        if name == "test":
            packed_counts["test"] = len(
                coordinated_pack(Dataset.from_dict({"input_ids": tokenized}), MAX_ROW_TOKENS, split="test", num_proc=1)
            )
        else:
            train_tokens.extend(tokenized)

    packed_counts["train"] = len(
        coordinated_pack(Dataset.from_dict({"input_ids": train_tokens}), MAX_ROW_TOKENS, num_proc=1)
    )

    train_rows = [row for rows in shards.values() for row in rows]
    dataset = DatasetDict(
        train=Dataset.from_list(train_rows, features=ROW_FEATURES),
        test=Dataset.from_list(test, features=ROW_FEATURES),
    )
    for split, source in (("train", train_rows), ("test", test)):
        if any(actual != expected for actual, expected in zip(dataset[split], source, strict=True)):
            raise ValueError(f"{split} changed on Arrow conversion")

    args.out.mkdir(parents=True)
    train = args.out / "train.jsonl"
    with train.open("x", encoding="utf-8") as output:
        output.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in train_rows)
    dataset.save_to_disk(args.out / "dataset")
    fingerprint = {
        "counts": counts,
        "max_tokens": maxima,
        "packed_rows": packed_counts,
        "steps_per_epoch": math.ceil(packed_counts["train"] / 8),
        "train_sha256": hashlib.sha256(train.read_bytes()).hexdigest(),
        "test_source_sha256": SFT_TEST_SHA256,
        "dataset_sha256": {
            str(path.relative_to(args.out / "dataset")): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((args.out / "dataset").rglob("*"))
            if path.is_file()
        },
    }
    (args.out / "fingerprint.json").write_text(json.dumps(fingerprint, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(fingerprint))  # noqa: T201


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("shards", "india", "test", "india-eval", "fresh", "regression", "tokenizer", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--india-rows", type=int, default=2400)
    assemble(parser.parse_args())
