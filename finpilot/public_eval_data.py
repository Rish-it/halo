"""Pinned public benchmark inputs and deterministic sample selection."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

SEED = 33
COUNTS = {"finqa": 32, "tatqa": 24, "convfinqa": 16, "bfcl": 32}
FULL_COUNTS = {"finqa": 1147, "tatqa": 1663, "convfinqa": 116, "bfcl": 1390}
BFCL_STRATA = {
    "simple_python": 4,
    "simple_java": 4,
    "simple_javascript": 4,
    "multiple": 4,
    "parallel": 4,
    "parallel_multiple": 4,
    "irrelevance": 8,
}
BFCL_VERSION = "2026.3.23"
RELEASES = {
    "finqa": ("czyssrs/FinQA", "0f16e2867befa6840783e58be38c9efb9229d742"),
    "tatqa": ("NExTplusplus/TAT-QA", "870accc41953dcde885aabeb963d94aabdc0fbc3"),
    "convfinqa": ("czyssrs/ConvFinQA", "cf3eed2d5984960bf06bb8145bcea5e80b0222a6"),
    "bfcl": ("ShishirPatil/gorilla", "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"),
}
# Local names are distinct so all releases can share a single external input directory.
ASSETS = {
    "finqa-test.json": (
        "finqa",
        "dataset/test.json",
        "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc",
    ),
    "finqa_scorer.py": (
        "finqa",
        "code/evaluate/evaluate.py",
        "845cd131cab843eceff256cf6d392978cc470a7da4a80107beb56027fdca5c13",
    ),
    "tatqa-test.json": (
        "tatqa",
        "dataset_raw/tatqa_dataset_test_gold.json",
        "c4d08418359c1d76468dec420ee748a37f48c06b63cb8ec2766f19d5d314b597",
    ),
    "tatqa_metric.py": (
        "tatqa",
        "tatqa_metric.py",
        "2aeeac479f89f8c76300af1cc0e8d098eb86af84bc386b38b6ab4af484a6dea8",
    ),
    "tatqa_utils.py": (
        "tatqa",
        "tatqa_utils.py",
        "a84bb2f960737cf0a53733637a674cc4b20ef030a2be6a4b21dc2c4356f415ec",
    ),
    "convfinqa.zip": (
        "convfinqa",
        "data.zip",
        "d764271fae60d81b62e6d58dfc481807ebc8cfbcd633811241723c4a2101072a",
    ),
    "convfinqa_scorer.py": (
        "convfinqa",
        "code/utils/general_utils.py",
        "bbe88b84ebe7026dc940e1c0e955cf63ac5b1082049e32f2ec1cc29482452b2d",
    ),
}


@dataclass(frozen=True)
class Item:
    benchmark: str
    id: str
    row: dict


def _read_asset(cache, name, download=False):
    benchmark, remote_path, digest = ASSETS[name]
    path = cache / name
    if path.exists():
        data = path.read_bytes()
    elif download:
        repository, revision = RELEASES[benchmark]
        url = f"https://raw.githubusercontent.com/{repository}/{revision}/{remote_path}"
        with urlopen(url, timeout=60) as response:  # noqa: S310 - fixed HTTPS release URLs
            data = response.read()
    else:
        raise FileNotFoundError(f"{path} is missing. Run public_eval prepare first.")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    if download and not path.exists():
        path.write_bytes(data)
    return data


def prepare_finance(cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    for name in ASSETS:
        _read_asset(cache, name, download=True)


def read_scorer(cache: Path, name: str):
    return _read_asset(cache, name)


def select_items(items, category, count):
    by_id = {item.id: item for item in items}
    if len(by_id) != len(items) or len(items) < count:
        raise ValueError(f"{category} has duplicate IDs or fewer than {count} eligible items")
    return sorted(items, key=lambda item: (hashlib.sha256(f"{SEED}:{category}:{item.id}".encode()).digest(), item.id))[
        :count
    ]


def load_finance_items(cache: Path):
    finqa = [Item("finqa", row["id"], row) for row in json.loads(_read_asset(cache, "finqa-test.json"))]
    tatqa = [
        Item(
            "tatqa",
            question["uid"],
            {"table": group["table"]["table"], "paragraphs": group["paragraphs"], "qa": question},
        )
        for group in json.loads(_read_asset(cache, "tatqa-test.json"))
        for question in group["questions"]
    ]
    with ZipFile(io.BytesIO(_read_asset(cache, "convfinqa.zip"))) as archive:
        convfinqa = [Item("convfinqa", row["id"], row) for row in json.loads(archive.read("data/dev.json"))]
        turn_ids = [row["id"] for row in json.loads(archive.read("data/dev_turn.json"))]
    pools = {"finqa": finqa, "tatqa": tatqa, "convfinqa": convfinqa}
    holdout = {name: sorted(item.id for item in pool) for name, pool in pools.items()}
    holdout["convfinqa_turns"] = sorted(turn_ids)
    pools["convfinqa"] = [item for item in convfinqa if len(item.row["annotation"]["dialogue_break"]) == 2]
    sample = {name: select_items(pool, name, COUNTS[name]) for name, pool in pools.items()}
    return sample, pools, holdout
