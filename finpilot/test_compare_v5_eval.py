"""Offline checks for the required settings of paired India evals."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from finpilot.compare_v5_eval import TOOL_MAX_NEW_TOKENS, load_india, validate_india_mode


class IndiaEvalModeTests(unittest.TestCase):
    def test_registered_b44_digests_admit_legacy_batch_metadata(self):
        summary = {"seed": None, "thinking": "off", "max_new_tokens": TOOL_MAX_NEW_TOKENS}
        digests = {
            "base": "a2a33381d1dd43897728331deacfcda50f99dc8d58284fd10f0f758fac1be675",
            "v5": "9eeda057a77a2fe08a178a7de877c34efe70fbebed21e9370812f285cd5c24a5",
            "v6": "5834c580a530b5027fd071e32ae0c630ad497c7546c6a2144f47092bebd9943d",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "india.jsonl"
            path.touch()
            for arm, digest in digests.items():
                hasher = Mock()
                hasher.hexdigest.return_value = digest
                with self.subTest(arm=arm), patch("hashlib.file_digest", return_value=hasher):
                    validate_india_mode(summary, path)

    def test_legacy_or_mismatched_mode_refused_before_pairing(self):
        dataset = {"sample": {"tool": "emi", "turns": [{"gold": {"payment": 100}}]}}
        record = {
            "id": "sample",
            "tool": "emi",
            "log": [{"turn": 0, "gold": {"payment": 100}, "correct": True}],
        }
        summary = {
            "items": 1,
            "items_with_error": 0,
            "item_accuracy": 1,
            "seed": None,
            "thinking": "off",
            "max_new_tokens": TOOL_MAX_NEW_TOKENS,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "india.jsonl"
            for settings in ({}, {"batch_size": 1}, {"batch_size": 8, "thinking": "low"}, {"batch_size": 8, "seed": 0}):
                with self.subTest(settings=settings):
                    path.write_text(json.dumps(record) + "\n" + json.dumps({"summary": summary | settings}) + "\n")
                    with self.assertRaisesRegex(ValueError, "rerun with greedy decoding"):
                        load_india(path, dataset)
            path.write_text(json.dumps(record) + "\n" + json.dumps({"summary": summary | {"batch_size": 8}}) + "\n")
            self.assertEqual(load_india(path, dataset)[0], {"sample": True})
