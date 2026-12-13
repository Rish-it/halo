"""Offline tests for the staged SFT dataset and evaluation worker."""

import importlib
import json
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from datasets import load_from_disk


def _import_worker():
    modal = MagicMock(**{"is_local.return_value": False})
    modal.__version__ = "0.0.0"  # modal_app pins this version when it builds the public-eval image at import
    modal.App.return_value.function.side_effect = lambda **_: lambda function: function
    module_name = f"{__package__}.modal_app" if __package__ else "modal_app"
    with patch.dict("sys.modules", {"modal": modal}):
        return importlib.import_module(module_name)


class StagedSFTTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "data").mkdir()
        (self.root / "configs").mkdir()
        self.train = self.root / "data" / "train.jsonl"
        self.test = self.root / "data" / "test.jsonl"
        self.train.write_text('{"prompt": "before", "reasoning_effort": "none"}\n')
        self.test.write_text('{"prompt": "test", "reasoning_effort": "none"}\n')
        self.saved = self.root / "data" / "sft" / "run"
        self.child = Mock()
        self.worker = _import_worker()
        self.enterContext(
            patch.multiple(
                self.worker, ROOT=self.root, WORKSPACE=Path(__file__).resolve().parents[1], subprocess=self.child
            )
        )
        self.enterContext(patch("datasets.config.HF_DATASETS_CACHE", self.root / "cache"))

    def test_refreshes_replaced_source_with_same_metadata(self):
        self.worker._sft("run", "")
        self.assertEqual(load_from_disk(self.saved)["train"][0]["prompt"], "before")
        original = self.train.stat()
        self.train.write_text(self.train.read_text().replace("before", "after!"))
        os.utime(self.train, ns=(original.st_atime_ns, original.st_mtime_ns))
        self.assertEqual(self.train.stat().st_size, original.st_size)
        self.assertEqual(self.train.stat().st_mtime_ns, original.st_mtime_ns)

        self.worker._sft("run", "")

        splits = load_from_disk(self.saved)
        self.assertEqual(splits["train"][0]["prompt"], "after!")
        self.assertEqual(splits["test"][0]["prompt"], "test")
        self.assertEqual(self.child.run.call_count, 2)

    def test_refuses_missing_null_and_non_none_effort(self):
        for row in (
            {"prompt": "missing"},
            {"prompt": "null", "reasoning_effort": None},
            {"prompt": "low", "reasoning_effort": "low"},
        ):
            with self.subTest(row=row):
                self.test.write_text(json.dumps(row) + "\n")
                with self.assertRaisesRegex(ValueError, "test.jsonl must contain reasoning_effort='none'"):
                    self.worker._sft("run", "")

        self.assertFalse(self.saved.exists())
        self.child.run.assert_not_called()


class EvaluationWorkerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "results").mkdir()
        self.worker = _import_worker()

    def test_runner_probe_uses_worker_workspace_when_mount_is_missing(self):
        workspace = self.root / "workspace"
        child = Mock(returncode=1, stdout="")
        with (
            patch.object(self.worker, "WORKSPACE", workspace),
            patch.object(self.worker.subprocess, "run", return_value=child) as run,
        ):
            self.assertFalse(self.worker._supports_eval_runner())
        run.assert_called_once_with(
            [sys.executable, workspace / "finpilot/eval_agent.py", "--help"], capture_output=True, text=True
        )

    def test_host_probe_accepts_explicit_checkout(self):
        workspace = self.root / "checkout"
        child = Mock(returncode=0, stdout="--seed --thinking --batch-size")
        with patch.object(self.worker.subprocess, "run", return_value=child) as run:
            self.assertTrue(self.worker._supports_eval_runner(workspace))
        run.assert_called_once_with(
            [sys.executable, workspace / "finpilot/eval_agent.py", "--help"], capture_output=True, text=True
        )

    def test_default_batch_preserves_historical_output_and_uses_requested_budget(self):
        previous = self.root / "results/base-eval-b9-greedy-off-10.jsonl"
        previous.write_text("previous result\n")
        new_out = previous.with_name("base-eval-b9-greedy-off-10-batch8.jsonl")
        summary = {"items": 10, "item_accuracy": 0.7}

        def run(cmd, *, cwd, check, timeout):
            self.assertEqual(cwd, self.worker.WORKSPACE)
            self.assertTrue(check)
            self.assertEqual(timeout, 598)
            self.assertEqual(cmd[cmd.index("--data") + 1], self.root / "data/eval-b9.jsonl")
            self.assertEqual(cmd[cmd.index("--out") + 1], new_out)
            self.assertEqual(cmd[cmd.index("--batch-size") + 1], "8")
            self.assertEqual(cmd[cmd.index("--thinking") + 1], "off")
            self.assertNotIn("--seed", cmd)
            new_out.write_text(json.dumps({"summary": summary}) + "\n")

        with (
            patch.multiple(self.worker, ROOT=self.root, _job=lambda name: nullcontext(), _require_eval_runner=Mock()),
            patch.object(self.worker, "monotonic", side_effect=[100, 102, 201]),
            patch.object(self.worker.subprocess, "run", side_effect=run) as child,
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(
                self.worker.evaluate(split="eval-b9", limit=10, timeout_seconds=600), summary
            )
            child.assert_called_once()
        self.assertEqual(previous.read_text(), "previous result\n")

    def test_evaluation_refuses_unsupported_budget_before_starting_worker(self):
        with patch.multiple(self.worker, _job=Mock(), _require_eval_runner=Mock()):
            with self.assertRaisesRegex(ValueError, "timeout_seconds"):
                self.worker.evaluate(timeout_seconds=self.worker.EVAL_TIMEOUT)
            with self.assertRaisesRegex(ValueError, "require greedy decoding"):
                self.worker.evaluate(seed=0, batch_size=8)
            self.worker._job.assert_not_called()

    def test_eval_arm_name_keeps_default_for_default_adapter_even_with_v8_run(self):
        default_dir = "code/n02-v7-adapters/raw_w/raw_c"
        self.assertEqual(self.worker.eval_arm_name("v8-packed", default_dir, "v7", default_dir), "v7")
        self.assertEqual(self.worker.eval_arm_name("v8-packed", "code/n04-v8-adapters/w/c", "v7", default_dir), "v8")
        self.assertEqual(self.worker.eval_arm_name("eval-r1", "code/n04-v8-adapters/w/c", "v7", default_dir), "v8")
        self.assertEqual(self.worker.eval_arm_name("v8-packed", "jobs/abc123/checkpoint", "v7", default_dir), "v8")
