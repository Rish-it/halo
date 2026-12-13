"""Exercise Modal continuation staging, recipe reuse and artifact publication."""

import importlib
import json
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import numpy as np
import yaml
from safetensors.numpy import save_file


class ContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        modal = MagicMock()
        modal.__version__ = "1.7.0"
        modal.is_local.return_value = False
        modal.App.return_value.function.side_effect = lambda **kwargs: lambda function: function
        modal.App.return_value.local_entrypoint.return_value.side_effect = lambda function: function
        with patch.dict(sys.modules, {"modal": modal}):
            cls.worker = importlib.import_module("finpilot.modal_train_cont")

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.worker.volume.reset_mock()
        self.workspace = Path(__file__).resolve().parents[1]
        self.mini = self.root / "models/Mini"
        self.mini.mkdir(parents=True)
        recipe = yaml.safe_load((self.workspace / self.worker.RECIPE).read_text())
        self.mini.with_suffix(".revision").write_text(recipe["model_revision"])
        for name in ("config.json", "model.safetensors.index.json", "model-00001-of-00001.safetensors"):
            (self.mini / name).write_text("staged")
        (self.root / "results").mkdir()
        self.staged = self.root / "continuation-inputs/smoke"
        (self.staged / "adapter").mkdir(parents=True)
        self.paths = self.worker._input_paths(
            self.staged / "continuation.jsonl", self.staged / "test.jsonl", self.staged / "adapter"
        )
        (self.staged / "continuation.jsonl").write_text("{}\n")
        (self.staged / "test.jsonl").write_text("{}\n")
        (self.staged / "adapter/adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32}))
        save_file({"lora": np.ones((2, 16), dtype=np.float32)}, self.staged / "adapter/adapter_model.safetensors")
        self.enterContext(
            patch.multiple(
                self.worker.modal_app,
                WORKSPACE=self.workspace,
                MINI=self.mini,
                ROOT=self.root,
                _job=lambda _: nullcontext(),
            )
        )
        self.enterContext(patch.object(self.worker, "LOCAL_MINI", self.root / "mini-local"))

    def test_local_preflight_and_detached_submission(self):
        with (
            patch.dict(
                "os.environ", {"MODAL_PROFILE": "rishitsharmar89", "FINPILOT_CONTINUATION_LR": "", "HF_TOKEN": "t"}
            ),
            patch.object(self.worker, "run_continuation") as function,
            patch.object(self.worker, "_code_commit", return_value="abc123"),
        ):
            args = (
                "smoke",
                str(self.paths["continuation.jsonl"]),
                str(self.paths["test.jsonl"]),
                str(self.staged / "adapter"),
                3,
                500,
            )
            with self.assertRaisesRegex(ValueError, "FINPILOT_CONTINUATION_LR"):
                self.worker.continue_sft(*args)
            self.worker.volume.batch_upload.assert_not_called()
            function.with_options.assert_not_called()

            with patch.dict("os.environ", {"FINPILOT_CONTINUATION_LR": "3e-5"}):
                self.worker.continue_sft(*args)
            submit = function.with_options.return_value
            submit.spawn.assert_called_once_with(
                "smoke", 3, ["3e-5"], {name: self.worker._sha256(path) for name, path in self.paths.items()}, 500
            )
            submit.spawn.return_value.get.assert_called_once_with()
            self.worker.continue_sft(*args, continuation_lr="5e-5")
            self.assertEqual(submit.spawn.call_args.args[2], ["5e-5"])
            self.assertEqual(
                self.worker.volume.batch_upload.return_value.__enter__.return_value.put_file.call_count, 8
            )
            submit.spawn.reset_mock()
            self.worker.continue_sft(*args[:4], 125, 4000, continuation_lr="3e-5")
            self.assertEqual(submit.spawn.call_args.args[1], 125)
            for bad in (99, 150):
                with self.assertRaisesRegex(ValueError, "Use 3, 125 or 200 steps"):
                    self.worker.continue_sft(*args[:4], bad, 4000, continuation_lr="3e-5")

    def test_worker_reuses_driver_and_publishes_only_adapter_and_log(self):
        adapter = self.staged / "adapter"
        output = self.root / "results/smoke"

        def train(command, *, cwd, env, stdout, **kwargs):
            self.assertEqual(command[1:4], ["-u", "-m", "finpilot.train_v6"])
            self.assertEqual(command[4:], [self.staged, adapter, cwd, "3", "3e-5"])
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertEqual(self.worker.LOCAL_MINI.resolve(), self.mini)
            effective = yaml.safe_load((cwd / self.worker.RECIPE).read_text())
            expected = yaml.safe_load((self.workspace / self.worker.RECIPE).read_text())
            self.assertEqual(effective, {**expected, "log_decoded_samples": True})
            checkpoint = cwd / "checkpoints/checkpoint-3"
            checkpoint.mkdir(parents=True)
            (checkpoint / "adapter_config.json").write_bytes((adapter / "adapter_config.json").read_bytes())
            (checkpoint / "adapter_model.safetensors").write_bytes(
                (adapter / "adapter_model.safetensors").read_bytes()
            )
            (checkpoint / "trainer_state.json").touch()
            (checkpoint / "rng_state.pth").touch()
            (checkpoint.parent / "log").mkdir()
            for name in ("train_sample.txt", "eval_sample.txt"):
                (checkpoint.parent / "log" / name).write_text("=== Sample 1 ===\n<|message_model|>example")
            stdout.write("step=1 loss=0.046\n")

        digests = {name: self.worker._sha256(path) for name, path in self.paths.items()}
        with (
            patch.object(self.worker.subprocess, "check_output", return_value="137000"),
            patch.object(self.worker.subprocess, "run", side_effect=train),
            patch("huggingface_hub.HfApi") as api,
            patch.object(self.worker, "strip_training_state", wraps=self.worker.strip_training_state) as strip,
        ):
            api.return_value.bucket_info.return_value.private = True
            self.worker._run("smoke", 3, ["3e-5"], digests, 500)
            strip.assert_called_once()
            api.return_value.batch_bucket_files.assert_called_once_with(
                self.worker.BUCKET,
                add=[
                    (output / "checkpoint/adapter_config.json", "jobs/smoke/checkpoint/adapter_config.json"),
                    (
                        output / "checkpoint/adapter_model.safetensors",
                        "jobs/smoke/checkpoint/adapter_model.safetensors",
                    ),
                    (output / "logs/train.log", "jobs/smoke/logs/train.log"),
                ],
            )
        log = (output / "logs/train.log").read_text()
        self.assertIn("step=1 loss=0.046", log)
        sample = output / "logs/train_sample.txt"
        self.assertIn(f"tokenizer_render_sha256 train_sample.txt {self.worker._sha256(sample)}", log)
        self.assertFalse(self.worker.LOCAL_MINI.exists())
        self.assertEqual(sorted(p.name for p in (output / "checkpoint").iterdir()), sorted(self.worker.ADAPTER_FILES))
