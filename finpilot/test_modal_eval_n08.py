"""Exercise the Modal B44 India-200 worker: pairing with HF job 6b1bd82e, single arm only, merge + v5_eval india."""

import importlib
import io
import json
import subprocess
import sys
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch


class EvalN08Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        modal = MagicMock()
        modal.__version__ = "1.7.0"
        modal.is_local.return_value = False
        modal.App.return_value.function.side_effect = lambda **kwargs: lambda function: function
        modal.App.return_value.local_entrypoint.return_value.side_effect = lambda function: function
        with patch.dict(sys.modules, {"modal": modal}):
            cls.worker = importlib.import_module("finpilot.modal_eval_n08")

    def _archive(self) -> bytes:
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            info = tarfile.TarInfo("data/india-200.jsonl")
            info.size = 4
            tar.addfile(info, io.BytesIO(b"data"))
        return buffer.getvalue()

    def test_run_runs_single_arm_merge_and_v5_eval_india_and_uploads(self):
        worker = self.worker
        root = Path(self.enterContext(TemporaryDirectory()))
        sha = lambda data: worker.hashlib.sha256(data).hexdigest()  # noqa: E731
        archive = self._archive()
        adapter = {name: name.encode() for name in worker.V7_SHA}
        blobs = {f"code/{sha(archive)}.tar.gz": archive, **{f"{worker.V7_DIR}/{n}": d for n, d in adapter.items()}}
        mini = root / "models/Inkling-2-Mini"
        mini.mkdir(parents=True)
        (mini / "model-00001-of-00001.safetensors").write_bytes(b"w")
        mini.with_suffix(".revision").write_text(worker.MINI_REVISION)
        api = MagicMock()
        api.download_bucket_files.side_effect = lambda bucket, files, raise_on_missing_files: [
            Path(local).write_bytes(blobs[remote]) for remote, local in files
        ]
        commands = []
        uploaded = {}

        def fake_batch(bucket, add):
            for path, remote in add:
                uploaded[remote] = Path(path).read_text()

        api.batch_bucket_files.side_effect = fake_batch

        def fake_run(command, **kwargs):
            commands.append(command)
            if "finpilot.v5_eval" in command:
                out_dir = Path(command[command.index("--out") + 1])
                (out_dir / "india-v5.jsonl").write_text('{"summary": {"items": 200}}\n')
            return subprocess.CompletedProcess(command, 0)

        pins = {
            "ARCHIVE": sha(archive),
            "DATA_SHA": sha(b"data"),
            "V7_SHA": {n: sha(d) for n, d in adapter.items()},
            "LOCAL_MINI": root / "mini-local",
        }
        disk = MagicMock(free=100 * 2**30)
        with (
            patch.multiple(worker, **pins),
            patch.object(worker.modal_app, "MINI", mini),
            patch.object(worker.modal_app, "vol", MagicMock()),
            patch.object(worker.shutil, "disk_usage", return_value=disk),
            patch("huggingface_hub.HfApi", return_value=api),
            patch.object(worker.subprocess, "run", side_effect=fake_run),
        ):
            worker._run("v8-with-default-adapter", 2350)
        self.assertEqual(len(commands), 2)
        merge_cmd, eval_cmd = commands
        self.assertTrue(merge_cmd[1].endswith("scripts/after_training/merge_peft_adapters.py"))
        self.assertEqual(merge_cmd[merge_cmd.index("--task") + 1], "causal_lm")
        self.assertEqual(merge_cmd[merge_cmd.index("--dtype") + 1], "bfloat16")
        self.assertEqual(merge_cmd[merge_cmd.index("--device_map") + 1], "auto")
        self.assertTrue(merge_cmd[merge_cmd.index("--adapter_dir") + 1].endswith("/v7"))
        self.assertEqual(eval_cmd[1:4], ["-m", "finpilot.v5_eval", "india"])
        self.assertEqual(eval_cmd[eval_cmd.index("--data") + 1], "data")
        self.assertEqual(eval_cmd[eval_cmd.index("--model") + 1], merge_cmd[merge_cmd.index("--output_dir") + 1])
        rows = [json.loads(line) for line in uploaded["jobs/v8-with-default-adapter/results/timings.jsonl"].splitlines()]
        self.assertEqual([r.get("arm") or r["step"] for r in rows], ["v7", "total"])
        self.assertIn("jobs/v8-with-default-adapter/results/v7/india-v5.jsonl", uploaded)
        self.assertIn("jobs/v8-with-default-adapter/results/v7.log", uploaded)
        self.assertTrue((root / "mini-local").is_symlink())

    def test_fetch_rejects_wrong_sha(self):
        api = MagicMock()
        api.download_bucket_files.side_effect = lambda bucket, files, raise_on_missing_files: [
            Path(local).write_bytes(b"x") for _, local in files
        ]
        with TemporaryDirectory() as temp, self.assertRaisesRegex(ValueError, "does not match"):
            self.worker._fetch(api, "x", Path(temp) / "x", "0" * 64)

    def test_run_selects_v8_adapter_single_arm_no_base(self):
        worker = self.worker
        root = Path(self.enterContext(TemporaryDirectory()))
        sha = lambda data: worker.hashlib.sha256(data).hexdigest()  # noqa: E731
        archive = self._archive()
        v8_dir = "jobs/v8-dept-modal/checkpoint"
        adapter = {"adapter_config.json": b"v8cfg", "adapter_model.safetensors": b"v8wts"}
        v8_sha = {n: sha(d) for n, d in adapter.items()}
        blobs = {f"code/{sha(archive)}.tar.gz": archive, **{f"{v8_dir}/{n}": d for n, d in adapter.items()}}
        mini = root / "models/Inkling-2-Mini"
        mini.mkdir(parents=True)
        (mini / "model-00001-of-00001.safetensors").write_bytes(b"w")
        mini.with_suffix(".revision").write_text(worker.MINI_REVISION)
        api = MagicMock()
        api.download_bucket_files.side_effect = lambda bucket, files, raise_on_missing_files: [
            Path(local).write_bytes(blobs[remote]) for remote, local in files
        ]
        commands = []
        uploaded = {}
        api.batch_bucket_files.side_effect = lambda bucket, add: uploaded.update(
            {remote: Path(path).read_text() for path, remote in add}
        )

        def fake_run(command, **kwargs):
            commands.append(command)
            if "finpilot.v5_eval" in command:
                out_dir = Path(command[command.index("--out") + 1])
                (out_dir / "india-v5.jsonl").write_text('{"summary": {"items": 200}}\n')
            return subprocess.CompletedProcess(command, 0)

        pins = {"ARCHIVE": sha(archive), "DATA_SHA": sha(b"data"), "LOCAL_MINI": root / "mini-local"}
        disk = MagicMock(free=100 * 2**30)
        with (
            patch.multiple(worker, **pins),
            patch.object(worker.modal_app, "MINI", mini),
            patch.object(worker.modal_app, "vol", MagicMock()),
            patch.object(worker.shutil, "disk_usage", return_value=disk),
            patch("huggingface_hub.HfApi", return_value=api),
            patch.object(worker.subprocess, "run", side_effect=fake_run),
        ):
            worker._run("v8-india", 2350, adapter_dir=v8_dir, adapter_sha=v8_sha)
        self.assertEqual(len(commands), 2)
        rows = [json.loads(line) for line in uploaded["jobs/v8-india/results/timings.jsonl"].splitlines()]
        self.assertEqual([r.get("arm") or r["step"] for r in rows], ["v8", "total"])
        self.assertTrue(commands[0][commands[0].index("--adapter_dir") + 1].endswith("/v8"))
        self.assertTrue(commands[1][commands[1].index("--out") + 1].endswith("/v8"))
        self.assertIn("jobs/v8-india/results/v8/india-v5.jsonl", uploaded)
        self.assertNotIn("jobs/v8-india/results/base.log", uploaded)

    def test_entrypoint_forwards_v8_and_rejects_partial_args(self):
        worker = self.worker
        cfg_sha, w_sha = "c" * 64, "d" * 64
        v8_dir = "jobs/v8-dept-modal/checkpoint"
        spawn = MagicMock()
        run_eval = MagicMock()
        run_eval.with_options.return_value.spawn = spawn
        with (
            patch.object(worker, "run_eval", run_eval),
            patch.object(worker, "_code_commit", return_value="deadbeef"),
            patch.dict("os.environ", {"MODAL_PROFILE": "rishitsharmar89", "HF_TOKEN": "tok"}),
        ):
            worker.eval_n08("v8-india", adapter_dir=v8_dir, config_sha=cfg_sha, weights_sha=w_sha)
            worker.eval_n08("b44-v7-india")
        first_call, second_call = spawn.call_args_list
        self.assertEqual(
            first_call.args,
            ("v8-india", worker.TIMEOUT, v8_dir, {"adapter_config.json": cfg_sha, "adapter_model.safetensors": w_sha}),
        )
        self.assertEqual(second_call.args, ("b44-v7-india", worker.TIMEOUT, worker.V7_DIR, worker.V7_SHA))
        with self.assertRaisesRegex(ValueError, "together"):
            worker.eval_n08("v8-india", adapter_dir=v8_dir)
