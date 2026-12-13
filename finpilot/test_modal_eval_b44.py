"""Exercise B44 Modal eval staging, sha checks and result upload."""

import contextlib
import hashlib
import importlib
import io
import json
import struct
import sys
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


class EvalB44Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        modal = MagicMock()
        modal.__version__ = "1.7.0"
        modal.is_local.return_value = False
        modal.App.return_value.function.side_effect = lambda **kwargs: lambda function: function
        modal.App.return_value.local_entrypoint.return_value.side_effect = lambda function: function
        with patch.dict(sys.modules, {"modal": modal}):
            cls.worker = importlib.import_module("finpilot.modal_eval_b44")

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.api = MagicMock()
        self.api.download_bucket_files.side_effect = self._download

    def _tar(self, members):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as tar:
            for name, data in members.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        return buffer.getvalue()

    def _download(self, bucket, files, raise_on_missing_files):
        for remote, local in files:
            Path(local).write_bytes(self.blobs[remote])

    def test_stage_checks_every_sha_then_returns_client(self):
        worker = self.worker
        sha = lambda data: worker.hashlib.sha256(data).hexdigest()  # noqa: E731
        archive = self._tar({"finpilot/__init__.py": b""})
        runtime = self._tar({"runtime.tar": self._tar({"venv/bin/python": b"py"})})
        adapter = {"adapter_config.json": b"{}", "adapter_model.safetensors": self._safetensors("layers.0.attn.wk_dv.lora_A.weight")}
        pins = {
            "ARCHIVE": sha(archive), "RUNTIME": sha(runtime), "DATA_SHA": sha(b"corpus"),
            "V7_SHA": {name: sha(data) for name, data in adapter.items()}, "RUNTIME_DIR": self.root / "runtime",
        }
        with patch.multiple(worker, **pins):
            self.blobs = {
                f"code/{sha(archive)}.tar.gz": archive,
                f"code/{sha(runtime)}.tar.gz": runtime,
                f"code/n02-v7-data/{sha(b'corpus')}/continuation.jsonl": b"corpus",
                **{f"{worker.V7_DIR}/{name}": data for name, data in adapter.items()},
            }
            client = worker._stage(self.api, self.root / "work")
        self.assertEqual(client, self.root / "runtime/venv/bin/python")
        self.assertTrue((self.root / "work/repo/finpilot/__init__.py").is_file())
        self.assertTrue((self.root / "work/v7/adapter_model.safetensors").is_file())

    def _safetensors(self, key):
        header = json.dumps({key: {}}).encode()
        return struct.pack("<Q", len(header)) + header

    def test_raw_peft_adapter_is_rejected_before_the_gpu_starts(self):
        weights = self.root / "w.safetensors"
        weights.write_bytes(self._safetensors("model.language_model.layers.0.self_attn.k_proj.linear.lora_A.weight"))
        with self.assertRaisesRegex(ValueError, "not an engine adapter"):
            self.worker._require_engine_names(weights)

    def test_fetch_rejects_wrong_sha(self):
        self.blobs = {"x": b"data"}
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.worker._fetch(self.api, "x", self.root / "x", "0" * 64)

    def test_upload_skips_gen_and_other_suffixes(self):
        (self.root / "v7/gen").mkdir(parents=True)
        for name in ("packed.json", "v7/fresh.jsonl", "v7/gen/raw.json", "weights.bin"):
            (self.root / name).write_text("{}")
        self.worker._upload(self.api, self.root, "run1")
        uploaded = {remote for _, remote in self.api.batch_bucket_files.call_args.kwargs["add"]}
        self.assertEqual(uploaded, {"jobs/run1/results/packed.json", "jobs/run1/results/v7/fresh.jsonl"})

    def test_entrypoint_rejects_bad_mode(self):
        with self.assertRaisesRegex(ValueError, "packed, fresh or departments"):
            self.worker.eval_b44("r1", "india")

    def test_stage_custom_v8_adapter_and_arm_label(self):
        worker = self.worker
        sha = lambda data: worker.hashlib.sha256(data).hexdigest()  # noqa: E731
        archive = self._tar({"finpilot/__init__.py": b""})
        runtime = self._tar({"runtime.tar": self._tar({"venv/bin/python": b"py"})})
        adapter = {"adapter_config.json": b"{}", "adapter_model.safetensors": self._safetensors("layers.0.attn.wk_dv.lora_A.weight")}
        v8_dir = "code/n04-v8-adapters/raw_w/raw_c"
        v8_sha = {name: sha(data) for name, data in adapter.items()}
        pins = {"ARCHIVE": sha(archive), "RUNTIME": sha(runtime), "DATA_SHA": sha(b"corpus"), "RUNTIME_DIR": self.root / "runtime"}
        with patch.multiple(worker, **pins):
            self.blobs = {
                f"code/{sha(archive)}.tar.gz": archive,
                f"code/{sha(runtime)}.tar.gz": runtime,
                f"code/n02-v7-data/{sha(b'corpus')}/continuation.jsonl": b"corpus",
                **{f"{v8_dir}/{name}": data for name, data in adapter.items()},
            }
            arm = worker.modal_app.eval_arm_name("v8-packed", v8_dir, "v7", worker.V7_DIR)
            worker._stage(self.api, self.root / "work", adapter_dir=v8_dir, adapter_sha=v8_sha, arm=arm)
        self.assertEqual(arm, "v8")
        self.assertEqual(worker.modal_app.eval_arm_name("v8-packed", worker.V7_DIR, "v7", worker.V7_DIR), "v7")
        self.assertTrue((self.root / "work/v8/adapter_model.safetensors").is_file())

    def test_entrypoint_selects_v8_or_defaults_to_v7_and_rejects_partial_args(self):
        worker = self.worker
        cfg_sha, w_sha = "a" * 64, "b" * 64
        v8_dir = "code/n04-v8-adapters/raw_w/raw_c"
        spawn = MagicMock()
        run_eval = MagicMock()
        run_eval.with_options.return_value.spawn = spawn
        with (
            patch.object(worker, "run_eval", run_eval),
            patch.object(worker, "_code_commit", return_value="deadbeef"),
            patch.dict("os.environ", {"MODAL_PROFILE": "rishitsharmar89", "HF_TOKEN": "tok"}),
        ):
            worker.eval_b44("v8-packed", "packed", adapter_dir=v8_dir, config_sha=cfg_sha, weights_sha=w_sha)
            worker.eval_b44("n06-v7-packed", "packed")
        first_call, second_call = spawn.call_args_list
        self.assertEqual(
            first_call.args,
            ("v8-packed", "packed", worker.TIMEOUTS["packed"], v8_dir, {"adapter_config.json": cfg_sha, "adapter_model.safetensors": w_sha}),
        )
        self.assertEqual(second_call.args, ("n06-v7-packed", "packed", worker.TIMEOUTS["packed"], worker.V7_DIR, worker.V7_SHA))
        with self.assertRaisesRegex(ValueError, "together"):
            worker.eval_b44("v8-packed", "packed", adapter_dir=v8_dir)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            worker.eval_b44("v8-packed", "packed", adapter_dir=v8_dir, config_sha="bad", weights_sha=w_sha)
        with self.assertRaisesRegex(ValueError, "Invalid bucket adapter path"):
            worker.eval_b44("v8-packed", "packed", adapter_dir="../escape", config_sha=cfg_sha, weights_sha=w_sha)

    def test_stage_departments_skips_archive_and_data_corpus(self):
        worker = self.worker
        sha = lambda data: worker.hashlib.sha256(data).hexdigest()  # noqa: E731
        runtime = self._tar({"runtime.tar": self._tar({"venv/bin/python": b"py"})})
        adapter = {"adapter_config.json": b"{}", "adapter_model.safetensors": self._safetensors("layers.0.attn.wk_dv.lora_A.weight")}
        with patch.multiple(
            worker,
            RUNTIME=sha(runtime),
            V7_SHA={name: sha(data) for name, data in adapter.items()},
            RUNTIME_DIR=self.root / "runtime",
        ):
            self.blobs = {
                f"code/{sha(runtime)}.tar.gz": runtime,
                **{f"{worker.V7_DIR}/{name}": data for name, data in adapter.items()},
            }
            client = worker._stage(self.api, self.root / "work", include_archive=False)
        self.assertEqual(client, self.root / "runtime/venv/bin/python")
        fetched = [remote for call in self.api.download_bucket_files.call_args_list for remote, _ in call.args[1]]
        self.assertNotIn(f"code/{worker.ARCHIVE}.tar.gz", fetched)
        self.assertNotIn(f"code/n02-v7-data/{worker.DATA_SHA}/continuation.jsonl", fetched)
        self.assertTrue((self.root / "work/v7/adapter_model.safetensors").is_file())

    def test_entrypoint_departments_spawns_within_cap_and_supports_custom_adapter(self):
        worker = self.worker
        self.assertLessEqual(worker.TIMEOUTS["departments"], 670)
        cfg_sha, w_sha = "a" * 64, "b" * 64
        v8_dir = "code/n04-v8-adapters/raw_w/raw_c"
        spawn = MagicMock()
        run_eval = MagicMock()
        run_eval.with_options.return_value.spawn = spawn
        with (
            patch.object(worker, "run_eval", run_eval),
            patch.object(worker, "_code_commit", return_value="deadbeef"),
            patch.dict("os.environ", {"MODAL_PROFILE": "rishitsharmar89", "HF_TOKEN": "tok"}),
        ):
            worker.eval_b44("N10-v7-dept-eval", "departments")
            worker.eval_b44("v8-dept", "departments", adapter_dir=v8_dir, config_sha=cfg_sha, weights_sha=w_sha)
        run_eval.with_options.assert_any_call(timeout=670, secrets=[unittest.mock.ANY])
        first_call, second_call = spawn.call_args_list
        self.assertEqual(first_call.args, ("N10-v7-dept-eval", "departments", 670, worker.V7_DIR, worker.V7_SHA))
        self.assertEqual(
            second_call.args,
            ("v8-dept", "departments", 670, v8_dir, {"adapter_config.json": cfg_sha, "adapter_model.safetensors": w_sha}),
        )

    def test_run_departments_uses_workspace_and_checks_sha(self):
        worker = self.worker
        workspace = self.root / "workspace"
        dept_file = workspace / worker.DEPT_DATA
        dept_file.parent.mkdir(parents=True)
        dept_file.write_text('{"id":"d1"}\n', encoding="utf-8")
        mini = self.root / "mini"
        mini.mkdir()
        mini.with_suffix(".revision").write_text(worker.MINI_REVISION, encoding="utf-8")
        local_mini = self.root / "mini-local"
        client = self.root / "runtime/venv/bin/python"
        hf_api = MagicMock()
        hf_api.bucket_info.return_value = SimpleNamespace(private=True)
        stage_mock = MagicMock(return_value=client)
        with (
            patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(HfApi=MagicMock(return_value=hf_api))}),
            patch.multiple(
                worker,
                volume=MagicMock(),
                LOCAL_MINI=local_mini,
                DEPT_SHA=hashlib.sha256(dept_file.read_bytes()).hexdigest(),
                _stage=stage_mock,
                _upload=MagicMock(),
            ),
            patch.multiple(worker.modal_app, MINI=mini, WORKSPACE=workspace),
            patch.object(worker.subprocess, "run") as subproc,
        ):
            worker._run("N10-v7-dept-eval", "departments", 670)
        subproc.assert_called_once()
        cmd = subproc.call_args.args[0]
        kwargs = subproc.call_args.kwargs
        self.assertEqual(cmd[:5], [client, "-", unittest.mock.ANY, unittest.mock.ANY, "v7"])
        self.assertEqual(cmd[5:8], [dept_file, hashlib.sha256(dept_file.read_bytes()).hexdigest(), "240"])
        self.assertEqual(kwargs["input"], worker.DEPARTMENTS)
        self.assertEqual(kwargs["cwd"], workspace)
        self.assertIn(str(workspace), kwargs["env"]["PYTHONPATH"].split(":"))
        self.assertEqual(kwargs["env"]["HF_HUB_OFFLINE"], "1")
        stage_mock.assert_called_once_with(
            hf_api, unittest.mock.ANY, adapter_dir=worker.V7_DIR, adapter_sha=None, arm="v7", include_archive=False
        )

        # Corrupt data file fails before starting vLLM subprocess.
        dept_file.write_text("tampered\n", encoding="utf-8")
        with (
            patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(HfApi=MagicMock(return_value=hf_api))}),
            patch.multiple(
                worker,
                volume=MagicMock(),
                LOCAL_MINI=local_mini,
                _stage=MagicMock(return_value=client),
                _upload=MagicMock(),
            ),
            patch.multiple(worker.modal_app, MINI=mini, WORKSPACE=workspace),
            patch.object(worker.subprocess, "run") as subproc_bad,
            self.assertRaisesRegex(ValueError, "does not match SHA-256"),
        ):
            worker._run("N10-v7-dept-eval", "departments", 670)
        subproc_bad.assert_not_called()

    def test_departments_script_runs_registry_scorer_with_noop_checks(self):
        from finpilot import eval_agent, public_eval, public_eval_vllm, v5_eval_smoke

        repo_root = Path(__file__).resolve().parents[1]
        data_file = repo_root / self.worker.DEPT_DATA
        items = [json.loads(line) for line in data_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(items), 240)
        self.assertEqual(hashlib.sha256(data_file.read_bytes()).hexdigest(), self.worker.DEPT_SHA)
        by_question = {item["turns"][0]["user"]: item for item in items}

        class FakeTokenizer:
            def apply_chat_template(self, messages, *, tools=None, reasoning_effort=None, **_kwargs):
                assert reasoning_effort == "none"
                assert tools is not None
                return {"input_ids": messages}

        adapter_sha = self.worker.V7_SHA["adapter_model.safetensors"]

        def make_generator(mode):
            class FakeVllmGenerator:
                def __init__(self, model, max_model_len, max_new_tokens, deadline, adapter=None):
                    assert model == "/tmp/mini-local"
                    assert max_model_len == public_eval.MAX_MODEL_LEN
                    assert max_new_tokens == eval_agent.MAX_NEW_TOKENS
                    assert deadline > 0
                    self.settings = {
                        "mode": "vllm",
                        "image": public_eval_vllm.VLLM_IMAGE,
                        "model": model,
                        "thinking": "off",
                        "lora_enabled": True,
                        "max_new_tokens": max_new_tokens,
                        "adapter": str(adapter),
                        "adapter_sha256": adapter_sha,
                    }
                    self.max_new_tokens = max_new_tokens
                    self.max_model_len = max_model_len
                    self.tokenizer = FakeTokenizer()

                def _generate(self, messages, capture_raw, request_timeout=90):
                    assert capture_raw is True
                    assert request_timeout == 150
                    if mode == "empty":
                        raw = eval_agent._EOS
                    elif mode == "nonsense":
                        raw = v5_eval_smoke._native_call("not_a_finance_tool", {}) + eval_agent._EOS
                    elif mode == "direct_no_tool":
                        raw = "Based on standard finance rules, here is a general summary without calling any tool." + eval_agent._EOS
                    else:
                        questions = [m["content"] for m in messages if m["role"] == "user"]
                        item = by_question[questions[0]]
                        turn = item["turns"][len(questions) - 1]
                        action = turn.get("expected_action", item.get("kind"))
                        if action == "ask":
                            field = turn["missing_field"]
                            phrase = eval_agent._CLARIFICATION_ALIASES.get(field, (field.replace("_", " "),))[0]
                            raw = f"What is the {phrase}?" + eval_agent._EOS
                        else:
                            raw = v5_eval_smoke._item_gold(item, turn, messages[-1]["role"] == "tool") + eval_agent._EOS
                    return {"raw": raw, "finish_reason": "stop", "usage": None}

            return FakeVllmGenerator

        for mode, expected_passed in (("gold", 240), ("nonsense", 0), ("empty", 0), ("direct_no_tool", 48)):
            with self.subTest(mode=mode):
                out_dir = self.root / f"out-{mode}"
                out_dir.mkdir()
                argv = [
                    "departments",
                    str(out_dir),
                    str(self.root / "v7"),
                    "v7",
                    str(data_file),
                    self.worker.DEPT_SHA,
                    "240",
                    "600",
                ]
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(public_eval_vllm, "VllmGenerator", make_generator(mode)),
                    patch.object(public_eval_vllm, "serve_mini", lambda gen, log: contextlib.nullcontext()),
                ):
                    exec(compile(self.worker.DEPARTMENTS, "<departments>", "exec"), {"__name__": "__main__"})
                report = json.loads((out_dir / "departments-v7.json").read_text(encoding="utf-8"))
                self.assertTrue(report["complete"])
                self.assertEqual(report["batch_size"], public_eval_vllm.VLLM_CONCURRENCY)
                self.assertEqual(report["settings"]["checkpoint"], "v7")
                self.assertEqual(report["settings"]["thinking"], "off")
                self.assertEqual(report["summary"]["n"], 240)
                self.assertEqual(report["summary"]["passed"], expected_passed)
                self.assertEqual(report["summary"]["items_with_error"], 0)
                self.assertEqual(set(report["summary"]["per_department"]), {
                    "accounting", "banking_credit", "corporate_finance",
                    "fixed_income", "investments_portfolio", "personal_tax",
                })
                self.assertEqual(len(report["items"]), 240)


if __name__ == "__main__":
    unittest.main()
