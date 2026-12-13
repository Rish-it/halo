"""CPU tests for FinPilot SFT v7 data builder, completion masking, and continuation schedule."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

import yaml

from finpilot import build_v7 as b7
from finpilot.public_eval import _bfcl_prediction
from finpilot.public_eval_calculate import _answer_text, _numeric_answer
from finpilot.recipe_pin import validate_pinned_recipe
from finpilot.train_v6 import build_v6_recipe

REPO = Path(__file__).resolve().parents[1]


def _calc_row(result, reply):
    return {
        "messages": [
            {"role": "system", "content": b7.REPORT_SYSTEM},
            {"role": "user", "content": "Report excerpts:\nx\nTable:\ny\n\nQuestion: what was the change in percent?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {"name": "calculate", "arguments": {"program": "subtract(5, 3)"}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_0", "name": "calculate", "content": json.dumps({"result": result})},
            {"role": "assistant", "content": reply},
        ],
        "tools": [],
        "reasoning_effort": "none",
    }


def _wrap_ast_gold(args: dict) -> dict:
    """Wrap raw Python typed gold args in bfcl-eval's possible_answer list format (never calling type converters)."""
    wrapped = {}
    for pname, pval in args.items():
        if isinstance(pval, dict):
            wrapped[pname] = [{k: [v] for k, v in pval.items()}]
        else:
            wrapped[pname] = [pval]
    return wrapped


class CleanPercentagePointsTests(unittest.TestCase):
    def test_rewrites_percentage_points_to_parseable_number(self):
        for res, reply, expected in (
            (-2.4, "The answer is -2.4 percentage points.", "The answer is -2.4."),
            (144357.0, "The answer is 144357 percentage points.", "The answer is 144357."),
            (0.75, "The answer is 0.75 percentage points.", "The answer is 0.75."),
        ):
            with self.subTest(res=res):
                row = _calc_row(res, reply)
                self.assertEqual(b7.clean_calculate_percentage_points(row), 1)
                final = row["messages"][-1]["content"]
                self.assertEqual(final, expected)
                val, pct = _numeric_answer(_answer_text(final))
                self.assertFalse(pct)
                self.assertAlmostEqual(val, res, places=5)
                # Idempotent second pass
                self.assertEqual(b7.clean_calculate_percentage_points(row), 0)

    def test_valid_bare_and_decimal_rows_unchanged(self):
        for res, reply in (
            (0.16958, "As a decimal ratio, the answer is 0.16958."),
            (-4.0, "The answer is -4."),
            ("yes", "Yes."),
        ):
            row = _calc_row(res, reply)
            self.assertEqual(b7.clean_calculate_percentage_points(row), 0)
            self.assertEqual(row["messages"][-1]["content"], reply)

    def test_rejects_unparseable_or_mismatched_calculate_reply(self):
        with self.assertRaisesRegex(ValueError, "does not parse"):
            b7.clean_calculate_percentage_points(_calc_row(21.7, "The answer is 21.7 million."))
        with self.assertRaisesRegex(ValueError, "disagrees with tool result"):
            b7.clean_calculate_percentage_points(_calc_row(0.15, "The answer is 15."))


class SyntheticBfclV7Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generated, cls.java_js_gold = b7.generate_bfcl_v7_rows_with_gold(seed=b7.SEED)

    def test_exact_counts_uniqueness_schema_coverage_and_determinism(self):
        self.assertEqual(len(self.generated["bfcl_v7_parallel"]), 600)
        self.assertEqual(len(self.generated["bfcl_v7_single_multiple"]), 400)
        self.assertEqual(len(self.generated["bfcl_v7_java_js"]), 300)
        self.assertEqual(len(self.generated["bfcl_v7_abstention"]), 300)
        self.assertEqual(len(self.java_js_gold), 300)

        # Zero duplicate synthetic rows across all 1,600 rows
        all_rows = [row for pairs in self.generated.values() for _, row in pairs]
        self.assertEqual(len({b7._canonical_row(r) for r in all_rows}), 1600)
        self.assertEqual(len({(r["messages"][1]["content"], r["messages"][-1]["content"]) for r in all_rows}), 1600)

        # Widen Java (>=8 schemas, all 10 types) & JS (>=6 schemas, all 7 pinned types)
        self.assertGreaterEqual(len(b7.JAVA_TOOLS), 8)
        self.assertGreaterEqual(len(b7.JS_TOOLS), 6)
        self.assertEqual(
            set(b7._java_types_covered()),
            {"Array", "ArrayList", "HashMap", "String", "any", "boolean", "double", "float", "integer", "long"},
        )
        self.assertEqual(
            set(b7._js_types_covered()),
            {"Boolean", "String", "any", "array", "dict", "float", "integer"},
        )

        # Determinism
        again_rows, again_gold = b7.generate_bfcl_v7_rows_with_gold(seed=b7.SEED)
        self.assertEqual(self.generated, again_rows)
        self.assertEqual(self.java_js_gold, again_gold)

    def test_abstention_is_pure_irrelevance_not_missing_required_arg(self):
        banned_missing_arg_phrases = (
            "for my pallet",
            "sometime next month",
            "without specifying a window",
            "for my team on",
            "as soon as the shift ends",
        )
        for key, row in self.generated["bfcl_v7_abstention"]:
            user_txt = row["messages"][1]["content"].lower()
            for phrase in banned_missing_arg_phrases:
                self.assertNotIn(phrase, user_txt, f"{key} uses dropped missing-arg phrasing: {phrase!r}")

    def test_sample_deterministic_enforces_max_repeats_cap(self):
        dup_row = {"messages": [{"role": "user", "content": "same"}], "tools": [], "reasoning_effort": "none"}
        items = [(f"dup_{i}", dict(dup_row)) for i in range(7)] + [
            (
                f"uniq_{i}",
                {"messages": [{"role": "user", "content": f"u{i}"}], "tools": [], "reasoning_effort": "none"},
            )
            for i in range(6)
        ]
        picked = b7._sample_deterministic(items, 8, "cap_test", max_repeats=4)
        self.assertEqual(len(picked), 8)
        dup_count = sum(1 for _, r in picked if r == dup_row)
        self.assertLessEqual(dup_count, 4)

    def test_every_row_round_trips_bfcl_parser_with_zero_format_bugs(self):
        for group, pairs in self.generated.items():
            for key, row in pairs:
                self.assertEqual(row["tools"], [], key)
                self.assertEqual(row["reasoning_effort"], "none", key)
                reply = row["messages"][-1]["content"]
                self.assertNotIn("<|content_invoke_tool_json|>", reply, key)
                self.assertNotIn('"argument":', reply, key)
                parsed = _bfcl_prediction({"finish_reason": "stop", "reply": reply})
                self.assertIsInstance(parsed, list, key)
                if group == "bfcl_v7_abstention":
                    self.assertEqual(reply, "[]", key)
                    self.assertEqual(parsed, [], key)
                elif group == "bfcl_v7_parallel":
                    self.assertGreaterEqual(len(parsed), 2, key)
                else:
                    self.assertEqual(len(parsed), 1, key)
                if group == "bfcl_v7_java_js":
                    self.assertIn(b7.BFCL_JAVA_JS_SUFFIX, row["messages"][0]["content"], key)
                    # Every Java/JS argument value must be a JSON string without double-wrapping quotes
                    ((_, args),) = parsed[0].items()
                    for k, val in args.items():
                        self.assertIsInstance(val, str, f"{key}.{k}")
                        self.assertFalse(
                            len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'),
                            f"{key}.{k}={val!r} has extra inner quotes",
                        )

    def test_java_js_and_python_rows_pass_bfcl_ast_checker_with_independent_gold(self):
        try:
            from bfcl_eval.constants.enums import Language  # noqa: PLC0415
            from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker  # noqa: PLC0415
        except ImportError:
            self.skipTest("bfcl-eval not installed in this Python")

        # 1. Verify ALL 300 Java/JS rows against INDEPENDENT typed gold (raw Python int/float/bool/str/list/dict).
        checked_java_js = 0
        for key, row in self.generated["bfcl_v7_java_js"]:
            sys_txt = row["messages"][0]["content"]
            funcs = json.loads(sys_txt.split("Tool declarations:\n", 1)[1])
            pred = json.loads(row["messages"][-1]["content"])
            gold_entry = self.java_js_gold[key]
            ((fname, raw_gold_args),) = gold_entry.items()
            lang = Language.JAVA if key.startswith("bfcl_v7_java_") else Language.JAVASCRIPT
            cat = "simple_java" if lang == Language.JAVA else "simple_javascript"
            res = ast_checker(
                funcs, pred, [{fname: _wrap_ast_gold(raw_gold_args)}], lang, cat, "gorilla-openfunctions-v2"
            )
            self.assertTrue(res["valid"], f"{key}: {res}")
            checked_java_js += 1
        self.assertEqual(checked_java_js, 300)

        # 2. Verify ALL 1,000 Python BFCL rows against official ast_checker.
        checked_py = 0
        for group in ("bfcl_v7_parallel", "bfcl_v7_single_multiple"):
            for key, row in self.generated[group]:
                sys_txt = row["messages"][0]["content"]
                funcs = json.loads(sys_txt.split("Tool declarations:\n", 1)[1])
                pred = json.loads(row["messages"][-1]["content"])
                gt = [{fn: _wrap_ast_gold(a)} for call in pred for fn, a in call.items()]
                if group == "bfcl_v7_parallel":
                    cat = "parallel_multiple" if len({next(iter(c)) for c in pred}) > 1 else "parallel"
                else:
                    cat = "multiple" if len(funcs) > 1 else "simple_python"
                res = ast_checker(funcs, pred, gt, Language.PYTHON, cat, "gorilla-openfunctions-v2")
                self.assertTrue(res["valid"], f"{key}: {res}")
                checked_py += 1
        self.assertEqual(checked_py, 1000)

    def test_negative_java_literal_suffix_regression(self):
        try:
            from bfcl_eval.constants.enums import Language  # noqa: PLC0415
            from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker  # noqa: PLC0415
        except ImportError:
            self.skipTest("bfcl-eval not installed in this Python")

        fn = [
            {
                "name": "Demo.measure",
                "description": "Measure numeric Java suffixes.",
                "parameters": {
                    "type": "dict",
                    "properties": {
                        "weight": {"type": "float", "description": "Weight"},
                        "count": {"type": "long", "description": "Count"},
                        "ratio": {"type": "double", "description": "Ratio"},
                    },
                    "required": ["weight", "count", "ratio"],
                },
            }
        ]
        gt = [{"Demo.measure": {"weight": [52.7], "count": [42], "ratio": [1.25]}}]

        # Valid suffixes pass
        ok = ast_checker(
            fn,
            [{"Demo.measure": {"weight": "52.7f", "count": "42L", "ratio": "1.25"}}],
            gt,
            Language.JAVA,
            "simple_java",
            "gorilla-openfunctions-v2",
        )
        self.assertTrue(ok["valid"], ok)

        # Suffix-less float FAILS
        bad_float = ast_checker(
            fn,
            [{"Demo.measure": {"weight": "52.7", "count": "42L", "ratio": "1.25"}}],
            gt,
            Language.JAVA,
            "simple_java",
            "gorilla-openfunctions-v2",
        )
        self.assertFalse(bad_float["valid"])
        self.assertEqual(bad_float["error_type"], "type_error:simple")

        # Suffix-less long FAILS
        bad_long = ast_checker(
            fn,
            [{"Demo.measure": {"weight": "52.7f", "count": "42", "ratio": "1.25"}}],
            gt,
            Language.JAVA,
            "simple_java",
            "gorilla-openfunctions-v2",
        )
        self.assertFalse(bad_long["valid"])
        self.assertEqual(bad_long["error_type"], "type_error:simple")

        # Suffixed double FAILS (java_type_converter requires plain decimal for double)
        bad_double = ast_checker(
            fn,
            [{"Demo.measure": {"weight": "52.7f", "count": "42L", "ratio": "1.25d"}}],
            gt,
            Language.JAVA,
            "simple_java",
            "gorilla-openfunctions-v2",
        )
        self.assertFalse(bad_double["valid"])
        self.assertEqual(bad_double["error_type"], "type_error:simple")


class CompletionMaskTests(unittest.TestCase):
    def test_assistant_only_completion_mask_on_v7_rows(self):
        try:
            import torch  # noqa: PLC0415

            from halo.data.completion_spans import (  # noqa: PLC0415
                PACKED_SPAN_POLICY,
                SpanBounds,
                mask_batch_to_completion_spans,
                resolve_span_bounds,
            )
            from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template  # noqa: PLC0415
            from halo.kernels.logprobs import LABEL_IGNORE_INDEX  # noqa: PLC0415
        except ImportError:
            self.skipTest("torch/halo not installed in this Python")

        recipe = yaml.safe_load((REPO / "finpilot" / "sft-v5.yaml").read_text(encoding="utf-8"))
        template = recipe["assistant_message_template"]
        self.assertEqual(template, "<|message_model|>")

        # 1. Offline deterministic check of Halo's exact span masker on a multi-turn conversation:
        #    [SYS ... END] [USER ... END] [MODEL call ... END EOS] [TOOL ... END] [MODEL final ... END EOS]
        SYS, USER, MODEL, TOOL, END, EOS = 1001, 1002, 1003, 1004, 1005, 1006
        seq = [
            SYS,
            10,
            11,
            END,
            USER,
            20,
            21,
            22,
            END,
            MODEL,
            30,
            31,
            END,
            EOS,
            TOOL,
            40,
            41,
            END,
            MODEL,
            50,
            51,
            52,
            END,
            EOS,
        ]
        t_ids = torch.tensor([seq], dtype=torch.long)
        batch = mask_batch_to_completion_spans(
            {"input_ids": t_ids, "labels": t_ids.clone()},
            [MODEL],
            frozenset({EOS}),
            train_on_last_assistant_only=False,
            response_prompt_template=template,
            tokenizer=None,
            span_policy=PACKED_SPAN_POLICY,
            span_bounds=SpanBounds(),
        )
        labels = batch["labels"][0].tolist()
        # System (0..3), User (4..8), and Tool (14..17) MUST all be masked -100; Assistant turns (9..13, 18..23) unmasked.
        for idx in (*range(0, 9), *range(14, 18)):
            self.assertEqual(labels[idx], LABEL_IGNORE_INDEX, f"non-assistant token at {idx} was not masked")
        for idx in (*range(9, 14), *range(18, 24)):
            self.assertEqual(labels[idx], seq[idx], f"assistant token at {idx} was unexpectedly masked")

        # 2. If the local Inkling-2-Mini tokenizer is available, verify real apply_chat_template + masking on v7 rows.
        tok_candidates = [
            Path(os.environ["FINPILOT_TOKENIZER_DIR"]) if "FINPILOT_TOKENIZER_DIR" in os.environ else None,
            Path("/private/tmp/b48b-x86.qtyHCe/v6inputs/src/tokenizer"),
        ]
        tok_dir = next((p for p in tok_candidates if p is not None and p.is_dir()), None)
        if tok_dir is None:
            return
        from transformers import AutoTokenizer  # noqa: PLC0415

        tok = AutoTokenizer.from_pretrained(tok_dir)
        resp_ids = tokenize_response_template(template, tok)
        eos_ids = resolve_eos_token_ids(tok)
        bounds = resolve_span_bounds(tok, template, eos_ids)
        rows_by_group = b7.generate_bfcl_v7_rows(seed=b7.SEED)
        sample_rows = [
            rows_by_group["bfcl_v7_parallel"][0][1],
            rows_by_group["bfcl_v7_single_multiple"][0][1],
            rows_by_group["bfcl_v7_java_js"][0][1],
            rows_by_group["bfcl_v7_abstention"][0][1],
            _calc_row(2.0, "The answer is 2."),
        ]
        for idx, row in enumerate(sample_rows):
            rendered = tok.apply_chat_template(row["messages"], tools=row["tools"] or None, tokenize=False)
            ids = tok.encode(rendered, add_special_tokens=False)
            t = torch.tensor([ids], dtype=torch.long)
            masked = mask_batch_to_completion_spans(
                {"input_ids": t, "labels": t.clone()},
                resp_ids,
                eos_ids,
                train_on_last_assistant_only=False,
                response_prompt_template=template,
                tokenizer=tok,
                span_policy=PACKED_SPAN_POLICY,
                span_bounds=bounds,
            )["labels"][0].tolist()
            unmasked_ids = [tid for tid, lab in zip(ids, masked, strict=True) if lab != LABEL_IGNORE_INDEX]
            masked_ids = [tid for tid, lab in zip(ids, masked, strict=True) if lab == LABEL_IGNORE_INDEX]
            self.assertTrue(unmasked_ids, f"row {idx}: no unmasked assistant tokens")
            self.assertTrue(masked_ids, f"row {idx}: no masked prompt tokens")
            unmasked_text = tok.decode(unmasked_ids, skip_special_tokens=False)
            self.assertNotIn("<|message_system|>", unmasked_text, f"row {idx}: system leaked into labels")
            self.assertNotIn("<|message_user|>", unmasked_text, f"row {idx}: user leaked into labels")
            self.assertNotIn("<|message_tool|>", unmasked_text, f"row {idx}: tool leaked into labels")
            self.assertIn(row["messages"][-1]["content"], unmasked_text, f"row {idx}: assistant reply missing")


class ContinuationScheduleTests(unittest.TestCase):
    def test_hf_train_v6_step_and_lr_guards_without_leaking_tmp(self):
        script = str(REPO / "finpilot" / "hf_train_v6.sh")
        result = subprocess.run(["bash", "-n", script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            base_env = {k: v for k, v in os.environ.items() if k != "FINPILOT_CONTINUATION_LR"}
            base_env["TMPDIR"] = tmp

            # Missing LR fails specifically on FINPILOT_CONTINUATION_LR
            r_no_lr = subprocess.run(
                ["bash", script, "a", "b", "c", "d", "e", "f", "g", "h", "150"],
                capture_output=True,
                text=True,
                env=base_env,
            )
            self.assertNotEqual(r_no_lr.returncode, 0)
            self.assertIn("FINPILOT_CONTINUATION_LR", r_no_lr.stderr)

            # Disallowed step count (99) fails specifically at step guard
            r_bad_step = subprocess.run(
                ["bash", script, "a", "b", "c", "d", "e", "f", "g", "h", "99"],
                capture_output=True,
                text=True,
                env={**base_env, "FINPILOT_CONTINUATION_LR": "3e-5"},
            )
            self.assertNotEqual(r_bad_step.returncode, 0)
            self.assertIn("steps must be 3, 125, 150, or 200, got 99", r_bad_step.stderr)

            # Allowed step counts (3, 125, 150, 200) pass LR + step guards and reach sha256 validation
            for ok_steps in ("3", "125", "150", "200"):
                with self.subTest(steps=ok_steps):
                    r_ok = subprocess.run(
                        ["bash", script, "a", "b", "c", "d", "e", "f", "g", "h", ok_steps],
                        capture_output=True,
                        text=True,
                        env={**base_env, "FINPILOT_CONTINUATION_LR": "3e-5"},
                    )
                    self.assertNotEqual(r_ok.returncode, 0)
                    self.assertIn("Invalid sha256: b", r_ok.stderr)
                    self.assertNotIn("steps must be", r_ok.stderr)

            # No leaked finpilot-v6.* scratch dirs from validation failures
            self.assertEqual(list(Path(tmp).glob("finpilot-v6.*")), [])

    def test_hf_train_v6_uploads_intermediates_and_samples_on_any_exit(self):
        script_text = (REPO / "finpilot" / "hf_train_v6.sh").read_text(encoding="utf-8")
        match = re.search(
            r"python - \"\$scratch\" \"\$steps\" \"\$status\" <<'PY' \|\| exit 1\n(.*?)\nPY", script_text, re.S
        )
        self.assertIsNotNone(match, "Could not locate upload Python block in hf_train_v6.sh")
        upload_code = match.group(1)

        def run_upload(status: str, *, include_final: bool) -> tuple[subprocess.CompletedProcess, list[str], Path]:
            tmp = tempfile.TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            root = Path(tmp.name)
            scratch = root / "scratch"
            (scratch / "checkpoints" / "log").mkdir(parents=True)
            (scratch / "train.log").write_text("step 50 loss=0.5\n", encoding="utf-8")
            (scratch / "checkpoints" / "log" / "train_sample.txt").write_text("=== Sample 1 ===\n", encoding="utf-8")

            # Intermediate checkpoint-50 with training state that must be stripped
            c50 = scratch / "checkpoints" / "checkpoint-50"
            c50.mkdir(parents=True)
            (c50 / "adapter_config.json").write_text("{}", encoding="utf-8")
            (c50 / "adapter_model.safetensors").write_bytes(b"weights50")
            (c50 / "trainer_state.json").write_text("{}", encoding="utf-8")
            (c50 / "optimizer.pt").write_bytes(b"opt")

            # Partial/corrupt checkpoint-100 (missing adapter_model.safetensors) must not upload
            c100 = scratch / "checkpoints" / "checkpoint-100"
            c100.mkdir(parents=True)
            (c100 / "adapter_config.json").write_text("{}", encoding="utf-8")

            if include_final:
                c150 = scratch / "checkpoints" / "checkpoint-150"
                c150.mkdir(parents=True)
                (c150 / "adapter_config.json").write_text("{}", encoding="utf-8")
                (c150 / "adapter_model.safetensors").write_bytes(b"weights150")
                (c150 / "rng_state.pth").write_bytes(b"rng")

            # Stub huggingface_hub recording uploaded remote paths
            stub_dir = root / "stub"
            stub_dir.mkdir()
            record = root / "uploaded.json"
            (stub_dir / "huggingface_hub.py").write_text(
                "import json, os\n"
                "from types import SimpleNamespace\n"
                "class HfApi:\n"
                "    def __init__(self, token=None): pass\n"
                "    def bucket_info(self, b): return SimpleNamespace(private=True)\n"
                "    def batch_bucket_files(self, b, add):\n"
                f"        open({str(record)!r}, 'w').write(json.dumps([dst for _, dst in add]))\n",
                encoding="utf-8",
            )
            env = {
                **os.environ,
                "PYTHONPATH": f"{stub_dir}:{REPO}",
                "HF_JOB_ID": "job123",
                "HF_JOB_OWNER": "Rishh00",
                "HF_NAMESPACE": "Rishh00",
                "FINPILOT_BUCKET": "Rishh00/finpilot-runs",
            }
            proc = subprocess.run(
                [sys.executable, "-c", upload_code, str(scratch), "150", status],
                capture_output=True,
                text=True,
                env=env,
            )
            uploaded = json.loads(record.read_text(encoding="utf-8")) if record.exists() else []
            return proc, uploaded, scratch

        # Non-zero exit (e.g. SIGTERM 143 timeout): logs, decoded sample, and stripped checkpoint-50 MUST upload!
        proc_term, uploaded_term, scratch_term = run_upload("143", include_final=False)
        self.assertEqual(proc_term.returncode, 0, proc_term.stderr)
        self.assertEqual(
            uploaded_term,
            [
                "jobs/job123/logs/train.log",
                "jobs/job123/logs/train_sample.txt",
                "jobs/job123/checkpoints/checkpoint-50/adapter_config.json",
                "jobs/job123/checkpoints/checkpoint-50/adapter_model.safetensors",
            ],
        )
        self.assertFalse((scratch_term / "checkpoints" / "checkpoint-50" / "trainer_state.json").exists())
        self.assertFalse((scratch_term / "checkpoints" / "checkpoint-50" / "optimizer.pt").exists())

        # Success exit (0): final checkpoint-150 uploads to /checkpoint/, intermediates to /checkpoints/, plus sample!
        proc_ok, uploaded_ok, scratch_ok = run_upload("0", include_final=True)
        self.assertEqual(proc_ok.returncode, 0, proc_ok.stderr)
        self.assertEqual(
            uploaded_ok,
            [
                "jobs/job123/logs/train.log",
                "jobs/job123/logs/train_sample.txt",
                "jobs/job123/checkpoint/adapter_config.json",
                "jobs/job123/checkpoint/adapter_model.safetensors",
                "jobs/job123/checkpoints/checkpoint-50/adapter_config.json",
                "jobs/job123/checkpoints/checkpoint-50/adapter_model.safetensors",
            ],
        )
        self.assertFalse((scratch_ok / "checkpoints" / "checkpoint-150" / "rng_state.pth").exists())

    def test_train_v6_build_recipe_schedule_and_pins(self):
        recipe_path = REPO / "finpilot" / "sft-v5.yaml"
        for steps, exp_eval, exp_save, exp_limit, exp_decoded in (
            (3, 3, 3, 2, True),
            (150, 25, 50, 3, False),
            (200, 25, 50, 4, False),
        ):
            with self.subTest(steps=steps):
                cfg = build_v6_recipe(Path("/tmp/scratch"), steps, 3e-5, recipe_path=recipe_path)
                validate_pinned_recipe(cfg)
                self.assertEqual(cfg["max_steps"], steps)
                self.assertEqual(cfg["eval_steps"], exp_eval)
                self.assertEqual(cfg["save_steps"], exp_save)
                self.assertEqual(cfg["save_total_limit"], exp_limit)
                self.assertIs(cfg["log_decoded_samples"], exp_decoded)
                self.assertEqual(cfg["learning_rate"], 3e-5)
                self.assertTrue(cfg["save_only_model"])


class PublicRebuildV7Tests(unittest.TestCase):
    def test_cli_full_build_still_requires_full_args_without_rebuild(self):
        proc = subprocess.run(
            [sys.executable, str(REPO / "finpilot" / "build_v7.py"), "--src", "/tmp/s", "--out", "/tmp/o"],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": f"{REPO}:{REPO / 'finpilot'}"},
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("full build requires", proc.stderr)
        self.assertIn("--rebuild", proc.stderr)

    def test_rebuild_rejects_tampered_manifests(self):
        sys.path.insert(0, str(REPO / "finpilot"))
        import build_v5 as v5  # noqa: PLC0415
        import build_v6 as v6  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmp:
            pub = Path(tmp) / "pub"
            pub.mkdir()
            (pub / "v5_manifest.json").write_text("{}", encoding="utf-8")
            (pub / "b48b_manifest.json").write_text("{}", encoding="utf-8")
            (pub / "manifest.json").write_text(
                json.dumps(
                    {"sha256": {"continuation": b7.EXPECTED_CONTINUATION_SHA256, "test": v5.EXPECTED_TEST_SHA256}}
                ),
                encoding="utf-8",
            )
            args = Namespace(rebuild=pub, src=Path(tmp) / "src", out=Path(tmp) / "out", download=False)
            with self.assertRaises(ValueError):
                b7.rebuild(args)

            # With v5/b48b manifests bypassed, tampered continuation sha in v7 manifest must fail loudly.
            (pub / "manifest.json").write_text(
                json.dumps({"sha256": {"continuation": "0" * 64, "test": v5.EXPECTED_TEST_SHA256}}),
                encoding="utf-8",
            )
            v5_stub = json.dumps({"ids": {"train": {}, "test": {}}, "outputs": {}})
            b48b_stub = json.dumps({"added_rows": {}, "source_ids": {}})
            with (
                mock.patch.object(v5, "read_pinned", side_effect=[v5_stub, b48b_stub]),
                self.assertRaisesRegex(ValueError, "continuation sha"),
            ):
                b7.rebuild(args)

            # Verify helper _rows_sha256 matches write_rows byte-for-byte.
            sample = [{"a": 1, "b": "₹10"}, {"a": 2}]
            out_p = Path(tmp) / "rows.jsonl"
            self.assertEqual(b7._rows_sha256(sample), v6.write_rows(out_p, sample))
            self.assertEqual(b7._rows_sha256(sample), hashlib.sha256(out_p.read_bytes()).hexdigest())

    def test_rebuild_tail_index_alignment_and_mismatch_fail_closed(self):
        sys.path.insert(0, str(REPO / "finpilot"))
        import build_v5 as v5  # noqa: PLC0415
        import build_v6 as v6  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmp:
            pub = Path(tmp) / "pub"
            src = Path(tmp) / "src"
            out = Path(tmp) / "out"
            pub.mkdir()
            src.mkdir()

            own_row = {"messages": [{"role": "user", "content": "hi"}], "tools": [], "reasoning_effort": "none"}
            pub_row = {"messages": [{"role": "user", "content": "finqa"}], "tools": [], "reasoning_effort": "none"}
            drop_row = {"messages": [{"role": "user", "content": "drop"}], "tools": [], "reasoning_effort": "none"}
            test_row = {"messages": [{"role": "user", "content": "test"}], "tools": [], "reasoning_effort": "none"}

            own_train_sha = v6.write_rows(pub / "own_train.jsonl", [own_row])
            own_test_sha = v6.write_rows(pub / "own_test.jsonl", [test_row])
            v5_train_sha = b7._rows_sha256([own_row, pub_row, drop_row])
            v5_test_sha = b7._rows_sha256([test_row])

            v5_m = {
                "ids": {
                    "train": {
                        "india_v2": ["india_v2:0"],
                        "finqa": ["f0"],
                        "tatqa_direct": [b7.EXCLUDED_TATQA_DIRECT_UID],
                    },
                    "test": {"india_v2_test": ["sft_test:0"]},
                },
                "outputs": {"own_train": own_train_sha, "own_test": own_test_sha},
            }
            b48b_m = {
                "added_rows": {
                    "finqa_calculate": 1,
                    "convfinqa_calculate": 0,
                    "tatqa_calculate": 0,
                    "tatqa_scaled_answer": 1,
                    "bfcl_near_miss": 3,
                    "bfcl_exclusion": 2,
                    "bfcl_call": 5,
                    "india_lakh": 1,
                    "india_monthly_total": 1,
                },
                "source_ids": {
                    "finqa_calculate": ["fc0"],
                    "convfinqa_calculate": [],
                    "tatqa_calculate": [],
                    "tatqa_scaled_answer": ["ts0"],
                    "india_lakh": ["synthetic_india_0"],
                    "india_monthly_total": ["synthetic_india_1"],
                },
            }
            (pub / "v5_manifest.json").write_text(json.dumps(v5_m), encoding="utf-8")
            (pub / "b48b_manifest.json").write_text(json.dumps(b48b_m), encoding="utf-8")
            (pub / "manifest.json").write_text(
                json.dumps({"sha256": {"continuation": b7.EXPECTED_CONTINUATION_SHA256, "test": v5_test_sha}}),
                encoding="utf-8",
            )
            (src / "tatqa-train.json").write_text(json.dumps([{"questions": [{"uid": "ts0"}]}]), encoding="utf-8")

            captured_buckets = {}

            def fake_assemble(buckets, test_rows, *, measure, out_dir, gate_fn=None):
                captured_buckets.update({k: [key for key, _ in vals] for k, vals in buckets.items()})
                return {"sha256": {"continuation": b7.EXPECTED_CONTINUATION_SHA256, "test": v5_test_sha}}

            def fake_read_pinned(path, digest):
                return Path(path).read_bytes()

            args = Namespace(rebuild=pub, src=src, out=out, download=True)
            with (
                mock.patch.object(v5, "download_sources") as dl_mock,
                mock.patch.object(v5, "read_pinned", side_effect=fake_read_pinned),
                mock.patch.object(v5, "EXPECTED_TEST_SHA256", v5_test_sha),
                mock.patch.object(v6, "V5_TRAIN_SHA256", v5_train_sha),
                mock.patch.object(
                    v5,
                    "public_candidates",
                    return_value={
                        "finqa": [("f0", [], [], pub_row)],
                        "tatqa_direct": [(b7.EXCLUDED_TATQA_DIRECT_UID, [], [], drop_row)],
                    },
                ),
                mock.patch.object(
                    v6,
                    "report_candidates",
                    return_value={
                        "finqa_calculate": [("fc0", [], [], pub_row, ())],
                        "convfinqa_calculate": [],
                        "tatqa_calculate": [],
                        "tatqa_scaled_answer": [("ts0", [], [], pub_row, ())],
                    },
                ),
                mock.patch.object(
                    v6,
                    "india_rows",
                    return_value=[
                        ("india_lakh", "a", "equity_capital_gains", {}),
                        ("india_monthly_total", "b", "goal_plan", {}),
                    ],
                ),
                mock.patch.object(
                    v6,
                    "india_row",
                    side_effect=lambda a, n, args_: {
                        "messages": [{"role": "user", "content": a}],
                        "tools": [],
                        "reasoning_effort": "none",
                    },
                ),
                mock.patch.object(v6, "fix_calculate_row", return_value=0),
                mock.patch.object(v6, "fix_scaled_row", return_value=0),
                mock.patch.object(v6, "refresh_outputs", return_value=0),
                mock.patch.object(v6, "row_tokens", return_value=lambda r: 10),
                mock.patch.object(b7, "_assemble_v7", side_effect=fake_assemble),
            ):
                res = b7.rebuild(args)
                dl_mock.assert_called_once_with(src)
                self.assertEqual(res["sha256"]["continuation"], b7.EXPECTED_CONTINUATION_SHA256)
                self.assertEqual(captured_buckets.get("tatqa_direct", []), [])
                self.assertEqual(captured_buckets["finqa_calculate"], ["v6_finqa_0"])
                self.assertEqual(captured_buckets["tatqa_scaled_answer"], ["v6_scaled_1"])
                # Skips 3+2+5=10 BFCL rows -> india_lakh at idx 12, india_monthly_total at idx 13.
                self.assertEqual(captured_buckets["india_lakh"], ["v6_lakh_12"])
                self.assertEqual(captured_buckets["india_monthly_total"], ["v6_monthly_13"])

            # Bad final continuation digest must fail closed.
            with (
                mock.patch.object(v5, "read_pinned", side_effect=fake_read_pinned),
                mock.patch.object(v5, "EXPECTED_TEST_SHA256", v5_test_sha),
                mock.patch.object(v6, "V5_TRAIN_SHA256", v5_train_sha),
                mock.patch.object(
                    v5,
                    "public_candidates",
                    return_value={
                        "finqa": [("f0", [], [], pub_row)],
                        "tatqa_direct": [(b7.EXCLUDED_TATQA_DIRECT_UID, [], [], drop_row)],
                    },
                ),
                mock.patch.object(
                    v6,
                    "report_candidates",
                    return_value={
                        "finqa_calculate": [("fc0", [], [], pub_row, ())],
                        "convfinqa_calculate": [],
                        "tatqa_calculate": [],
                        "tatqa_scaled_answer": [("ts0", [], [], pub_row, ())],
                    },
                ),
                mock.patch.object(
                    v6,
                    "india_rows",
                    return_value=[
                        ("india_lakh", "a", "equity_capital_gains", {}),
                        ("india_monthly_total", "b", "goal_plan", {}),
                    ],
                ),
                mock.patch.object(
                    v6,
                    "india_row",
                    side_effect=lambda a, n, args_: {
                        "messages": [{"role": "user", "content": a}],
                        "tools": [],
                        "reasoning_effort": "none",
                    },
                ),
                mock.patch.object(v6, "fix_calculate_row", return_value=0),
                mock.patch.object(v6, "fix_scaled_row", return_value=0),
                mock.patch.object(v6, "refresh_outputs", return_value=0),
                mock.patch.object(v6, "row_tokens", return_value=lambda r: 10),
                mock.patch.object(
                    b7, "_assemble_v7", return_value={"sha256": {"continuation": "f" * 64, "test": v5_test_sha}}
                ),
                self.assertRaisesRegex(ValueError, "Rebuilt continuation.jsonl sha"),
            ):
                b7.rebuild(Namespace(rebuild=pub, src=src, out=out, download=False))

    def test_rebuild_refuses_out_equal_to_bundle_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            pub = Path(tmp) / "pub"
            pub.mkdir()
            with self.assertRaisesRegex(ValueError, "must not equal --rebuild"):
                b7.rebuild(Namespace(rebuild=pub, src=Path(tmp) / "src", out=pub, download=False))

    def test_bundle_writes_only_non_fintabnet_files_and_guards_violations(self):
        sys.path.insert(0, str(REPO / "finpilot"))
        import build_v5 as v5  # noqa: PLC0415
        import build_v6 as v6  # noqa: PLC0415

        # Negative checks: FinTabNet / report markers must raise loudly.
        for bad in (
            {
                "messages": [{"role": "system", "content": b7.REPORT_SYSTEM}, {"role": "user", "content": "q"}],
                "tools": [],
            },
            {
                "messages": [
                    {"role": "system", "content": "Read the financial report and give the requested value."},
                    {"role": "user", "content": "q"},
                ],
                "tools": [],
            },
            {
                "messages": [{"role": "user", "content": "Report excerpts:\nTable:\n| Year | Rev |"}],
                "tools": [],
            },
        ):
            with self.assertRaisesRegex(ValueError, "must not be published"):
                b7._assert_no_fintabnet_rows([bad], label="own_train.jsonl")

        with tempfile.TemporaryDirectory() as tmp:
            v5_dir = Path(tmp) / "v5"
            b48b_dir = Path(tmp) / "b48b"
            v7_dir = Path(tmp) / "v7"
            out_bundle = Path(tmp) / "bundle"
            for d in (v5_dir, b48b_dir, v7_dir):
                d.mkdir()

            own_row = {"messages": [{"role": "user", "content": "hi"}], "tools": [], "reasoning_effort": "none"}
            finqa_row = {
                "messages": [{"role": "system", "content": b7.REPORT_SYSTEM}, {"role": "user", "content": "table"}],
                "tools": [],
                "reasoning_effort": "none",
            }
            test_own = {"messages": [{"role": "user", "content": "t"}], "tools": [], "reasoning_effort": "none"}
            v6.write_rows(v5_dir / "train.jsonl", [own_row, finqa_row])
            v6.write_rows(v5_dir / "test.jsonl", [test_own])
            own_train_sha = b7._rows_sha256([own_row])
            own_test_sha = b7._rows_sha256([test_own])
            v5_train_sha = b7._rows_sha256([own_row, finqa_row])
            v5_test_sha = b7._rows_sha256([test_own])

            v5_m = {
                "ids": {
                    "train": {"india_v2": ["india_v2:0"], "finqa": ["f0"]},
                    "test": {"india_v2_test": ["sft_test:0"]},
                },
                "outputs": {"own_train": own_train_sha, "own_test": own_test_sha},
            }
            (v5_dir / "manifest.json").write_text(json.dumps(v5_m), encoding="utf-8")
            (b48b_dir / "manifest.json").write_text(json.dumps({"added_rows": {}, "source_ids": {}}), encoding="utf-8")
            (v7_dir / "manifest.json").write_text(
                json.dumps({"sha256": {"continuation": b7.EXPECTED_CONTINUATION_SHA256, "test": v5_test_sha}}),
                encoding="utf-8",
            )

            # Reject when output dir matches bundle dir.
            with self.assertRaisesRegex(ValueError, "must not equal --out"):
                b7.bundle(Namespace(bundle=out_bundle, out=out_bundle, v5=v5_dir, b48b=b48b_dir, v7=v7_dir))

            def fake_read_pinned(path, digest):
                return Path(path).read_bytes()

            with (
                mock.patch.object(v5, "read_pinned", side_effect=fake_read_pinned),
                mock.patch.object(v5, "EXPECTED_TEST_SHA256", v5_test_sha),
                mock.patch.object(v6, "V5_TRAIN_SHA256", v5_train_sha),
            ):
                info = b7.bundle(Namespace(bundle=out_bundle, out=None, v5=v5_dir, b48b=b48b_dir, v7=v7_dir))
                self.assertEqual(info["fintabnet_rows"], 0)
                self.assertEqual(info["own_train_rows"], 1)
                self.assertEqual(info["own_test_rows"], 1)
                self.assertEqual(sorted(p.name for p in out_bundle.iterdir()), sorted(b7.BUNDLE_FILES))
                self.assertNotIn("table", (out_bundle / "own_train.jsonl").read_text(encoding="utf-8"))

                # Refuses bundling into a directory holding raw continuation.jsonl
                (out_bundle / "continuation.jsonl").write_text("{}\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "forbidden raw file"):
                    b7.bundle(Namespace(bundle=out_bundle, out=None, v5=v5_dir, b48b=b48b_dir, v7=v7_dir))


if __name__ == "__main__":
    unittest.main()
