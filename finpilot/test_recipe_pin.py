"""Tests for the pinned LoRA recipe, the continuation LR guard and the export strip."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml
from recipe_pin import (
    FROM_SCRATCH_PEAK_LR,
    PINNED_RECIPE,
    is_training_state,
    parse_continuation_lr_argv,
    resolve_continuation_lr,
    strip_training_state,
    validate_pinned_recipe,
)

REPO = Path(__file__).resolve().parents[1]
TARGET_MODULES = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"


def load_recipe():
    return yaml.safe_load((REPO / "finpilot" / "sft-v5.yaml").read_text(encoding="utf-8"))


class PinnedRecipeTests(unittest.TestCase):
    def test_pinned_keys_match_v6_effective_values(self):
        recipe = load_recipe()
        validate_pinned_recipe(recipe)
        for key, expected in PINNED_RECIPE.items():
            self.assertEqual(recipe[key], expected, key)
        self.assertEqual(recipe["lora_target_modules"], TARGET_MODULES)

    def test_v6_reproduction_renders_the_v6_config(self):
        # "1e-4 --allow-scratch-peak" reproduces v6: the rendered learning_rate
        # is the yaml's from-scratch peak and no pinned key changes.
        recipe = load_recipe()
        base = dict(recipe)
        before = {key: recipe[key] for key in PINNED_RECIPE}
        overlay = {
            "dataset": ["scratch/data/dataset"],
            "model_name_or_path": "/tmp/mini-local",
            "output_dir": "scratch/checkpoints",
            "max_steps": 200,
            "save_strategy": "steps",
            "save_steps": 200,
            "save_only_model": True,
            "eval_steps": 200,
            "logging_nan_inf_filter": False,
            "max_consecutive_nonfinite_steps": 0,
            "learning_rate": parse_continuation_lr_argv(["1e-4", "--allow-scratch-peak"]),
        }
        recipe.update(overlay)
        self.assertEqual({key: recipe[key] for key in PINNED_RECIPE}, before)
        self.assertEqual(recipe["learning_rate"], base["learning_rate"])
        changed = {key for key in recipe if base.get(key) != recipe[key]}
        self.assertEqual(changed, set(overlay) - {"learning_rate"})

    def test_validate_rejects_missing_or_changed_pin(self):
        recipe = load_recipe()
        for key in PINNED_RECIPE:
            broken = dict(recipe)
            del broken[key]
            with self.assertRaisesRegex(ValueError, key):
                validate_pinned_recipe(broken)
        broken = dict(recipe, lora_r=8)
        with self.assertRaisesRegex(ValueError, "lora_r"):
            validate_pinned_recipe(broken)


class ContinuationLrTests(unittest.TestCase):
    def test_no_default_lr(self):
        with self.assertRaisesRegex(ValueError, "required"):
            resolve_continuation_lr()
        with self.assertRaisesRegex(ValueError, "required"):
            resolve_continuation_lr(None)
        with self.assertRaisesRegex(ValueError, "required"):
            parse_continuation_lr_argv([])

    def test_unknown_flag_refused(self):
        for argv in (
            ["3e-5", "--allow-peek"],
            ["3e-5", "allow-scratch-peak"],
            ["1e-4", "--force"],
            ["3e-5", "--allow-scratch-peak", "extra"],
        ):
            with self.assertRaisesRegex(ValueError, "Unknown|Unrecognized|from-scratch peak"):
                parse_continuation_lr_argv(argv)

    def test_argv_parse_accepts_explicit_rates(self):
        self.assertEqual(parse_continuation_lr_argv(["3e-5"]), 3e-5)
        self.assertEqual(parse_continuation_lr_argv(["5e-5"]), 5e-5)
        self.assertEqual(parse_continuation_lr_argv(["1e-4", "--allow-scratch-peak"]), FROM_SCRATCH_PEAK_LR)
        with self.assertRaisesRegex(ValueError, "from-scratch peak"):
            parse_continuation_lr_argv(["1e-4"])

    def test_explicit_lower_rate_passes(self):
        self.assertEqual(resolve_continuation_lr(2.0e-5), 2.0e-5)

    def test_from_scratch_peak_refused_without_flag(self):
        with self.assertRaisesRegex(ValueError, "from-scratch peak"):
            resolve_continuation_lr(FROM_SCRATCH_PEAK_LR)
        with self.assertRaisesRegex(ValueError, "from-scratch peak"):
            resolve_continuation_lr(2.0e-4)

    def test_from_scratch_peak_needs_and_accepts_flag(self):
        self.assertEqual(
            resolve_continuation_lr(FROM_SCRATCH_PEAK_LR, allow_scratch_peak=True), FROM_SCRATCH_PEAK_LR
        )

    def test_nonpositive_or_nonfinite_refused(self):
        for bad in (0.0, -1e-5, float("inf"), float("nan")):
            with self.assertRaisesRegex(ValueError, "positive and finite"):
                resolve_continuation_lr(bad)


class ShellScriptTests(unittest.TestCase):
    def test_scripts_parse(self):
        for name in ("hf_train_v5.sh", "hf_train_v6.sh"):
            result = subprocess.run(["bash", "-n", str(REPO / "finpilot" / name)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, f"{name}: {result.stderr}")

    def test_v5_upload_trap_imports_no_finpilot_module(self):
        # The EXIT trap can fire before /workspace is extracted, so its upload
        # python must not import finpilot.recipe_pin; the keep tuple alone
        # (which excludes trainer_state.json) filters training state.
        text = (REPO / "finpilot" / "hf_train_v5.sh").read_text(encoding="utf-8")
        self.assertNotIn("is_training_state", text)
        self.assertNotIn("finpilot.recipe_pin", text)
        keep_line = next(line for line in text.splitlines() if line.strip().startswith("keep ="))
        self.assertNotIn("trainer_state.json", keep_line)
        self.assertIn("logs/train.log", text)

    def test_v6_script_fails_fast_without_env_lr(self):
        script = str(REPO / "finpilot" / "hf_train_v6.sh")
        args = ["a", "b", "c", "d", "e", "f", "g", "h", "200"]
        env = {k: v for k, v in os.environ.items() if k != "FINPILOT_CONTINUATION_LR"}
        result = subprocess.run(["bash", script, *args], capture_output=True, text=True, env=env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("FINPILOT_CONTINUATION_LR", result.stderr)
        # With the var set the script gets past this check (it then fails on
        # the dummy sha arguments, without mentioning the LR var).
        result = subprocess.run(
            ["bash", script, *args], capture_output=True, text=True, env={**env, "FINPILOT_CONTINUATION_LR": "1e-4"}
        )
        self.assertNotIn("Set FINPILOT_CONTINUATION_LR", result.stderr)


class StripTrainingStateTests(unittest.TestCase):
    def test_strip_removes_only_training_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kept = ["adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "training_args.bin"]
            stripped = ["trainer_state.json", "scheduler.pt", "optimizer.pt", "rng_state.pth", "rng_state_0.pth"]
            for name in kept + stripped:
                (root / name).write_bytes(b"x")
            removed = strip_training_state(root)
            self.assertEqual([p.name for p in removed], sorted(stripped))
            self.assertEqual(sorted(p.name for p in root.iterdir()), sorted(kept))

    def test_predicate_covers_rng_variants(self):
        for name in ("trainer_state.json", "scheduler.pt", "optimizer.pt", "rng_state.pth"):
            self.assertTrue(is_training_state(name), name)
        for name in ("adapter_config.json", "adapter_model.safetensors", "optimizer_state.json"):
            self.assertFalse(is_training_state(name), name)


if __name__ == "__main__":
    unittest.main()
