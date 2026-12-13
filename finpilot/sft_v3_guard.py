"""Run Halo SFT with an exact loss gate and per-update timing."""

import json
import math
import runpy
import sys
from pathlib import Path
from time import monotonic

from transformers import TrainerCallback, trainer

# The smoke report reads these records from Modal's stdout.
# ruff: noqa: T201


class SFTLossGate(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        self.last_update = monotonic()
        self.step_50_checked = False

    def on_step_end(self, args, state, control, **kwargs):
        now = monotonic()
        print(json.dumps({"optimizer_step": state.global_step, "step_seconds": now - self.last_update}), flush=True)
        self.last_update = now
        if state.global_step > 50 and not self.step_50_checked:
            raise RuntimeError("Missing held-out loss at step 50")

    def on_log(self, args, state, control, logs=None, **kwargs):
        for name in ("loss", "train_loss", "eval_loss", "grad_norm"):
            if name in (logs or {}) and not math.isfinite(float(logs[name])):
                raise RuntimeError(f"Non-finite {name} at step {state.global_step}: {logs[name]}")
        if state.global_step == 50 and "eval_loss" in (logs or {}):
            value = float(logs["eval_loss"])
            print(json.dumps({"optimizer_step": 50, "held_out_loss": value}), flush=True)
            if value > 0.25:
                raise RuntimeError(f"Held-out loss at step 50 was {value}, above 0.25")
            self.step_50_checked = True

    def on_train_end(self, args, state, control, **kwargs):
        if args.max_steps != 3 and not self.step_50_checked:
            raise RuntimeError("Training ended before the held-out loss gate passed")


if __name__ == "__main__":
    trainer.DEFAULT_CALLBACKS = [*trainer.DEFAULT_CALLBACKS, SFTLossGate]
    entrypoint = Path.cwd() / "scripts/training/sft.py"
    sys.path[0] = str(entrypoint.parent)
    runpy.run_path(str(entrypoint), run_name="__main__")
