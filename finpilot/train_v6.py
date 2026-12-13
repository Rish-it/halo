"""Continue the v5 LoRA adapter using the reviewed v6 data."""

import json
import math
import os
import sys
from pathlib import Path

import yaml

from finpilot.recipe_pin import parse_continuation_lr_argv, validate_pinned_recipe


def build_v6_recipe(
    scratch: Path,
    steps: int,
    peak_lr: float,
    *,
    recipe_path: Path = Path("finpilot/sft-v5.yaml"),
) -> dict:
    """Validate pinned recipe keys and overlay v6/v7 continuation schedule."""
    recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    validate_pinned_recipe(recipe)
    eval_steps = min(25, steps)
    save_steps = min(50, steps)
    recipe.update(
        dataset=[str(scratch / "data" / "dataset")],
        model_name_or_path=os.environ.get("FINPILOT_BASE_MODEL", "/tmp/mini-local"),
        output_dir=str(scratch / "checkpoints"),
        max_steps=steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=max(2, (steps + save_steps - 1) // save_steps),
        save_only_model=True,
        eval_steps=eval_steps,
        logging_nan_inf_filter=False,
        max_consecutive_nonfinite_steps=0,
        learning_rate=peak_lr,
        log_decoded_samples=steps == 3,
    )
    return recipe


def main() -> None:
    from transformers import TrainerCallback  # noqa: PLC0415

    from finpilot.build_v5 import write_splits  # noqa: PLC0415
    from halo.checkpoint.parallel.adapters import restore_adapters  # noqa: PLC0415
    from halo.entrypoints.script import run_trainer  # noqa: PLC0415
    from scripts.training import sft  # noqa: PLC0415

    class FiniteLoss(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            logs = logs or {}
            for name in ("loss", "eval_loss", "train_loss"):
                if name in logs and not math.isfinite(logs[name]):
                    raise FloatingPointError(f"{name} is {logs[name]} at step {state.global_step}")

    data, adapter, scratch = map(Path, sys.argv[1:4])
    steps = int(sys.argv[4])
    if steps <= 0 or os.environ.get("WORLD_SIZE", "1") != "1":
        raise ValueError("FinPilot v6 requires a positive step count and one GPU")
    # argv[5] is the required explicit continuation peak LR (no default);
    # argv[6] may only be --allow-scratch-peak. Resolve before any work.
    peak_lr = parse_continuation_lr_argv(sys.argv[5:])
    splits = {}
    for split, filename in (("train", "continuation.jsonl"), ("test", "test.jsonl")):
        with (data / filename).open(encoding="utf-8") as rows:
            splits[split] = {"v6": [json.loads(row) for row in rows]}
    write_splits(scratch / "data", splits)

    recipe = build_v6_recipe(scratch, steps, peak_lr)
    config = scratch / "sft-v6.yaml"
    config.write_text(yaml.safe_dump(recipe), encoding="utf-8")

    def continue_training(trainer, context, **kwargs):
        if restore_adapters(str(adapter), trainer.model, is_cp_mode=False) is None:
            raise ValueError(f"No v5 adapter found in {adapter}")
        trainer.add_callback(FiniteLoss())
        run_trainer(trainer, context, **kwargs)
        if trainer.state.global_step != steps:
            raise RuntimeError(f"v6 finished at step {trainer.state.global_step}, expected {steps}")
        losses = {name for entry in trainer.state.log_history for name in entry}
        if not {"loss", "eval_loss"} <= losses:
            raise RuntimeError("v6 training did not report both train and held-out losses")

    # Initialize adapter tensors before the stock SFT loop creates its optimizer and schedule.
    sft.run_trainer = continue_training
    sys.argv[1:] = [str(config)]
    sft.with_distributed_teardown(sft.main)()


if __name__ == "__main__":
    main()
