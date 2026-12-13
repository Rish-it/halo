"""Pin the FinPilot LoRA recipe and strip training state from published checkpoints.

The pinned values are the ones SFT v5/v6 resolved from Halo defaults: LoRA r16
with alpha 32 on the text attention modules, completion-only masking on. Pinning
them in ``finpilot/sft-v5.yaml`` changes no effective value; it stops a later
Halo default change from silently changing the recipe the judges rerun.
"""

import math
from collections.abc import Sequence
from pathlib import Path

# From-scratch LoRA peak in finpilot/sft-v5.yaml. A continuation starts from an
# already-tuned adapter, so it must not silently re-peak here.
FROM_SCRATCH_PEAK_LR = 1.0e-4
# A continuation has NO default peak LR: the run brief must pass one explicitly
# (R39/R40a suggest roughly 3e-5 to 5e-5 for an SFT LoRA continuation; the
# run brief decides). A v6 reproduction passes 1e-4 with --allow-scratch-peak.

PINNED_RECIPE = {
    "lora_r": 16,
    "lora_alpha": 32,
    "train_on_completions_only": True,
    "enable_efficiency_metrics": True,
}

TRAINING_STATE_NAMES = frozenset({"trainer_state.json", "scheduler.pt", "optimizer.pt"})


def is_training_state(name: str) -> bool:
    return name in TRAINING_STATE_NAMES or name.startswith("rng_state")


def strip_training_state(directory: Path) -> list[Path]:
    """Remove trainer, scheduler, optimizer and RNG state files from a checkpoint directory."""
    removed = []
    for path in sorted(directory.iterdir()):
        if path.is_file() and is_training_state(path.name):
            path.unlink()
            removed.append(path)
    return removed


def resolve_continuation_lr(requested: float | None = None, *, allow_scratch_peak: bool = False) -> float:
    """Peak LR for a continuation run: explicit only, never the from-scratch peak silently."""
    if requested is None:
        raise ValueError(
            "Continuation learning rate is required: pass an explicit peak LR (there is no default); "
            "a v6 reproduction passes 1e-4 with --allow-scratch-peak"
        )
    if not math.isfinite(requested) or requested <= 0:
        raise ValueError(f"Continuation learning rate must be positive and finite, got {requested!r}")
    if requested >= FROM_SCRATCH_PEAK_LR and not allow_scratch_peak:
        raise ValueError(
            f"Continuation learning rate {requested:g} reaches the from-scratch peak "
            f"{FROM_SCRATCH_PEAK_LR:g}; pass an explicit lower rate or the allow-scratch-peak flag"
        )
    return requested


def parse_continuation_lr_argv(args: Sequence[str]) -> float:
    """Resolve argv[5:] for train_v6.py: [peak_lr] or [peak_lr, --allow-scratch-peak].

    Refuses a missing LR, any flag other than --allow-scratch-peak, and extra
    trailing arguments, so a typo can never silently change the peak.
    """
    if not args:
        raise ValueError(
            "Continuation learning rate is required as argv[5]: pass an explicit peak LR (there is no default)"
        )
    if len(args) > 2:
        raise ValueError(f"Unrecognized trailing arguments for train_v6.py: {' '.join(args[2:])}")
    allow_scratch_peak = False
    if len(args) == 2:
        if args[1] != "--allow-scratch-peak":
            raise ValueError(f"Unknown argument {args[1]!r}: expected '--allow-scratch-peak' or no flag")
        allow_scratch_peak = True
    try:
        requested = float(args[0])
    except ValueError:
        raise ValueError(f"Continuation learning rate must be a number, got {args[0]!r}") from None
    return resolve_continuation_lr(requested, allow_scratch_peak=allow_scratch_peak)


def validate_pinned_recipe(recipe: dict) -> None:
    """Raise unless every pinned key is present at its v5/v6 effective value."""
    for key, expected in PINNED_RECIPE.items():
        if recipe.get(key) != expected:
            raise ValueError(f"Pinned recipe key {key} must be {expected!r}, got {recipe.get(key)!r}")
