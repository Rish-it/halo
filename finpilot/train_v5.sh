#!/usr/bin/env bash
# Rebuild FinPilot SFT v5 from the pinned public releases and the published FinPilot rows, then train it.
# Usage, from the repo root in the Halo Hopper image: bash finpilot/train_v5.sh <directory holding manifest.json and own_*.jsonl>
set -euo pipefail
manifest=$(realpath "${1:?usage: train_v5.sh <published v5 directory>}/manifest.json")
src=$(realpath -m "${FINPILOT_V5_SRC:-finpilot/data/v5/src}")
(cd finpilot && python build_v5.py --download --src "$src" --rebuild "$manifest" --out data/v5)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py finpilot/sft-v5.yaml
