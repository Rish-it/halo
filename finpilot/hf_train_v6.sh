#!/usr/bin/env bash
# HF Jobs worker. Run through the approved factory launch command.
set -euo pipefail

archive=$1
archive_sha=$2
data=$3
continuation_sha=$4
test_sha=$5
adapter=$6
adapter_config_sha=$7
adapter_weights_sha=$8
steps=$9
# The run brief sets the explicit continuation peak LR; there is no default.
# A v6 reproduction sets FINPILOT_CONTINUATION_LR=1e-4 and FINPILOT_ALLOW_SCRATCH_PEAK=1.
continuation_lr=${FINPILOT_CONTINUATION_LR:?Set FINPILOT_CONTINUATION_LR to the explicit continuation peak LR from the run brief (no default)}
allow_scratch_peak=${FINPILOT_ALLOW_SCRATCH_PEAK:-0}
case "$allow_scratch_peak" in
    0|1) ;;
    *) printf 'FINPILOT_ALLOW_SCRATCH_PEAK must be 0 or 1, got %s\n' "$allow_scratch_peak" >&2; exit 1 ;;
esac
case "$steps" in
    3|125|150|200) ;;
    *) printf 'steps must be 3, 125, 150, or 200, got %s\n' "$steps" >&2; exit 1 ;;
esac
started=$(date +%s)

phase() {
    printf 'PHASE %s elapsed_s=%s\n' "$1" "$(( $(date +%s) - started ))"
}

check_sha() {
    [[ "$1" =~ ^[a-f0-9]{64}$ ]] || { printf 'Invalid sha256: %s\n' "$1" >&2; exit 1; }
    printf '%s  %s\n' "$1" "$2" | sha256sum -c -
}

upload_results() {
    status=$?
    trap - EXIT
    phase upload_start
    python - "$scratch" "$steps" "$status" <<'PY' || exit 1
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

root = Path(sys.argv[1])
steps = sys.argv[2]
success = sys.argv[3] == "0"
prefix = f"jobs/{os.environ['HF_JOB_ID']}"
bucket = os.environ["FINPILOT_BUCKET"]
api = HfApi(token=True)
if os.environ["HF_JOB_OWNER"].casefold() != os.environ["HF_NAMESPACE"].casefold() or not api.bucket_info(bucket).private:
    raise RuntimeError("Expected the approved job namespace and a private results bucket")
files = []
log = root / "train.log"
if log.is_file():
    files.append((log, f"{prefix}/logs/train.log"))
# Upload decoded smoke samples (e.g. checkpoints/log/train_sample.txt) on any exit when present.
log_dir = root / "checkpoints" / "log"
if log_dir.is_dir():
    for sample in sorted(log_dir.glob("*_sample.txt")):
        if sample.is_file() and sample.stat().st_size:
            files.append((sample, f"{prefix}/logs/{sample.name}"))
ckpts_dir = root / "checkpoints"
final_ckpt = ckpts_dir / f"checkpoint-{steps}"
if ckpts_dir.is_dir() or success:
    repo_dir = root / "repo"
    if repo_dir.is_dir() and str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    from finpilot.recipe_pin import strip_training_state

    if success:
        strip_training_state(final_ckpt)
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            file = final_ckpt / name
            if not file.is_file() or not file.stat().st_size:
                raise RuntimeError(f"Expected a completed v6 checkpoint with {name}")
            files.append((file, f"{prefix}/checkpoint/{name}"))
    # Upload stripped intermediate checkpoints (e.g. checkpoint-50, checkpoint-100) on ANY exit.
    if ckpts_dir.is_dir():
        for ckpt in sorted(ckpts_dir.glob("checkpoint-*")):
            if not ckpt.is_dir() or (success and ckpt == final_ckpt):
                continue
            strip_training_state(ckpt)
            adapter_files = [ckpt / name for name in ("adapter_config.json", "adapter_model.safetensors")]
            if all(f.is_file() and f.stat().st_size for f in adapter_files):
                for file in adapter_files:
                    files.append((file, f"{prefix}/checkpoints/{ckpt.name}/{file.name}"))
if files:
    api.batch_bucket_files(bucket, add=files)
PY
    phase upload_done
    exit "$status"
}

check_sha "$archive_sha" "$archive"
check_sha "$continuation_sha" "$data/continuation.jsonl"
check_sha "$test_sha" "$data/test.jsonl"
check_sha "$adapter_config_sha" "$adapter/adapter_config.json"
check_sha "$adapter_weights_sha" "$adapter/adapter_model.safetensors"
df -h /tmp
free_kib=$(df -Pk /tmp | awk 'NR == 2 { print $4 }')
if (( free_kib < 35 * 1024 * 1024 )); then
    printf 'Need 35 GiB free in /tmp for the local Mini copy and training outputs.\n' >&2
    exit 1
fi
gpu_free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
if [[ ! "$gpu_free_mib" =~ ^[0-9]+$ ]] || (( gpu_free_mib < 92000 )); then
    printf 'Need one GPU with at least 92,000 MiB free.\n' >&2
    exit 1
fi
scratch=$(mktemp -d "${TMPDIR:-/tmp}/finpilot-v6.XXXXXX")
trap upload_results EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

test -s /mini/config.json
test -s /mini/model.safetensors.index.json
phase copy_start
mkdir /tmp/mini-local
cp -r /mini/. /tmp/mini-local/
test -s /tmp/mini-local/model-00001-of-00001.safetensors
phase copy_done

mkdir "$scratch/repo"
tar -xzf "$archive" -C "$scratch/repo"
cd "$scratch/repo"
export PYTHONPATH="$PWD:$PWD/finpilot"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
phase train_start
train_args=("$data" "$adapter" "$scratch" "$steps" "$continuation_lr")
if [[ "$allow_scratch_peak" == "1" ]]; then
    train_args+=(--allow-scratch-peak)
fi
# Bash runs the TERM trap only after the foreground pipeline returns, so an HF timeout would
# skip the checkpoint upload. FINPILOT_TRAIN_BUDGET_S (a few minutes under --timeout) stops
# training first; 0 means no budget.
HF_HUB_OFFLINE=1 timeout -s TERM -k 60 "${FINPILOT_TRAIN_BUDGET_S:-0}" python -m finpilot.train_v6 "${train_args[@]}" 2>&1 | tee "$scratch/train.log"
phase train_done
