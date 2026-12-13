#!/usr/bin/env bash
set -euo pipefail

stage=$1
mode=$2
input=$3
digest=$4
shift 4
work=$(mktemp -d /tmp/b40-worker.XXXXXX)
mkdir "$work/results"
cd "$stage"
export PYTHONDONTWRITEBYTECODE=1
export VLLM_SERVER_DEV_MODE=0

if [[ "$mode" == smoke ]]; then
    exec "${B40_CPU_PYTHON:-python3.12}" -m finpilot.v5_eval smoke --data data \
        --out "$work/results" --bfcl-python "$input"
fi

bucket=/finpilot-bucket
model=/tmp/mini-local
python=python
client=python
if [[ "$mode" == packed ]]; then
    runtime="$bucket/code/04a72c3532e7a7bd0d2af3cdbd397c24b92fbcdc27701ae8ca08ef313d8d3116.tar.gz"
    cp "$runtime" "$work/b33-kit.tar.gz"
    printf '%s  %s\n' 04a72c3532e7a7bd0d2af3cdbd397c24b92fbcdc27701ae8ca08ef313d8d3116 \
        "$work/b33-kit.tar.gz" | sha256sum -c -
    mkdir -p /b33-runtime
    tar -xOf "$work/b33-kit.tar.gz" runtime.tar | tar -xf - -C /b33-runtime
    client=/b33-runtime/venv/bin/python
    python=$client
fi

job_time() {
    "$client" - <<'PY'
import os
from datetime import UTC, datetime

from huggingface_hub import HfApi

owner = os.environ["HF_JOB_OWNER"]
if owner.casefold() != "rishh00" or not HfApi(token=True).bucket_info("Rishh00/finpilot-runs").private:
    raise RuntimeError("Expected a job and a private output bucket in Rishh00")
job = HfApi(token=True).inspect_job(job_id=os.environ["HF_JOB_ID"], namespace=owner)
elapsed = int((datetime.now(UTC) - job.started_at).total_seconds())
remaining = int(os.environ["HF_JOB_TIMEOUT"]) - max(0, elapsed) - 40
if remaining <= 0:
    raise TimeoutError("HF setup exhausted the evaluation window")
print(remaining)
PY
}

upload() {
    status=$?
    trap - EXIT
    "${client}" - "$work/results" <<'PY' || exit 1
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

owner = os.environ["HF_JOB_OWNER"]
bucket = "Rishh00/finpilot-runs"
api = HfApi(token=True)
if owner.casefold() != bucket.split("/")[0].casefold() or not api.bucket_info(bucket).private:
    raise RuntimeError("Refusing to upload outside the expected private bucket")
root = Path(sys.argv[1])
job = os.environ["HF_JOB_ID"]
files = [
    (path, f"jobs/{job}/results/{path.relative_to(root).as_posix()}")
    for path in sorted(root.rglob("*")) if path.is_file()
]
if files:
    api.batch_bucket_files(bucket, add=files)
PY
    exit "$status"
}

job_time >/dev/null
trap upload EXIT
[[ "$input" =~ ^[[:alnum:]_./-]+$ && "$input" != /* && "$input" != *..* ]]
[[ "$digest" =~ ^[a-f0-9]{64}$ && "$1" =~ ^[a-f0-9]{64}$ ]]
mkdir "$work/adapter"
cp "$bucket/$input/adapter_config.json" "$bucket/$input/adapter_model.safetensors" "$work/adapter/"
printf '%s  %s\n' "$digest" "$work/adapter/adapter_model.safetensors" | sha256sum -c -
printf '%s  %s\n' "$1" "$work/adapter/adapter_config.json" | sha256sum -c -

nvidia-smi --query-gpu=name,memory.free --format=csv,noheader
test -s "$model/model-00001-of-00001.safetensors"

case "$mode" in
    india)
        "$python" - "$work/adapter/adapter_config.json" "$model" "$input" "$digest" "$1" \
            "$work/results/checkpoint.json" <<'PY'
import json
import sys
from pathlib import Path

path, model, prefix, weights_sha, config_sha, provenance = sys.argv[1:]
config = json.loads(Path(path).read_text())
base = "thinkingmachines/Inkling-2-Mini"
revision = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
if (config["base_model_name_or_path"] not in (base, model) or config.get("r") != 16
        or config.get("revision") not in (None, revision)):
    raise ValueError("Expected B38 rank-16 PEFT trained on the pinned Mini release")
config["base_model_name_or_path"] = model
Path(path).write_text(json.dumps(config))
Path(provenance).write_text(json.dumps({
    "base": f"{base}@{revision}", "b38_checkpoint": prefix,
    "raw_adapter_sha256": weights_sha, "raw_config_sha256": config_sha,
}) + "\n")
PY
        export PYTHONPATH=/workspace
        timeout --kill-after=5s "$(job_time)" "$python" /workspace/scripts/after_training/merge_peft_adapters.py \
            --adapter_dir "$work/adapter" --output_dir "$work/merged" --task causal_lm \
            --dtype bfloat16 --device_map auto
        HF_HUB_OFFLINE=1 "$python" -m finpilot.v5_eval india --data data --out "$work/results" \
            --model "$work/merged" --seconds "$(job_time)" --python "$python"
        ;;
    packed)
        if ! command -v vllm >/dev/null; then
            printf '%s\n' "The pinned vLLM image is required." >&2
            exit 1
        fi
        remaining=$(job_time)
        HF_HUB_OFFLINE=1 "$python" -m finpilot.v5_eval packed --data data --out "$work/results" \
            --model "$model" --adapter "$work/adapter" --seconds "$remaining" --bfcl-python "$client"
        ;;
    *)
        exit 2
        ;;
esac
