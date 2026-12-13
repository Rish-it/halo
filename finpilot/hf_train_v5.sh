#!/usr/bin/env bash
# B38: stage and launch the v5 (+B28+B37) SFT train on HF Jobs end to end.
#   bash finpilot/hf_train_v5.sh stage   # git-archive HEAD + verify published v5 dir; upload both to the private bucket
#   bash finpilot/hf_train_v5.sh smoke   # 3-step smoke job through ops/factory/launch (exercises copy, rebuild, save, upload)
#   HF_TIMEOUT_S=12600 bash finpilot/hf_train_v5.sh train   # full run; set HF_TIMEOUT_S from the smoke timings (cap $20)
# FININK_OPS overrides the default ~/Desktop/fin-ink/ops. Set HF_NAMESPACE to the job namespace
# and FINPILOT_BUCKET to the private bucket ID. B38_DRY=1 prints the launch checks.
set -euo pipefail

BUCKET=${FINPILOT_BUCKET:?Set FINPILOT_BUCKET to the private bucket ID}
PUB_DIR=${B38_PUBLISHED:-b38-published}
PUB_REMOTE=published-v5-b38
OPS=${FININK_OPS:-"$HOME/Desktop/fin-ink/ops"}
IMAGE=public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5
MODEL_VOLUME="hf://models/thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9:/mini:ro"
EXPECTED_OWN_TRAIN=55cb11914cae0605f6453367b290cc924178120e31935cf4e583af5aa515ca69
EXPECTED_TEST=c5917558b72f161b670517c6cb0262f9e8c1264211a55159e7bd3f099bbfcc1c
EXPECTED_OWN_TEST=993ffb99515581922a763cc1755fa2a9dbaed2c0c37f4216603126691dadc776

# Runs inside the job container. Args: $1 code tarball stem, $2 its sha256, $3 published manifest path
# (in the bucket mount), rest passed through to sft.py.
BOOTSTRAP=$(cat <<'EOS'
archive=/finpilot-bucket/code/$1.tar.gz
sha256sum -c <<< "$2  $archive"
pub=$3
shift 3
T0=$(date +%s)
phase() { echo "PHASE $1 elapsed_s=$(( $(date +%s) - T0 ))"; }
OUT=checkpoints/sft-v5
LOG=/tmp/train.log
UPLOADED=0
upload_outputs() {
    [ "$UPLOADED" = 1 ] && return 0
    UPLOADED=1
    phase upload_start
    python3 - "$OUT" "$LOG" <<'PY'
import os, sys
from pathlib import Path

from huggingface_hub import HfApi

out_dir, log_file = Path(sys.argv[1]), Path(sys.argv[2])
owner, job = os.environ.get("HF_JOB_OWNER", ""), os.environ.get("HF_JOB_ID", "")
if not job:
    print("UPLOAD SKIPPED: HF_JOB_ID is not set in this environment", flush=True)
    raise SystemExit(0)
bucket = os.environ["FINPILOT_BUCKET"]
if owner.casefold() != os.environ["HF_NAMESPACE"].casefold():
    raise RuntimeError(f"Unexpected job owner: {owner}")
api = HfApi(token=True)
if not api.bucket_info(bucket).private:
    raise RuntimeError("Output bucket is not private")
adds = []
ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[-1])) if out_dir.is_dir() else []
keep = ("adapter_config.json", "adapter_model.safetensors", "training_args.bin")
for f in sorted(ckpts[-1].iterdir()) if ckpts else []:
    if f.is_file() and (f.name in keep or f.name.startswith(("tokenizer", "special_tokens", "chat_template", "generation_config"))):
        adds.append((f, f"jobs/{job}/checkpoint/{f.name}"))
if log_file.is_file():
    adds.append((log_file, f"jobs/{job}/logs/train.log"))
print(f"Uploading {len(adds)} files to {bucket}/jobs/{job}/", flush=True)
if adds:
    api.batch_bucket_files(bucket, add=adds)
print("UPLOAD DONE", flush=True)
PY
    phase upload_done
}
trap upload_outputs EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
phase copy_start
mkdir -p /tmp/mini-local && cp -r /mini/. /tmp/mini-local/
phase copy_done
cd / && mv /workspace /workspace-image && mkdir /workspace && cd /workspace && tar -xzf "$archive"
phase extract_done
(cd finpilot && python build_v5.py --download --src /tmp/v5-src --rebuild "$pub" --out data/v5)
phase rebuild_done
set -o pipefail
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py finpilot/sft-v5.yaml --model_name_or_path=/tmp/mini-local "$@" 2>&1 | tee "$LOG"
phase train_done
upload_outputs
EOS
)

sha_of() { shasum -a 256 "$1" | cut -d' ' -f1; }

stage() {
    local stem tarball sha
    stem=$(git rev-parse HEAD)
    tarball=/tmp/b38-v5-$stem.tar.gz
    git archive HEAD -o "$tarball"
    listing=$(tar -tzf "$tarball")
    grep -qx "finpilot/hf_train_v5.sh" <<< "$listing" || { echo "tarball misses hf_train_v5.sh" >&2; exit 1; }
    build_v5_in_tarball=$(tar -xzOf "$tarball" finpilot/build_v5.py)
    grep -q "with-b28-b37" <<< "$build_v5_in_tarball" || { echo "tarball build_v5.py misses --with-b28-b37" >&2; exit 1; }
    sha=$(sha_of "$tarball")
    [ "$(sha_of "$PUB_DIR/own_train.jsonl")" = "$EXPECTED_OWN_TRAIN" ] || { echo "own_train sha mismatch in $PUB_DIR" >&2; exit 1; }
    [ "$(sha_of "$PUB_DIR/test.jsonl")" = "$EXPECTED_TEST" ] || { echo "test sha mismatch in $PUB_DIR" >&2; exit 1; }
    [ "$(sha_of "$PUB_DIR/own_test.jsonl")" = "$EXPECTED_OWN_TEST" ] || { echo "own_test sha mismatch in $PUB_DIR" >&2; exit 1; }
    [ -f "$PUB_DIR/manifest.json" ] || { echo "missing $PUB_DIR/manifest.json" >&2; exit 1; }
    hf buckets info "$BUCKET" --json | python3 -c 'import json, sys; sys.exit(not json.load(sys.stdin)["private"])' || { echo "bucket $BUCKET is not private" >&2; exit 1; }
    echo "Staging code $stem sha256=$sha"
    hf buckets cp "$tarball" "hf://buckets/$BUCKET/code/$stem.tar.gz"
    for f in manifest.json own_train.jsonl own_test.jsonl; do
        hf buckets cp "$PUB_DIR/$f" "hf://buckets/$BUCKET/$PUB_REMOTE/$f"
    done
    echo "Staged: hf://buckets/$BUCKET/code/$stem.tar.gz (sha256 $sha)"
    echo "Staged: hf://buckets/$BUCKET/$PUB_REMOTE/{manifest.json,own_train.jsonl,own_test.jsonl} (verified own_train $EXPECTED_OWN_TRAIN, test $EXPECTED_TEST)"
    echo "Next: bash finpilot/hf_train_v5.sh smoke"
}

launch() {
    local stem tarball sha pub run usd timeout_s name
    local -a gate_extra extra
    local namespace=${HF_NAMESPACE:?Set HF_NAMESPACE to the job namespace}
    stem=$(git rev-parse HEAD)
    tarball=/tmp/b38-v5-$stem.tar.gz
    [ -f "$tarball" ] || { echo "missing $tarball; run stage first" >&2; exit 1; }
    sha=$(sha_of "$tarball")
    pub=/finpilot-bucket/$PUB_REMOTE/manifest.json
    gate_extra=()
    [ "${B38_DRY:-}" = 1 ] && gate_extra+=(--dry)
    if [ "$1" = smoke ]; then
        run=B38-v5-smoke; usd=2.50; timeout_s=1800; name=b38-v5-smoke
        extra=(--max_steps=3 --eval_steps=3 --save_strategy=steps --save_steps=3)
    else
        run=B38-v5-train; usd=20.00; timeout_s=${HF_TIMEOUT_S:-12600}; name=b38-v5-train
        gate_extra+=(--smoke B38-v5-smoke)
        extra=(--save_strategy=steps --save_steps=25)
    fi
    "$OPS/factory/launch" "$run" --cwd "$PWD" --usd "$usd" ${gate_extra[@]+"${gate_extra[@]}"} -- \
        hf jobs run --namespace "$namespace" --attempts 1 --detach --secrets HF_TOKEN \
        --env "HF_NAMESPACE=$namespace" --env "FINPILOT_BUCKET=$BUCKET" \
        --volume "hf://buckets/$BUCKET:/finpilot-bucket:ro" \
        --volume "$MODEL_VOLUME" \
        --env PYTHONPATH=/workspace --env HF_HOME=/tmp/hf --env TMPDIR=/tmp \
        --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        --flavor h200 --timeout "${timeout_s}s" --name "$name" \
        "$IMAGE" -- bash -euc "$BOOTSTRAP" _ "$stem" "$sha" "$pub" "${extra[@]}"
}

case ${1:-} in
    stage) stage ;;
    smoke) launch smoke ;;
    train) launch train ;;
    *) echo "usage: bash finpilot/hf_train_v5.sh {stage|smoke|train}" >&2; exit 2 ;;
esac
