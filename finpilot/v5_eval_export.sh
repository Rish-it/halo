#!/usr/bin/env bash
# Export a saved attention adapter for packed Mini using the local Hopper image.
set -euo pipefail

if [[ $# != 3 ]]; then
    printf 'Usage: bash %s RAW_ADAPTER MINI_METADATA ENGINE_OUTPUT\n' "$0" >&2
    exit 2
fi
raw=$(cd "$1" && pwd -P)
metadata=$(cd "$2" && pwd -P)
output_parent=$(cd "$(dirname "$3")" && pwd -P)
output_name=$(basename "$3")
test -s "$raw/adapter_config.json"
test -s "$raw/adapter_model.safetensors"

docker run --rm -i --platform linux/amd64 --network none \
    -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 -e PYTHONPATH=/workspace \
    -v "$raw:/raw-adapter:ro" -v "$metadata:/mini-metadata:ro" -v "$output_parent:/output" \
    --entrypoint python public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5 - "$output_name" <<'PY'
import hashlib
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from halo.entrypoints.engine_adapter_export import export_engine_adapter
from halo.models.moe.family_specs import INKLING2_LOOP

raw = Path("/raw-adapter")
metadata = Path("/mini-metadata")
for filename, expected in (
    ("config.json", "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2"),
    ("model.safetensors.index.json", "c1631065b7b00787993522dddc66a68b3abee869192977fb3dcb796e63bc5838"),
):
    if hashlib.sha256((metadata / filename).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Mini metadata differs from the pinned release: {filename}")

config = json.loads((raw / "adapter_config.json").read_text())
base = "thinkingmachines/Inkling-2-Mini"
revision = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
supported_bases = (base, "/tmp/mini-local", "/mnt/halo/models/Inkling-2-Mini")
if (
    config.get("base_model_name_or_path") not in supported_bases
    or config.get("revision") not in (None, revision)
    or config.get("r") != 16
):
    raise ValueError("Expected rank-16 PEFT trained on the pinned Mini release")
config["base_model_name_or_path"] = str(metadata)
with TemporaryDirectory(prefix="b40-export.") as directory:
    adapter = Path(directory)
    (adapter / "adapter_config.json").write_text(json.dumps(config))
    shutil.copyfile(raw / "adapter_model.safetensors", adapter / "adapter_model.safetensors")
    # R21 verified offline Mini attention export against the packed vLLM engine.
    object.__setattr__(INKLING2_LOOP, "adapter_sync_backends", ("vllm",))
    export_engine_adapter(str(adapter), f"/output/{sys.argv[1]}", rollout_backend="vllm")
PY

shasum -a 256 "$output_parent/$output_name/adapter_config.json" "$output_parent/$output_name/adapter_model.safetensors"
