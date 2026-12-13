"""Run the B44/N10 v7 packed, fresh, or departments-240 eval on Modal H200, matching the HF B44 job (HF Jobs cannot pull the vLLM image)."""

# ruff: noqa: T201

import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import modal

from finpilot import modal_app
from finpilot.modal_train_cont import ADAPTER_FILES, BUCKET, _code_commit

ARCHIVE = "8c6ee1aaec59e34d89d9f552ba1ec1094678dc38a0b839621ca565b13273a01b"
RUNTIME = "04a72c3532e7a7bd0d2af3cdbd397c24b92fbcdc27701ae8ca08ef313d8d3116"
DATA_SHA = "87cce021968dd38e3f5aca9dca4cc6cf415b574547d33207b8117c32e841193f"
# vLLM serves the engine adapter, not the raw PEFT checkpoint (jobs/6b1bc7c27e960a4a63383cca/checkpoint, weights
# fd9ae317..., config f707eefa...). Export it on CPU with finpilot/v5_eval_export.sh and upload it to V7_DIR.
V7_DIR = "code/n02-v7-adapters/fd9ae317667cca004220e0b8c2c22582ba81af87c337389589536410c70573ee/f707eefaad3a01b3175540ab79572c98310bb2a97b33cf45df82b839881d4710"
V7_SHA = {
    "adapter_config.json": "702535a9d412d9a33e9b5dc1eef276a8fa18f537aad2c13ce4384f7d6cb3d10d",
    "adapter_model.safetensors": "08ff1b309e21a33f94189c03a8be63ac6e7c4966b3e64242af68d3bad0eb9af1",
}
MINI_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
DEPT_DATA = Path("finpilot/candidates/all_departments.jsonl")
DEPT_SHA = "95c49653a3bd5c69699d56067a23eae95da3c9da8feb5239d90490b62db85824"
DEPT_COUNT = 240
SEED = 9131
TIMEOUTS = {"packed": 1100, "fresh": 2000, "departments": 670}
RESERVE = 40  # seconds kept for the results upload
FRESH_MIN, FRESH_MAX = 1718, 1750
LOCAL_MINI = Path("/tmp/mini-local")
RUNTIME_DIR = Path("/b33-runtime")
PACKED = """
import sys
from pathlib import Path
from types import SimpleNamespace
from finpilot import v5_eval

out, adapter, seconds = sys.argv[1:]
v5_eval.PACKED_LANES = tuple(row for row in v5_eval.PACKED_LANES if row[0] == "v5" and row[1] != "departments")
v5_eval.run_packed(SimpleNamespace(
    seconds=int(seconds), data=Path("data"), out=Path(out), model=Path("/tmp/mini-local"),
    adapter=Path(adapter), bfcl_python=sys.executable,
))
"""
DEPARTMENTS = """
import hashlib
import json
import sys
from pathlib import Path
from time import monotonic
from finpilot import eval_agent, public_eval, v5_eval
from finpilot.public_eval_vllm import VllmGenerator, serve_mini

out, adapter, arm, data_path, expected_sha, expected_count, seconds = sys.argv[1:]
path = Path(data_path)
with path.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha:
        raise ValueError(f"{data_path} does not match SHA-256 {expected_sha}")
items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
count = int(expected_count)
if len(items) != count or len({item["id"] for item in items}) != count:
    raise ValueError(f"{data_path} requires {count} unique items, got {len(items)}")
out_dir = Path(out)
log = out_dir / "departments.vllm.log"
generator = VllmGenerator(
    "/tmp/mini-local", public_eval.MAX_MODEL_LEN, eval_agent.MAX_NEW_TOKENS,
    monotonic() + int(seconds), adapter,
)
settings = {
    **generator.settings,
    "max_new_tokens": generator.max_new_tokens,
    "max_model_len": generator.max_model_len,
    "server_log": str(log),
    "checkpoint": arm,
}
with serve_mini(generator, log):
    report = v5_eval.evaluate_india(items, v5_eval.india_generator(generator), settings, candidates=True)
v5_eval.write_report(out_dir / f"departments-{arm}.json", report)
if not report["complete"]:
    raise RuntimeError(f"Incomplete departments-240 run for {arm}")
"""
app = modal_app.app
volume = modal_app.vol


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fetch(api, remote: str, local: Path, digest: str) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    api.download_bucket_files(BUCKET, [(remote, local)], raise_on_missing_files=True)
    if _sha256(local) != digest:
        raise ValueError(f"{remote} does not match SHA-256 {digest}")


def _require_engine_names(weights: Path) -> None:
    """Fail before the GPU starts if the adapter holds raw PEFT names (vLLM add_lora rejects them)."""
    with weights.open("rb") as stream:
        header = json.loads(stream.read(struct.unpack("<Q", stream.read(8))[0]))
    if not any(".attn.w" in key for key in header) or any(".linear." in key for key in header):
        raise ValueError(f"{weights} is not an engine adapter (expected ...attn.wk_dv names, got raw PEFT names)")


def _stage(
    api,
    work: Path,
    adapter_dir: str = V7_DIR,
    adapter_sha: dict[str, str] | None = None,
    arm: str = "v7",
    *,
    include_archive: bool = True,
) -> Path:
    """Fetch and verify the code archive, runtime kit, data and engine adapter; return the client python."""
    sha_map = V7_SHA if adapter_sha is None else adapter_sha
    if include_archive:
        repo = work / "repo"
        archive = work / "code.tar.gz"
        _fetch(api, f"code/{ARCHIVE}.tar.gz", archive, ARCHIVE)
        with tarfile.open(archive) as tar:
            tar.extractall(repo, filter="data")
        _fetch(api, f"code/n02-v7-data/{DATA_SHA}/continuation.jsonl", work / "corpus/continuation.jsonl", DATA_SHA)
    runtime = work / "runtime.tar.gz"
    _fetch(api, f"code/{RUNTIME}.tar.gz", runtime, RUNTIME)
    RUNTIME_DIR.mkdir(exist_ok=True)
    with tarfile.open(runtime) as outer, outer.extractfile("runtime.tar") as inner, tarfile.open(fileobj=inner) as tar:
        tar.extractall(RUNTIME_DIR, filter="fully_trusted")  # ponytail: our own sha-pinned kit, holds a venv with symlinks
    for name in ADAPTER_FILES:
        _fetch(api, f"{adapter_dir}/{name}", work / arm / name, sha_map[name])
    _require_engine_names(work / arm / ADAPTER_FILES[1])
    return RUNTIME_DIR / "venv/bin/python"


def _upload(api, results: Path, run: str) -> None:
    files = [
        (path, f"jobs/{run}/results/{path.relative_to(results).as_posix()}")
        for path in sorted(results.rglob("*"))
        if path.is_file() and path.suffix in {".json", ".jsonl", ".log"} and "gen" not in path.relative_to(results).parts
    ]
    if files:
        api.batch_bucket_files(BUCKET, add=files)


def _run(
    run: str,
    mode: str,
    timeout_seconds: int,
    adapter_dir: str = V7_DIR,
    adapter_sha: dict[str, str] | None = None,
) -> None:
    from huggingface_hub import HfApi  # noqa: PLC0415 - installed in the Halo worker image

    started = monotonic()
    api = HfApi(token=True)
    if not api.bucket_info(BUCKET).private:
        raise RuntimeError(f"Expected {BUCKET} to be private")

    def remaining() -> int:
        left = int(timeout_seconds - (monotonic() - started) - RESERVE)
        if left <= 0:
            raise TimeoutError("Eval setup exhausted the timeout")
        return left

    volume.reload()
    if modal_app.MINI.with_suffix(".revision").read_text().strip() != MINI_REVISION:
        raise ValueError(f"Staged Mini revision differs from {MINI_REVISION}")
    arm = modal_app.eval_arm_name(run, adapter_dir, "v7", V7_DIR)
    with TemporaryDirectory(prefix="b44-eval-", dir="/tmp") as temp:
        work = Path(temp)
        results = work / "results"
        results.mkdir()
        try:
            client = _stage(
                api,
                work,
                adapter_dir=adapter_dir,
                adapter_sha=adapter_sha,
                arm=arm,
                include_archive=mode != "departments",
            )
            if LOCAL_MINI.is_symlink():
                LOCAL_MINI.unlink()
            LOCAL_MINI.symlink_to(modal_app.MINI, target_is_directory=True)
            repo = modal_app.WORKSPACE if mode == "departments" else work / "repo"
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "VLLM_SERVER_DEV_MODE": "0", "HF_HUB_OFFLINE": "1"}
            if mode == "departments":
                env["PYTHONPATH"] = f"{repo}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(repo)
                data_path = repo / DEPT_DATA
                if _sha256(data_path) != DEPT_SHA:
                    raise ValueError(f"{DEPT_DATA} does not match SHA-256 {DEPT_SHA}")
                command = [client, "-", results, work / arm, arm, data_path, DEPT_SHA, str(DEPT_COUNT), str(remaining())]
                subprocess.run(command, input=DEPARTMENTS, text=True, cwd=repo, env=env, check=True, timeout=remaining())
            elif mode == "packed":
                command = [client, "-", results, work / arm, str(remaining())]
                subprocess.run(command, input=PACKED, text=True, cwd=repo, env=env, check=True, timeout=remaining())
            else:
                seconds = remaining()
                if seconds < FRESH_MIN:
                    raise TimeoutError(f"Need {FRESH_MIN}s for the fresh eval, have {seconds}s")
                seconds = min(seconds, FRESH_MAX)
                command = [
                    client, "-m", "finpilot.fresh_eval", "--seed", str(SEED), "--model", LOCAL_MINI,
                    "--adapter", work / arm, "--out", results / arm, "--seconds", str(seconds),
                    "--cache", "data/public-eval", "--bfcl-python", client,
                    "--train-split", "data/india-train-original.jsonl", "--corpus", work / "corpus/continuation.jsonl",
                ]
                subprocess.run(command, cwd=repo, env=env, check=True, timeout=remaining())
        finally:
            _upload(api, results, run)


run_eval = app.function(
    image=modal_app.vllm_image,
    volumes={str(modal_app.ROOT): volume},
    gpu="H200",
    cpu=8,
    memory=131072,
    retries=0,
    timeout=max(TIMEOUTS.values()),
    startup_timeout=45,
    scaledown_window=2,
)(_run)


@app.local_entrypoint()
def eval_b44(
    run: str,
    mode: str,
    adapter_dir: str = "",
    config_sha: str = "",
    weights_sha: str = "",
) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", run):
        raise ValueError("Run name must use letters, numbers, underscores or hyphens")
    if mode not in TIMEOUTS:
        raise ValueError("Use mode packed, fresh or departments")
    resolved_dir, resolved_sha = modal_app.resolve_adapter_args(
        adapter_dir, config_sha, weights_sha, V7_DIR, V7_SHA
    )
    if os.environ.get("MODAL_PROFILE") != "rishitsharmar89":
        raise ValueError("Launch through the factory using the rishitsharmar89 Modal profile")
    print(f"run={run} mode={mode} adapter_dir={resolved_dir} code_commit={_code_commit()}", flush=True)
    token_file = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "token"
    token = os.environ.get("HF_TOKEN") or (token_file.read_text().strip() if token_file.is_file() else "")
    if not token:
        raise ValueError("Log in with the hf CLI or set HF_TOKEN before launching")
    call = run_eval.with_options(timeout=TIMEOUTS[mode], secrets=[modal.Secret.from_dict({"HF_TOKEN": token})]).spawn(
        run, mode, TIMEOUTS[mode], resolved_dir, resolved_sha
    )
    print(f"run={run} function_call_id={call.object_id}", flush=True)
    call.get()
