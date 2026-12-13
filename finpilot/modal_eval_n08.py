"""Run the paired B44 India-200 eval on Modal H200, matching HF job 6b1bd82e (hopper-1.3.0, archive 8c6ee1aa, batch 8, thinking off)."""

# ruff: noqa: T201

import hashlib
import json
import os
import re
import shutil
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
DATA_SHA = "84e00f46bb0a8a42d7ffbf7e421955801ea623679b64ad6b612ada746e7b492e"
V7_DIR = "jobs/6b1bc7c27e960a4a63383cca/checkpoint"
V7_SHA = {
    "adapter_config.json": "f707eefaad3a01b3175540ab79572c98310bb2a97b33cf45df82b839881d4710",
    "adapter_model.safetensors": "fd9ae317667cca004220e0b8c2c22582ba81af87c337389589536410c70573ee",
}
MINI_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
TIMEOUT = 2350  # matches 6b1bd82e timeout; ~$4.20 at ~$6.43/h
RESERVE = 40  # seconds kept for the results upload
LOCAL_MINI = Path("/tmp/mini-local")
app = modal_app.app


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fetch(api, remote: str, local: Path, digest: str) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    api.download_bucket_files(BUCKET, [(remote, local)], raise_on_missing_files=True)
    if _sha256(local) != digest:
        raise ValueError(f"{remote} does not match SHA-256 {digest}")


def _stage(
    api, work: Path, adapter_dir: str = V7_DIR, adapter_sha: dict[str, str] | None = None, arm: str = "v7"
) -> Path:
    """Fetch and verify the code archive, the frozen India-200 file and the raw PEFT adapter; return the repo root."""
    sha_map = V7_SHA if adapter_sha is None else adapter_sha
    repo = work / "repo"
    archive = work / "code.tar.gz"
    _fetch(api, f"code/{ARCHIVE}.tar.gz", archive, ARCHIVE)
    with tarfile.open(archive) as tar:
        tar.extractall(repo, filter="data")
    if _sha256(repo / "data/india-200.jsonl") != DATA_SHA:
        raise ValueError("india-200.jsonl does not match the frozen SHA-256")
    for name in ADAPTER_FILES:
        _fetch(api, f"{adapter_dir}/{name}", work / arm / name, sha_map[name])
    return repo


def _upload(api, results: Path, run: str) -> None:
    files = [
        (path, f"jobs/{run}/results/{path.relative_to(results).as_posix()}")
        for path in sorted(results.rglob("*"))
        if path.is_file() and path.suffix in {".json", ".jsonl", ".log"}
    ]
    if files:
        api.batch_bucket_files(BUCKET, add=files)


def _arm(arm: str, repo: Path, work: Path, results: Path, remaining) -> dict:
    """Merge the PEFT adapter and run v5_eval india (batch 8, thinking off) matching HF job 6b1bd82e."""
    merged = work / f"merged-{arm}"
    arm_out = results / arm
    arm_out.mkdir()
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": f"{repo}:{modal_app.WORKSPACE}",
    }
    merge_command = [
        sys.executable,
        str(modal_app.WORKSPACE / "scripts/after_training/merge_peft_adapters.py"),
        "--adapter_dir",
        str(work / arm),
        "--output_dir",
        str(merged),
        "--task",
        "causal_lm",
        "--dtype",
        "bfloat16",
        "--device_map",
        "auto",
    ]
    eval_command = [
        sys.executable,
        "-m",
        "finpilot.v5_eval",
        "india",
        "--data",
        "data",
        "--out",
        str(arm_out),
        "--model",
        str(merged),
        "--seconds",
        str(remaining()),
        "--python",
        sys.executable,
    ]
    started = monotonic()
    try:
        with (results / f"{arm}.log").open("w") as log:
            subprocess.run(merge_command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=remaining())
            eval_command[eval_command.index("--seconds") + 1] = str(remaining())
            subprocess.run(eval_command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=remaining())
    finally:
        shutil.rmtree(merged, ignore_errors=True)
    return {"arm": arm, "exit": 0, "wall_s": round(monotonic() - started, 1)}


def _run(
    run: str,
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

    modal_app.vol.reload()
    if modal_app.MINI.with_suffix(".revision").read_text().strip() != MINI_REVISION:
        raise ValueError(f"Staged Mini revision differs from {MINI_REVISION}")
    arm_name = modal_app.eval_arm_name(run, adapter_dir, "v7", V7_DIR)
    with TemporaryDirectory(prefix="n08-", dir="/tmp") as temp:
        work = Path(temp)
        results = work / "results"
        results.mkdir()
        timings = results / "timings.jsonl"

        def record(row: dict) -> None:
            with timings.open("a") as sink:
                sink.write(json.dumps(row) + "\n")

        try:
            repo = _stage(api, work, adapter_dir=adapter_dir, adapter_sha=adapter_sha, arm=arm_name)
            if shutil.disk_usage("/tmp").free < 55 * 2**30:
                raise RuntimeError("Need 55 GiB free in /tmp")
            if LOCAL_MINI.is_symlink():
                LOCAL_MINI.unlink()
            LOCAL_MINI.symlink_to(modal_app.MINI, target_is_directory=True)
            if not (LOCAL_MINI / "model-00001-of-00001.safetensors").stat().st_size:
                raise ValueError("Staged Mini weights are empty")
            record(_arm(arm_name, repo, work, results, remaining))
        finally:
            record({"step": "total", "wall_s": round(monotonic() - started, 1)})
            _upload(api, results, run)


run_eval = app.function(
    image=modal_app.halo_image,
    volumes={str(modal_app.ROOT): modal_app.vol},
    gpu="H200",
    cpu=8,
    memory=131072,
    retries=0,
    timeout=TIMEOUT,
    startup_timeout=45,
    scaledown_window=2,
)(_run)


@app.local_entrypoint()
def eval_n08(
    run: str,
    adapter_dir: str = "",
    config_sha: str = "",
    weights_sha: str = "",
) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", run):
        raise ValueError("Run name must use letters, numbers, underscores or hyphens")
    resolved_dir, resolved_sha = modal_app.resolve_adapter_args(
        adapter_dir, config_sha, weights_sha, V7_DIR, V7_SHA
    )
    if os.environ.get("MODAL_PROFILE") != "rishitsharmar89":
        raise ValueError("Launch through the factory using the rishitsharmar89 Modal profile")
    print(f"run={run} adapter_dir={resolved_dir} code_commit={_code_commit()}", flush=True)
    token_file = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "token"
    token = os.environ.get("HF_TOKEN") or (token_file.read_text().strip() if token_file.is_file() else "")
    if not token:
        raise ValueError("Log in with the hf CLI or set HF_TOKEN before launching")
    call = run_eval.with_options(secrets=[modal.Secret.from_dict({"HF_TOKEN": token})]).spawn(
        run, TIMEOUT, resolved_dir, resolved_sha
    )
    print(f"run={run} function_call_id={call.object_id}", flush=True)
    call.get()
