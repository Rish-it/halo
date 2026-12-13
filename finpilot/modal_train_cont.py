"""Run the FinPilot v6 continuation recipe on Modal H200."""

# ruff: noqa: T201

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import modal

from finpilot import modal_app
from finpilot.recipe_pin import parse_continuation_lr_argv, strip_training_state

BUCKET = "Rishh00/finpilot-runs"
RECIPE = Path("finpilot/sft-v5.yaml")
LOCAL_MINI = Path("/tmp/mini-local")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
SMOKE_TIMEOUT = 500
MAX_TIMEOUT = 6200  # ~$11.07 at the measured ~$6.43/h for this function: keeps a 200-step run under its $11.10 cap
app = modal_app.app
volume = modal_app.vol


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _lr_args(continuation_lr: str = "") -> list[str]:
    peak = continuation_lr or os.environ.get("FINPILOT_CONTINUATION_LR")
    if not peak:
        raise ValueError("Set FINPILOT_CONTINUATION_LR to an explicit continuation learning rate")
    args = [peak]
    allow_peak = os.environ.get("FINPILOT_ALLOW_SCRATCH_PEAK", "0")
    if allow_peak not in {"0", "1"}:
        raise ValueError("FINPILOT_ALLOW_SCRATCH_PEAK must be 0 or 1")
    if allow_peak == "1":
        args.append("--allow-scratch-peak")
    parse_continuation_lr_argv(args)
    return args


def _code_commit() -> str:
    """Modal ships the working tree, so only a clean checkout makes the logged commit the code that ran."""
    if subprocess.run(
        ["git", "status", "--porcelain"], cwd=modal_app.CHECKOUT, capture_output=True, text=True, check=True
    ).stdout:
        raise ValueError(f"Commit or discard changes in {modal_app.CHECKOUT} before launching")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=modal_app.CHECKOUT, text=True).strip()


def _input_paths(data_file: Path, test_file: Path, adapter_dir: Path) -> dict[str, Path]:
    return {
        "continuation.jsonl": data_file,
        "test.jsonl": test_file,
        **{f"adapter/{name}": adapter_dir / name for name in ADAPTER_FILES},
    }


def _prepare_recipe(scratch: Path, *, smoke: bool) -> None:
    import yaml  # noqa: PLC0415 - installed in the Halo worker image

    recipe = yaml.safe_load((modal_app.WORKSPACE / RECIPE).read_text())
    revision = modal_app.MINI.with_suffix(".revision").read_text().strip()
    if revision != recipe["model_revision"]:
        raise ValueError(
            f"Staged Mini revision {revision} differs from the recipe revision {recipe['model_revision']}"
        )
    for name in ("config.json", "model.safetensors.index.json", "model-00001-of-00001.safetensors"):
        if not (modal_app.MINI / name).stat().st_size:
            raise ValueError(f"The staged Mini model has an empty {name}")
    recipe["log_decoded_samples"] = smoke
    (scratch / RECIPE).parent.mkdir()
    (scratch / RECIPE).write_text(yaml.safe_dump(recipe))


def _adapter_schema(directory: Path) -> dict:
    from safetensors import safe_open  # noqa: PLC0415 - installed in the Halo worker image

    config = json.loads((directory / ADAPTER_FILES[0]).read_text())
    with safe_open(directory / ADAPTER_FILES[1], framework="np") as tensors:
        keys = tensors.keys()
        shapes = {key: tensors.get_slice(key).get_shape() for key in keys}
    if not shapes:
        raise ValueError(f"The adapter in {directory} is empty")
    return {"rank": config["r"], "alpha": config["lora_alpha"], "shapes": shapes}


def _train(staged: Path, output: Path, steps: int, lr_args: list[str], deadline: float) -> dict[str, Path]:
    log_path = output / "logs/train.log"
    log_path.parent.mkdir()
    with TemporaryDirectory(prefix="finpilot-cont-", dir="/tmp") as temp, log_path.open("w", buffering=1) as log:
        scratch = Path(temp)
        _prepare_recipe(scratch, smoke=steps == 3)
        gpu_free_mib = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
        ).strip()
        if not gpu_free_mib.isdecimal() or int(gpu_free_mib) < 92000:
            raise RuntimeError("Need one GPU with at least 92,000 MiB free")
        workspace = modal_app.WORKSPACE
        env = {**os.environ, "PYTHONPATH": f"{workspace}:{workspace / 'finpilot'}", "HF_HUB_OFFLINE": "1"}
        print(f"steps={steps} continuation_lr={lr_args[0]}", file=log)
        LOCAL_MINI.symlink_to(modal_app.MINI, target_is_directory=True)
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "finpilot.train_v6",
                    staged,
                    staged / "adapter",
                    scratch,
                    str(steps),
                    *lr_args,
                ],
                cwd=scratch,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=deadline - monotonic(),
            )
        finally:
            LOCAL_MINI.unlink()

        checkpoint = scratch / "checkpoints" / f"checkpoint-{steps}"
        strip_training_state(checkpoint)
        # Copy to the volume before any check, so a failed check never loses a paid run's adapter.
        (output / "checkpoint").mkdir()
        for name in ADAPTER_FILES:
            shutil.copyfile(checkpoint / name, output / "checkpoint" / name)
        if _adapter_schema(checkpoint) != _adapter_schema(staged / "adapter"):
            raise ValueError("Saved adapter rank, alpha or tensor shapes differ from the source adapter")
        if steps == 3:
            for name in ("train_sample.txt", "eval_sample.txt"):
                sample = output / "logs" / name
                shutil.copyfile(scratch / "checkpoints/log" / name, sample)
                print(f"tokenizer_render_sha256 {name} {_sha256(sample)}", file=log)
    return {f"checkpoint/{name}": output / "checkpoint" / name for name in ADAPTER_FILES}


def _run(run: str, steps: int, lr_args: list[str], digests: dict[str, str], timeout_seconds: int) -> None:
    from huggingface_hub import HfApi  # noqa: PLC0415 - installed in the Halo worker image

    deadline = monotonic() + timeout_seconds - 30
    api = HfApi(token=True)
    if not api.bucket_info(BUCKET).private:
        raise RuntimeError(f"Expected {BUCKET} to be private")
    with modal_app._job(run):
        root = modal_app.ROOT
        staged = root / "continuation-inputs" / run
        for name, digest in digests.items():
            if _sha256(staged / name) != digest:
                raise ValueError(f"Staged {name} does not match SHA-256 {digest}")
        output = root / "results" / run
        output.mkdir()
        # Keep the run claimed if Modal reschedules the input after a worker crash.
        volume.commit()
        print(f"run={run} input_sha256={json.dumps(digests, sort_keys=True)}", flush=True)
        artifacts = {}
        try:
            artifacts = _train(staged, output, steps, lr_args, deadline)
        finally:
            log = output / "logs/train.log"
            if log.is_file():
                artifacts["logs/train.log"] = log
            if artifacts:
                api.batch_bucket_files(BUCKET, add=[(path, f"jobs/{run}/{name}") for name, path in artifacts.items()])


run_continuation = app.function(
    image=modal_app.halo_image.add_local_file(modal_app.CHECKOUT / RECIPE, str(modal_app.WORKSPACE / RECIPE)),
    volumes=modal_app.gpu["volumes"],
    gpu=modal_app.gpu["gpu"],
    cpu=8,
    memory=131072,
    retries=0,
    timeout=SMOKE_TIMEOUT,
    startup_timeout=45,
    scaledown_window=2,
)(_run)


@app.local_entrypoint()
def continue_sft(
    run: str,
    data_file: str,
    test_file: str,
    adapter_dir: str,
    steps: int,
    timeout_seconds: int,
    continuation_lr: str = "",
) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", run):
        raise ValueError("Run name must use letters, numbers, underscores or hyphens")
    timeout_limit = SMOKE_TIMEOUT if steps == 3 else MAX_TIMEOUT
    if steps not in {3, 125, 200} or not 30 < timeout_seconds <= timeout_limit:
        raise ValueError(f"Use 3, 125 or 200 steps and a timeout between 31 and {timeout_limit} seconds")
    if os.environ.get("MODAL_PROFILE") != "rishitsharmar89":
        raise ValueError("Launch through the factory using the rishitsharmar89 Modal profile")
    print(f"run={run} code_commit={_code_commit()}", flush=True)
    lr_args = _lr_args(continuation_lr)
    # The factory hook refuses env prefixes on launch lines, so the LR comes as an argument
    # and the token from the local huggingface_hub login instead of the environment.
    token_file = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "token"
    token = os.environ.get("HF_TOKEN") or (token_file.read_text().strip() if token_file.is_file() else "")
    if not token:
        raise ValueError("Log in with the hf CLI or set HF_TOKEN before launching")
    secret = modal.Secret.from_dict({"HF_TOKEN": token})
    paths = _input_paths(Path(data_file).expanduser(), Path(test_file).expanduser(), Path(adapter_dir).expanduser())
    digests = {name: _sha256(path) for name, path in paths.items()}
    with volume.batch_upload() as upload:
        for name, path in paths.items():
            upload.put_file(path, f"/continuation-inputs/{run}/{name}")
    call = run_continuation.with_options(timeout=timeout_seconds, secrets=[secret]).spawn(
        run, steps, lr_args, digests, timeout_seconds
    )
    print(f"run={run} function_call_id={call.object_id}", flush=True)
    call.get()
