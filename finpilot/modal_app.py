"""FinPilot jobs for the Halo Hopper image. HF Jobs runs the same functions as Modal."""

# Job diagnostics go to stdout on both platforms.
# ruff: noqa: T201

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from contextlib import contextmanager, suppress
from itertools import islice
from pathlib import Path
from time import monotonic, time

WORKSPACE = Path("/workspace")
CHECKOUT = Path(__file__).resolve().parents[1]
ROOT = Path("/mnt/halo")
BASE = "thinkingmachines/Inkling-2-Mini"
MINI = ROOT / "models/Inkling-2-Mini"
RECIPE = Path("examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml")
MASKING = Path("halo/data/completion_spans.py")
MASKING_SHA256 = "08a199f0ab9be7abc9530735d880cfa6b40fd1d9dcff4ac98d7360361c859b29"
EVAL_TIMEOUT = 3600
V3_BUDGET_SECONDS = {"smoke": 520, "train": 6100, "eval200": 2470, "regression": 800}
V3_MERGE_RESERVE_SECONDS = 150
V3_RUN = "sft-v3"
V3_GUARD = Path("finpilot/sft_v3_guard.py")
EXTRA_WORKER_FILES = (V3_GUARD, *(Path("finpilot") / name for name in ("fintax.py", "fintools_us.py", "fintools_uk.py")))
INDIA_EVAL_SHA256 = "84e00f46bb0a8a42d7ffbf7e421955801ea623679b64ad6b612ada746e7b492e"
REGRESSION_SHA256 = "daac79336c6fd3b5fa293a0bafbb5c11d6c88ba05a232f55ca9f47fb3b6069d6"
REGRESSION_SCORER_SHA256 = "483eb91e894bf63bf8866b4e71566408ef4bbcfd17a6589b0f6c7c12e27cc502"
V3_BILLING_RATE = 0.00177496
vol = None


def _verify_masking(checkout):
    digest = hashlib.sha256((checkout / MASKING).read_bytes()).hexdigest()
    if digest != MASKING_SHA256:
        raise RuntimeError(f"{MASKING} sha256={digest}; expected the pinned tool-span fix {MASKING_SHA256}")


def _supports_eval_runner(workspace=None):
    # Modal mounts this file outside the worker's checkout.
    runner = (WORKSPACE if workspace is None else workspace) / "finpilot" / "eval_agent.py"
    help_result = subprocess.run([sys.executable, runner, "--help"], capture_output=True, text=True)
    flags = set(re.findall(r"(?<!\S)--[\w-]+(?=\s|$)", help_result.stdout))
    return help_result.returncode == 0 and {"--seed", "--thinking", "--batch-size"} <= flags


def _require_eval_runner():
    if not _supports_eval_runner():
        raise RuntimeError(f"Mount the current checkout at {WORKSPACE}; eval_agent.py must expose --seed, --thinking, and --batch-size")


def _reject_nonempty_output(path):
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Output path is in use: {path}. Choose a new run name or move the existing output.")


def resolve_adapter_args(
    adapter_dir: str,
    config_sha: str,
    weights_sha: str,
    default_dir: str,
    default_sha: dict[str, str],
) -> tuple[str, dict[str, str]]:
    """Return a validated bucket adapter directory and SHA-256 map, defaulting when omitted."""
    overrides = (adapter_dir, config_sha, weights_sha)
    if not any(overrides):
        return default_dir, dict(default_sha)
    if not all(overrides):
        raise ValueError("Pass --adapter-dir, --config-sha, and --weights-sha together")
    cleaned = adapter_dir.strip("/")
    if not cleaned or ".." in Path(cleaned).parts:
        raise ValueError(f"Invalid bucket adapter path: {adapter_dir!r}")
    for label, digest in (("config_sha", config_sha), ("weights_sha", weights_sha)):
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"{label} must be a 64-character lowercase SHA-256 hex digest")
    return cleaned, {"adapter_config.json": config_sha, "adapter_model.safetensors": weights_sha}


def eval_arm_name(run: str, adapter_dir: str, default: str, default_dir: str = "") -> str:
    """Derive the local arm folder/label so v8 runs write distinct output names."""
    if default_dir and adapter_dir.strip("/") == default_dir.strip("/"):
        return default
    return "v8" if "v8" in run.lower() or "v8" in adapter_dir.lower() else default


@contextmanager
def _job(name):
    started = monotonic()
    try:
        import halo  # noqa: PLC0415 - available in the worker image

        source = Path(halo.__file__).resolve()
        print(f"halo.__file__={source}", flush=True)
        if source != WORKSPACE / "halo/__init__.py":
            raise RuntimeError("Set PYTHONPATH to the checkout mounted at /workspace")
        _verify_masking(WORKSPACE)
        print(f"{MASKING} sha256={MASKING_SHA256}", flush=True)
        if vol is not None:
            vol.reload()
        try:
            for folder in ("hf", "tmp", "checkpoints", "models", "results", "configs"):
                (ROOT / folder).mkdir(parents=True, exist_ok=True)
            yield
        finally:
            if vol is not None:
                vol.commit()
    finally:
        print(f"{name} elapsed_seconds={monotonic() - started:.2f}", flush=True)


def inspect(data_file: str = "/mnt/halo/data/train.jsonl", n: int | None = None):
    with _job("inspect"):
        from huggingface_hub import HfApi, snapshot_download  # noqa: PLC0415
        from jinja2 import TemplateError  # noqa: PLC0415
        from transformers import AutoTokenizer  # noqa: PLC0415

        from halo.data.conversation import parse_tool_call_arguments, resolve_row_tools  # noqa: PLC0415

        if n is not None and n < 1:
            raise ValueError("n must be positive")
        revision_file = MINI.with_suffix(".revision")
        if revision_file.is_file():
            revision = revision_file.read_text().strip()
        else:
            revision = HfApi().model_info(BASE, token=False).sha
            snapshot_download(BASE, revision=revision, local_dir=MINI, token=False)
            revision_file.write_text(revision)

        tokenizer = AutoTokenizer.from_pretrained(MINI, local_files_only=True)
        shown = False
        maximum = 0
        count = 0
        with open(data_file) as rows:
            for count, line in enumerate(islice(rows, n), 1):
                row = json.loads(line)
                messages = parse_tool_call_arguments(row["messages"])
                tools = resolve_row_tools(row, "tools")
                if not isinstance(tools, list):
                    raise ValueError(f"Expected tool schemas as a list on row {count}")
                if count == 1:
                    template = tokenizer.get_chat_template(tools=tools)
                    digest = hashlib.sha256(template.encode()).hexdigest()
                    print(f"model_revision={revision} template_sha256={digest}\n{template}")
                rendered = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False)
                tokens = len(tokenizer.encode(rendered, add_special_tokens=False))
                maximum = max(maximum, tokens)
                calls = [call["function"] for msg in messages for call in (msg.get("tool_calls") or [])]
                if shown or not calls:
                    continue
                start = rendered.index("<|message_system|>tool_declare<|content_xml|>")
                end_marker = "<|end_message|>"
                end = rendered.index(end_marker, start) + len(end_marker)
                schema_tokens = len(tokenizer.encode(rendered[start:end], add_special_tokens=False))
                print(f"row={count} dict_arguments row_tokens={tokens} tool_schema_tokens={schema_tokens}\n{rendered}")
                for function in calls:
                    if not isinstance(function["arguments"], dict):
                        raise ValueError(f"Expected object arguments on row {count}")
                    function["arguments"] = json.dumps(function["arguments"])
                try:
                    wire = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False)
                except (TemplateError, TypeError, ValueError) as exc:
                    print(f"string_arguments rejected: {type(exc).__name__}: {exc}")
                else:
                    print(f"string_arguments rendered (identical={wire == rendered}):\n{wire}")
                shown = True
        print(f"file={data_file} rows_scanned={count} max_row_tokens={maximum}")
        if not shown:
            raise ValueError("The inspected rows contained no tool call; increase n or select a training file")


def _sft(run, data_file, *, entrypoint="scripts/training/sft.py", timeout=None, **overrides):
    import yaml  # noqa: PLC0415

    output = ROOT / "checkpoints" / run
    _reject_nonempty_output(output)
    dataset = data_file
    if not dataset:
        from datasets import load_dataset  # noqa: PLC0415

        # Halo reads a local directory with load_from_disk, so save the staged pair as one DatasetDict.
        dataset = str(ROOT / "data" / "sft" / run)
        staged = {split: str(ROOT / "data" / f"{split}.jsonl") for split in ("train", "test")}
        # A staged file can change without a new mtime, which the JSON loader uses in its cache key.
        digest = hashlib.sha256()
        for path in staged.values():
            with open(path, "rb") as source:
                digest.update(hashlib.file_digest(source, "sha256").digest())
        splits = load_dataset("json", name=f"finpilot-sft-{digest.hexdigest()}", data_files=staged)
        for split, rows in splits.items():
            if "reasoning_effort" not in rows.column_names or rows.unique("reasoning_effort") != ["none"]:
                raise ValueError(f"{staged[split]} must contain reasoning_effort='none' on every row.")
        splits.save_to_disk(dataset)
    cfg = yaml.safe_load((WORKSPACE / RECIPE).read_text())
    cfg.update(
        model_name_or_path=str(MINI),
        dataset=[dataset],
        test_size=None,  # keep the staged split: a ratio concatenates train and test and re-splits them
        tools_field="tools",
        reasoning_effort_field="reasoning_effort",  # rows carry "none": the level evaluate renders at --thinking off
        output_dir=str(output),
        gradient_accumulation_steps=8,
        dataset_num_proc=8,
        warmup_steps=10,
        eval_steps=25,
        save_strategy="epoch",
        report_to="none",
    )
    cfg.update(overrides)
    config = ROOT / "configs" / f"{run}.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    subprocess.run([sys.executable, entrypoint, config], cwd=WORKSPACE, check=True, timeout=timeout)


def smoke(data_file: str = "", run: str = "smoke"):
    with _job("smoke"):
        _sft(run, data_file, max_steps=3, eval_strategy="no", save_strategy="steps", save_steps=3)


def train(run: str = "sft-v1", epochs: float = 2.0, lr: float = 1e-4, data_file: str = ""):
    with _job("train"):
        _sft(run, data_file, num_train_epochs=epochs, learning_rate=lr)


def merge(run: str = "sft-v1", adapter_dir: str = "", timeout_seconds: int | None = None):
    with _job("merge"):
        from transformers.trainer_utils import get_last_checkpoint  # noqa: PLC0415

        output = ROOT / "models" / f"{run}-merged"
        _reject_nonempty_output(output)
        adapter = Path(adapter_dir) if adapter_dir else ROOT / "checkpoints" / run
        if not adapter_dir and not (adapter / "adapter_config.json").is_file():
            adapter = Path(get_last_checkpoint(str(adapter)) or adapter)
        subprocess.run(
            [
                sys.executable,
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                adapter,
                "--output_dir",
                output,
                "--task",
                "causal_lm",
                "--dtype",
                "bfloat16",
                "--device_map",
                "auto",
            ],
            cwd=WORKSPACE,
            check=True,
            timeout=timeout_seconds,
        )


def evaluate(
    model: str = "base",
    split: str = "eval",
    limit: int = 0,
    seed: int | None = None,
    thinking: str = "off",
    batch_size: int | None = None,
    timeout_seconds: int = EVAL_TIMEOUT - 100,
):
    _require_eval_runner()
    if limit < 0:
        raise ValueError("limit must be zero (all items) or positive")
    if batch_size is None:
        batch_size = 8 if seed is None else 1
    if batch_size < 1 or (batch_size > 1 and seed is not None):
        raise ValueError("batch_size must be positive and values greater than 1 require greedy decoding")
    if not 0 < timeout_seconds <= EVAL_TIMEOUT - 100:
        raise ValueError(f"timeout_seconds must be between 1 and {EVAL_TIMEOUT - 100}")
    started = monotonic()
    with _job("evaluate"):
        path = MINI if model == "base" else ROOT / "models" / f"{model}-merged"
        sampling = "greedy" if seed is None else str(seed)
        batch_suffix = f"-batch{batch_size}" if batch_size > 1 else ""
        out = ROOT / "results" / f"{model}-{split}-{sampling}-{thinking}-{limit or 'all'}{batch_suffix}.jsonl"
        _reject_nonempty_output(out)  # the runner truncates --out, so a rerun would erase the earlier result
        cmd = [
            sys.executable,
            "finpilot/eval_agent.py",
            "--model",
            path,
            "--data",
            ROOT / "data" / f"{split}.jsonl",
            "--out",
            out,
            "--thinking",
            thinking,
            "--batch-size",
            str(batch_size),
        ]
        if seed is not None:
            cmd.extend(["--seed", str(seed)])
        if limit:
            cmd.extend(["--limit", str(limit)])
        # Leave time for the worker to commit partial results before the platform deadline.
        remaining = timeout_seconds - (monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("Evaluation setup exhausted timeout_seconds")
        subprocess.run(cmd, cwd=WORKSPACE, check=True, timeout=remaining)
        elapsed = monotonic() - started
        summary = json.loads(out.read_text().strip().splitlines()[-1])["summary"]  # runner writes JSONL, summary last
        print(f"items={summary['items']} wall_seconds_per_item={elapsed / summary['items']:.3f} (includes load)")
        return summary


def _v3_seconds_left(deadline_unix):
    remaining = int(deadline_unix - time()) - 15
    if remaining <= 0:
        raise TimeoutError("SFT v3 phase exhausted its deadline")
    return remaining


def _verify_v3_hash(path, expected):
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: expected sha256 {expected}, got {actual}")


def _v3_dataset(fingerprint):
    if re.fullmatch(r"[0-9a-f]{64}", fingerprint) is None:
        raise ValueError("Pass the SHA-256 of the validated corpus fingerprint")
    staged = ROOT / "data" / V3_RUN / fingerprint
    manifest = staged / "fingerprint.json"
    _verify_v3_hash(manifest, fingerprint)
    record = json.loads(manifest.read_text())
    dataset = staged / "dataset"
    files = {str(path.relative_to(dataset)) for path in dataset.rglob("*") if path.is_file()}
    if files != set(record["dataset_sha256"]) or not files:
        raise ValueError("Staged SFT v3 dataset files differ from the corpus fingerprint")
    for path, digest in record["dataset_sha256"].items():
        _verify_v3_hash(dataset / path, digest)
    print(f"corpus_fingerprint={fingerprint} train_sha256={record['train_sha256']}", flush=True)
    return str(dataset), record["steps_per_epoch"]


def _run_sft_v3(phase: str, deadline_unix: int, fingerprint: str):
    _v3_seconds_left(deadline_unix)
    if phase in ("smoke", "train"):
        training = phase == "train"
        with _job(f"{V3_RUN}-{phase}"):
            if training:
                _reject_nonempty_output(ROOT / "models" / f"{V3_RUN}-merged")
            dataset, steps_per_epoch = _v3_dataset(fingerprint)
            if steps_per_epoch < 50:
                raise ValueError("The staged corpus would finish before the step-50 gate")
            options = {"num_train_epochs": 1.0, "learning_rate": 1e-4}
            if not training:
                options.update(max_steps=3, eval_strategy="no", save_strategy="steps", save_steps=3)
            timeout = _v3_seconds_left(deadline_unix) - (V3_MERGE_RESERVE_SECONDS if training else 0)
            if timeout <= 0:
                raise TimeoutError("The deadline leaves no time for SFT v3 before the merge reserve")
            _sft(
                V3_RUN if training else f"smoke-{V3_RUN}",
                dataset,
                entrypoint=V3_GUARD,
                timeout=timeout,
                **options,
            )
        if training:
            merge.local(run=V3_RUN, timeout_seconds=_v3_seconds_left(deadline_unix))
    elif phase == "eval200":
        _verify_v3_hash(ROOT / "data/eval.jsonl", INDIA_EVAL_SHA256)
        evaluate.local(model=V3_RUN, split="eval", thinking="off", batch_size=8,
                       timeout_seconds=_v3_seconds_left(deadline_unix))
    elif phase == "regression":
        with _job(f"{V3_RUN}-regression"):
            frozen = ROOT / "data" / V3_RUN / "b21"
            scorer = frozen / "eval_agent.py"
            data = frozen / "general_regression.json"
            _verify_v3_hash(scorer, REGRESSION_SCORER_SHA256)
            _verify_v3_hash(data, REGRESSION_SHA256)
            out = ROOT / "results/general-regression-base-vs-sft-v3-full.json"
            _reject_nonempty_output(out)
            subprocess.run(
                [sys.executable, scorer, "general-regression", "--base", MINI, "--sft-v2",
                 ROOT / "models" / f"{V3_RUN}-merged", "--data", data, "--out", out, "--revision", "5e2e19c8"],
                env={**os.environ, "PYTHONPATH": f"{WORKSPACE / 'finpilot'}:{WORKSPACE}"},
                cwd=WORKSPACE,
                check=True,
                timeout=_v3_seconds_left(deadline_unix),
            )
    else:
        raise ValueError(f"Unknown phase {phase}")


def sft_v3(
    phase: str, deadline_unix: int, fingerprint: str = "", smoke_usd: float = 0.0, projected_usd: float = 0.0
):
    cap = V3_BUDGET_SECONDS[phase]
    if phase == "train":
        if not 0 < smoke_usd <= 1:
            raise ValueError("Supply the logged smoke cost before training")
        if not smoke_usd < projected_usd <= 10.50:
            raise ValueError("Supply the measured all-in cost projection, at most $10.50")
        cap = min(cap, int((11 - smoke_usd) / V3_BILLING_RATE) - 20)
    if not 30 < deadline_unix - time() <= cap:
        raise ValueError(f"Set an absolute deadline at most {cap} seconds from launch")
    print(f"app_id={app.app_id} phase={phase} deadline_unix={deadline_unix}", flush=True)
    call = None
    try:
        worker = sft_v3_worker.with_options(timeout=_v3_seconds_left(deadline_unix))
        call = worker.spawn(phase, deadline_unix, fingerprint)
        print(f"function_call_id={call.object_id}", flush=True)
        call.get(timeout=_v3_seconds_left(deadline_unix))
    except BaseException:
        with suppress(Exception):
            if call is not None:
                call.cancel(terminate_containers=True)
        with suppress(Exception):
            app.stop()
        raise


def public_evaluate(
    model: str = "base",
    scope: str = "frozen",
    cache: str = "/mnt/halo/data/public-eval",
    bfcl_python: str = "/mnt/halo/public-eval-scorer/bin/python",
    adapter: str = "",
    client_python: str = "",
):
    """Run public eval using the staged packed Mini release and optional R21 adapter."""
    if scope not in ("frozen", "full") or model not in ("base", "sft-v2"):
        raise ValueError("Choose scope frozen or full and model base or sft-v2")
    if (model == "sft-v2") != bool(adapter):
        raise ValueError("Supply the engine-exported --adapter for sft-v2 only")
    out = ROOT / "results" / f"{model}-public-eval-{scope}.json"
    seconds = 3800 if scope == "full" else 1400
    if vol is not None:
        vol.reload()
    (ROOT / "tmp").mkdir(parents=True, exist_ok=True)
    _reject_nonempty_output(out)
    command = [
        client_python or sys.executable, "-m", "finpilot.public_eval", "--cache", cache, "--bfcl-python", bfcl_python,
        "run", "--scope", scope, "--model", MINI, "--timeout-seconds", str(seconds), "--out", out,
    ]
    if adapter:
        command.extend(("--adapter", adapter))
    try:
        subprocess.run(command, cwd=WORKSPACE, check=True, timeout=seconds + 20)
    finally:
        if vol is not None:
            vol.commit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    jobs = parser.add_subparsers(required=True)
    jobs.add_parser("check-masking").set_defaults(job=_verify_masking, checkout=CHECKOUT)
    jobs.add_parser("check-evaluate").set_defaults(job=_require_eval_runner)
    probe = jobs.add_parser("inspect")
    probe.set_defaults(job=inspect)
    probe.add_argument("--data-file", default="/mnt/halo/data/train.jsonl")
    probe.add_argument("--n", type=int)
    smoke_job = jobs.add_parser("smoke")
    smoke_job.set_defaults(job=smoke)
    smoke_job.add_argument("--data-file", default="")
    smoke_job.add_argument("--run", default="smoke")
    eval_job = jobs.add_parser("evaluate")
    eval_job.set_defaults(job=evaluate)
    eval_job.add_argument("--model", default="base")
    eval_job.add_argument("--split", default="eval")
    eval_job.add_argument("--limit", type=int, default=0)
    eval_job.add_argument("--seed", type=int)
    eval_job.add_argument("--thinking", choices=("off", "low", "default"), default="off")
    eval_job.add_argument("--batch-size", type=int)
    eval_job.add_argument("--timeout-seconds", type=int, default=EVAL_TIMEOUT - 100)
    public_job = jobs.add_parser("public-evaluate")
    public_job.set_defaults(job=public_evaluate)
    public_job.add_argument("--model", default="base")
    public_job.add_argument("--scope", choices=("frozen", "full"), default="frozen")
    public_job.add_argument("--adapter", default="")
    public_job.add_argument("--client-python", default="")
    public_job.add_argument("--cache", default="/mnt/halo/data/public-eval")
    public_job.add_argument("--bfcl-python", default="/mnt/halo/public-eval-scorer/bin/python")
    args = vars(parser.parse_args())
    args.pop("job")(**args)
else:
    import modal

    app = modal.App("halo-fin")
    vol = modal.Volume.from_name("halo-fin", version=2, create_if_missing=True)
    # Only tracked runtime inputs, including native kernel sources. Keep data and credentials off the image.
    paths = (
        "halo",
        "scripts/training/sft.py",
        "scripts/cli_arguments.py",
        "scripts/after_training/merge_peft_adapters.py",
        "finpilot/*.py",
        "finpilot/data/public_eval_ids.json",
        "finpilot/candidates/all_departments.jsonl",
        str(RECIPE),
        "jinja-templates",
    )
    local = modal.is_local()
    if local:
        _verify_masking(CHECKOUT)
        files = subprocess.check_output(["git", "ls-files", "-z", "--", *paths], cwd=CHECKOUT)
        included = {Path(os.fsdecode(p)) for p in files.split(b"\0") if p}
        included.update(EXTRA_WORKER_FILES)
        included.update(parent for p in tuple(included) for parent in p.parents)
    else:
        included = set()
    halo_image = (
        modal.Image.from_registry(
            "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
        )
        .entrypoint([])
        .env(
            {
                "PYTHONPATH": str(WORKSPACE),
                "HF_HOME": str(ROOT / "hf"),
                "TMPDIR": str(ROOT / "tmp"),
                "HALO_DATA_ROOT": str(ROOT),
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            }
        )
        .add_local_dir(CHECKOUT, remote_path=str(WORKSPACE), ignore=lambda p: p not in included)
    )
    resources = {"image": halo_image, "volumes": {str(ROOT): vol}}
    inspect = app.function(**resources, cpu=2, memory=8192, timeout=3600)(inspect)
    gpu = {**resources, "gpu": "H200"}
    smoke = app.function(**gpu, timeout=1800)(smoke)
    train = app.function(**gpu, timeout=7200)(train)
    merge = app.function(**gpu, timeout=1800)(merge)
    if not local or _supports_eval_runner(CHECKOUT):
        evaluate = app.function(**gpu, timeout=EVAL_TIMEOUT)(evaluate)
    sft_v3_worker = app.function(**gpu, timeout=max(V3_BUDGET_SECONDS.values()))(_run_sft_v3)
    sft_v3 = app.local_entrypoint()(sft_v3)
    from finpilot.public_eval_vllm import VLLM_IMAGE

    vllm_image = (
        modal.Image.from_registry(VLLM_IMAGE)
        .entrypoint([])
        .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
        .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": str(ROOT / "hf"), "TMPDIR": str(ROOT / "tmp")})
        .add_local_dir(
            CHECKOUT, remote_path=str(WORKSPACE), ignore=lambda p: p not in included or p.parts[:1] != ("finpilot",)
        )
    )
    public_evaluate = app.function(image=vllm_image, volumes={str(ROOT): vol}, gpu="H200", timeout=3900)(
        public_evaluate
    )
