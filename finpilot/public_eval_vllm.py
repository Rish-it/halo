"""Serve and query the R21 Inkling-2-Mini vLLM engine."""

import hashlib
import json
import os
import signal
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from itertools import repeat
from pathlib import Path
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen

from .eval_agent import _CONTENT, _EOS
from .public_eval_api import post_completion, transport_error

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo@sha256:32b9c4ef43570bf342f979e51d1117df16c634713e8d3021097e896911c9c542"
VLLM_CONCURRENCY = 64
URL = "http://127.0.0.1:8000"
# R21-mini-rl finpilot/vllm_mini.py measured this eager, single-H200 serve configuration.
SERVE_ARGS = (
    "--host", "127.0.0.1", "--port", "8000", "--quantization", "inkling2",
    "--gpu-memory-utilization", "0.85", "--moe-backend", "triton", "--enforce-eager",
)  # fmt: skip
LORA_ARGS = (
    "--enable-lora", "--max-loras", "2", "--max-cpu-loras", "4", "--max-lora-rank", "16",
    "--lora-target-modules", "qkvr", "wo_ud",
)  # fmt: skip


def _stop_server(server):
    with suppress(ProcessLookupError):
        os.killpg(server.pid, signal.SIGTERM)
    try:
        server.wait(timeout=10)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(server.pid, signal.SIGKILL)
        server.wait()


@contextmanager
def serve_mini(generator, log_path):
    """Start the R21 vLLM process and reap its process group on exit."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("x") as log:
        server = subprocess.Popen(
            generator.command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while generator.remaining() > 0:
                if server.poll() is not None:
                    raise RuntimeError(f"vLLM exited with status {server.returncode}. See {log_path}.")
                try:
                    with urlopen(f"{URL}/health", timeout=min(5, generator.remaining())):  # noqa: S310
                        break
                except (URLError, OSError):
                    sleep(min(2, generator.remaining()))
            else:
                raise TimeoutError(f"vLLM startup exceeded its deadline. See {log_path}.")
            yield
        finally:
            _stop_server(server)


class VllmGenerator:
    def __init__(self, model, max_model_len, max_new_tokens, deadline, adapter=None):
        path = Path(model).resolve(strict=True)
        config = json.loads((path / "config.json").read_text())
        if config.get("model_type") != "inkling2_loop":
            raise ValueError("The R21 vLLM lane requires an Inkling-2-Mini checkpoint")
        quant = config.get("quantization_config") or {}
        if quant.get("quant_algo") not in ("NVFP4", "MXFP8"):
            raise ValueError("The R21 vLLM pin requires packed NVFP4 or MXFP8 experts. Use the release and --adapter.")
        self.served_model = "mini-adapter" if adapter else "mini-base"
        self.command = [
            "vllm",
            "serve",
            str(path),
            "--served-model-name",
            "mini-base",
            *SERVE_ARGS,
            "--max-model-len",
            str(max_model_len),
            *LORA_ARGS,
        ]
        self.settings = {
            "mode": "vllm",
            "image": VLLM_IMAGE,
            "model": str(path),
            "thinking": "off",
            "lora_enabled": True,
            "max_new_tokens": max_new_tokens,
        }
        if adapter:
            adapter = Path(adapter).resolve(strict=True)
            with (adapter / "adapter_model.safetensors").open("rb") as weights:
                self.settings["adapter_sha256"] = hashlib.file_digest(weights, "sha256").hexdigest()
            rank = json.loads((adapter / "adapter_config.json").read_text()).get("r")
            if type(rank) is not int or not 1 <= rank <= 16:
                raise ValueError("The R21 vLLM lane requires an engine adapter of rank 1 to 16")
            self.settings["adapter"] = str(adapter)
            self.command.extend(("--lora-modules", f"{self.served_model}={adapter}"))
        self.deadline = deadline
        self.max_model_len = max_model_len
        self.max_new_tokens = max_new_tokens
        self.tokenizer = self._load_tokenizer(path)

    @staticmethod
    def _load_tokenizer(path):
        from transformers import AutoTokenizer  # noqa: PLC0415 - local worker dependency

        return AutoTokenizer.from_pretrained(path, local_files_only=True)

    def remaining(self):
        return max(0.0, self.deadline - monotonic())

    def _generate(self, ids, capture_raw, request_timeout=90):
        timeout = min(request_timeout, self.remaining())
        if timeout <= 0:
            return transport_error("vLLM generation deadline reached")
        max_tokens = min(self.max_new_tokens, self.max_model_len - len(ids))
        if max_tokens <= 0:
            return transport_error("prompt exceeds vLLM context window")
        # R21 sends rendered token IDs to the completions API and keeps the original special tokens.
        body = {
            "model": self.served_model,
            "prompt": ids,
            "max_tokens": max_tokens,
            "temperature": 0,
            "skip_special_tokens": False,
        }
        payload, error = post_completion(f"{URL}/v1/completions", {"Content-Type": "application/json"}, body, timeout)
        if error:
            return transport_error(error)
        try:
            choice = payload["choices"][0]
            raw, finish = choice["text"], choice["finish_reason"]
            if not isinstance(raw, str) or finish not in ("stop", "length"):
                return transport_error("unexpected vLLM completion")
        except (TypeError, KeyError, IndexError):
            return transport_error("missing vLLM completion fields")
        parts = [value for kind, value in _CONTENT.findall(raw) if kind == "text"]
        reply = "\n".join(parts) if parts else raw.removesuffix(_EOS).removesuffix("<|end_message|>")
        response = {"reply": reply, "finish_reason": finish, "usage": payload.get("usage")}
        if capture_raw:
            response["raw"] = raw
        return response

    def __call__(self, conversations, *, tools=None, record_raw=False):
        if self.remaining() <= 0:
            return [transport_error("vLLM generation deadline reached") for _ in conversations]
        ids = [
            self.tokenizer.apply_chat_template(
                messages,
                tools=tools,
                reasoning_effort="none",
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
            )["input_ids"]
            for messages in conversations
        ]
        with ThreadPoolExecutor(max_workers=min(len(ids), VLLM_CONCURRENCY)) as pool:
            return list(pool.map(self._generate, ids, repeat(record_raw or tools is not None)))
