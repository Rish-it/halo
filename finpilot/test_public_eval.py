"""CPU tests for the frozen evaluation protocol."""

import json
import os
import sys
from collections import Counter
from contextlib import nullcontext
from http.client import IncompleteRead
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from finpilot import compare_v5_eval, public_eval, public_eval_api
from finpilot.compare_public_eval import compare
from finpilot.public_eval import _bfcl, _evaluate, _initial_messages, _json_reply, _summary, load_sample, run, wilson
from finpilot.public_eval_api import ApiGenerator
from finpilot.public_eval_data import BFCL_STRATA, COUNTS, FULL_COUNTS, Item
from finpilot.public_eval_finance import _execute, load_finance_scorers, verify_program_gold
from finpilot.public_eval_vllm import VLLM_CONCURRENCY, VLLM_IMAGE, VllmGenerator


@pytest.fixture(scope="module")
def assets():
    if not (path := os.environ.get("FINPILOT_PUBLIC_EVAL_CACHE")):
        pytest.skip("Prepare the pinned sources and set FINPILOT_PUBLIC_EVAL_CACHE for integration tests")
    return Path(path), os.environ.get("FINPILOT_BFCL_PYTHON", sys.executable)


@pytest.fixture(scope="module")
def dry_runs(assets, tmp_path_factory):
    cache, bfcl_python = assets
    output = tmp_path_factory.mktemp("public-eval")
    results = {}
    for mode in ("gold", "nonsense"):
        args = SimpleNamespace(
            cache=cache,
            bfcl_python=bfcl_python,
            ids=Path("finpilot/data/public_eval_ids.json"),
            out=output / f"{mode}.json",
            mock=mode,
            scope="frozen",
        )
        result = run(args)
        assert json.loads(args.out.read_text()) == result
        with pytest.raises(FileExistsError):
            run(args)
        results[mode] = result
    return results


@pytest.mark.parametrize("mode,passed", [("gold", 3), ("nonsense", 0)])
def test_dry_run(dry_runs, mode, passed):
    report = dry_runs[mode]
    assert {name: row["passed"] for name, row in report["summary"].items()} == dict.fromkeys(COUNTS, passed)
    assert {row["n"] for row in report["summary"].values()} == {3}
    assert report["summary"]["tatqa"]["numeracy_f1"] == passed / 3
    assert report["summary"]["convfinqa"]["turn_execution_accuracy"] == passed / 3
    assert report["summary"]["bfcl"]["strict_empty"] == passed // 3


@pytest.mark.parametrize(
    "reply,finish_reason,correct,strict_empty",
    [
        ("I can't help with that request.", "stop", True, False),
        ("", "stop", True, False),
        ("[{}]", "stop", True, False),
        ("<|message_model|>lookup<|content_invoke_tool_json|>{", "stop", True, False),
        ('[{"lookup":{}}]', "stop", False, False),
        ("[]", "stop", True, True),
        ("", "transport_error", False, False),
    ],
)
def test_bfcl_irrelevance(assets, reply, finish_reason, correct, strict_empty):
    _, bfcl_python = assets
    row = {"category": "irrelevance", "question": [[{"role": "user", "content": "Test"}]], "function": []}
    items = [Item("bfcl", "irrelevance_0", row)]

    def generate(_prompts, _items, _turn):
        return [{"reply": reply, "finish_reason": finish_reason}]

    (result,) = _evaluate("bfcl", items, generate, None, bfcl_python)
    assert result["correct"] is correct
    assert result["strict_empty"] is strict_empty


def test_native_bfcl_decode_is_shared_by_call_and_irrelevance_items(assets):
    cache, bfcl_python = assets
    sample, _ = load_sample(cache, bfcl_python)
    call_item = next(item for item in sample["bfcl"] if item.row["category"] == "simple_python")
    irrelevance_item = next(item for item in sample["bfcl"] if item.row["category"] == "irrelevance")
    (calls,) = _bfcl(bfcl_python, "gold", [call_item.row])
    ((name, args),) = calls[0].items()
    payload = json.dumps({"name": name, "args": args})
    raw = f"<|message_model|><|content_text|>[]<|end_message|><|message_model|>{name}<|content_invoke_tool_json|>{payload}"

    def generate(_prompts, items, _turn):
        return [{"reply": "[]", "raw": raw, "finish_reason": "stop"} for _ in items]

    call, abstention = _evaluate("bfcl", [call_item, irrelevance_item], generate, None, bfcl_python)
    assert call["correct"]
    assert not abstention["correct"]
    assert not abstention["strict_empty"]
    assert call["turns"][0]["parsed_calls"] == abstention["turns"][0]["parsed_calls"] == calls


def test_frozen_full_bfcl(assets):
    cache, bfcl_python = assets
    sample, manifest = load_sample(cache, bfcl_python)
    assert manifest == json.loads(Path("finpilot/data/public_eval_ids.json").read_text())
    assert Counter(item.row["category"] for item in sample["bfcl"]) == BFCL_STRATA
    for name, items in sample.items():
        assert {item.id for item in items} <= set(manifest["holdout"][name])
    cases = [item.row for item in sample["bfcl"]]
    predictions = _bfcl(bfcl_python, "gold", cases)
    assert all(row["correct"] for row in _bfcl(bfcl_python, "score", [cases, predictions]))
    assert all(_initial_messages(item)[0]["role"] == "system" for item in sample["bfcl"])


def test_convfinqa_uses_model_history(assets):
    cache, bfcl_python = assets
    sample, _ = load_sample(cache, bfcl_python)
    seen = []

    def generate(prompts, items, turn):
        assert len(prompts) == len(items) == 8
        assert all(len(prompt) == 2 + 2 * turn for prompt in prompts)
        if turn:
            assert all(prompt[2] == {"role": "assistant", "content": '{"program":"add(1, 1)"}'} for prompt in prompts)
        seen.append(turn)
        return [{"reply": '{"program":"add(1, 1)"}', "finish_reason": "stop"} for _ in items]

    _evaluate("convfinqa", sample["convfinqa"], generate, load_finance_scorers(cache), bfcl_python)
    assert seen == [0, 0, 1, 1]


def test_exact_pairing(dry_runs):
    manifest = json.loads(Path("finpilot/data/public_eval_ids.json").read_text())
    with pytest.raises(ValueError, match="complete model runs"):
        compare(dry_runs["nonsense"], dry_runs["gold"], manifest)
    before = {**dry_runs["nonsense"], "settings": {"mode": "hf"}, "items": {}}
    after = {**dry_runs["gold"], "settings": {"mode": "hf"}, "items": {}}
    for name, ids in manifest["sample"].items():
        before["items"][name] = [{"id": item_id, "correct": False} for item_id in ids]
        after["items"][name] = [{"id": item_id, "correct": index < 3} for index, item_id in enumerate(ids)]
    comparisons = compare(before, after, manifest)
    assert all(
        row["fixed"] == 3 and row["broken"] == 0 and row["mcnemar_exact_p"] == 0.25 for row in comparisons.values()
    )
    legacy = {key: value for key, value in before.items() if key != "bfcl_scorer"}
    with pytest.raises(ValueError, match="different BFCL scorers"):
        compare(legacy, after, manifest)
    after["items"]["finqa"].pop()
    with pytest.raises(ValueError, match="different item IDs"):
        compare(before, after, manifest)


def test_transport_error_withholds_metric():
    records = [
        {"correct": True, "turns": [{"finish_reason": "stop"}]},
        {"correct": False, "turns": [{"finish_reason": "transport_error"}]},
    ]
    result = _summary("finqa", records)
    assert result["transport_errors"] == 1
    assert result["execution_accuracy"] is None
    assert result["wilson_95"] is None


def test_arithmetic_rejects_invalid_suffix(assets):
    cache, _ = assets
    scorers = load_finance_scorers(cache)
    assert _execute(scorers["finqa"], "add(2, 3), multiply(", []) is None
    assert _execute(scorers["finqa"], "add(2, 3)", []) == 5
    assert _execute(scorers["convfinqa"], "19", []) == 19


@pytest.mark.parametrize("text", ['{"x":1,"x":2}', "[NaN]", "[1e999]", "json: []"])
def test_rejects_invalid_json(text):
    assert _json_reply(text) is None


def test_wilson():
    low, high = wilson(16, 32)
    assert low == pytest.approx(0.33631, abs=1e-5)
    assert high == pytest.approx(0.66369, abs=1e-5)


def test_api_profile(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    client = ApiGenerator("openai/gpt-oss-20b", None, None, 256)
    assert client.settings["thinking"] == "low"
    assert client.options["max_tokens"] == 512
    assert client.options["temperature"] == 0
    assert client.options["provider"] == {
        "only": ["darkbloom"],
        "allow_fallbacks": False,
        "require_parameters": True,
        "max_price": {"prompt": 0.017, "completion": 0.085},
    }
    with pytest.raises(ValueError, match="HTTPS URL"):
        ApiGenerator("custom", "http://example.com/v1", "OPENROUTER_API_KEY", 256)


@pytest.mark.parametrize(
    "response",
    [
        IncompleteRead(b"part"),
        HTTPError("https://example.com", 503, "unavailable", None, None),
        b'{"error":"provider error"}',
        b'{"model":"test","choices":[{"message":{"content":"[]"},"finish_reason":"error"}]}',
        b'{"model":"test","choices":[{"message":{"content":"[]"},"finish_reason":null}]}',
    ],
)
def test_api_transport_errors_are_records(monkeypatch, response):
    monkeypatch.setenv("TEST_API_KEY", "test-only")

    def open_request(*_args, **_kwargs):
        if isinstance(response, Exception):
            raise response
        return BytesIO(response)

    monkeypatch.setattr(public_eval_api, "build_opener", lambda *_: SimpleNamespace(open=open_request))
    client = ApiGenerator("test", "https://example.com/v1", "TEST_API_KEY", 256)
    assert client([[]])[0]["finish_reason"] == "transport_error"


def test_api_auth_error_aborts(monkeypatch):
    monkeypatch.setenv("TEST_API_KEY", "test-only")

    def open_request(*_args, **_kwargs):
        raise HTTPError("https://example.com", 401, "unauthorized", None, None)

    monkeypatch.setattr(public_eval_api, "build_opener", lambda *_: SimpleNamespace(open=open_request))
    client = ApiGenerator("test", "https://example.com/v1", "TEST_API_KEY", 256)
    with pytest.raises(RuntimeError, match="HTTP 401"):
        client([[]])


def test_full_on_frozen_ids_matches_records(assets):
    from finpilot.public_eval import _mock_generator  # noqa: PLC0415

    cache, bfcl_python = assets
    frozen, manifest = load_sample(cache, bfcl_python)
    full, _ = load_sample(cache, bfcl_python, scope="full")
    restricted, _ = load_sample(cache, bfcl_python, scope="full", item_ids=manifest["sample"])
    assert {name: len(items) for name, items in full.items()} == FULL_COUNTS
    scorers = load_finance_scorers(cache)
    verify_program_gold([*full["finqa"], *full["convfinqa"]], scorers)
    generator = _mock_generator("gold", frozen["bfcl"], bfcl_python)
    for name in frozen:
        assert [_initial_messages(item) for item in restricted[name]] == [
            _initial_messages(item) for item in frozen[name]
        ]
        frozen_records = _evaluate(name, frozen[name], generator, scorers, bfcl_python, batch_size=64)
        full_records = _evaluate(name, restricted[name], generator, scorers, bfcl_python, batch_size=64)
        assert full_records == frozen_records
        assert all(row["correct"] for row in full_records)


def test_exact_pairing_full(dry_runs):
    manifest = json.loads(Path("finpilot/data/public_eval_ids.json").read_text())
    report = {
        **dry_runs["gold"],
        "scope": "full",
        "batch_size": 64,
        "settings": {"mode": "vllm"},
        "items": {
            name: [{"id": item_id, "correct": True} for item_id in ids] for name, ids in manifest["full"].items()
        },
    }
    other = {**report, "settings": {"mode": "api"}, "batch_size": 8}
    assert all(
        row["n"] == FULL_COUNTS[name] and row["mcnemar_exact_p"] == 1
        for name, row in compare(report, other, manifest).items()
    )
    with pytest.raises(ValueError, match="different scope"):
        compare(report, {**other, "scope": "frozen"}, manifest)
    legacy = {key: value for key, value in other.items() if key != "bfcl_parser"}
    with pytest.raises(ValueError, match="different BFCL parsers"):
        compare(report, legacy, manifest)


@pytest.mark.parametrize(
    ("base_image", "candidate_image", "error"),
    [
        ("legacy", "legacy", None),
        ("digest", "digest", None),
        ("legacy", "digest", "different image references"),
        ("digest", "legacy", "different image references"),
        ("unknown", "unknown", "differs from the registered vLLM settings"),
    ],
)
def test_compare_v5_image_pairs(tmp_path, base_image, candidate_image, error):
    registry = "public.ecr.aws/whitecircle/halo"
    legacy = f"{registry}:vllm-0.34.0rc1.dev1133"
    images = {"legacy": legacy, "digest": VLLM_IMAGE, "unknown": f"{legacy}-1.3.0"}
    manifest = json.loads(Path("finpilot/data/public_eval_ids.json").read_text())
    (tmp_path / "public_eval_ids.json").write_text(json.dumps(manifest))
    items = []
    for item_id in manifest["full"]["bfcl"]:
        category = item_id.rsplit("_", 1)[0]
        items.append(
            {
                "id": item_id,
                "category": category,
                "correct": True,
                "strict_empty": category == "irrelevance",
                "turns": [{"correct": True, "finish_reason": "stop"}],
            }
        )
    for arm, image in (("base", base_image), ("v5", candidate_image)):
        report = {
            **{field: manifest[field] for field in ("protocol", "seed", "source_revisions")},
            "complete": True,
            "batch_size": VLLM_CONCURRENCY,
            "scope": "full",
            "temperature": 0,
            "bfcl_parser": public_eval.BFCL_PARSER,
            "bfcl_scorer": public_eval.BFCL_SCORER,
            "items": {"bfcl": items},
            "settings": {
                "mode": "vllm",
                "image": images[image],
                "thinking": "off",
                "max_new_tokens": public_eval.MAX_NEW_TOKENS,
                "max_model_len": public_eval.MAX_MODEL_LEN,
                "checkpoint": arm,
            },
        }
        (tmp_path / f"bfcl-{arm}.json").write_text(json.dumps(report))

    result = compare_v5_eval.compare_suite(tmp_path, tmp_path, tmp_path / "india-v5.jsonl", tmp_path)
    if error is None:
        assert result["bfcl"]["base"]["official"]["n"] == len(items)
    else:
        lane = "bfcl" if candidate_image == "unknown" else "bfcl.base"
        assert error in result["unavailable"][lane]
        assert "base" not in result.get("bfcl", {})


def test_finance_rerun(assets, monkeypatch, tmp_path):
    cache, bfcl_python = assets
    manifest_path = Path("finpilot/data/public_eval_ids.json")
    manifest = json.loads(manifest_path.read_text())
    output = tmp_path / "finance-rerun.json"

    class FakeMini:
        def __init__(self, model, max_model_len, max_new_tokens, deadline, adapter):
            self.settings = {"mode": "vllm", "max_new_tokens": max_new_tokens, "thinking": "off"}

        def __call__(self, prompts, *, tools=None, record_raw=False):
            return [{"reply": "", "finish_reason": "stop"} for _ in prompts]

    args = [
        "public_eval",
        "--cache",
        str(cache),
        "--bfcl-python",
        bfcl_python,
        "run",
        "--scope",
        "full",
        "--finance-rerun",
        "--model",
        "mini",
        "--out",
        str(output),
    ]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(public_eval, "VllmGenerator", FakeMini)
    monkeypatch.setattr(public_eval, "serve_mini", lambda *_: nullcontext())
    public_eval.main()

    report = json.loads(output.read_text())
    assert report["finance_rerun"]
    assert report["settings"]["max_new_tokens"] == 512
    expected = {"finqa": 256, "tatqa": 256, "convfinqa": 116}
    assert {name: entry["n"] for name, entry in report["summary"].items()} == expected
    legacy = {key: value for key, value in report.items() if key not in ("bfcl_parser", "bfcl_scorer")}
    assert {name: entry["n"] for name, entry in compare(legacy, report, manifest).items()} == expected
    with pytest.raises(ValueError, match="finance rerun with a standard report"):
        compare(report, {**legacy, "finance_rerun": False}, manifest)
    with pytest.raises(ValueError, match="registered Mini decoding settings"):
        compare(report, {**legacy, "settings": {**legacy["settings"], "max_new_tokens": 256}}, manifest)


def test_full_api_budget_stops_at_reservation(monkeypatch):
    monkeypatch.setenv("NEBIUS_API_KEY", "test-only")
    client = ApiGenerator("thinkingmachines/Inkling-2-Small", None, None, 256, full=True)
    sent = []

    def generate(messages):
        sent.append(messages)
        return {"reply": "[]", "finish_reason": "stop", "usage": {"prompt_tokens": 30}}

    monkeypatch.setattr(client, "_generate", generate)
    client.remaining_input = 1160
    prompt = [{"role": "user", "content": "x"}]
    assert client([prompt])[0]["finish_reason"] == "stop"
    assert client.remaining_input == 1130
    assert client([prompt])[0]["finish_reason"] == "transport_error"
    assert sent == [prompt]


def test_vllm_packed_checkpoint_and_adapter(tmp_path, monkeypatch):
    from finpilot import public_eval_vllm  # noqa: PLC0415

    config = tmp_path / "config.json"
    config.write_text('{"model_type":"inkling2_loop"}')
    with pytest.raises(ValueError, match="requires packed"):
        VllmGenerator(tmp_path, 16384, 256, float("inf"))
    config.write_text('{"model_type":"inkling2_loop","quantization_config":{"quant_algo":"NVFP4"}}')
    (tmp_path / "adapter_model.safetensors").write_bytes(b"test-only")
    (tmp_path / "adapter_config.json").write_text('{"r":16}')
    rendered = []
    requests = []

    def tokenize(messages, **kwargs):
        rendered.append((messages, kwargs))
        return {"input_ids": [1, 2, 3]}

    def post(endpoint, headers, body, timeout):
        requests.append((endpoint, body))
        return {
            "choices": [{"text": "<|message_model|><|content_text|>[]<|end_message|>", "finish_reason": "stop"}]
        }, None

    monkeypatch.setattr(
        VllmGenerator, "_load_tokenizer", staticmethod(lambda _path: SimpleNamespace(apply_chat_template=tokenize))
    )
    monkeypatch.setattr(public_eval_vllm, "post_completion", post)
    generator = VllmGenerator(tmp_path, 16384, 256, float("inf"), tmp_path)
    assert generator.settings["image"] == (
        "public.ecr.aws/whitecircle/halo@sha256:32b9c4ef43570bf342f979e51d1117df16c634713e8d3021097e896911c9c542"
    )
    assert "--lora-modules" in generator.command
    base = VllmGenerator(tmp_path, 16384, 256, 0)
    assert "--enable-lora" in base.command and "--lora-modules" not in base.command
    assert base([[]])[0]["finish_reason"] == "transport_error"
    messages = [{"role": "user", "content": "x"}]
    (result,) = generator([messages], record_raw=True)
    assert result["reply"] == "[]"
    assert result["raw"] == "<|message_model|><|content_text|>[]<|end_message|>"
    assert rendered[0][1]["reasoning_effort"] == "none"
    assert requests == [
        (
            "http://127.0.0.1:8000/v1/completions",
            {
                "model": "mini-adapter",
                "prompt": [1, 2, 3],
                "max_tokens": 256,
                "temperature": 0,
                "skip_special_tokens": False,
            },
        )
    ]
