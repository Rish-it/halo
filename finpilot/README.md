# FinPilot

FinPilot is an educational calculator for Indian personal finance. It shows its working and assumptions. It does not give financial advice.

Inkling 2 Mini uses nine tools. Income tax (old, new or both for tax year 2026–27), equity capital gains and HRA apply to India. Loan payments, monthly investing, deposit maturity, inflation, goal planning and retirement corpus calculations support INR and USD.

| File | What it does |
|---|---|
| [fintools.py](fintools.py) | Defines the calculators and their JSON schemas. `RULES` holds the tax rules. Run `python fintools.py` for calculator checks. |
| [gen_data.py](gen_data.py) | Builds SFT conversations for `train` and `test` and scored items for `eval` and `fresh`. The held-out splits use distinct phrasings and exclude training calculations. |
| [gen_abstain.py](gen_abstain.py) | Builds rows where no declared tool fits (direct answer), a required number is missing (one question) or the request is complete (tool call). Each row declares a different mix of calculators and distractor tools. `--held-out` names the scored files whose calculations it must not repeat. |
| [jurisdiction.py](jurisdiction.py) | Rejects a row that mixes rupees with another currency, uses US or UK terms with rupees, or uses lakh, crore or Indian grouping with another currency. |
| [eval_agent.py](eval_agent.py) | Runs calculator conversations and scores final answers against calculator outputs. |
| [modal_app.py](modal_app.py) | Runs Mini inspection, SFT smoke and training, adapter merge, and evaluation on the Halo Hopper image. |
| [fincalc.py](fincalc.py) | Runs the `calculate` tool: FinQA programs with the release executor's semantics. `fintools.call_tool` dispatches it. |
| [build_v5.py](build_v5.py) | Builds SFT v5 into `data/v5`. With `--finpilot` it runs the full build and its overlap gate. With `--rebuild` it recreates the published dataset from pinned public downloads. [data/v5/CARD.md](data/v5/CARD.md) is the data card. |
| [sft-v5.yaml](sft-v5.yaml), [train_v5.sh](train_v5.sh) | Hold the SFT v5 training recipe. `bash finpilot/train_v5.sh <published v5 directory>` rebuilds the dataset and trains on it. |

## Generate and check the data

Run the unit tests from the checkout root with `datasets` and `PyYAML` installed. Generate training data first because the held-out splits read `train.jsonl` from the output directory to check for overlap.

```bash
python3 -m unittest discover -s finpilot -p 'test_*.py'
(
  cd finpilot
  python3 gen_data.py --split train --n 2400 --seed 1
  python3 gen_data.py --split test --n 120 --seed 2
  python3 gen_data.py --split eval --n 200 --seed 3
  python3 gen_data.py --split fresh --n 200 --seed 99 --out data/fresh.jsonl
  python3 gen_abstain.py --held-out data/eval.jsonl data/fresh.jsonl --out data/b25/abstain.jsonl
)
```

## First runs on Modal

Run from the checkout root. Set `LAUNCH` to the absolute path of `ops/factory/launch` and set each cap to its approved dollar amount. Use `modal setup` if your CLI needs authentication. The jobs read `data/train.jsonl`, `data/test.jsonl`, `data/eval.jsonl` and `data/fresh.jsonl` from the private `halo-fin` v2 volume, mounted at `/mnt/halo`. For a new volume, run `modal volume create halo-fin --version 2` and upload each generated file with `modal volume put halo-fin finpilot/data/<file> /data/<file>`. Inspect downloads the public Mini release anonymously and records its revision on the volume. The other jobs load the staged model or merged weights from the same volume.

Get CEO approval for each run and pass the factory gate with `--dry` before submitting. Export the builder version in your shell so the factory passes it to Modal. Both platforms check the mounted SHA-256 against the pinned [tool-span masking fix](../README.md#changes-since-dec-1).

1. Run CPU inspect as `B2-smoke-inspect`. Check `rows_scanned` against the full training file and check that `max_row_tokens` is below 8192. Use `--n` only to inspect a prefix.

   ```bash
   export MODAL_IMAGE_BUILDER_VERSION=2025.06
   "$LAUNCH" B2-smoke-inspect --cwd "$PWD" --usd "${INSPECT_CAP:?}" -- \
     modal run finpilot/modal_app.py::inspect
   ```

2. Run the three-step SFT smoke on H200 and record `B2-smoke-h200 PASS` in the ledger after `checkpoints/smoke/checkpoint-3` is saved. Use a fresh `--run` name for another smoke. Smoke and train save the staged train and test splits to `data/sft/<run>` and train on them as staged. Pass `--data-file` to use another dataset Halo reads; give it its own test split, because Halo evaluates a source without one on its first 100 training rows.

   ```bash
   "$LAUNCH" B2-smoke-h200 --cwd "$PWD" --usd "${SMOKE_CAP:?}" -- \
     modal run finpilot/modal_app.py::smoke
   ```

3. Check the evaluator CLI locally, then run the first baseline eval on 10 items. Use the logged `wall_seconds_per_item`, which includes model loading, when planning a larger eval. The runner appends each finished item to `results/<model>-<split>-<greedy|seed>-<thinking>-<limit|all>.jsonl` and writes the summary as its last line. Evaluate refuses a result file that already exists.

   ```bash
   python3 finpilot/modal_app.py check-evaluate
   "$LAUNCH" B2-eval-10 --cwd "$PWD" --usd "${EVAL_CAP:?}" --smoke B2-smoke-h200 -- \
     modal run finpilot/modal_app.py::evaluate --limit 10
   ```

For an approved training run use `::train --run <name>` through the same factory gate, with `--detach` after `run`: without it Modal stops the app when the local client exits or disconnects. Use `::merge --run <name>` for its latest checkpoint or pass `--adapter-dir` for a specific checkpoint. Train and merge reject a populated output directory. Evaluate a merged run with `--model <name>`. Omit `--seed` for greedy decoding or pass an integer to sample. Match the split, limit, seed and thinking mode in paired evaluations.

B7 reports the base model at `--thinking off` as its primary number. SFT trains on that same prompt, "Thinking effort level: 0", because training rows carry `"reasoning_effort": "none"`.
B7 also reports the base model with `--thinking default` (level 0.9) as a secondary number.

## Hugging Face Jobs

After the first Modal sequence, you can run the same inspect, smoke and eval workers on HF Jobs. Use a private bucket with the same data layout. Set `HF_BUCKET` to its owner/name. The CLI uploads the staged tracked checkout files on submission. The private writable bucket retains the Mini snapshot and run artifacts. Run inspect there before smoke so the model is staged on that platform.

```bash
set -e -o pipefail
checkout=$(pwd)
stage=$(mktemp -d)
git ls-files -z -- halo scripts/training/sft.py scripts/cli_arguments.py \
  scripts/after_training/merge_peft_adapters.py jinja-templates \
  examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml 'finpilot/*.py' |
  tar -cf - --null -T - | tar -x -C "$stage"
python3 "$stage/finpilot/modal_app.py" check-masking
image=public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5
mounts=(-v "$stage:/workspace:ro" -v "hf://buckets/${HF_BUCKET:?}:/mnt/halo"
        -e PYTHONPATH=/workspace -e HF_HOME=/mnt/halo/hf -e HALO_DATA_ROOT=/mnt/halo
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
```

Use the approved HF ledger names and caps. Check for a smoke PASS on HF before evaluating there.

```bash
"$LAUNCH" B2-smoke-inspect-hf --cwd "$checkout" --usd "${HF_INSPECT_CAP:?}" -- \
  hf jobs run --flavor cpu-xl --timeout 60m "${mounts[@]}" "$image" -- \
  python /workspace/finpilot/modal_app.py inspect

"$LAUNCH" B2-smoke-h200-hf --cwd "$checkout" --usd "${HF_SMOKE_CAP:?}" -- \
  hf jobs run --flavor h200 --timeout 30m "${mounts[@]}" "$image" -- \
  python /workspace/finpilot/modal_app.py smoke

python3 "$stage/finpilot/modal_app.py" check-evaluate
"$LAUNCH" B2-eval-10-hf --cwd "$checkout" --usd "${HF_EVAL_CAP:?}" --smoke B2-smoke-h200-hf -- \
  hf jobs run --flavor h200 --timeout 60m "${mounts[@]}" "$image" -- \
  python /workspace/finpilot/modal_app.py evaluate --limit 10
```
