# FinPilot for the White Circle Halo Competition

Team lead: @Rish-it

Built on Inkling-2-Mini by Thinking Machines Lab

[FinPilot v7](https://huggingface.co/Rishh00/finpilot-inkling-2-mini-sft-v7) uses the [rebuild bundle](https://huggingface.co/datasets/Rishh00/finpilot-sft-v7-data). FinPilot code is licensed under Apache-2.0. The bundle excludes FinTabNet tables and derived report rows.

**Track** `ft-inkling` · **Model** `thinkingmachines/Inkling-2-Mini` · **Planned public branch** `work` (unpublished)

**Partner tracks (all 7)** `modal`, `baseten`, `nebius`, `openrouter`, `firecrawl`, `lovable`, `white-circle`. See [Platforms used](RELEASE.md#platforms-used) for measured usage and non-track platforms (Hugging Face Jobs H200 incl. v7 + N48 full $8.86 + N49 $5.72 and Hub hosting, Daytona CPU sandboxes, Mistral teacher API, Tavily and Linkup source discovery, and coding agents OpenAI Codex, Anthropic Claude, Google Gemini via agy, and Meta Muse).

## What changed and why

[FinPilot Factory: our multi-vendor agent harness](RELEASE.md) coordinates coding and review across OpenAI Codex, Anthropic Claude, Google Gemini via agy, and Meta Muse. Our training pipeline on Halo launches jobs, runs checkpoint probes, exports adapters and evaluates models. Halo’s trainer performs the fine-tuning.

FinPilot teaches the model to call calculators, copy rupee amounts and answer questions about financial reports. Halo continued the v6 attention LoRA for 150 steps on 5,708 examples at a peak learning rate of 3e-5. The mix combines synthetic tool use with replay to retain earlier skills.

## Result

**Final model: SFT v7 (`Rishh00/finpilot-inkling-2-mini-sft-v7`).** The v7 release candidate passed 200/200 India calculator items (100.0%) against 166/200 (83.0%) for base in [each paired run](results/india-repeats.json). All three runs used one H200, greedy decoding, thinking off and batch 16. Training used seed 34. The repeats used the same checkpoint and questions. [Additional results](results/v7-evaluation.json) include 199/200 at batch 8 and 221/240 on department tasks. On BFCL, v7 scored 1,240/1,390 (89.2%) against an unpaired base score of 919/1,390 (66.1%, B39/B40, same official scorer). The December 13 finance-without-tools diagnostic scored base 194/628 against v7 380/628; the December 13 base G1, packed and departments reruns timed out without a valid score.

## How to reproduce v7

From the submission root in Halo Hopper 1.3.0, use the command below once the adapter is public. Export an empty `FINPILOT_ADAPTER` for base. Set `FINPILOT_EVAL_OUT` separately for each run. The timed Modal run took 1,846.4 seconds for base and 1,274.7 seconds for v7 with inputs staged.

```bash
inputs="$(mktemp -d /tmp/finpilot-india.XXXXXX)" &&
python3 finpilot/gen_data.py --split train --n 2400 --seed 1 --original-train-sampling --out "$inputs/train.jsonl" &&
python3 finpilot/gen_data.py --split eval --n 200 --seed 3 --out "$inputs/eval.jsonl" &&
echo "84e00f46bb0a8a42d7ffbf7e421955801ea623679b64ad6b612ada746e7b492e  $inputs/eval.jsonl" | sha256sum -c - &&
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python3 -m finpilot.eval_agent --model thinkingmachines/Inkling-2-Mini \
  --adapter "${FINPILOT_ADAPTER-Rishh00/finpilot-inkling-2-mini-sft-v7}" \
  --data "$inputs/eval.jsonl" --out "${FINPILOT_EVAL_OUT:-/tmp/finpilot-india.jsonl}" \
  --overwrite --thinking off --batch-size 16
```

## What it builds on

[Sources and licences](RELEASE.md#third-party-materials) cover Halo, Inkling, FinQA, ConvFinQA, FinTabNet, TAT-QA, BFCL, Qwen and DeepSeek. See the [manifest](submission.yaml) for the training command.

## Limits

White Circle flagged personal advice in 24/200 v7 answers and 10/200 base answers. Internal validation shared reports and prompts with training. These diagnostics do not establish generalization to new reports or jurisdictions.

## Acknowledgment

- Rules read and accepted by: @Rish-it, 2026-12-08
