---
base_model: thinkingmachines/Inkling-2-Mini
license: apache-2.0
datasets:
- Rishh00/finpilot-sft-v7-data
tags: [lora, halo-competition, finance]
---

# FinPilot v7

Team lead: @Rish-it

We trained FinPilot v7 with [Halo 1.3.0](https://github.com/whitecircle/halo) for the WhiteCircle Halo competition (`ft-inkling`).

Built on Inkling-2-Mini by Thinking Machines Lab

[Public fork · work branch](https://github.com/Rish-it/halo/tree/work) · [Model](https://huggingface.co/Rishh00/finpilot-inkling-2-mini-sft-v7) · [Rebuild data](https://huggingface.co/datasets/Rishh00/finpilot-sft-v7-data) · [Session archive](https://huggingface.co/datasets/Rishh00/finpilot-trajectories)

The adapter, original FinPilot code, rebuild artifacts and session archive use [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0). Halo and third-party materials retain their own licences. The rebuild bundle excludes FinTabNet tables and derived report rows.

Our training pipeline on Halo launches jobs, runs checkpoint probes, exports adapters and evaluates models. Halo’s trainer performs the fine-tuning.

This attention LoRA adapter adds calculator use and Indian currency formatting to Inkling-2-Mini at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. We continued v6 with rank 16, alpha 32, seed 34 and a peak learning rate of 3e-5 for 150 steps on 5,708 examples.

## Evaluation and limits

The training seed was 34. The seeds below select evaluation items. Greedy repeats reuse the same questions.

| Evaluation split | Item seed | v7 result | Source |
|---|---:|---|---|
| India held-out calculator tasks, batch 16 | 3 | 200/200, base 166/200 in each of three runs | [Paired runs](https://github.com/Rish-it/halo/blob/work/competition/results/india-repeats.json) |
| G1 strict global holdout, snapshot `ccf13dba` | 9101 | 479/600 overall. Common 188/250, US 132/150, EU/UK 72/100, India 87/100 | [Regional results](https://github.com/Rish-it/halo/blob/work/competition/RELEASE.md#evaluation) |
| Packed pool of BFCL v4 and calculator-assisted FinQA test, TAT-QA test and ConvFinQA dev | 33 | 1,692/2,018 | [Component scores](https://github.com/Rish-it/halo/blob/work/competition/results/v7-evaluation.json) |
| BFCL v4 official subset within the packed pool | 33 | 1,240/1,390 (89.2%), base 919/1,390 (66.1%, unpaired B39/B40 rescore, same official scorer) | [BFCL breakdown](https://github.com/Rish-it/halo/blob/work/competition/results/v7-evaluation.json) |
| Six department holdouts | 27 | 221/240 | [Department breakdown](https://github.com/Rish-it/halo/blob/work/competition/results/v7-evaluation.json) |
| Fresh India, BFCL, FinQA, TAT-QA and ConvFinQA pool | 9131 | 214/254, base 124/254 | [Fresh splits](https://github.com/Rish-it/halo/blob/work/competition/results/v7-evaluation.json) |
| Paired peer comparisons across seven tasks and three models | 33 for finance, 3 for India | 21/21 wins after Holm correction | [Comparison scope](https://github.com/Rish-it/halo/blob/work/competition/RELEASE.md#evaluation) |

The peer study compared DianJin-R1-7B (`2c22344c`), Fin-R1 (`026768c4`) and Fino1-14B (`391bfcff`) on 1,456 items per model. It counted FinQA (256), TAT-QA (256) and ConvFinQA (116) both with and without a calculator, plus India (200). The v7 India reference used batch 8 and passed 199/200. Serving configurations and templates differed across models.

The batch-16 India runs used one H200 with thinking off. Base-model G1, packed and department reruns on December 13 timed out without a valid score, so those rows report v7 only. The December 13 finance-without-tools diagnostic completed for both models on the same 628 items: base 194/628 against v7 380/628. White Circle flagged personal advice in 24 v7 replies versus 10 base replies. This educational calculator can give inappropriate advice and make numerical errors. It needs the FinPilot tool implementations. Its validation data shares report contexts with training.

## Reproduce

Use the submission checkout and Halo Hopper 1.3.0. Export an empty `FINPILOT_ADAPTER` to score base. Use a different output path for each run. See `competition/results/india-repeats.json` for job IDs and item hashes.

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

The raw adapter SHA-256 is `fd9ae317667cca004220e0b8c2c22582ba81af87c337389589536410c70573ee`. See `competition/submission.yaml` for the training command and `competition/RELEASE.md` for source credits.

## Platforms used

- **Partner tracks (all 7):** Modal (H200 training/paired evals; $113.31 credits by Dec 12, Dec 13 N43 ~$18.61, later total not metered), Baseten (DeepSeek-V4-Pro-0813 teacher, 123 retained v7 rows; $35.10 credit), Nebius Token Factory (Qwen3.8-27B teacher, 121 retained v7 rows; $33.60 list / ~$39.65 incl. VAT, later total not metered), OpenRouter (40-sample teacher bake-off; $0.76 of $15 grant), Firecrawl (20 B12 source checks; 142 credits, $0), Lovable (writeup site + Playground built and hosted; 3.9 credits first build, later edits not metered), White Circle (Halo 1.3.0 training + saved-reply safety audits; $0 metered).
- **Non-track platforms:** Hugging Face (HF Jobs H200 incl. v7 SFT, N47 $5.55, full N48 9-job $8.86, N49 $5.72, plus Hub hosting; $77.67 by Dec 12, later account total not metered), Daytona (CPU sandboxes; $0 B57 rehearsal, total not metered), Mistral (DeepSeek-V4.1-Flash teacher API; $6.29 + $3.0100818 meter), Tavily (32 credits, $0), Linkup ($0.16), and coding agents (OpenAI Codex, Anthropic Claude, Google Gemini via agy, Meta Muse — $23.12 Muse by Dec 9, rest not metered) under FinPilot Factory: our multi-vendor agent harness.

## Versions and attribution

- Base and parent adapter — Inkling-2-Mini `fcd43a42` and FinPilot v6 `c33299d6`.
- Teacher models — Qwen3.8-27B, DeepSeek-V4-Pro-0813 and DeepSeek-V4.1-Flash (endpoint `deepseek-v4-1-flash-1017`).
- Report sources — Chen et al., FinQA `0f16e286` and ConvFinQA `cf3eed2d` with IBM FinTabNet tables, and Zhu et al., TAT-QA `870accc4`. Reconstruction retrieves the pinned sources locally.
- Evaluation — Berkeley Function Calling Leaderboard v4 with bfcl-eval 2026.3.23, revision `6ea57973`.

See the [release notes](https://github.com/Rish-it/halo/blob/work/competition/RELEASE.md#third-party-materials) for full revisions, licences and source links.
