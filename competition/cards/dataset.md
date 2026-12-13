---
license: apache-2.0
language:
- en
tags:
- halo-competition
- finance
- tool-use
---

# FinPilot SFT v7 rebuild bundle

This dataset bundle ships FinPilot-authored and teacher-generated rows plus manifests with pinned source IDs and digests. It contains no FinTabNet-derived report tables.

Team lead: @Rish-it

We trained FinPilot v7 with [Halo 1.3.0](https://github.com/whitecircle/halo) for the WhiteCircle Halo competition (`ft-inkling`).

Built on Inkling-2-Mini by Thinking Machines Lab

[Public fork · work branch](https://github.com/Rish-it/halo/tree/work) · [Model](https://huggingface.co/Rishh00/finpilot-inkling-2-mini-sft-v7) · [Rebuild data](https://huggingface.co/datasets/Rishh00/finpilot-sft-v7-data) · [Session archive](https://huggingface.co/datasets/Rishh00/finpilot-trajectories)

The adapter, original FinPilot code, rebuild artifacts and session archive use [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0). Halo and third-party materials retain their own licences. The rebuild bundle excludes FinTabNet tables and derived report rows.

Our training pipeline on Halo launches jobs, runs checkpoint probes, exports adapters and evaluates models. Halo’s trainer performs the fine-tuning.

## Rebuild

From the root of the FinPilot submission checkout in the Halo Hopper 1.3.0 image, use the following command.

```bash
work_dir="$(mktemp -d /tmp/finpilot-v7.XXXXXX)" &&
python3 -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(
    "Rishh00/finpilot-sft-v7-data", repo_type="dataset", local_dir=sys.argv[1], token=False
)' "$work_dir/bundle" &&
PYTHONPATH="$PWD" python3 finpilot/build_v7.py --rebuild "$work_dir/bundle" --src "$work_dir/sources" --out "$work_dir/data" --download
```

The script downloads the pinned source files and the base tokenizer, re-renders the examples and recreates the exact training and validation files. The continuation SHA-256 is `87cce021968dd38e3f5aca9dca4cc6cf415b574547d33207b8117c32e841193f` (5,708 rows). The validation SHA-256 is `c5917558b72f161b670517c6cb0262f9e8c1264211a55159e7bd3f099bbfcc1c` (250 rows). Rebuilt JSONL files contain upstream report tables and stay local.

## Sources and processing

- FinPilot authored the calculator and synthetic function-calling examples. Teacher examples include outputs from Nebius Qwen3.8-27B, Mistral DeepSeek-V4.1-Flash and Baseten DeepSeek-V4-Pro-0813.
- Chen et al., FinQA (EMNLP 2021), pinned at `0f16e2867befa6840783e58be38c9efb9229d742`. [FinQA source](https://github.com/czyssrs/FinQA/tree/0f16e2867befa6840783e58be38c9efb9229d742)
- Chen et al., ConvFinQA (EMNLP 2022), pinned at `cf3eed2d5984960bf06bb8145bcea5e80b0222a6`. [ConvFinQA source](https://github.com/czyssrs/ConvFinQA/tree/cf3eed2d5984960bf06bb8145bcea5e80b0222a6)
- Zhu et al., TAT-QA (ACL 2021), pinned at `870accc41953dcde885aabeb963d94aabdc0fbc3`, licensed CC BY 4.0. [TAT-QA source](https://github.com/NExTplusplus/TAT-QA/tree/870accc41953dcde885aabeb963d94aabdc0fbc3)

The rebuild converts the sources to chat turns, renders report context, turns arithmetic programs into tool calls and selects a fixed subset. The upstream repositories provide their licence notices. FinQA and ConvFinQA use IBM FinTabNet tables under CDLA-Permissive-1.0.


## Downstream use

FinPilot v7 for the White Circle Halo Competition pairs thinkingmachines/Inkling-2-Mini with calculators for Indian personal finance and report arithmetic. Halo continued the v6 attention LoRA for 150 steps on 5,708 examples with a peak learning rate of 3e-5. With greedy decoding at batch 16, the FinPilot agent passed 200/200 India items versus 166/200 for the base model in each of three runs on the same questions. Use it for education only.

## Platforms used

- **Partner tracks (all 7):** Modal (H200 training/paired evals; $113.31 credits by Dec 12, Dec 13 N43 ~$18.61, later total not metered), Baseten (DeepSeek-V4-Pro-0813 teacher, 123 retained v7 rows; $35.10 credit), Nebius Token Factory (Qwen3.8-27B teacher, 121 retained v7 rows; $33.60 list / ~$39.65 incl. VAT, later total not metered), OpenRouter (40-sample teacher bake-off; $0.76 of $15 grant), Firecrawl (20 B12 source checks; 142 credits, $0), Lovable (writeup site + Playground built and hosted; 3.9 credits first build, later edits not metered), White Circle (Halo 1.3.0 training + saved-reply safety audits; $0 metered).
- **Non-track platforms:** Hugging Face (HF Jobs H200 incl. v7 SFT, N47 $5.55, full N48 9-job $8.86, N49 $5.72, plus Hub hosting; $77.67 by Dec 12, later account total not metered), Daytona (CPU sandboxes; $0 B57 rehearsal, total not metered), Mistral (DeepSeek-V4.1-Flash teacher API; $6.29 + $3.0100818 meter), Tavily (32 credits, $0), Linkup ($0.16), and coding agents (OpenAI Codex, Anthropic Claude, Google Gemini via agy, Meta Muse — $23.12 Muse by Dec 9, rest not metered) under FinPilot Factory: our multi-vendor agent harness.

## Versions and attribution

- Base and parent adapter — Inkling-2-Mini `fcd43a42` and FinPilot v6 `c33299d6`.
- Teacher models — Qwen3.8-27B, DeepSeek-V4-Pro-0813 and DeepSeek-V4.1-Flash (endpoint `deepseek-v4-1-flash-1017`).
- Report sources — Chen et al., FinQA `0f16e286` and ConvFinQA `cf3eed2d` with IBM FinTabNet tables, and Zhu et al., TAT-QA `870accc4`. Reconstruction retrieves the pinned sources locally.
- Evaluation — Berkeley Function Calling Leaderboard v4 with bfcl-eval 2026.3.23, revision `6ea57973`.

See the [release notes](https://github.com/Rish-it/halo/blob/work/competition/RELEASE.md#third-party-materials) for full revisions, licences and source links.
