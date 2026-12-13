# FinPilot release notes for the White Circle Halo Competition

Team lead: @Rish-it

Built on Inkling-2-Mini by Thinking Machines Lab

[FinPilot v7](https://huggingface.co/Rishh00/finpilot-inkling-2-mini-sft-v7) uses the [rebuild bundle](https://huggingface.co/datasets/Rishh00/finpilot-sft-v7-data). FinPilot code is licensed under Apache-2.0. The bundle excludes FinTabNet tables and derived report rows.

## FinPilot Factory: our multi-vendor agent harness

FinPilot Factory coordinates coding and review across vendors’ agents. Our training pipeline on Halo launches jobs, runs checkpoint probes, exports adapters and evaluates models. Halo’s trainer performs the fine-tuning.

## Evaluation

With greedy decoding at batch 16, the FinPilot agent passed 200/200 India items versus 166/200 for the base model in each of three runs on the same questions. The [evaluation command](SUBMISSION.md#how-to-reproduce-v7) reproduces this comparison. The [saved results](results/v7-evaluation.json) also cover fresh seed 9131 (214/254) and departments (221/240).

The packed suite scored 1,692/2,018 across BFCL (1,240/1,390, 89.2%) and calculator-assisted FinQA (190/256), TAT-QA (174/256) and ConvFinQA (88/116). Strict G1 (held-out seed 9101, snapshot `ccf13dba`, Modal run `ap-Mqwf4kuaCcEWzpPEjiBqGZ`) scored 479/600 across common questions (188/250), US (132/150), EU/UK (72/100) and India (87/100). In a separate paired comparison, v7 won 21/21 model and task comparisons under the tested settings after Holm correction. The peer run `ap-ugTkl3B3WgPDJVyWLoL1ml` compared DianJin-R1-7B, Fin-R1 and Fino1-14B across India at batch 8 and FinQA, TAT-QA and ConvFinQA with and without calculator access. The finance diagnostics share report contexts with training.

Base-model comparison points: on BFCL the base model scored 919/1,390 (66.1%) under the same official scorer (unpaired B39/B40 rescore of saved base replies) against 1,240/1,390 (89.2%) for v7. In the December 13 packed job the finance-without-tools diagnostic completed for both models on the same 628 items: base 194/628 against v7 380/628, with 362 truncated base turns against none for v7. The December 13 base-model G1, packed and departments reruns timed out without a valid score (HF Jobs `6b1ed461`, `6b1ed460`, `6b1ed462` and retry `6b1ed694`), so this release reports no base score for those suites.

## Platforms used

These are snapshots through December 13, 2026. Each figure covers the scope shown. Account credit usage can include other work. A dash means no measurement is available. API sample counts measure activity, not time. The rows cannot be summed into a project bill.

### Partner tracks entered (all 7 competition partner tracks)

| Platform | Work, measured volume and why | Hours | USD / credits and scope |
| --- | --- | ---: | --- |
| Modal (`modal`) | Halo SFT training, paired India-200 H200 evaluation (1,846.4 s base + 1,274.7 s v7 = 3,143.5 s job), supplemental BFCL/finance/G1/peer evals and on-policy sampling — fast single-H200 iteration and paired evals | 0.8732 for paired India job | $113.31 account credits used by Dec 12 14:13 IST ($0 charged); Dec 13 N43 scoped ~$18.61 of $25 cap; account total after Dec 12 not metered |
| Baseten (`baseten`) | DeepSeek-V4-Pro-0813 teacher generation supplying 123 retained v7 examples (plus N05 stream) — verified calculator/reasoning traces | — | $35.10 Dec Model API free credit applied by Dec 12 |
| Nebius Token Factory (`nebius`) | Qwen3.8-27B teacher generation supplying 121 retained v7 examples (plus Qwen stream and N03 smoke) — open-weight multi-teacher diversity | — | $33.60 list (~$39.65 incl. VAT) for Qwen stream, cap hit Dec 12; $0.016158 N03 smoke; account total not metered |
| OpenRouter (`openrouter`) | 40-sample B28 teacher bake-off — rapid side-by-side teacher comparison before full generation | — | $0.76 of $15 grant used by Dec 12 |
| Firecrawl (`firecrawl`) | B12 primary-source checks across 20 snapshots plus smoke verifying 43 finance constants — ground FY 2026-27 rules in primary pages | — | 142 credits, $0 for B12 |
| Lovable (`lovable`) | Public writeup site and interactive FinPilot Playground built and hosted on Lovable — open-access writeup and live browser demo | — | 3.9 credits measured for the first build (`CTO-sync:279`); later edits not metered |
| White Circle (`white-circle`) | Halo 1.3.0 training framework and policy audits on saved replies (B52d 571 events, RL-3 171 events, N48 safety scans; flagged advice in 10/200 base vs 24/200 v7 India replies, 0 added flags on N48; no policy reward in SFT) — training framework and automated safety auditing | — | $0 metered on competition credit |

### Non-track platforms and coding agents

| Platform | Work and measured volume | Hours | USD / credits and scope |
| --- | --- | ---: | --- |
| Hugging Face (HF Jobs + Hub) | Halo v7 SFT, paired India reruns, Dec 13 N47 ($5.550), full N48 9-job H200 run (6,379 s incl. India retry `6b1e9b05`, $8.86 / $8.859722), and N49 (4,117 s, $5.72 / $5.718056); Hub hosts model, rebuild dataset and session archive | 14.35 H200-h by Dec 12 02:28 IST; 1.772 h N48; 1.144 h N49 | $71.75 by Dec 12 02:28 IST; $77.67 period usage Dec 12 14:13 IST; Dec 13 scoped N47 $5.55, N48 full $8.86 (recreation $1.233333), N49 $5.72; account total after Dec 12 not metered |
| Daytona | CPU sandboxes for rebuilds, adapter exports, stream drivers and clean-checkout tests | — | $0 recorded for B57 clean-clone rehearsal; total not metered |
| Mistral | DeepSeek-V4.1-Flash teacher API supplying 16 retained v7 examples from the 2,640-sample B28 run and `mistral-small-2603` stream | — | $6.29 for `mistral-small-2603` stream; $3.0100818 B28 meter incl. reserves, settled charge not metered |
| Tavily | B12 source discovery, 32 credits | — | $0 for B12 |
| Linkup | B12 smoke and 30 discovery searches | — | $0.16 for B12 |
| FinPilot Factory coding agents | OpenAI Codex, Anthropic Claude, Google Gemini via agy, and Meta Muse — FinPilot Factory: our multi-vendor agent harness for builds, cross-vendor reviews and paired eval orchestration | — | $23.12 prepaid Muse credits used by Dec 9 09:49 IST; later Muse sessions and Codex/Claude/agy subscriptions not metered |

## Third-party materials

The [evaluation pins](../finpilot/public_eval_data.py) and [source notices](v5-notices.md) identify the revisions and transformations. Keep the upstream notices with any redistributed material.

| Material | Version and licence | Use and distribution |
| --- | --- | --- |
| [Halo](https://github.com/whitecircle/halo/tree/4a6c0a60420262c1da8de11b32277a0d1bc1581b) | 1.3.0, [Halo License](../LICENSE) | SFT and adapter loading |
| [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) | fcd43a42, Apache-2.0 | Base and tokenizer. Distribute the adapter separately. |
| [FinQA](https://github.com/czyssrs/FinQA/tree/0f16e2867befa6840783e58be38c9efb9229d742) and [ConvFinQA](https://github.com/czyssrs/ConvFinQA/tree/cf3eed2d5984960bf06bb8145bcea5e80b0222a6) by Chen et al. | 2021 and 2022, respectively. MIT repositories, IBM FinTabNet tables under [CDLA-Permissive-1.0](https://cdla.dev/permissive-1-0/) | Rebuild locally from upstream. Treat FinTabNet as train-only. Never publish report text, tables, derived rows or traces containing them. |
| [TAT-QA](https://github.com/NExTplusplus/TAT-QA/tree/870accc41953dcde885aabeb963d94aabdc0fbc3) by Zhu et al. | 2021, dataset CC BY 4.0, code MIT | Rebuild locally with attribution. FinPilot converts programs to calculator calls and renders answer spans and scales. |
| [BFCL](https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8) | v4, bfcl-eval 2026.3.23, [data](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) and repository Apache-2.0 | Evaluation only. Publish aggregate scores. |
| [Kensho BizBench](https://huggingface.co/datasets/kensho/bizbench/tree/0a793f2f886156902c72b4a22cab82bb9dceaecf) | Reviewed snapshot 0a793f2f, Apache-2.0 at collection level | Global D8 input. Exclude CodeFinQA, CodeTAT-QA and embedded filings from redistribution. |
| [NVIDIA Nemotron SpecializedDomains Finance](https://huggingface.co/datasets/nvidia/Nemotron-SpecializedDomains-Finance-v1) | v1, CC BY 4.0 | Global D4 input and department experiments outside v7. Preserve UUIDs and credit NVIDIA for transformed rows. Exclude source filings. |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | Apache-2.0 | Nebius teacher |
| [DeepSeek-V4-Pro-0813](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813) and [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | MIT for both. Mistral endpoint deepseek-v4-1-flash-1017 | Baseten and Mistral teachers respectively |

## Proposed public cut

For v7 use only the five files in [BUNDLE_FILES](../finpilot/build_v7.py). The files are `own_train.jsonl`, `own_test.jsonl`, `v5_manifest.json`, `b48b_manifest.json` and `manifest.json`. The two JSONL files include synthetic rows and teacher outputs. Check provider terms for the exact services and prompts before releasing either file. The three manifests record provenance and rebuild hashes. Keep all upstream report data out of the bundle, including 2,108 FinTabNet-derived continuation rows and 70 validation rows. Publish no OpenStax CC BY-NC-SA material, other noncommercial data, unlicensed excerpts or raw API transcripts.

The reconstructed files must match the [dataset card](cards/dataset.md). This cut requires confirmation that reconstruction satisfies the competition's full-data requirement. If any retained row lacks redistribution rights, hold the release until the issue is resolved or retrain and remeasure on cleared inputs. The v7 allowlist does not cover the global retrains.


## Global retrains under review

N45 and N46 share global-v1, SHA-256 `0317c130c7e367240aa6fc9fb9a1714ee5c47a180b97cfafa368f8604da96201`. Both start from Inkling. N45 adapts attention and experts, while N46 adapts attention only. The v7 numbers above cannot be attributed to either retrain.

| Component after filtering | Rows | Proposed treatment |
| --- | ---: | --- |
| D8 mixed report sources | 5,990 | Withhold the entire slice. FinQA, ConvFinQA and BizBench derivatives can carry FinTabNet content. Reconstruct locally using source IDs, hashes and code. |
| D4 statements | 1,487 | Withhold until row attribution and the rights to underlying extracts are checked. Rebuild from NVIDIA v1 with source UUIDs and transformation notes. |
| India replay | 737 | Withhold pending review of the selected B48b training indices. |
| Remaining synthetic slices | 15,716 | Candidate pool only. Check template provenance, regional notices, API terms and the absence of noncommercial materials before release. |

These groups sum to 23,930 rows. Derive membership from the pre-shuffle source manifest and selected indices. A prefix of the shuffled training file would mix all four groups. Preserve attribution for [UK Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) sources and check the original EU and US notices. Several slice manifests credit Meta Muse Ember 1.1 for template writing. Its service terms need separate review from the v7 teacher weight licences. Do not publish global-v1 as a single file.
