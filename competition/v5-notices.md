# FinPilot SFT v5 (data card)

Supervised fine-tuning data for FinPilot on Inkling-2-Mini, built for the White Circle Halo Competition (`ft-inkling` track). It teaches two things: Indian personal-finance questions answered through FinPilot's nine India calculators, and questions about financial-report excerpts and tables answered through one arithmetic tool, `calculate`. A small set of abstention rows teaches the model not to call a tool that does not fit the request.

## What is published, and how to rebuild it

The published dataset holds only rows FinPilot wrote: the India rows and the abstention rows (`own_train.jsonl`, `own_test.jsonl`), the build script, and `manifest.json`, which lists every row's source id and the SHA-256 of every file. No FinQA, ConvFinQA or TAT-QA text or table is republished.

One command, from the Halo repo root in the Halo Hopper image, rebuilds the full corpus and trains on it:

```bash
bash finpilot/train_v5.sh <directory holding manifest.json and own_*.jsonl>
```

It downloads FinQA, ConvFinQA and TAT-QA from the pinned upstream commits below and the Inkling-2-Mini tokenizer at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, checks each file's SHA-256, rebuilds `train.jsonl` and `test.jsonl` from the manifest's ids, and fails unless every rebuilt file matches the manifest's hash. It then trains with `finpilot/sft-v5.yaml`: LoRA r16 on the text tower's attention, the SFT v2 settings, seed 34, base model pinned to the same revision. The full build (`build_v5.py --finpilot`) also reads FinPilot's private eval sets to run the overlap gate. The rebuild needs only public inputs, because the manifest already records which items passed the gate.

## Composition

| Part | Train rows | Test rows | Source | Licence |
|---|---:|---:|---|---|
| India tool use (SFT v2, two template phrases reworded) | 2,400 | 120 | FinPilot generator, every number from `fintools` | ours |
| FinQA train | 3,930 | 40 | [czyssrs/FinQA @ 0f16e28](https://github.com/czyssrs/FinQA/tree/0f16e2867befa6840783e58be38c9efb9229d742) | MIT |
| ConvFinQA train | 550 conversations | 30 | [czyssrs/ConvFinQA @ cf3eed2](https://github.com/czyssrs/ConvFinQA/tree/cf3eed2d5984960bf06bb8145bcea5e80b0222a6) | MIT |
| TAT-QA train, arithmetic | 2,300 | 20 | [NExTplusplus/TAT-QA @ 870accc](https://github.com/NExTplusplus/TAT-QA/tree/870accc41953dcde885aabeb963d94aabdc0fbc3) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| TAT-QA train, span / multi-span / count | 1,500 | 20 | same | CC BY 4.0 |
| Abstention (own templates) | 300 | 20 | `build_v5.abstention_rows` | ours |
| **Total** | **10,980** | **250** | | |

B32's 320 v4 rows are left out. Their calls use an older six-tool registry, and none of their 240 calls replays to the recorded output on SFT v2's calculators. No conversion of them can be both deterministic and verified.

The two test splits measure different things:

- **Public test rows (130)** come from the same train releases but are content-separated from train. No train row shares a filing page or a table with a test row, and none reaches a number-masked word 5-gram Jaccard of 0.3 with one, on the full prompt or on any single turn.
- **India test rows (120)** are SFT v2's test split, a **seen-template diagnostic**. Its rows come from the same generator templates as the India train rows, so its loss shows template fit, not generalization.

## Credits and licences

FinQA: Chen et al., "FinQA: A Dataset of Numerical Reasoning over Financial Data", EMNLP 2021. ConvFinQA: Chen et al., "ConvFinQA: Exploring the Chain of Numerical Reasoning in Conversational Finance Question Answering", EMNLP 2022. TAT-QA: Zhu et al., "TAT-QA: A Question Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance", ACL 2021, used under CC BY 4.0.

The report tables in FinQA and ConvFinQA come from IBM's FinTabNet, licensed under the [Community Data License Agreement – Permissive, Version 1.0](https://cdla.dev/permissive-1-0/). The underlying documents are annual reports that S&P 500 companies filed with the SEC. FinPilot uses these tables for training only and does not republish them.

**Change notice.** The build changes the source data. It re-renders each item's text and table into a chat prompt. It turns each program or derivation into a `calculate` call. It writes the answers, and it drops the items listed under Verification. The source releases themselves are not modified.

FinQA's licence notice:

```
MIT License

Copyright (c) 2021 Zhiyu Chen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

ConvFinQA's licence notice:

```
MIT License

Copyright (c) 2022 Zhiyu Chen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Row format

Each row is `{"messages": [...], "tools": [...], "reasoning_effort": "none"}`, with tool-call arguments as JSON objects.

- **Report rows** declare only `calculate` and use their own system prompt.
- **India rows** declare the nine India tools and keep the v2 system prompt.
- **Abstention rows** declare one unrelated tool, call nothing, and contain no numerals in the answer.

`fintools.call_tool` dispatches `calculate` at runtime. The India prompt's tool list does not declare it.

A report question that needs arithmetic gets one `calculate` call. Its `program` is the dataset's own program in FinQA syntax, for example `subtract(206588, 181001), divide(#0, 181001)`, and a table operation also passes the numbers of the row it names. The answer quotes the tool's `result`. TAT-QA arithmetic derivations are translated into the same syntax, and a percentage asked for as a percentage gets a final `multiply(#k, const_100)`. A FinQA or ConvFinQA answer is written as a decimal ratio when the question uses a ratio word as a whole word: percent, percentage, percentual, ratio, proportion, proportional, portion, "share of", or `%`.

Some answers skip the tool:

- A **ConvFinQA lookup** skips it only when its number equals a table cell, read the way the FinQA executor reads a cell, in a row or column labelled with the year the question asks about.
- A **TAT-QA span** skips it only when the span appears in the report and every span containing a digit equals a table cell exactly, labelled with the year the question asks about.
- An **India answer** states only numbers that its prompt, the tool schemas, a call or a tool result gives; two template phrases that named a rule number and the surcharge threshold were reworded.
- A **TAT-QA count** answers directly.

## Verification

- **Gold agreement.** Every program is executed and compared with the released answer: within 1e-5 for FinQA and ConvFinQA, as the official executor checks, and at two decimals for TAT-QA, as its official metric compares. All 6,251 FinQA and every ConvFinQA train program agree. These items are dropped:

  | Source | Dropped | Reason |
  |---|---:|---|
  | ConvFinQA | 712 conversations | a lookup's number is only in the prose, not a table cell |
  | TAT-QA arithmetic | 194 | disagree with gold |
  | TAT-QA arithmetic | 41 | derivations cannot be translated |
  | TAT-QA direct | 2,456 | an answer number is not a table cell |
  | TAT-QA direct | 148 | span not in the report |

- **Held-out separation.** The build fails if any train row does any of the following:
  - carries the id or filing page of a held-out item;
  - shares a table with one (cells compared after lower-casing and removing spaces, `$` and commas, across every source and filing year);
  - repeats a held-out prompt with digits masked;
  - reaches a number-masked word 5-gram Jaccard of 0.3 with a held-out item, on the full prompt or on any single turn;
  - asks a held-out question again, isolated from its report (masked-equal or Jaccard 0.3), over the same operands or to the same answer.

  The held-out pool holds FinQA dev and test, ConvFinQA dev and test, TAT-QA dev and test, the B33 public-eval holdout (all four sets), FinPilot's India eval, its fresh hold-out, the general regression set and the SFT test split. In all it has 10,551 ids, 1,230 tables and 11,956 turns. The highest similarity left per source is under 0.3, and so is the highest against the v5 public test rows.

- **BFCL.** Every train row is also compared with the user turns of nine BFCL v4 categories at the pinned gorilla commit: simple_python, simple_java, simple_javascript, multiple, parallel, parallel_multiple, irrelevance, live_irrelevance and live_relevance. The check is the masked-prompt test and the 5-gram Jaccard test above. It does not cover BFCL's function documentation, its other categories, or phrasing shorter than five words.

- **Length.** Every row is under 8,192 tokens with Halo's training renderer and the Inkling-2-Mini template at thinking effort zero. The longest row has 4,097 tokens.

- **Reproducibility.** Two builds produce byte-identical files, and a rebuild from fresh downloads plus the published rows matches the manifest's hashes.

## Limits

- The report data are US annual reports in US dollars. The India rows are the only rupee data.
- ConvFinQA keeps 550 conversations. Its short follow-up questions ("what is the percent change?") also occur in ConvFinQA dev, and any single turn at 0.3 or more drops the whole conversation.
- Five FinQA items are dropped because a ujson round trip would change a number in their call (it reads 0.7 back as 0.7000000000000001). The dataset's messages/tools columns are stdlib-JSON strings, which the loader parses exactly, so no kept row's numbers change.
- Answers quote the tool's result rounded to five decimals.
- The abstention rows cover a few request types and fourteen unrelated tools. They are not a general refusal set.
