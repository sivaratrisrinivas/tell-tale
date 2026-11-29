---
license: apache-2.0
language: [en]
library_name: onnx
base_model: answerdotai/ModernBERT-base
pipeline_tag: text-classification
datasets: [open-index/open-github-issues]
tags: [ai-text-detection, github, pull-requests, onnx]
---

# Telltale

Telltale estimates whether a GitHub pull request or issue **description** was fully machine-written.
It is a ModernBERT-base encoder with two heads, exported to ONNX (fp32, ~600 MB) for CPU use in a GitHub Action.
The weights file is named `onnx/model.int8.onnx` for compatibility, but holds fp32 weights: int8 quantization
dropped validation AUROC from 0.99999 to 0.60, so it was rejected.

- `p_machine`: calibrated probability that the title + body were fully machine-written.
- `closest_family`: which of 10 model families the text most resembles (shown only above the threshold).

## Intended use

Triage help for maintainers: a label and a collapsible comment that say "a maintainer should look at this".

**Not for punishing contributors.** A flag is a heuristic, not proof. Do not use Telltale to ban, shame,
auto-close or rank people. It does not read code, does not judge quality (a machine-written PR can be a good
PR), and is not meant to flag human writing that an AI only polished for grammar.

## How it was trained

- **Human data:** GitHub issues and PRs created before 2022-01-01 (pre-ChatGPT, human by construction) from
  golang/go, python/cpython, rust-lang/rust, swiftlang/swift and mdn/content, via
  open-index/open-github-issues (ODC-By 1.0). Bots removed, bodies under 30 words dropped, near-duplicates
  removed with MinHash, templates kept as filled in.
- **Mirrors:** for each human item, gpt-oss-20b wrote a short topic; a rotating model family then wrote a new
  PR/issue on that topic, either as "a person who asked a chatbot" or "an autonomous coding agent".
  The same text normalizer is applied to both classes.
- **Hard negatives:** the model scored a 100K pre-2022 pool; the highest-scoring human items (false positives
  by construction) were mirrored and added to training, retraining from the base model each round.
- **Objective:** CE(human vs machine) + 0.3 × CE(family, machine rows only). Temperature-scaled on validation;
  threshold chosen for ≤0.75% false positives on validation human text, refit on the shipped ONNX file:
  **0.0030** (stored in `onnx/telltale_config.json`).
- **Round 1 training set:** 23,241 rows (46% machine), including 3,000 mined hard negatives, 2,948 mirrors of
  them and 1,495 AI-polished human items labeled human. Trained 3 epochs on a Kaggle T4; best step 1089.

### Generator models (Head B families)

DeepSeek-V4.1-Flash (MIT), GLM-5.3-Flash (MIT), Gemma-4-26B-A4B-it (Apache-2.0), gpt-oss-120b (Apache-2.0),
MiniMax-M3.1-Flash (MiniMax Community), Qwen3.8-27B (Apache-2.0), Inkling-2-Mini (Apache-2.0),
Nemotron-3.5-Lightning-30B-A3B (OpenMDW-1.1), Hy4-flash (Tencent Hy 1.0), Kimi-K3 (Kimi K3 license).
Held out for testing only: Mistral-Large-4. Llama-3.3-70B was excluded because its license requires models
trained on its outputs to carry "Llama" in their name.

## Evaluation

Round 1, scored with the shipped ONNX file at threshold 0.0030. AUROC (T1+T2) 0.9999. Test sets were never
used for training or threshold fitting.

| Set | Measures | v1 target | Result |
|---|---|---|---|
| T1 held-out human, same repos | false positive rate | ≤1% (stretch 0.1%) | **0.60%** (n=998) ✅ |
| T2 held-out mirrors, seen families | true positive rate | ≥90% | **99.69%** (n=977) ✅ |
| T3 unseen family (Mistral-Large-4) | true positive rate | ≥80% | **100.00%** (n=233) ✅ |
| T4 unseen repo (vuejs/core) | FPR / TPR | ≤2% / ≥85% | **0.20% / 97.68%** (n=974) ✅ |
| T5 AI-polished human text | flagged | ≤5% | **2.60%** (n=500) ✅ |
| T6 real-world, 2025+ GitHub, labels by provenance | precision / recall / human FPR | report honestly | **92% / 77% / 13%** (n=45: 30 machine, 15 human); ≥50 words: 94% / 85% / 8% (n=33). Small n, see below |
| T7 fingerprint, seen families | top-1 accuracy | report | 62.64% (n=977) |

Latency on CPU (Kaggle, fp32 ONNX): load 1.5 s, 0.7 s to score a 400-word description. ONNX matches the
PyTorch model to within 1e-6 in probability on 200 validation texts.

### T6: real 2025+ PRs and issues (small, read the caveats)

`telltale t6` ([T6_GUIDE.md](T6_GUIDE.md)) collected 45 PRs and issues created in 2025 or later from repos outside
training, run 29 Nov 2026. **Machine** items were opened by the Copilot coding agent or Devin apps, or carried a
Claude Code footer or Codex task link (at most one per repo). **Human** items come from Servo, Gentoo and Asahi
Linux, which ban AI-generated contributions. Agent footers and run links were cut before scoring.

| Subset | machine / human n | precision | recall (95% CI) | human FPR (95% CI) | AUROC |
|---|---|---|---|---|---|
| all | 30 / 15 | 92% | 77% (59-88%) | 13% (4-38%) | 0.893 |
| ≥ 50 words (Action default) | 20 / 13 | 94% | 85% (64-95%) | 8% (1-33%) | 0.946 |
| < 50 words | 10 / 2 | 86% | 60% (31-83%) | 50% (9-91%) | 0.600 |

| Source | flagged | median words |
|---|---|---|
| Copilot coding agent PRs | 8 / 8 | 118 |
| Devin PRs | 6 / 7 | 181 |
| Claude Code PRs | 6 / 8 | 49 |
| Claude Code issues | 3 / 5 | 43 |
| Codex PRs | 0 / 2 | 25 |
| Servo, Gentoo, Asahi (human) | 2 / 15 | 87-150 |

What it shows:

- **Long, agent-style descriptions are caught** (Copilot 8/8, Devin 6/7). This is the case Telltale was built for.
- **Terse agent text is missed.** Short Claude Code and Codex bodies score like human text. The model learned the
  verbose, sectioned style of chatbot and agent prose, not "any machine-written text".
- **Non-English text is out of scope.** All 3 non-English machine items (German, Japanese) were missed; the model
  is English-only.
- **Some "machine" items barely contain writing** (a migration stub, a draft placeholder, an automated
  dependency-refresh note). Their misses say little about the detector.
- **False positives:** a 630-word Asahi PR heavy with bold markdown (p=0.99; the project bans AI, but we can't
  rule out AI help) and a 46-word Servo bug report (p=0.02, under the Action's 50-word floor).
- **Caveats:** 45 items, so intervals are wide. Labels come from provenance, not from reading: a "no AI" policy is
  not proof, and an agent footer does not prove the agent wrote the description. The human side is three
  projects only.

### Breakdowns (T1 + T2 test sets)

| Slice | Human n | Machine n | FPR | TPR |
|---|---|---|---|---|
| < 50 words | 83 | 147 | **4.82%** | 97.96% |
| 50-200 words | 675 | 634 | 0.30% | 100.00% |
| > 200 words | 240 | 196 | 0.00% | 100.00% |
| issues | 742 | 731 | 0.13% | 99.86% |
| pull requests | 256 | 246 | 1.95% | 99.19% |
| golang/go | 206 | 203 | 0.49% | 99.51% |
| mdn/content | 31 | 31 | 3.23% | 100.00% |
| python/cpython | 329 | 325 | 0.00% | 100.00% |
| rust-lang/rust | 296 | 286 | 0.68% | 99.30% |
| swiftlang/swift | 136 | 132 | 1.47% | 100.00% |

Stricter thresholds: 0.0073 gives T1 0.20%, T2 99.59%, T5 2.00% (set `threshold: 0.0073` in
`.github/telltale.yml`). A looser 0.0023 gives T1 0.70%, T5 3.20%.

Family attribution is weakest for Kimi (1 of 20 right), MiniMax (often read as GLM) and Hy4 (often read as
Inkling). Treat `closest_family` as a hint.

### What the false positives have in common

Mining the 3,000 highest-scoring human texts from a 100K pre-2022 pool (after round 1) showed they are
**short** (42% under 50 words vs 13% of the pool), **list-heavy** (38% vs 8%), **PRs rather than issues**
(63% vs 26%) and over-represent rust-lang/rust (57% vs 30%), whose PR template produces terse bulleted
descriptions. They rarely contain code blocks (21% vs 59%). Non-ASCII ratio was no different from the pool.

## Limitations

- Trained on six large projects; other communities' writing styles may score differently.
- Short texts (<50 words) are the hardest (4.8% human FPR); the Action skips texts under 50 words by default.
- Human training text is from before 2022, so it never mentions 2025+ versions or APIs. Mirrors share topics
  with their sources to limit this era leakage. On real 2025+ text (T6) recall drops to 77%, mostly on short
  or non-English agent text.
- Terse machine-written descriptions (a few plain sentences) usually pass unflagged.
- New model families appear monthly. The pipeline is cheap to rerun with new generators.
- Non-native English writers may be over-flagged; this was not measured directly. Read the false-positive analysis above.
- Terse, bulleted PR descriptions (common with PR templates) are the main source of false positives.

## Usage

```python
from telltale.inference import OnnxScorer
s = OnnxScorer("onnx/")              # folder with model.int8.onnx (fp32), tokenizer.json, telltale_config.json
print(s.score("Fix parser crash", "body markdown...").to_dict())
```

## Attribution

Human text from GitHub's public API via [open-index/open-github-issues](https://hf.co/datasets/open-index/open-github-issues),
licensed ODC-By 1.0. Method after Pangram's published technical reports.
