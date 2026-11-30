# Telltale

A slop detector for open-source PRs. Telltale is a small open model plus a GitHub Action. It flags pull
requests and issues whose written description looks **fully machine-written**, labels them
`telltale: possibly machine-written`, and leaves one collapsible comment. It never closes, locks or blocks anything.

It is trained the Pangram way: real pre-2022 GitHub text (human by construction) is paired with LLM-written
"mirrors" on the same topic from 10 model families, then the model is retrained on its own false positives.

## How it works

```mermaid
flowchart TD
    subgraph data["Data"]
        H["Human text: GitHub issues and PRs<br/>created before 2022, bots filtered"]
        D["MinHash dedupe + splits<br/>vuejs/core held out as unseen repo"]
        T["Topic of each item<br/>(gpt-oss-20b)"]
        M["AI mirrors on the same topic<br/>from 10 open model families<br/>(Mistral held out as unseen family)"]
        H --> D --> T --> M
    end

    subgraph train["Training"]
        B["ModernBERT-base, two heads<br/>A: human or machine<br/>B: closest model family"]
        P["Score a 100K pool of human text"]
        N["Mirror its top false positives<br/>(hard negatives)"]
        C["Calibrate: temperature scaling,<br/>threshold for 0.75% FPR on validation"]
        B --> P --> N -->|"retrain each round"| B
        B --> C
    end

    subgraph ship["Ship"]
        E["Eval T1-T7, export fp32 ONNX"]
        HF[("Hugging Face model<br/>Srini410/telltale")]
        E --> HF
    end

    subgraph action["GitHub Action"]
        EV["PR or issue opened or edited"]
        SK{"Bot, maintainer,<br/>or under 50 words?"}
        SC["Score title + body only<br/>(PR code is never checked out)"]
        F{"Above threshold?"}
        L["Add label + one collapsed comment"]
        OK["No label<br/>(clears an earlier flag)"]
        X["Skip"]
        EV --> SK
        SK -->|yes| X
        SK -->|no| SC --> F
        F -->|yes| L
        F -->|no| OK
    end

    M --> B
    C --> E
    HF --> SC
```

The Action only labels and comments. It never closes, locks or blocks anything; a maintainer decides.

## Layout

| Path | What |
|---|---|
| `telltale/data/` | extraction, bot/length/date filters, MinHash dedupe, splits, T6 candidate finder, dataset card |
| `telltale/mirrors/` | HF router client, prompts, filters, cost ledger with hard cap, response cache |
| `telltale/train/` | two-head model, training loop, calibration, hard-negative mining |
| `telltale/eval/` | T1-T7 harness and markdown report |
| `telltale/export/` | ONNX export, int8-vs-fp32 drift check, parity and latency checks |
| `telltale/inference.py` | scoring API shared by eval, Action and Space (ONNX path needs no torch) |
| `action/` | `action.yml`, `entrypoint.py`, example workflow and config |
| `space/` | optional Gradio demo + deploy script (Gradio Spaces need a Hugging Face PRO account) |
| `configs/` | `prices.yaml`, `models.yaml` (roster + license review), `budget.yaml`, `data.yaml`, `train.yaml` |
| `notebooks/kaggle_train.ipynb` | free-GPU training, eval, mining, export, push |
| `docs/DECISIONS.md` | every place the spec left something open, and what was chosen |

## Setup

Step-by-step guides: **[PILOT_GUIDE.md](PILOT_GUIDE.md)** (M0-M2) and **[TRAINING_GUIDE.md](TRAINING_GUIDE.md)** (dataset push + Kaggle training), **[ROUND1_GUIDE.md](ROUND1_GUIDE.md)** (hard negatives + safer ONNX export), **[DEPLOY_GUIDE.md](DEPLOY_GUIDE.md)** (Action, optional demo Space).

```bash
git clone https://github.com/sivaratrisrinivas/tell-tale.git && cd tell-tale
python3 -m venv .venv && source .venv/bin/activate
pip install -e .              # data + mirror generation only (M0-M3), no torch
pip install -e ".[dev,space]" # + training, ONNX, tests, Space
export HF_TOKEN=hf_...        # fine-grained token with "Make calls to Inference Providers" (+ write for pushes)
pytest -q                     # offline: unit tests + an end-to-end CPU smoke test with a fake LLM
```

## Run it, milestone by milestone

Paid steps go through the ledger (`runs/ledger.jsonl`). Every call is cached on disk, so reruns are free, and
everything halts at `cap_usd` (default **$18**, in `configs/budget.yaml`). `telltale ledger` shows spend by model.

| # | Command | Cost |
|---|---|---|
| M0 | `telltale test-call` (one cheap call that logs its cost) | ~$0.00001 |
| M1 | `telltale data extract` (prints counts by repo, kind and length; writes `runs/data/counts.md`) | free |
| M2 | `telltale mirrors probe` (finds each model's thinking-off switch, ~$0.10), then `telltale mirrors pilot` (200 mirrors across all 11 families, writes `runs/mirrors/pilot_review.md` with 20 pairs to review, and prints the v0 cost from measured per-mirror costs) | ~$0.20 |
| M3 | `telltale mirrors v0`, then `telltale data push <you>/telltale-data` (private) | ~$7.50 |
| M4 | `notebooks/kaggle_train.ipynb` (ROUND=0) or `telltale data build && telltale train` | free (Kaggle) |
| M5 | `telltale eval --model runs/model/v0/best` | free |
| M6 | `telltale mine --model … --round 1` (or `telltale data pull` after Kaggle), `telltale mirrors hardneg --round 1`, `telltale data build --with-hard-negatives`, retrain (repeat up to 3 rounds) | ~$2 per round |
| M7 | `telltale mirrors polish` (T5) and `--train 1500` (polished human text for training), `telltale data realworld`, hand-check `runs/data/t6_candidates.csv`, final `telltale eval` | ~$0.50 |
| M8 | `telltale export --model … --out runs/onnx` (int8 vs fp32 drift check on validation, refits the threshold on the shipped file, prints latency) | free |
| M9 | add `action/example-workflow.yml` to a sandbox repo | free |
| M10 | `telltale push-model <you>/telltale`; optional demo `space/build_space.sh <you>/telltale-demo` | free; the Space needs HF PRO |

Stop at M2 and read the pilot pairs and the real cost (including reasoning tokens) before running M3.

## Using the Action

```yaml
# .github/workflows/telltale.yml
on:
  pull_request_target: {types: [opened, edited]}
  issues: {types: [opened, edited]}
permissions: {contents: read, pull-requests: write, issues: write}
jobs:
  telltale:
    runs-on: ubuntu-latest
    steps:
      - uses: sivaratrisrinivas/tell-tale/action@v0.1.1
        with:
          model-repo: Srini410/telltale
          hf-token: ${{ secrets.HF_TOKEN }}   # read token; only while the model repo is private
```

It reads only the title and body from the event payload, never checks out PR code, skips bots and
owners/members/collaborators, and skips texts under 50 words (short texts are where false positives
concentrate, see below). Optional `.github/telltale.yml`: see `action/telltale.example.yml` (threshold, min_words,
label, comment, exempt_users). The threshold defaults to the one shipped in the model repo (0.0030).
The model is fp32 ONNX (~600 MB; int8 quantization broke accuracy, so it was rejected) and is cached with
`actions/cache`. Measured on Kaggle CPU: load 1.5 s, scoring a 400-word description 0.7 s.

## Status

Round 1 is trained and shipped to the (private) Hub repo `Srini410/telltale`: ModernBERT-base, two heads,
one hard-negative round, fp32 ONNX, threshold **0.0030** (fit for 0.75% false positives on validation).
All v1 acceptance targets pass on the shipped ONNX file:

| Set | What | Result | v1 target |
|---|---|---|---|
| T1 | held-out human, same repos: false positives | **0.60%** (998) | ≤1% |
| T2 | held-out mirrors, seen families: caught | **99.69%** (977) | ≥90% |
| T3 | unseen family (Mistral-Large-4): caught | 100.00% (233) | ≥80% |
| T4 | unseen repo (vuejs/core): FP / caught | 0.20% / 97.68% (974) | ≤2% / ≥85% |
| T5 | AI-polished human text: flagged | **2.60%** (500) | ≤5% |
| T7 | closest-family top-1 accuracy | 62.64% (977) | report only |

Weak spot: human texts under 50 words are flagged 4.8% of the time (83 in test), so the Action skips them by
default. PR descriptions (1.95% FPR) are harder than issues (0.13%). T6 (hand-checked 2025+ real-world text)
has not been run yet. Full numbers and caveats: [MODEL_CARD.md](MODEL_CARD.md).

## Data and licenses

Human text: [open-index/open-github-issues](https://hf.co/datasets/open-index/open-github-issues), ODC-By 1.0
(attribution required). Generator licenses were reviewed for training-on-outputs; see `configs/models.yaml`.
Code: Apache-2.0.
