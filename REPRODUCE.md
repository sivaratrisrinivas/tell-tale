# Reproducing Telltale

Everything needed to rebuild the model from scratch, milestone by milestone. The README has the short version.

## Guides

Step-by-step, copy-paste guides, in the order they were run:

1. [PILOT_GUIDE.md](PILOT_GUIDE.md): M0–M2, first paid calls and the 200-mirror pilot
2. [TRAINING_GUIDE.md](TRAINING_GUIDE.md): dataset push and Kaggle training
3. [ROUND1_GUIDE.md](ROUND1_GUIDE.md): hard negatives and the safer ONNX export
4. [T6_GUIDE.md](T6_GUIDE.md): the real-world check on 2025+ PRs and issues
5. [DEPLOY_GUIDE.md](DEPLOY_GUIDE.md): the Action and the optional demo Space

## Setup

```bash
git clone https://github.com/sivaratrisrinivas/tell-tale.git && cd tell-tale
python3 -m venv .venv && source .venv/bin/activate
pip install -e .              # data + mirror generation only (M0-M3), no torch
pip install -e ".[dev,space]" # + training, ONNX, tests, Space
export HF_TOKEN=hf_...        # fine-grained token with "Make calls to Inference Providers" (+ write for pushes)
pytest -q                     # offline: unit tests + an end-to-end CPU smoke test with a fake LLM
```

## Milestones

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

## Code layout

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
