# Round 2: fix the time confound (T8)

T8 failed: on 2025-26 posts by long-time maintainers of the training repos, round 1 flags 8.62% (2.1% of 2025
posts, 15% of 2026 posts). The bar is 3% (docs/DECISIONS.md). Every human training example is from before 2022, so
the model partly learned the date. This round adds **recent human text** to the human class:

- 2024-26 issues and PRs from projects whose policy forbids AI-generated contributions: **Servo** (since 27 Jun
  2024), **Gentoo** (since 14 Apr 2024), **Asahi Linux** (2025+), **Godot** (since 30 Jun 2026). Only items created
  after each policy. Sources and dates live in `configs/recent.yaml`.
- Each recent item also gets **one mirror**, so the model can't just learn "these projects are human".
- 80% go to train, 10% to validation (so the threshold is fitted on recent text too), and 10% to a new test,
  **T1r**.
- **No leaks:** none of these projects is a training repo or a T8 repo; T6 items and your `runs/t8/t8_collected.csv`
  items are excluded by id.
- No new hard-negative round, so the effect of the recent text can be read on its own.
- The new model goes to a **separate private repo, `Srini410/telltale-r2`**. The Action keeps using round 1 until
  round 2 passes.

**Cost:** about **$2-3.50** of HF credits (step 4 prints the exact estimate first). Ledger cap stays $18.
**Time:** about 30 minutes on your machine, then about 5 hours on Kaggle, then 15 minutes for T6 and T8.

Run each step in WSL, one at a time, and send me the output where it says so.

## Step 1. Get the code (free)

```bash
cd ~/workspace/github.com/sivaratrisrinivas/tell-tale
```
```bash
source .venv/bin/activate
```
```bash
git pull origin claude/project-thread-t8opnr
```
```bash
pip install -e .
```
**Check:** `telltale data recent --help` prints a usage line.

## Step 2. Collect the recent human text (free, about 20 minutes)

Needs `GITHUB_TOKEN` (same as T8).
```bash
telltale data recent
```
It prints one line per project, then a table of counts. **Send me that output** before going on. I'll check the
numbers per project look right.

## Step 3. See the mirror cost (free)

```bash
telltale mirrors recent --dry-run
```
It prints the number of items and an estimate like `estimate $2.40`. **Send me that line.**

## Step 4. Write the mirrors (about $2-3.50)

Steps 4 to 6 need your **write** token in `HF_TOKEN` (the one you used for rounds 0 and 1).
```bash
export HF_TOKEN=hf_your_write_token
```
```bash
telltale mirrors recent
```
Every call is cached: if it stops, run the same command again and it picks up where it left off.
**Check:** the last line shows the ledger total, roughly $10-11.

## Step 5. Build the table and push it (free)

```bash
telltale data build --with-hard-negatives --with-recent
```
**Check:** the last lines include `added to train: {... 'recent_human': ..., 'recent_mirror': ...}` and
`recent items outside train: {...}`. If `recent_human` is missing, stop and send the output.
```bash
telltale data push Srini410/telltale-data
```
**Check:** `pushed https://huggingface.co/datasets/Srini410/telltale-data (private)`.

## Step 6. Re-import the notebook and run it on Kaggle (free, about 5 hours)

1. In WSL: `explorer.exe notebooks`
2. On Kaggle, open your Telltale notebook, **File → Import Notebook**, upload `kaggle_train.ipynb`. It says
   `ROUND = 2`, `RECENT = True` and `MODEL_REPO = "Srini410/telltale-r2"`.
3. Check **GPU T4 x2**, **Internet On**, and both secrets (`HF_TOKEN`, `GITHUB_TOKEN`).
4. **Save Version → Save & Run All (Commit)**.

When it's done, send me `raw/reports/round2.md` and `raw/reports/round2_onnx.md` from your dataset on the Hub. They
now include **T1r** (recent human: false flags) and **T2r** (mirrors of recent items: caught).

## Step 7. Re-run T6 and T8 on the new model (free, about 15 minutes)

Same items as before, new model:
```bash
telltale t8 --model-repo Srini410/telltale-r2 --from-csv runs/t8/t8_collected.csv --out runs/t8_r2
```
```bash
telltale t6 --model-repo Srini410/telltale-r2 --from-csv docs/t6/t6_scored_2026-11-29.csv --out runs/t6_r2
```
Send me `runs/t8_r2/t8.md` and `runs/t6_r2/t6.md`. The T8 verdict line decides whether round 2 replaces round 1.
