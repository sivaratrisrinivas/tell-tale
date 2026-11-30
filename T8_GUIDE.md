# T8: the time-confound test

Every human example the model trained on is from before 2022, and every machine example is from 2026. So the
model might have learned "old GitHub writing vs new GitHub writing" instead of "human vs machine". T8 checks
that: it scores **2025-26 issues and PRs written by long-time maintainers** of the training repos and counts how
many get flagged.

The pass bar was written into `docs/DECISIONS.md` (2026-11-30) before any of this code existed:
**pass if at least 300 items and no more than 3% flagged.** Under 300 items is inconclusive. Over 3% means the
model needs recent human text in training (a later step).

`telltale t8` does it in one go:

1. **Collects items** from GitHub search: golang/go, python/cpython, rust-lang/rust, swiftlang/swift and
   mdn/content, created 2025-01-01 to 2026-11-30. It keeps an item only if the author is an owner, member or
   collaborator of the repo, their GitHub account is from before 2022, it isn't a bot, it has no AI footer or
   AI co-author line, and it has at least 50 words (the Action's floor). At most 10 per author, 120 per repo.
2. **Downloads the shipped model** from your private Hub repo and scores every item at its threshold (0.0030).
3. **Writes** `runs/t8/t8.md` (pass/fail line first, then the raw table) and `runs/t8/t8_scored.csv`.

**Cost:** free. **Time:** about 15 minutes (mostly waiting between GitHub searches).
Nothing here is used for training.

Run each step in WSL, one at a time.

## Step 1. Go to the repo and get the T8 code

```bash
cd ~/workspace/github.com/sivaratrisrinivas/tell-tale
```
```bash
source .venv/bin/activate
```
```bash
git fetch origin claude/project-thread-t8opnr
```
```bash
git checkout claude/project-thread-t8opnr
```
```bash
pip install -e . onnxruntime tokenizers scikit-learn
```
**Check:** `telltale t8 --help` prints a usage line.

## Step 2. Check your tokens

T8 needs a GitHub token (it looks up each author's account age, which GitHub only allows with a token).
```bash
echo "HF: ${HF_TOKEN:0:3}  GitHub: ${GITHUB_TOKEN:0:4}"
```
You should see `HF: hf_` and `GitHub: ghp_` (or `gith`). If GitHub is blank, either run `gh auth login`, or make
a token with **no boxes ticked** at <https://github.com/settings/tokens/new?description=telltale-t8> and run:
```bash
export GITHUB_TOKEN=ghp_your_token
```

## Step 3. Run it

```bash
telltale t8
```
It prints one line per repo (for example `rust-lang/rust: 140 candidates after ...`), then the account-age
check, then the report. The first line of the report is the verdict.

**If it says INCONCLUSIVE** (under 300 items), don't read the scores yet. Run it again with more pages:
`telltale t8 --pages 6`.

**If it stops after collecting** (for example during the model download), you don't need to collect again:
`telltale t8 --from-csv runs/t8/t8_collected.csv`

## Step 4. Send me the two files

```bash
explorer.exe runs/t8
```
Drag **`t8.md`** and **`t8_scored.csv`** into the chat. The verdict line goes into the model card as is. After
that I'll read the flagged items; if any look AI-assisted, they get a note in a separate "after reading" table
that can't change the verdict.
