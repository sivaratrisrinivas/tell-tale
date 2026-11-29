# T6: the real-world check

Every number in the model card so far comes from our own pipeline: pre-2022 human text against mirrors we
generated. T6 asks the honest question: **how does the shipped model do on real 2025+ PRs and issues it has
never seen?**

`telltale t6` does it in one go:

1. **Collects ~65 items** from GitHub search, all created in 2025 or later, none from the six training repos.
   - **Machine-written** (by who wrote them, not by how they read): PRs opened by the Copilot coding agent or
     Devin, and PRs/issues carrying a "Generated with Claude Code" footer or a Codex task link.
   - **Human-written:** PRs and issues from projects that ban AI-generated contributions (Servo, Gentoo,
     Asahi Linux). A ban isn't proof, so these count as "human by policy".
   - Agent footers and run links are cut out before scoring, so the model has to judge the writing, not the
     signature. At most one machine item per repo, so no single project's template dominates.
2. **Downloads the shipped model** from your private Hub repo and scores every item at its threshold (0.0030).
3. **Writes two files:** `runs/t6/t6_scored.csv` (every item, its text, label and score) and `runs/t6/t6.md`
   (precision, recall, false positives, short-text results).

**Cost:** free. **Time:** about 10 minutes, mostly the one-time 600 MB model download.
Nothing here is used for training.

Run the terminal steps in WSL, one at a time.

## Step 1. Go to the repo and get the T6 code

```bash
cd ~/workspace/github.com/sivaratrisrinivas/tell-tale
```
```bash
source .venv/bin/activate
```
```bash
git fetch origin claude/project-thread-dvv8f0
```
```bash
git checkout claude/project-thread-dvv8f0
```
```bash
pip install -e . onnxruntime tokenizers scikit-learn
```
**Check:** `telltale t6 --help` prints a usage line.

## Step 2. Make sure your Hugging Face token is set

The model repo is private, so the download needs your token. If it's already in `~/.bashrc`, skip this.
```bash
export HF_TOKEN=hf_your_token
```
A read token is enough.

## Step 3. Run it

```bash
telltale t6
```
It prints one line per source (for example `copilot-agent: 8 of 100 search results kept`), then the report.
If you have the `gh` command logged in, it uses that for faster GitHub searches. Without it, it still works,
it just waits a few seconds between searches.

**If a source says `search failed (422)`**, GitHub didn't accept that search; the rest still run. Tell me which one.

## Step 4. Send me the two files

```bash
explorer.exe runs/t6
```
That opens the folder in Windows. Drag **`t6_scored.csv`** and **`t6.md`** into the chat.

I'll read every item, mark any whose label looks wrong as `unsure` (for example a "Claude Code" PR whose
description a person clearly wrote by hand), re-score with your corrections, and put the results in the model
card.

---

### Re-scoring after label fixes (I'll tell you if this is needed)

```bash
telltale t6 --from-csv runs/t6/t6_scored.csv
```
This keeps the `verdict` column as edited and only re-scores.
