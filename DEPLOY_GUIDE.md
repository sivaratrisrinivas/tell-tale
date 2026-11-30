# Deploy: GitHub Action (+ optional demo Space)

The round 1 model is trained and sits in your private Hub repo `Srini410/telltale` (fp32 ONNX, threshold
0.0030). The code already reads the model and its threshold from there, so nothing needs editing. This guide
puts it in front of people:

1. a **read token**, so the Action can download your private model,
2. the **model card** on the Hub, with the real numbers,
3. a **release tag** for the Action, and a **test run** on a sandbox repo,
4. optionally, the **demo Space** (a web page where anyone can paste a PR description).

**Cost:** free for the Action (free GitHub Actions minutes on public repos). The demo Space is **not free any
more**: Hugging Face now only runs Gradio Spaces on free CPU for PRO accounts (about $9/month). Free accounts can
only host static Spaces, so `build_space.sh` fails with a `402 Payment Required` error. Skip it unless you upgrade.
**Time:** about 20 minutes.

Run the terminal steps in WSL, inside the repo, with the venv active:
```bash
cd ~/workspace/github.com/sivaratrisrinivas/tell-tale
source .venv/bin/activate
git checkout main
git pull
export HF_TOKEN=hf_your_write_token     # skip if it's already in ~/.bashrc
```
`git pull` needs the deploy PR merged first.

## Step 1. Make a read-only token (browser, free)

The Space and the Action only need to *download* the model, so give them a token that can't change anything.

1. Open https://huggingface.co/settings/tokens and click **Create new token**.
2. Pick **Read** at the top, name it `telltale-read`, click **Create token**.
3. Copy it (it starts with `hf_`). You'll paste it into a GitHub secret in Step 4 (and into the Space, if you deploy one later).

Keep your write token for your own terminal only. Never paste it into a Space or a GitHub secret.

## Step 2. Update the model card on the Hub (free)

The model page still says "TBD". This replaces it with `MODEL_CARD.md` from the repo:
```bash
python -c "from huggingface_hub import upload_file; upload_file(path_or_fileobj='MODEL_CARD.md', path_in_repo='README.md', repo_id='Srini410/telltale', commit_message='Round 1 results')"
```
**Check:** https://huggingface.co/Srini410/telltale shows a results table with T1 0.60%.

## Step 3. Tag a release of the Action (free)

Repos use the Action by version (`sivaratrisrinivas/tell-tale/action@v0.1.1`), and each fix gets a new tag. v0.1.0 had a bug (it failed in other repos at "Set up Python"), so tag v0.1.1. Run this after the fix PR is merged and `git pull` has fetched it:
```bash
git tag v0.1.1
```
```bash
git push origin v0.1.1
```
**Check:** https://github.com/sivaratrisrinivas/tell-tale/tags lists `v0.1.1`.

## Step 4. Try the Action on a sandbox repo (browser, free)

1. **Make a repo.** Go to https://github.com/new, name it `telltale-sandbox`, choose **Public**, tick
   **Add a README file**, click **Create repository**.
2. **Add the read token as a secret.** In the new repo: **Settings → Secrets and variables → Actions →
   New repository secret**. Name: `HF_TOKEN`. Secret: the read token from Step 1. Click **Add secret**.
3. **Add the workflow.** Click **Add file → Create new file**. Name it `.github/workflows/telltale.yml`
   (typing the slashes makes the folders). Paste the contents of
   [`action/example-workflow.yml`](action/example-workflow.yml). Click **Commit changes**.
4. **Let it score your own posts.** Telltale normally skips the repo's owner and collaborators, so for this test
   turn that off. **Add file → Create new file**, name `.github/telltale.yml`, contents:
   ```yaml
   skip_maintainers: false
   ```
   Commit it.
5. **Open a test issue.** **Issues → New issue**. Title: `Enhance error handling in parser module`. Body: copy
   the example body from [`space/app.py`](space/app.py) (the `EXAMPLE_BODY` text; it needs at least 50 words). Click **Create**.
6. **Watch it run.** Open the **Actions** tab. The first run takes about 2 minutes (it downloads the model once;
   later runs use the cache and take under a minute).

**Check:** back on the issue there's a purple label `telltale: possibly machine-written` and one collapsed
comment with the score. Now edit the issue body to a few sentences in your own words (still 50+ words) and
save: the label should disappear and the comment should change to "no longer flagged".

To use it on a real project, repeat steps 2 and 3 there and skip step 4.

## Optional: deploy the demo Space (needs Hugging Face PRO)

Hugging Face only runs Gradio apps on free CPU hardware for PRO accounts. On a free account the script below
stops with `402 Payment Required`. If you upgrade at https://huggingface.co/subscribe/pro, then:

Put the read token from Step 1 in a variable (this only lasts for this terminal window):
```bash
export SPACE_HF_TOKEN=hf_your_read_token
```

Then build and upload the Space:
```bash
bash space/build_space.sh Srini410/telltale-demo
```
This creates a public Space called `telltale-demo`, saves the read token in it as a secret (so the Space can
download your private model), and uploads the app.
**Check:** the last line says `Deployed https://huggingface.co/spaces/Srini410/telltale-demo`.

Open that link. The status badge goes **Building** then **Running**, which takes about 3 to 5 minutes the first
time (it downloads the 600 MB model). Then click **Score** on the example text.
**Check:** it shows a p_machine close to 1 and "possibly machine-written". Try one of your own real PR
descriptions too: it should come out below the 0.0030 threshold.

If the badge says **Runtime error**, click **Logs** and send me the last 20 lines.

## Optional: make the model public

While the model repo is private, every Space and every repo using the Action needs a read token. If you make
`Srini410/telltale` public (model page → **Settings → Change repo visibility**), nobody needs a token: delete
the `hf-token:` line from the workflow. Anyone could then download the weights, and that can't be taken back,
so only do this when you're happy with the model card.

## What changed in the code for this step

- Space: reads model + threshold from the Hub repo, warns on texts under 50 words, deploy script stores the read
  token as a Space secret and works with current `huggingface_hub` (no `huggingface-cli` needed).
- Action: `min_words` default 30 → 50 (short human texts had a 4.8% false-positive rate), new
  `skip_maintainers` option for testing, example workflow passes `hf-token`.
- README, MODEL_CARD, DECISIONS: round 1 results.

## Rename the weights file on the Hub (optional, free, ~1 minute)

Round 1 shipped its fp32 weights as `onnx/model.int8.onnx`. New exports call it `onnx/model.onnx`, and the Action
reads the name from `onnx/telltale_config.json`, so nothing breaks if you skip this. To rename the shipped file
(a server-side copy; nothing is downloaded), after `git pull` and `pip install -e .`, with a **write** token:
```bash
telltale rename-weights Srini410/telltale
```
**Check:** https://huggingface.co/Srini410/telltale/tree/main/onnx lists both `model.onnx` and `model.int8.onnx`.
Keep the old file while anyone uses Action v0.1.1, which always downloads it. Then tag v0.1.2 the same way as
Step 3, so new installs read the name from the config.
