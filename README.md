# Telltale

Telltale flags GitHub PRs and issues whose description looks fully machine-written. It labels and comments; it
never closes or blocks.

## Results on real PRs

On 45 real PRs and issues from 2025–26, from repos never seen in training
([T6](MODEL_CARD.md#t6-real-2025-prs-and-issues-small-read-the-caveats), run 29 Nov 2026):

- Catches **23 of 30** agent-written items (77%). Long agent PRs (Copilot coding agent, Devin): **14 of 15**.
- Wrongly flags **2 of 15** human items (13%; 95% CI 4–38%, a small sample).
- On 2026 posts by long-time maintainers of the training repos, wrongly flags **15%**
  ([T8](MODEL_CARD.md#t8-recent-human-text-from-the-training-repos-fails); 2.1% for 2025 posts).
- Misses: short text, non-English text, terse Claude Code and Codex descriptions.

On synthetic held-out tests it scores much higher (99.7% caught, 0.6% false flags). Those tests come from the
same recipe as training, so treat them as an upper bound. Every number, with sample sizes and caveats, is in
[MODEL_CARD.md](MODEL_CARD.md); the raw T6 table is in [docs/t6/](docs/t6/).

## Try it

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
          hf-token: ${{ secrets.HF_TOKEN }}   # read token; needed while the model repo is private
```

It reads only the title and body from the event payload and never checks out PR code. It skips bots,
owners/members/collaborators and texts under 50 words. Optional settings (threshold, min_words, label, comment,
exempt_users) go in `.github/telltale.yml`; see [action/telltale.example.yml](action/telltale.example.yml).
The model is fp32 ONNX (~600 MB, cached between runs); scoring a 400-word description takes about 0.7 s on CPU.

![Telltale label and comment on a test issue](docs/demo.png)

*What a maintainer sees: a `telltale: possibly machine-written` label and a collapsed comment with the score. Telltale never closes or blocks anything; this test issue was closed by hand.*

## Good at, bad at

- **Good at:** long, sectioned agent-style descriptions (Copilot coding agent 8/8, Devin 6/7 on real PRs).
- **Bad at:** texts under 50 words (skipped by default), non-English text, terse agent text (Claude Code, Codex),
  and PRs that are only a filled-in template checklist, where there is little writing to judge.
- **Not built for:** judging code quality, flagging AI-polished human writing (it flags 2.6% of those), or
  punishing contributors. A flag means "a maintainer should look", nothing more.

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

Human examples are real GitHub issues and PRs written before 2022. Machine examples are "mirrors": new PRs and
issues on the same topics, written by 10 open model families. The model is retrained on its own false positives
and calibrated for at most 0.75% false flags on validation, following the recipe in Pangram's
[technical report](https://arxiv.org/abs/2402.14873).

## Known limitations

- **Time confound (measured).** Every human training example is from before 2022 and every machine example is from
  2026. On 580 posts from 2025–26 by long-time maintainers of the training repos, the model flags **8.6%** (95% CI
  6.6–11.2%), against 0.6% on older text. Split by year: 2.1% of 2025 posts, **15% of 2026 posts**. Part of that may
  be real AI help, but either way expect about 1 in 7 recent maintainer posts in these repos to be flagged. This
  fails the 3% bar set before the test ([T8](MODEL_CARD.md#t8-recent-human-text-from-the-training-repos-fails));
  a retrain with recent human text is planned.
- **Small real-world test.** T6 has 15 human items from three projects (Servo, Gentoo, Asahi Linux). Labels come
  from provenance (no-AI policies, agent footers), not from reading the text.
- **English only.** 3 of the 4 non-English items in T6 were missed.
- **Model-family guess is weak.** The closest-family hint is right 63% of the time on synthetic text and 1 in 20
  times for Kimi. The Action's comment currently shows it, labelled as a hint.

## Reproduce

```bash
git clone https://github.com/sivaratrisrinivas/tell-tale.git && cd tell-tale
pip install -e ".[dev]"
pytest -q   # offline: unit tests + an end-to-end CPU run with a fake LLM, no spend
```

Total spend: **$7.64** of an $18 hard cap. Training ran on a free Kaggle T4.
The full milestone-by-milestone pipeline, step guides and code layout are in [REPRODUCE.md](REPRODUCE.md).
Design choices are logged in [docs/DECISIONS.md](docs/DECISIONS.md).

## Data, licenses, ethics

- Human text: [open-index/open-github-issues](https://hf.co/datasets/open-index/open-github-issues), ODC-By 1.0
  (attribution required).
- Generator licenses were reviewed for training on their outputs; see `configs/models.yaml`. Llama-3.3 was
  excluded because of its naming clause.
- Code: Apache-2.0.
- Telltale is a triage hint, not proof. Do not use it to ban, shame, auto-close or rank contributors.
