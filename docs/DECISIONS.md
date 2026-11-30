# Decisions where the spec left room

Each item: what the spec said, what was built, how to change it.

## Open questions for the owner (spec section), with the default chosen

1. **Credits on personal account or org?** Default: personal account. To bill an org, set `bill_to` in
   `configs/budget.yaml` (sends `X-HF-Bill-To`). HF Jobs is not used; training runs on Kaggle.
2. **English only or multilingual?** English only: `answerdotai/ModernBERT-base`. Switch with
   `base_model: jhu-clsp/mmBERT-small` in `configs/train.yaml`.
3. **Public or private on the Hub?** Private by default (`telltale data push` / `push-model` take `--public`).
   The Action and Space can read a private model with an `HF_TOKEN`, but a public model is simpler for adopters.
4. **Which repo for the Action pilot?** Not chosen. Any sandbox repo works; `action/example-workflow.yml` is ready.
5. **PRs only, or issues too?** Both, as the spec's trigger list says (`pull_request_target` and `issues`).

## Data

- **Which tables.** The `issues` table already contains PRs (`is_pull_request`) with title and body, so the human
  set reads only `issues`. `pull_requests` adds merge/diff stats, which Telltale ignores (description only).
- **Bots.** The `issues` table has no user type, so bots are matched by name: `[bot]` suffix, dependabot, renovate,
  github-actions, `robot-*`, names ending in `bot`, and known project bots (bors, miss-islington, bedevere,
  gopherbot, rustbot, ...). List in `configs/data.yaml`.
- **HTML comments are stripped by the normalizer** (both classes). Humans leave template instructions like
  `<!-- describe your change -->` in place and LLMs never write them, so keeping them would teach the
  formatting artifact the spec warns about. Everything else in the template is kept as filled in.
- **Template detection**: a body "used a template" if it has 2+ markdown section headings (or bold-line headings)
  or 2+ checkboxes. Those headings become `{template_hint}`.
- **Split sizes.** Core 10,000 → 8,000/1,000/1,000 stratified by repo+kind; vuejs/core: 500 items (T4);
  AI-polished sources: a separate 500 held-out items (not taken from the core test set, so T1 stays clean);
  pool: 100,000. Mirrors inherit their source item's split so a topic never crosses splits.
- **Mistral (T3) mirrors**: 300 extra mirrors written for core-test items (owner cut it from 800 on 26 Nov after the
  second pilot: Mistral still reasons and only ~61% of its mirrors pass the filters, so expect ~180-250 usable T3
  mirrors; enough for a TPR estimate within about ±5 points). T2 keeps all 1,000 seen-family test mirrors.
  Total mirrors ≈ 10,000 core + 500 vuejs + 300 Mistral. `telltale mirrors estimate` prints the cost.
- **T6 candidates.** In open-github-issues the `comments` table is populated only for mdn/content and vuejs/core
  among the six repos, so the keyword search over comments mostly finds candidates there; AI-related labels from
  `timeline_events` are also used. Only comments by OWNER/MEMBER/COLLABORATOR count. The arXiv study's data
  (2611.15159) is not wired in yet; check whether it has been released.

## Generators and licenses

Reviewed each Hub `LICENSE` on 26 Nov 2026 (spec rule: drop a model whose terms don't allow training on outputs):

- **Llama-3.3-70B: disabled.** Its license allows training on outputs but requires any such model to be named
  "Llama…". Set `enabled: true` in `configs/models.yaml` if you accept that.
- **MiniMax-M3.1-Flash: kept, flagged.** Grant is non-commercial and silent on outputs; fine for a free detector.
- Everything else is MIT, Apache-2.0, OpenMDW (explicitly no restriction on outputs), or MIT-like with MaaS
  clauses that don't apply.
- So **Head B is 10-way**, not 11. Its size comes from config, so re-enabling Llama makes it 11 automatically.
- Kimi keeps its 300-mirror quota. Llama's ~890 v0 slots are spread across the other families.
- Hard-negative rounds rotate across all families except quota-limited Kimi.

## Generation details

- Topic call: gpt-oss-20b, `reasoning_effort: low`, temperature 0.2, `max_tokens` 300. It is cached, so a retry
  or a second (Mistral) mirror of the same item reuses the topic for free.
- **Thinking off (changed after the first M2 pilot, 26 Nov).** The first pilot showed 8 of 11 families (deepseek,
  glm, hy4, inkling, kimi, minimax, qwen, mistral) still spending ~900+ hidden reasoning tokens per call. The
  `chat_template_kwargs` guesses only worked for Nemotron. With `max_tokens: 900` the reasoning used the whole
  budget, the visible answer came back empty or cut off, the mirror was rejected (96/200 accepted), and the retry
  paid again. Measured v0 cost at that point: ~$24, over the cap.
  Fixes:
  1. `telltale mirrors probe` tries 8 known switches per family (`reasoning_effort: none`, two
     `chat_template_kwargs` spellings, `thinking: {type: disabled}`, `reasoning: {enabled: false}`,
     `reasoning_effort: low`, a `/no_think` prompt suffix) on one short prompt, keeps the first that brings
     reasoning under 50 tokens, and writes `configs/thinking.yaml`, which overrides `models.yaml`. About $0.10.
  2. If no switch works for a family, the probe gives it a bigger `mirror_max_tokens` (900 + 1.5-2× its
     reasoning, max 4,000) so it pays once instead of twice.
  3. A mirror cut off by `finish_reason: length` retries once with double the budget instead of the same budget.
  4. Inline `<think>…</think>` blocks are stripped from every response.
  5. The pilot and `mirrors estimate --from-pilot` now project v0 cost from the **measured cost per accepted
     mirror** for each family, times the real v0 mix (Kimi 300, Mistral 300, ~1,130 for the rest). The old
     extrapolation multiplied the pilot's per-call average by 10,000, which ignored rejects and the v0 mix.
  Expected v0 cost: about **$4.50** if thinking turns off everywhere; about **$20** if it stays on for all eight
  (Kimi ~$7.80, Qwen ~$4.20, Mistral ~$3.40 of that).
- **If Kimi or Qwen still reason after the probe, disable them** (`enabled: false` in `configs/models.yaml`).
  That takes v0 back to roughly $8.50–9. Their mirrors are spread over the other families, and Head B drops to 9
  or 8 classes. Head B's size comes from config, so nothing else changes. T7 then reports attribution over the
  remaining families only. Mistral can't be dropped without losing T3, so it was cut instead: `sizes.mistral_mirrors` is now 300
  (second pilot, 26 Nov: 186/200 accepted overall; Mistral and MiniMax still reason).
- `{n_words}` = source body word count rounded to 10 (min 30), so mirrors are length-matched.
- A rejected mirror (refusal, empty, outside 0.5–2× source length, >10% shared 8-grams) gets one retry with a
  new temperature; if that also fails it's kept in the JSONL with its `reject` reason and excluded from training.
- Persona A/B and temperature (uniform 0.6–1.0) are derived from a hash of the item id, so runs are reproducible
  and reruns hit the cache.
- Budget guard: before each call the ledger checks spend plus that call's worst case (prompt + full `max_tokens`)
  against the cap.

## Model and training

- Pooling: masked mean over the last hidden state; dropout 0.1; two linear heads.
- Custom training loop (not HF Trainer) for the masked CE_B and best-AUROC checkpointing.
- On a T4, if batch 16 × 1,024 tokens runs out of memory, use `--per-device-batch-size 8 --grad-accum 4`
  (same effective batch of 32).
- Threshold: the smallest value that keeps validation human FPR ≤ `target_fpr` after temperature scaling.
  Round 0 used 1% and landed at 1.20% on test (12 of 998: val/test noise at this size). From round 1 the target
  is 0.75%, which leaves margin under the 1% T1 goal; the eval report prints the T2/T3/T5 cost at 1%, 0.75%, 0.5%.
- AI-polished human text: 1,500 *train-split* human items get the T5 "fix grammar and spelling only" pass and join
  training labeled human (`origin = polished_human`). The spec says polished human text must not be flagged; it
  doesn't forbid training on polished copies of training items. The 500 T5 test items are never trained on.
- ONNX: int8 quantizes encoder MatMuls only, per channel (heads and embeddings stay fp32). Export compares int8
  with fp32 on validation and ships fp32 if AUROC drops > 0.001 or > 1% of flags change, then refits temperature
  and threshold on the shipped file. Until 2026-11-30 the file kept the name `model.int8.onnx` either way (now
  `model.onnx`, see the review follow-ups below); `telltale_config.json` records `onnx_precision`.

## Action

- If an edit brings a flagged item under the threshold, the label is removed and the same comment is updated to
  say so. The spec only says "update that same comment"; removing our own label seemed the honest reading.
- `min_words` default raised from 30 to 50 after round 1: human texts under 50 words had a 4.8% false-positive
  rate (0.3% at 50-200 words). Repos can lower it in `.github/telltale.yml`.
- Round 1 shipped fp32 (int8 AUROC fell to 0.60 on validation). The threshold always comes from the model repo's
  `onnx/telltale_config.json` (0.0030 for round 1), so the Action and Space never hard-code it.
- Config is read from the base repo through the contents API, never from the PR head.
- The model is downloaded over plain HTTPS from `huggingface.co/<repo>/resolve/<rev>/onnx/…` and cached by
  model repo + revision.

## Layout

The spec's tree (`data/ mirrors/ train/ eval/ export/`) lives under a `telltale/` Python package so it's
importable and pip-installable. `action/`, `space/`, `configs/` sit at the top level as specified.

## 2026-11-30: review follow-ups

- **README restructured** to lead with the real-world T6 result (23 of 30 caught, 2 of 15 human flagged) instead
  of the synthetic 99.7%, which comes from the same recipe as training and is an upper bound. Added "Good at,
  bad at" and "Known limitations" (time confound, small T6, English only, weak family guess). The milestone table,
  setup and code layout moved to `REPRODUCE.md`. All numbers are copied from MODEL_CARD.md and docs/t6/.
- **Stale status removed.** The README said T6 had not been run; it ran on 2026-11-29 (docs/t6/).
- **Weights renamed `model.int8.onnx` -> `model.onnx`.** The old name held fp32 weights and read like a bug.
  Export now writes `model.onnx` and records `"onnx_file": "model.onnx"` in `telltale_config.json`. The Action
  downloads the config first and takes the weights name from it; a config without the key means the old name,
  so the round 1 Hub repo keeps working unchanged. `OnnxScorer` resolves the same way (config key, then
  `model.onnx`, then `model.int8.onnx`). `telltale rename-weights <repo>` renames on the Hub with a server-side
  copy (no download) and keeps the old file by default, because Action v0.1.1 and earlier always fetch it.
- **Not changed here** (need the owner): making the Hub model public, the T8 time-confound test and its pass
  bar, growing T6, retraining. The Action comment still shows the closest-family hint; hiding it is a separate
  change.


## 2026-11-30: T8 time-confound test, pass bar (written before any T8 scoring code)

**Question.** Every human training item is from before 2022 and every machine item is from 2026. Did the model
learn "old GitHub style vs new GitHub style" instead of "human vs machine"? T8 scores recent text that is almost
certainly human and counts how much of it gets flagged.

**Sample (fixed now, not tuned after seeing scores).**
- GitHub issues and PRs created 2025-01-01 to 2026-11-30 in the training repos: golang/go, python/cpython,
  rust-lang/rust, swiftlang/swift, mdn/content. (vuejs/core is the T4 held-out repo, so it is left out.)
- Author is a long-time maintainer: `author_association` is OWNER, MEMBER or COLLABORATOR, and the GitHub account
  was created before 2022-01-01.
- No bot logins (the `bot_patterns` in configs/data.yaml). Any item whose body carries an agent footer or AI
  co-author line (the T6 signature list: "Generated with Claude Code", Codex task links, Copilot/Devin text,
  `Co-authored-by:`) is **dropped**, not stripped.
- Same 50-word floor as the Action, counted on the composed title + body after the shared normalizer.
- At most 10 items per author and 120 per repo, so a few prolific maintainers don't dominate.

**Metric.** False-positive rate at the shipped threshold (read from the Hub repo's `telltale_config.json`,
0.0030 for round 1), with a Wilson 95% interval.

**Pass bar.**
- **Pass:** at least 300 items and FPR **<= 3.0%** (point estimate) on the raw table.
- **Inconclusive:** fewer than 300 items. Collect more (more search pages) before anyone reads the scores.
- **Fail:** FPR > 3.0%. Fallback: add 2023-26 human text from projects with no-AI policies (Servo, Gentoo, Asahi
  Linux and others) to the human class, retrain, and re-run T1-T8. That retrain is a separate later step.

**Score first, read after.** The raw table, scored before anyone reads the items, is the headline and alone decides
pass or fail. If reading later shows some flagged items were plausibly AI-assisted, they are listed in a separate
"after reading" table that cannot flip the verdict. Breakdowns by repo, kind, year and length are diagnostics.

For reference: T1 (pre-2022 human, same repos) is 0.60%; T6 human-by-policy is 2 of 15 (13%).

## 2026-11-30: T8 result: FAIL

`telltale t8` ran on the owner's machine: **50 of 580 flagged, FPR 8.62% (95% CI 6.60-11.19%)**, against the bar of
n >= 300 and FPR <= 3.0% written above. The bar is not moved. Raw report: docs/t8/.

Read after scoring (not part of the verdict): 2025 items 2.09% (6 of 287), 2026 items 15.02% (44 of 293). At least
one flagged item states it was drafted by Claude Code, so part of the 2026 rate may be real AI assistance; T8
can't separate that from style drift, and the raw table stands.

The fallback (recent human text from no-AI-policy projects, retrain, re-run T1-T8) is proposed in docs/t8/README.md
and is **not started**; it waits for the owner's OK.

## 2026-11-30: round 2 plan and what counts as success (written before any round 2 run)

The owner approved the T8 fallback. Round 2 adds recent human text; details and commands in ROUND2_GUIDE.md.

- **Sources** (configs/recent.yaml): Servo since 2024-06-27 (servo/servo#32287 merged), Gentoo since 2024-04-14
  (Council vote), Asahi Linux 2025+ (its policy page gives no date, so the same conservative window as T6), Godot since
  2026-06-30 (2026 contribution policy: no AI-generated text in human-to-human communication). Only items created
  after each policy. Other projects with bans but no verified start date are listed in the config, not used.
- **Same rules as the human set:** bots out, body >= 30 words, same normalizer, MinHash dedupe; plus agent footers
  dropped, at most 1,500 per repo and 100 per author.
- **Mirrors for every recent item** (training families, no quota'd ones), so project identity can't stand in for
  "human". Splits 80/10/10 train / val / `recent_test` (reported as T1r and T2r). T1-T5 keep their old test sets.
- **No new hard-negative round.** Round 2 changes one thing, so its effect on T8 can be read directly. Hard-negative
  rounds that were mined but never mirrored are no longer pulled into train by `data build` (round 2's mined ids
  existed from the round 1 notebook and would have added 3,000 human rows with no mirrors).
- **Leaks:** T8 repos, training repos and the T4 repo can't be sources; T6 ids and the owner's T8 ids are excluded.
  T6's human side comes from Servo, Gentoo and Asahi, which are now training projects, so after round 2 **T6's
  human FPR is no longer an out-of-distribution number** and is reported with that caveat.
- **Round 2 replaces round 1 only if** T8 on the same 580 items is <= 3.0% (the bar above, unchanged) **and** T1
  <= 1%, T2 >= 90%, T3 >= 80%, T4 within target and T5 <= 5% (the v1 targets). T1r, T2r, T6 and T7 are reported.
  Until then the Action keeps round 1 (`Srini410/telltale`); round 2 goes to `Srini410/telltale-r2`.
- **If T8 still fails:** check whether the 2026 flags concentrate on posts that look AI-assisted (hand-labelled
  subset) before any further retraining.
