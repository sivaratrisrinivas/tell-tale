# T8 results (2026-11-30)

- [`t8_2026-11-30.md`](t8_2026-11-30.md): the report exactly as `telltale t8` printed it. **This is the headline.**
- [`t8_flagged_2026-11-30.csv`](t8_flagged_2026-11-30.csv): the 50 flagged items, parsed from that report. The full
  580-row `t8_scored.csv` stays on the owner's machine (`runs/t8/`) so the same items can be rescored later.

**Verdict: FAIL.** 50 of 580 flagged, FPR 8.62% (95% CI 6.60-11.19%) against the bar of 3.0% fixed in
docs/DECISIONS.md before any T8 code was written. T1 on pre-2022 text from the same repos is 0.60%.

## Read after scoring (does not change the verdict)

Everything below was written after the scores were known. None of it moves the verdict.

- **2025 vs 2026.** 2025 items: 6 of 287 flagged (2.09%, CI 0.96-4.49%). 2026 items: 44 of 293 (15.02%, CI
  11.38-19.56%). That's 7x, between two halves of the same sample, same authors, same rules.
- **Two explanations, and T8 can't separate them.**
  1. *Style and topic drift.* 2026 text mentions things that didn't exist before 2022 (Swift 6.4, Go 1.27,
     Ubuntu 26.04, free threading, `~Escapable`), and the further text moves from the pre-2022 human set, the more
     it looks like the 2026 mirrors. This is the time confound T8 was built to catch.
  2. *Maintainers using AI.* Some flagged 2026 items probably were AI-assisted. One says so outright:
     [cpython#151475](https://github.com/python/cpython/issues/151475) opens with "AI Disclaimer: this issue was
     drafted by Claude Code" (a disclaimer, not a footer, so the filter kept it). Others read like tool summaries,
     e.g. [swift#92609](https://github.com/swiftlang/swift/pull/92609) ("This pull request improves the handling of
     ownership ... in Swift's SIL (Swift Intermediate Language)"). Many others read as plainly human: terse bug
     reports, Go issue templates, a Rust rollup list.
  Either way the deployment problem is the same: the Action would flag about 1 in 7 of 2026 maintainer posts in
  these repos.
- **By repo.** Swift (16.7%) and CPython (14.2%) carry most of it; Rust is 1.7%.
- **Many flags are near the threshold.** 21 of the 50 have p below 0.05. Raising the threshold to 0.05 would still
  flag 29 of 580 (5.0%) and would cost recall, so a threshold change alone does not pass the bar.
- **Length doesn't help.** 50-199 words 8.4%, 200+ words 9.2%.

## Proposed next step (not started; needs the owner's OK)

The fallback fixed in DECISIONS.md: add recent human text from projects that ban AI-generated contributions to the
human class, retrain, re-run T1-T8.

1. **Collect recent human text (free, owner's machine).** 2023-26 issues and PRs, at least 50 words, from
   projects with a no-AI policy, only items created *after* each project adopted its policy: Servo, Gentoo, Asahi
   Linux, plus candidates to verify (NetBSD, QEMU, GNOME Shell extensions; Zig moved to Codeberg). Target about
   3,000 items. Same normalizer and bot filters as the rest of the human set. Needs a new `telltale` collect
   command (search-based, like T8).
2. **Mirror them (about $1.70 of HF credits).** One mirror per new item, same recipe as v0 (about $0.55 per 1,000
   mirrors), so the new human text has machine twins on the same topics and the model can't learn "these projects
   are human".
3. **One hard-negative round (about $1.80)**, as in round 1.
4. **Retrain on Kaggle** (free T4, notebook ROUND=2), export, push to the private Hub repo.
5. **Re-run T1-T7 and T8 on the same 580 items** (`telltale t8 --from-csv runs/t8/t8_collected.csv`), same bar.

**Cost:** about $3.50-4 of the $10.36 left under the $18 cap. **Time:** an evening of runs on the owner's
machine plus one Kaggle session.

**Leakage to avoid.** T8's repos and authors stay out of training, so T8 stays a clean test. T6's human items come
from Servo, Gentoo and Asahi, so those exact items must be excluded from training, and T6 needs new human
sources, or its human FPR will look better than it is.

**What a retrain can't fix.** If maintainers really used AI on some 2026 posts, no retrain will stop those from
being flagged. If T8 still fails after the retrain and the 2026 flags concentrate on AI-looking items, the honest
next move is a hand-labelled 2026 subset, not more training.
