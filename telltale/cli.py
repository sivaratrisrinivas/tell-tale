"""`telltale` command line. Each subcommand maps to a milestone in the spec's build order."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RUNS = Path("runs")
HUMAN = RUNS / "data" / "human.parquet"
MIRRORS_V0 = RUNS / "mirrors" / "v0.jsonl"
MIRRORS_HELD = RUNS / "mirrors" / "heldout.jsonl"
MIRRORS_PILOT = RUNS / "mirrors" / "pilot.jsonl"
POLISHED = RUNS / "mirrors" / "polished.jsonl"
POLISHED_TRAIN = RUNS / "mirrors" / "polished_train.jsonl"
MIRRORS_RECENT = RUNS / "mirrors" / "recent.jsonl"
TABLE = RUNS / "table.parquet"


def _hn_mirror_paths() -> list[Path]:
    return sorted((RUNS / "mirrors").glob("hardneg_round*.jsonl"))


def _families():
    from .config import load_models, training_families

    return training_families(load_models())


# -- M0 ---------------------------------------------------------------------------------
def cmd_test_call(a):
    from .mirrors.generate import MirrorGenerator

    g = MirrorGenerator.from_configs()
    r = g.client.chat(g.models["topic"], "Reply with the single word: ok", max_tokens=a.max_tokens,
                      purpose="m0_test")
    print(json.dumps({"text": r.text, "usage": r.usage.__dict__, "cost_usd": r.cost_usd, "cached": r.cached}))
    print(f"ledger: ${g.client.ledger.spent:.6f} spent of ${g.client.ledger.cap:.2f} cap")


def cmd_ledger(a):
    from .config import load_yaml
    from .mirrors.ledger import Ledger

    b = load_yaml("budget.yaml")
    print(json.dumps(Ledger(b["ledger_path"], b["cap_usd"]).summary(), indent=2))


# -- M1 ---------------------------------------------------------------------------------
def cmd_extract(a):
    from .config import load_yaml
    from .data.extract import extract
    from .data.splits import counts_report, save_splits, make_splits

    cfg = load_yaml("data.yaml")
    df = extract(local_dir=a.local_dir, limit_per_repo=a.limit_per_repo)
    s = cfg["sizes"]
    sp = make_splits(df, heldout_repo=cfg["heldout_repo"], core=s["core"], pool=s["pool"],
                     heldout_n=s["heldout_repo"], polish=s["polished"], seed=cfg["seed"])
    save_splits(sp)
    print(counts_report(sp))


def cmd_realworld(a):
    from .data.realworld import find_candidates

    df = find_candidates(local_dir=a.local_dir, since=a.since)
    print(f"{len(df)} candidates -> runs/data/t6_candidates.csv. Hand-check them: set verdict to slop/human/unsure.")


# -- M2 / M3 ----------------------------------------------------------------------------
def _load_human():
    import pandas as pd

    return pd.read_parquet(HUMAN)


def _pilot_units():
    import pandas as pd

    from .mirrors.generate import pilot_unit_costs

    if MIRRORS_PILOT.exists() and MIRRORS_PILOT.stat().st_size:
        return pilot_unit_costs(pd.read_json(MIRRORS_PILOT, lines=True))
    return None


def _print_plan_cost(units=None):
    from .config import load_models, load_yaml
    from .mirrors.generate import estimate_cost, plan_v0

    models, budget, data = load_models(), load_yaml("budget.yaml"), load_yaml("data.yaml")
    plan = plan_v0(_load_human(), models, data)
    seen = estimate_cost(plan["seen"], models, budget, unit_costs=units)
    held = estimate_cost(plan["heldout"], models, budget, n_topics=0, unit_costs=units)
    total = round(seen["total"] + held["total"], 2)
    rows = sorted({**seen["mirrors"], **held["mirrors"]}.items(), key=lambda kv: -kv[1]["usd"])
    print("\nv0 plan cost (" + ("measured in pilot" if units else "token guesses, assumes thinking off") + "):")
    for fam, v in rows:
        acc = f"  accept {units[fam]['accept_rate']:.0%}" if units and fam in units else ""
        print(f"  {fam:10s} {v['n']:>6} mirrors  ${v['usd']:>7.2f}  [{v['source']}]{acc}")
    print(f"  topics                      ${seen['topics']:>7.2f}")
    print(f"  TOTAL v0                    ${total:>7.2f}   (cap ${budget['cap_usd']:.2f})")
    if total > budget["cap_usd"]:
        print("  !! over the cap. Run `telltale mirrors probe`, then re-run the pilot; or disable the costliest "
              "families in configs/models.yaml.")
    bad = [f for f, u in (units or {}).items() if u["accept_rate"] < 0.8]
    if bad:
        print(f"  !! low acceptance (<80%): {', '.join(sorted(bad))}. Check `reject` in runs/mirrors/pilot.jsonl.")
    return total


def cmd_estimate(a):
    _print_plan_cost(_pilot_units() if a.from_pilot else None)


def cmd_probe(a):
    from .config import heldout_families, training_families
    from .mirrors.generate import MirrorGenerator
    from .mirrors.probe import run_probe

    g = MirrorGenerator.from_configs()
    fams = a.families or (training_families(g.models) + heldout_families(g.models))
    run_probe(g.client, g.models, fams, base_mirror_tokens=g.budget["max_tokens"]["mirror"])
    print(f"wrote configs/thinking.yaml; ledger total ${g.client.ledger.spent:.4f}. Next: telltale mirrors pilot")


def cmd_pilot(a):
    import time

    from .mirrors.generate import MirrorGenerator, pilot_sample, review_pairs_md, pilot_unit_costs

    human = _load_human()
    if MIRRORS_PILOT.exists() and MIRRORS_PILOT.stat().st_size and not a.resume:
        old = MIRRORS_PILOT.with_name(f"pilot.{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
        MIRRORS_PILOT.rename(old)
        print(f"previous pilot kept as {old.name}")
    g = MirrorGenerator.from_configs()
    assign = pilot_sample(human, g.models, n=a.n)
    m = g.run(human, assign, MIRRORS_PILOT)
    (RUNS / "mirrors" / "pilot_review.md").write_text(review_pairs_md(human, m, n=20))
    ok = m[m["reject"].isna()]
    by = m.groupby("family").agg(n=("source_id", "size"), rejected=("reject", lambda s: s.notna().sum()),
                                 cost=("cost_usd", "sum"), out_tok=("completion_tokens", "mean"),
                                 reasoning_tok=("reasoning_tokens", "mean"))
    print(by.to_markdown())
    rej = m["reject"].value_counts()
    if len(rej):
        print("reject reasons: " + ", ".join(f"{k}={v}" for k, v in rej.items()))
    print(f"\npilot: {len(ok)}/{len(m)} accepted; mirror cost ${m['cost_usd'].sum():.4f}; "
          f"ledger total ${g.client.ledger.spent:.4f}")
    _print_plan_cost(pilot_unit_costs(m))
    print("Review runs/mirrors/pilot_review.md before running `telltale mirrors v0`.")


def cmd_v0(a):
    from .config import load_yaml
    from .mirrors.generate import MirrorGenerator, plan_v0

    human = _load_human()
    g = MirrorGenerator.from_configs()
    plan = plan_v0(human, g.models, load_yaml("data.yaml"))
    g.run(human, plan["seen"], MIRRORS_V0)
    g.run(human, plan["heldout"], MIRRORS_HELD)
    print(f"ledger total ${g.client.ledger.spent:.4f}")


def cmd_polish(a):
    from .config import load_yaml
    from .mirrors.generate import MirrorGenerator

    human = _load_human()
    g = MirrorGenerator.from_configs()
    if a.train:
        # training copies (human label) from the train split, never the T5 items
        items = human[human["split"] == "train"].sample(a.train, random_state=7)
        out = POLISHED_TRAIN
    else:
        items, out = human[human["split"] == "polish"], POLISHED
    g.polish(items, load_yaml("models.yaml")["polishers"], out)
    print(f"polished {len(items)} -> {out}; ledger total ${g.client.ledger.spent:.4f}")


def cmd_hardneg_mirrors(a):
    import pandas as pd

    from .config import load_models, training_families
    from .mirrors.generate import MirrorGenerator, assign_families

    human = _load_human()
    ids = pd.read_csv(RUNS / "hard_neg" / f"round{a.round}_ids.csv")["id"].tolist()
    g = MirrorGenerator.from_configs()
    fams = [f for f in training_families(g.models) if g.models[f].quota is None]  # skip quota'd Kimi here
    assign = assign_families(ids, fams, {}, seed=100 + a.round)
    g.run(human, assign, RUNS / "mirrors" / f"hardneg_round{a.round}.jsonl")
    print(f"ledger total ${g.client.ledger.spent:.4f}")


def cmd_recent(a):
    from .data.recent import collect, counts

    df = collect(a.config)
    print(counts(df))
    print(f"{len(df)} recent human items -> runs/data/recent.parquet. Next: telltale mirrors recent --dry-run")


def cmd_recent_mirrors(a):
    from .config import load_models, load_yaml, training_families
    from .data.recent import load_recent
    from .mirrors.generate import MirrorGenerator, assign_families, estimate_cost

    recent = load_recent()
    if recent is None:
        raise SystemExit("runs/data/recent.parquet is missing: run `telltale data recent` first.")
    models = load_models()
    fams = [f for f in training_families(models) if models[f].quota is None]
    assign = assign_families(recent["id"].tolist(), fams, {}, seed=200)
    est = estimate_cost(assign, models, load_yaml("budget.yaml"), unit_costs=_pilot_units())
    print(f"{len(assign)} recent items -> one mirror each across {len(fams)} families; estimate ${est['total']:.2f}")
    if a.dry_run:
        return
    g = MirrorGenerator.from_configs()
    g.run(recent, assign, MIRRORS_RECENT)
    print(f"ledger total ${g.client.ledger.spent:.4f}")


# -- dataset ----------------------------------------------------------------------------
def cmd_build(a):
    import pandas as pd

    from .train.dataset import build_table, guard_no_test_leak, load_mirrors
    from .train.hard_negatives import all_mined_ids

    from .data.recent import load_recent

    human = _load_human()
    recent = None
    if a.with_recent:
        recent = load_recent()
        if recent is None or not MIRRORS_RECENT.exists():
            raise SystemExit("--with-recent needs runs/data/recent.parquet and runs/mirrors/recent.jsonl "
                             "(`telltale data recent`, then `telltale mirrors recent`).")
    hn_paths = _hn_mirror_paths()
    mirrors = load_mirrors([MIRRORS_V0, MIRRORS_HELD, *hn_paths, *([MIRRORS_RECENT] if a.with_recent else [])])
    rounds = {int(p.stem[len("hardneg_round"):]) for p in hn_paths}
    hn = all_mined_ids(RUNS / "hard_neg", rounds=rounds) if a.with_hard_negatives else set()
    pol = pd.read_json(POLISHED_TRAIN, lines=True) if POLISHED_TRAIN.exists() and not a.no_polished else None
    table = build_table(human, mirrors, _families(), hn, pol, recent)
    guard_no_test_leak(table)
    table.to_parquet(TABLE, index=False)
    print(table.groupby(["split", "label"]).size().unstack(fill_value=0).to_markdown())
    extra = table[table["origin"].isin(["hard_negative", "hard_negative_mirror", "polished_human", "recent_human",
                                        "recent_mirror"])]
    if len(extra):
        tr = extra[extra["split"] == "train"]
        print("\nadded to train:", tr["origin"].value_counts().to_dict())
        rest = extra[extra["split"] != "train"]
        if len(rest):
            print("recent items outside train:", rest.groupby(["split", "origin"]).size().to_dict())


def cmd_pull(a):
    """Fetch what the Kaggle notebook pushed back (mined hard-negative ids, reports) into runs/."""
    import shutil

    from huggingface_hub import snapshot_download

    d = Path(snapshot_download(a.repo_id, repo_type="dataset",
                               allow_patterns=["raw/hard_neg/*", "raw/reports/*"]))
    for sub in ("hard_neg", "reports"):
        src = d / "raw" / sub
        if src.exists():
            shutil.copytree(src, RUNS / sub, dirs_exist_ok=True)
            print(f"{sub}: " + ", ".join(sorted(p.name for p in src.iterdir())))


def cmd_push_dataset(a):
    from .data.card import push_dataset

    push_dataset(a.repo_id, private=not a.public)


# -- M4 / M6 ----------------------------------------------------------------------------
def cmd_train(a):
    import pandas as pd

    from .config import load_yaml
    from .train.train import train

    cfg = load_yaml(a.config)
    for k in ("epochs", "per_device_batch_size", "grad_accum", "max_length"):
        v = getattr(a, k, None)
        if v:
            cfg[k] = v
    train(pd.read_parquet(a.table), _families(), cfg, a.out, base_model=a.base_model, max_steps=a.max_steps)


def cmd_mine(a):
    from .inference import load_scorer
    from .train.hard_negatives import all_mined_ids, mine, save_round

    human = _load_human()
    scorer = load_scorer(a.model)
    mined = mine(scorer, human, k=a.k, exclude=all_mined_ids(RUNS / "hard_neg"))
    save_round(mined, human[human["split"] == "pool"], a.round)
    print(f"round {a.round}: mined {len(mined)}; min p_machine {mined['p_machine'].min():.3f}")


# -- M5 / M7 ----------------------------------------------------------------------------
def cmd_eval(a):
    import pandas as pd

    from .eval.report import evaluate, save
    from .inference import load_scorer

    scorer = load_scorer(a.model)
    table = pd.read_parquet(a.table)
    polished = pd.read_json(POLISHED, lines=True) if POLISHED.exists() else None
    rw = pd.read_csv(a.realworld) if a.realworld and Path(a.realworld).exists() else None
    lat = None
    if a.latency_onnx:
        from .export.onnx_export import latency

        lat = latency(a.latency_onnx)
    res = evaluate(scorer, table, scorer.meta["families"], polished, rw)
    p = save(res, a.out, title=a.title, latency=lat)
    print(p.read_text())


def cmd_t6(a):
    from .eval.t6 import run

    p = run(a.model, a.model_repo, a.out, since=a.since, seed=a.seed, from_csv=a.from_csv)
    print(p.read_text())
    print(f"Wrote {p} and {p.parent / 't6_scored.csv'}")


def cmd_t8(a):
    from .eval.t8 import run

    p = run(a.model, a.model_repo, a.out, since=a.since, until=a.until, pages=a.pages, seed=a.seed,
            from_csv=a.from_csv)
    print(p.read_text())
    print(f"Wrote {p} and {p.parent / 't8_scored.csv'}")


# -- M8 ---------------------------------------------------------------------------------
def cmd_export(a):
    import pandas as pd

    from .export.onnx_export import export, latency, parity

    va = pd.read_parquet(a.table)
    va = va[va["split"] == "val"]
    # every human row (they set the threshold) plus a machine sample, to bound CPU time
    hum, mac = va[va["label"] == 0], va[va["label"] == 1]
    va = pd.concat([hum, mac.sample(min(len(mac), a.max_machine), random_state=0)])
    print(f"checking the export on {len(va)} validation texts ({len(hum)} human) on CPU")
    rep = export(a.model, a.out, va["text"].tolist(), va["label"].to_numpy(), mode=a.precision)
    print(json.dumps(rep, indent=2, default=float))
    print(json.dumps(latency(a.out), indent=2))
    sample = va["text"].sample(min(len(va), 200), random_state=1).tolist()
    print("torch (fp32, CPU) vs shipped ONNX on 200 validation texts:")
    print(json.dumps(parity(a.model, a.out, sample), indent=2))


def cmd_push_model(a):
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(a.repo_id, private=not a.public, exist_ok=True)
    api.upload_folder(repo_id=a.repo_id, folder_path=a.onnx_dir, path_in_repo="onnx")
    if a.torch_dir:
        api.upload_folder(repo_id=a.repo_id, folder_path=a.torch_dir, path_in_repo=".")
    if a.card:
        api.upload_file(path_or_fileobj=a.card, path_in_repo="README.md", repo_id=a.repo_id)
    print(f"pushed to https://huggingface.co/{a.repo_id} ({'public' if a.public else 'private'})")


def cmd_rename_weights(a):
    """Rename onnx/model.int8.onnx to onnx/model.onnx in a model repo, in one commit, without downloading it.

    The copy is server-side (same LFS blob, no extra storage). The config gets "onnx_file": "model.onnx", which
    the Action (v0.1.2+) and Space read. The old file is kept unless --delete-old, because Action v0.1.1 and
    earlier always download model.int8.onnx.
    """
    from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete, HfApi, hf_hub_download

    from .inference import LEGACY_ONNX_FILE, META_FILE, ONNX_FILE

    meta = json.loads(Path(hf_hub_download(a.repo_id, f"onnx/{META_FILE}", revision=a.revision)).read_text())
    if meta.get("onnx_file") == ONNX_FILE:
        print(f"{a.repo_id} already uses onnx/{ONNX_FILE}; nothing to do")
        return
    meta["onnx_file"] = ONNX_FILE
    ops = [CommitOperationCopy(f"onnx/{LEGACY_ONNX_FILE}", f"onnx/{ONNX_FILE}"),
           CommitOperationAdd(f"onnx/{META_FILE}", json.dumps(meta, indent=2).encode())]
    if a.delete_old:
        ops.append(CommitOperationDelete(f"onnx/{LEGACY_ONNX_FILE}"))
    info = HfApi().create_commit(a.repo_id, ops, revision=a.revision,
                                 commit_message=f"Rename onnx/{LEGACY_ONNX_FILE} to onnx/{ONNX_FILE} (fp32 weights)")
    print(f"done: {info.commit_url}")


def cmd_score(a):
    from .inference import load_scorer

    body = Path(a.body_file).read_text() if a.body_file else sys.stdin.read()
    print(json.dumps(load_scorer(a.model).score(a.title, body).to_dict(), indent=2))


def main(argv=None):
    p = argparse.ArgumentParser("telltale")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("test-call", help="M0: one cheap call that logs its cost"); s.add_argument("--max-tokens", type=int, default=64); s.set_defaults(f=cmd_test_call)
    s = sub.add_parser("ledger", help="spend summary"); s.set_defaults(f=cmd_ledger)

    d = sub.add_parser("data").add_subparsers(dest="sub", required=True)
    s = d.add_parser("extract", help="M1"); s.add_argument("--local-dir"); s.add_argument("--limit-per-repo", type=int); s.set_defaults(f=cmd_extract)
    s = d.add_parser("realworld", help="T6 candidates"); s.add_argument("--local-dir"); s.add_argument("--since", default="2025-01-01"); s.set_defaults(f=cmd_realworld)
    s = d.add_parser("build", help="assemble the labeled table"); s.add_argument("--with-hard-negatives", action="store_true"); s.add_argument("--no-polished", action="store_true", help="leave out polished_train.jsonl")
    s.add_argument("--with-recent", action="store_true", help="round 2: add recent human items + their mirrors"); s.set_defaults(f=cmd_build)
    s = d.add_parser("recent", help="round 2: collect 2024-26 human text from no-AI-policy projects (GitHub search)")
    s.add_argument("--config", default="recent.yaml"); s.set_defaults(f=cmd_recent)
    s = d.add_parser("pull", help="download mined ids + reports the notebook pushed"); s.add_argument("repo_id"); s.set_defaults(f=cmd_pull)
    s = d.add_parser("push", help="push dataset to the Hub (private by default)"); s.add_argument("repo_id"); s.add_argument("--public", action="store_true"); s.set_defaults(f=cmd_push_dataset)

    m = sub.add_parser("mirrors").add_subparsers(dest="sub", required=True)
    s = m.add_parser("estimate"); s.add_argument("--from-pilot", action="store_true", help="use measured pilot costs"); s.set_defaults(f=cmd_estimate)
    s = m.add_parser("probe", help="find a working thinking-off switch per family (~$0.10)"); s.add_argument("--families", nargs="*"); s.set_defaults(f=cmd_probe)
    s = m.add_parser("pilot", help="M2"); s.add_argument("--n", type=int, default=200); s.add_argument("--resume", action="store_true", help="continue the current pilot file instead of starting fresh"); s.set_defaults(f=cmd_pilot)
    s = m.add_parser("v0", help="M3"); s.set_defaults(f=cmd_v0)
    s = m.add_parser("polish", help="T5 set, or --train N polished train texts (labeled human)"); s.add_argument("--train", type=int, default=0); s.set_defaults(f=cmd_polish)
    s = m.add_parser("recent", help="round 2: one mirror per recent human item")
    s.add_argument("--dry-run", action="store_true", help="print the count and cost estimate, spend nothing"); s.set_defaults(f=cmd_recent_mirrors)
    s = m.add_parser("hardneg", help="M6 mirrors for a mined round"); s.add_argument("--round", type=int, required=True); s.set_defaults(f=cmd_hardneg_mirrors)

    s = sub.add_parser("train", help="M4/M6")
    s.add_argument("--table", default=str(TABLE)); s.add_argument("--out", default="runs/model/v0")
    s.add_argument("--config", default="train.yaml"); s.add_argument("--base-model"); s.add_argument("--max-steps", type=int)
    s.add_argument("--epochs", type=int); s.add_argument("--per-device-batch-size", type=int); s.add_argument("--grad-accum", type=int); s.add_argument("--max-length", type=int)
    s.set_defaults(f=cmd_train)
    s = sub.add_parser("mine", help="M6 hard negatives"); s.add_argument("--model", required=True); s.add_argument("--round", type=int, required=True); s.add_argument("--k", type=int, default=3000); s.set_defaults(f=cmd_mine)

    s = sub.add_parser("eval", help="M5/M7")
    s.add_argument("--model", required=True); s.add_argument("--table", default=str(TABLE)); s.add_argument("--out", default="runs/reports/eval.md")
    s.add_argument("--realworld", default="runs/data/t6_candidates.csv"); s.add_argument("--latency-onnx"); s.add_argument("--title", default="Telltale evaluation")
    s.set_defaults(f=cmd_eval)

    s = sub.add_parser("t6", help="T6 real-world check: collect 2025+ GitHub items and score them")
    s.add_argument("--model", help="local ONNX folder; default downloads --model-repo")
    s.add_argument("--model-repo", default="Srini410/telltale"); s.add_argument("--out", default="runs/t6")
    s.add_argument("--since", default="2025-01-01"); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--from-csv", help="re-score this CSV instead of collecting (keeps verdict edits)")
    s.set_defaults(f=cmd_t6)

    s = sub.add_parser("t8", help="T8 time-confound test: score 2025-26 text by long-time maintainers")
    s.add_argument("--model", help="local ONNX folder; default downloads --model-repo")
    s.add_argument("--model-repo", default="Srini410/telltale"); s.add_argument("--out", default="runs/t8")
    s.add_argument("--since", default="2025-01-01"); s.add_argument("--until", default="2026-11-30")
    s.add_argument("--pages", type=int, default=3, help="search pages (100 hits each) per repo, quarter and kind")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--from-csv", help="score this CSV instead of collecting (e.g. runs/t8/t8_collected.csv)")
    s.set_defaults(f=cmd_t8)

    s = sub.add_parser("export", help="M8"); s.add_argument("--model", required=True); s.add_argument("--out", default="runs/onnx")
    s.add_argument("--table", default=str(TABLE)); s.add_argument("--precision", choices=["auto", "int8", "fp32"], default="auto")
    s.add_argument("--max-machine", type=int, default=500); s.set_defaults(f=cmd_export)
    s = sub.add_parser("push-model"); s.add_argument("repo_id"); s.add_argument("--onnx-dir", default="runs/onnx"); s.add_argument("--torch-dir"); s.add_argument("--card", default="MODEL_CARD.md"); s.add_argument("--public", action="store_true"); s.set_defaults(f=cmd_push_model)
    s = sub.add_parser("rename-weights", help="rename onnx/model.int8.onnx to model.onnx on the Hub (server-side copy)")
    s.add_argument("repo_id"); s.add_argument("--revision", default="main"); s.add_argument("--delete-old", action="store_true")
    s.set_defaults(f=cmd_rename_weights)
    s = sub.add_parser("score"); s.add_argument("--model", required=True); s.add_argument("--title", default=""); s.add_argument("--body-file"); s.set_defaults(f=cmd_score)

    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
