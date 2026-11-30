"""Round 2: recent (2024-26) human text from projects that forbid AI-generated contributions.

Fixes the T8 time confound: every pre-2022 human item is old, every mirror is new, so the model partly learned the
date. These items join the human class (80% train, 10% val, 10% `recent_test`) and each gets one mirror, so the
model can't learn "these projects are human" either.

Leak rules:
- never from a training repo, the T4 held-out repo, or a T8 repo (T8 must stay a clean test)
- never a T6 item (ids in docs/t6/*.csv) or a T8 item (runs/t8/t8_collected.csv, if present)
- bots, agent footers and AI co-author lines are dropped, as in T6/T8
- exact and MinHash near-duplicates removed, as for the pre-2022 set
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_yaml
from ..eval.t6 import _SIGNATURE_LINES, _token
from ..eval.t8 import REPOS as T8_REPOS
from ..eval.t8 import quarters, search_all
from .dedupe import dedupe
from .extract import bot_regex, clean_items
from .splits import _stratified

OUT = Path("runs/data/recent.parquet")


def leak_ids(t6_glob: str = "docs/t6/*.csv", t8_csv: str = "runs/t8/t8_collected.csv") -> set[str]:
    ids: set[str] = set()
    for p in glob.glob(t6_glob) + ([t8_csv] if Path(t8_csv).exists() else []):
        df = pd.read_csv(p, usecols=["id"], keep_default_na=False)
        ids |= set(df["id"])
    return ids


def _raw(items: list[dict]) -> pd.DataFrame:
    """Search hits -> the columns clean_items expects, plus repo."""
    rows = []
    for it in items:
        rows.append({"repo": it["repository_url"].split("/repos/", 1)[1], "number": it["number"],
                     "is_pull_request": "pull_request" in it, "title": it.get("title") or "",
                     "body": it.get("body") or "", "author": (it.get("user") or {}).get("login", ""),
                     "created_at": it.get("created_at", ""),
                     "labels": [lab.get("name", "") for lab in it.get("labels") or []]})
    return pd.DataFrame(rows)


def assign_splits(df: pd.DataFrame, fracs: dict, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    s = _stratified(df, (fracs["train"], fracs["val"], fracs["recent_test"]), rng)
    return s.replace({"test": "recent_test"})


def collect(cfg_path: str = "recent.yaml", token: str | None = None, session=None, pause: float = 2.2,
            exclude: set[str] | None = None, out: Path | None = OUT) -> pd.DataFrame:
    cfg = load_yaml(cfg_path)
    data = load_yaml("data.yaml")
    if session is None:
        import requests

        session = requests.Session()
    token = token or _token()
    if not token:
        raise SystemExit("Needs a GitHub token. Set GITHUB_TOKEN, or run `gh auth login`.")
    bots = bot_regex(data["bot_patterns"])
    banned = set(data["repos"]) | {data["heldout_repo"]} | set(T8_REPOS)
    exclude = leak_ids() if exclude is None else exclude
    frames = []
    for src in cfg["sources"]:
        hits: list[dict] = []
        for a, b in quarters(src["since"], cfg["until"]):
            for kind in ("issue", "pr"):
                hits += search_all(f"{src['query']} is:{kind} created:{a}..{b}", token, session, cfg["pages"], pause)
        raw = _raw(hits).drop_duplicates(["repo", "number"]) if hits else pd.DataFrame()
        if raw.empty:
            print(f"  {src['name']}: 0 search hits")
            continue
        raw = raw[~raw["repo"].isin(banned)]
        n_sig = raw["body"].str.contains(_SIGNATURE_LINES).sum()
        raw = raw[~raw["body"].str.contains(_SIGNATURE_LINES)]
        parts = [clean_items(g, repo, cutoff=src["since"], min_words=cfg["min_body_words"], bots=bots, before=False)
                 for repo, g in raw.groupby("repo")]
        items = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        n_leak = int(items["id"].isin(exclude).sum()) if len(items) else 0
        if len(items):
            items = items[~items["id"].isin(exclude)]
            items["source"] = src["name"]
            items["policy_since"] = src["since"]
            frames.append(items)
        print(f"  {src['name']}: {len(hits)} hits -> {len(items)} kept "
              f"({n_sig} agent footers dropped, {n_leak} T6/T8 items dropped)")
    if not frames:
        raise SystemExit("No items collected. Check your internet connection and GITHUB_TOKEN.")
    df = pd.concat(frames, ignore_index=True)
    mh = data["minhash"]
    df = dedupe(df, num_perm=mh["num_perm"], threshold=mh["threshold"], shingle=mh["shingle"])
    df = df.sample(frac=1.0, random_state=cfg["seed"])
    df = df[df.groupby("author").cumcount() < cfg["max_per_author"]]
    df = df[df.groupby("repo").cumcount() < cfg["max_per_repo"]].reset_index(drop=True)
    df["split"] = assign_splits(df, cfg["splits"], cfg["seed"]).values
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
        (out.parent / "recent_counts.md").write_text(counts(df))
    return df


def counts(df: pd.DataFrame) -> str:
    return ("## Recent human items by source and split\n\n"
            + pd.crosstab(df["source"], df["split"], margins=True).to_markdown() + "\n\n"
            + pd.crosstab(df["repo"], df["kind"]).to_markdown() + "\n")


def load_recent(path: Path = OUT) -> pd.DataFrame | None:
    return pd.read_parquet(path) if Path(path).exists() else None


