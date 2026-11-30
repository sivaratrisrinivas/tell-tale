"""T8: time-confound test. Does the model flag recent text written by long-time maintainers?

Every human training item is from before 2022 and every machine item is from 2026, so the model may have learned
"old GitHub style vs new GitHub style". T8 scores 2025-26 issues and PRs in the training repos, written by people
who were maintainers before AI writing tools existed, and counts how many get flagged.

The sample rules and the pass bar were fixed in docs/DECISIONS.md (2026-11-30) before this code was written:
- created 2025-01-01..2026-11-30 in golang/go, python/cpython, rust-lang/rust, swiftlang/swift, mdn/content
- author_association OWNER/MEMBER/COLLABORATOR, account created before 2022-01-01, not a bot
- items with an agent footer or AI co-author line are dropped (not stripped)
- >= 50 words on the composed text (the Action's floor); <= 10 items per author, <= 120 per repo
- PASS: n >= 300 and FPR <= 3.0% on the raw table. Fewer than 300: inconclusive. Otherwise FAIL.

Score first, read after: the raw table decides. An `after_reading` column (blank by default) lets the owner mark
items they later believe were AI-assisted; those show up in a separate table and never change the verdict.

Usage (on a machine that can reach GitHub and Hugging Face; needs a GitHub token, see T8_GUIDE.md):
    telltale t8
Writes runs/t8/t8_scored.csv and runs/t8/t8.md. Nothing here is used for training.
"""
from __future__ import annotations

import json
import random
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from ..config import load_yaml
from ..data.extract import bot_regex
from ..text import compose, word_count
from .t6 import _SIGNATURE_LINES, _token, score, wilson

REPOS = ["golang/go", "python/cpython", "rust-lang/rust", "swiftlang/swift", "mdn/content"]
ASSOCIATIONS = ("OWNER", "MEMBER", "COLLABORATOR")
ACCOUNT_CUTOFF = "2022-01-01"
MIN_WORDS = 50
MAX_PER_AUTHOR = 10
MAX_PER_REPO = 120
MIN_N = 300
BAR = 0.03
T1_FPR = 0.0060  # round 1, pre-2022 human test split, same repos

_API = "https://api.github.com"
_HEADERS = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}


def quarters(since: str, until: str) -> list[tuple[str, str]]:
    """Split [since, until] into calendar-quarter windows, so each search query stays under GitHub's 1000 cap."""
    a, end = date.fromisoformat(since), date.fromisoformat(until)
    out = []
    while a <= end:
        q_end_month = ((a.month - 1) // 3 + 1) * 3
        nxt = date(a.year + (q_end_month == 12), q_end_month % 12 + 1, 1)
        b = min(nxt - timedelta(days=1), end)
        out.append((a.isoformat(), b.isoformat()))
        a = nxt
    return out


def _get(session, url: str, token: str, params: dict | None = None, retries: int = 2):
    h = {**_HEADERS, "Authorization": f"Bearer {token}"}
    for attempt in range(retries + 1):
        r = session.get(url, params=params or {}, headers=h, timeout=30)
        if r.status_code in (403, 429) and attempt < retries:  # rate limit: wait it out once or twice
            print(f"  rate limited ({r.status_code}), waiting 60 s...")
            time.sleep(60)
            continue
        return r
    return r


def search_all(query: str, token: str, session, pages: int, pause: float) -> list[dict]:
    items: list[dict] = []
    for page in range(1, pages + 1):
        if pause:
            time.sleep(pause)
        r = _get(session, f"{_API}/search/issues", token, {"q": query, "per_page": 100, "page": page})
        if r.status_code != 200:
            print(f"  search failed ({r.status_code}): {query} page {page}\n  {r.text[:200]}")
            break
        got = r.json().get("items", [])
        items += got
        if len(got) < 100:
            break
    return items


def account_created(login: str, token: str, session, cache: dict) -> str:
    if login not in cache:
        r = _get(session, f"{_API}/users/{login}", token)
        cache[login] = r.json().get("created_at", "") if r.status_code == 200 else ""
    return cache[login]


def _candidate(item: dict, repo: str, bots, min_words: int) -> tuple[dict | None, str]:
    """One search hit -> (row, "") or (None, reason it was dropped). Account age is checked later."""
    login = (item.get("user") or {}).get("login", "")
    if item.get("author_association") not in ASSOCIATIONS:
        return None, "not a maintainer (association)"
    if not login or bots.search(login):
        return None, "bot"
    title, body = item.get("title") or "", item.get("body") or ""
    if _SIGNATURE_LINES.search(body):
        return None, "agent footer / AI co-author"
    nw = word_count(compose(title, body))
    if nw < min_words:
        return None, f"under {min_words} words"
    kind = "pr" if "pull_request" in item else "issue"
    return {"id": f"{repo}#{item['number']}", "repo": repo, "kind": kind, "author": login,
            "author_association": item.get("author_association", ""), "created_at": item.get("created_at", ""),
            "url": item.get("html_url", ""), "title": title, "body": body, "n_words": nw}, ""


def collect(repos=REPOS, since: str = "2025-01-01", until: str = "2026-11-30", pages: int = 3, seed: int = 0,
            token: str | None = None, session=None, pause: float = 2.2, min_words: int = MIN_WORDS,
            account_cutoff: str = ACCOUNT_CUTOFF, max_per_author: int = MAX_PER_AUTHOR,
            max_per_repo: int = MAX_PER_REPO) -> tuple[pd.DataFrame, dict]:
    """Search each repo by quarter and kind, apply the DECISIONS.md rules, return (items, funnel counts)."""
    if session is None:
        import requests

        session = requests.Session()
    token = token or _token()
    if not token:
        raise SystemExit("T8 needs a GitHub token (account-age lookups). Set GITHUB_TOKEN, or run `gh auth login`.")
    bots = bot_regex(load_yaml("data.yaml")["bot_patterns"])
    funnel: dict[str, int] = {}
    cands: dict[str, dict] = {}
    for repo in repos:
        n_before = len(cands)
        for a, b in quarters(since, until):
            for kind in ("issue", "pr"):
                for it in search_all(f"repo:{repo} is:{kind} created:{a}..{b}", token, session, pages, pause):
                    funnel["search hits"] = funnel.get("search hits", 0) + 1
                    row, why = _candidate(it, repo, bots, min_words)
                    if row is None:
                        funnel[why] = funnel.get(why, 0) + 1
                    else:
                        cands.setdefault(row["id"], row)
        print(f"  {repo}: {len(cands) - n_before} candidates after association/bot/footer/length filters")

    cache: dict[str, str] = {}
    logins = sorted({r["author"] for r in cands.values()})
    print(f"Checking account age for {len(logins)} authors...")
    for login in logins:
        account_created(login, token, session, cache)
    rows = []
    for r in cands.values():
        made = cache.get(r["author"], "")
        if not made or made >= account_cutoff:
            k = "account created 2022 or later" if made else "account lookup failed"
            funnel[k] = funnel.get(k, 0) + 1
            continue
        rows.append({**r, "account_created": made})

    rng = random.Random(seed)
    rng.shuffle(rows)
    per_a: dict[str, int] = {}
    per_r: dict[str, int] = {}
    kept = []
    for r in rows:
        if per_a.get(r["author"], 0) >= max_per_author or per_r.get(r["repo"], 0) >= max_per_repo:
            funnel["over per-author / per-repo cap"] = funnel.get("over per-author / per-repo cap", 0) + 1
            continue
        per_a[r["author"]] = per_a.get(r["author"], 0) + 1
        per_r[r["repo"]] = per_r.get(r["repo"], 0) + 1
        kept.append(r)
    funnel["kept"] = len(kept)
    df = pd.DataFrame(kept)
    if not df.empty:
        df = df.sort_values(["repo", "created_at"]).reset_index(drop=True)
        df["after_reading"] = ""
    return df, funnel


def verdict(n: int, fp: int, bar: float = BAR, min_n: int = MIN_N) -> str:
    if n < min_n:
        return "INCONCLUSIVE"
    return "PASS" if fp / n <= bar else "FAIL"


def _row(name: str, d: pd.DataFrame) -> str:
    n, k = len(d), int(d["flagged"].sum())
    if not n:
        return f"| {name} | 0 | 0 | n/a | n/a |"
    lo, hi = wilson(k, n)
    return f"| {name} | {n} | {k} | {k / n:.2%} | {lo:.2%} to {hi:.2%} |"


def report(d: pd.DataFrame, threshold: float, funnel: dict | None = None) -> str:
    d = d.copy()
    d["flagged"] = d["flagged"].astype(bool)
    n, fp = len(d), int(d["flagged"].sum())
    v = verdict(n, fp)
    lo, hi = wilson(fp, n)
    fpr = fp / n if n else float("nan")
    L = ["# T8 time-confound test\n",
         (f"**{v}.** {fp} of {n} recent maintainer items flagged: FPR **{fpr:.2%}** (95% CI {lo:.2%} to {hi:.2%}). "
         f"Bar: n >= {MIN_N} and FPR <= {BAR:.1%} (docs/DECISIONS.md, 2026-11-30). Threshold {threshold:.4f}. "
         f"For reference, T1 on pre-2022 human text from the same repos is {T1_FPR:.2%}.\n"),
         "This is the raw table, scored before anyone read the items. It alone decides the verdict.\n",
         "| Subset | n | flagged | FPR | 95% CI |", "|---|---|---|---|---|", _row("**all**", d)]
    for col, label in (("repo", "repo"), ("kind", "kind")):
        for key, g in d.groupby(col, sort=True):
            L.append(_row(f"{label}: {key}", g))
    yr = d["created_at"].astype(str).str[:4]
    for y in sorted(yr.unique()):
        L.append(_row(f"year: {y}", d[yr == y]))
    L.append(_row("50-199 words", d[d["n_words"] < 200]))
    L.append(_row("200+ words", d[d["n_words"] >= 200]))

    if funnel:
        L += ["\n## How the sample was built\n", "| step | items |", "|---|---|"]
        L += [f"| {k} | {v_} |" for k, v_ in funnel.items()]

    L.append(f"\n## Flagged items ({fp})\n")
    for _, r in d[d["flagged"]].sort_values("p_machine", ascending=False).iterrows():
        snippet = " ".join(str(r["body"]).split())[:160]
        L.append(f"- p={r['p_machine']:.4f}, {r['n_words']} words, {r['author']}, [{r['id']}]({r['url']}): "
                 f"**{r['title']}** {snippet}")

    marked = d[d.get("after_reading", pd.Series("", index=d.index)).fillna("").astype(str).str.strip() != ""]
    if len(marked):
        rest = d.drop(marked.index)
        L += ["\n## After reading (does not change the verdict)\n",
              (f"{len(marked)} items were marked in `after_reading` once the scores were known. Without them: "
              f"{int(rest['flagged'].sum())} of {len(rest)} flagged.\n"),
              "| id | flagged | p_machine | note |", "|---|---|---|---|"]
        L += [f"| [{r['id']}]({r['url']}) | {bool(r['flagged'])} | {r['p_machine']:.4f} | {r['after_reading']} |"
              for _, r in marked.iterrows()]
    return "\n".join(L) + "\n"


def run(model_dir: str | None, model_repo: str, out_dir: str = "runs/t8", since: str = "2025-01-01",
        until: str = "2026-11-30", pages: int = 3, seed: int = 0, from_csv: str | None = None) -> Path:
    from ..inference import OnnxScorer

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    funnel = None
    if from_csv:  # re-score a CSV (keeps `after_reading` notes)
        df = pd.read_csv(from_csv, keep_default_na=False)
        fj = Path(from_csv).parent / "t8_funnel.json"
        funnel = json.loads(fj.read_text()) if fj.exists() else None
    else:
        print("Collecting from GitHub search (about 10 minutes)...")
        df, funnel = collect(since=since, until=until, pages=pages, seed=seed)
        if df.empty:
            raise SystemExit("No items collected. Check your internet connection and GITHUB_TOKEN.")
        df.to_csv(out / "t8_collected.csv", index=False)  # saved before scoring, so a crash doesn't cost a re-collect
        (out / "t8_funnel.json").write_text(json.dumps(funnel, indent=1))
    if model_dir is None:
        from huggingface_hub import snapshot_download

        model_dir = str(Path(snapshot_download(model_repo, allow_patterns=["onnx/*"], local_dir=f"runs/shipped/{model_repo.replace('/', '__')}")) / "onnx")
    scorer = OnnxScorer(model_dir)
    print(f"Scoring {len(df)} items...")
    d = score(df, scorer)
    thr = float(d.attrs["threshold"])
    d.to_csv(out / "t8_scored.csv", index=False)
    (out / "t8.md").write_text(report(d, thr, funnel))
    return out / "t8.md"
