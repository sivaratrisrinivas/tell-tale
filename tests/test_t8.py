import pandas as pd

from telltale.eval import t8
from telltale.inference import Score

LONG = ("I looked into the scheduler regression from last week and the cause is the new work stealing order. "
        "When two runners race on the same queue the slower one keeps retrying the lock, which shows up as the "
        "latency spike in the dashboard. Reverting the order fixes it locally; I will send a patch with a test.")


class FakeResp:
    def __init__(self, data, code=200):
        self.status_code, self._data, self.text = code, data, ""

    def json(self):
        return self._data


def _item(repo, n, login, assoc="MEMBER", body=LONG, pr=False, title="Scheduler regression"):
    it = {"number": n, "title": title, "body": body, "user": {"login": login}, "author_association": assoc,
          "created_at": "2025-05-01T00:00:00Z", "html_url": f"https://github.com/{repo}/issues/{n}"}
    if pr:
        it["pull_request"] = {}
    return it


class FakeSession:
    def __init__(self, hits):
        self.hits, self.queries, self.users = hits, [], []

    def get(self, url, params, headers, timeout):
        assert headers["Authorization"] == "Bearer t"
        if "/users/" in url:
            login = url.rsplit("/", 1)[1]
            self.users.append(login)
            made = {"newbie": "2023-02-01T00:00:00Z", "ghost": None}.get(login, "2015-01-01T00:00:00Z")
            return FakeResp({"created_at": made} if made else {}, 200 if made else 404)
        self.queries.append(params["q"])
        repo = params["q"].split()[0][5:]
        kind = "pr" if "is:pr" in params["q"] else "issue"
        if "2025-04-01" in params["q"] and params["page"] == 1:
            return FakeResp({"items": [it for r, k, it in self.hits if r == repo and k == kind]})
        return FakeResp({"items": []})


def test_quarters():
    assert t8.quarters("2025-01-01", "2025-07-15") == [
        ("2025-01-01", "2025-03-31"), ("2025-04-01", "2025-06-30"), ("2025-07-01", "2025-07-15")]
    q = t8.quarters("2025-01-01", "2026-11-30")
    assert len(q) == 8 and q[-1] == ("2026-10-01", "2026-11-30") and q[3] == ("2025-10-01", "2025-12-31")


def test_collect_applies_every_rule():
    r = "golang/go"
    hits = [
        (r, "issue", _item(r, 1, "alice")),                                    # kept
        (r, "issue", _item(r, 2, "bob", assoc="CONTRIBUTOR")),                 # not a maintainer
        (r, "issue", _item(r, 3, "gopherbot")),                                # bot
        (r, "issue", _item(r, 4, "carol", body=LONG + "\n\nGenerated with [Claude Code](https://claude.ai/code)")),
        (r, "issue", _item(r, 5, "dave", body="Too short to judge.")),         # under 50 words
        (r, "issue", _item(r, 6, "newbie")),                                   # account from 2023
        (r, "issue", _item(r, 7, "ghost")),                                    # lookup failed
        (r, "pr", _item(r, 8, "alice", assoc="COLLABORATOR", pr=True)),       # kept, PR
        (r, "pr", _item(r, 9, "alice", assoc="OWNER", pr=True)),              # over per-author cap of 2
        (r, "issue", _item(r, 10, "erin", body=LONG + "\n\nCo-authored-by: Copilot <x@github.com>")),
    ]
    s = FakeSession(hits)
    df, funnel = t8.collect(repos=[r], since="2025-01-01", until="2025-06-30", pages=2, token="t", session=s,
                            pause=0, max_per_author=2)
    assert sorted(df["id"]) in (["golang/go#1", "golang/go#8"], ["golang/go#1", "golang/go#9"],
                                ["golang/go#8", "golang/go#9"])
    assert set(df["kind"]) <= {"issue", "pr"} and (df["n_words"] >= 50).all()
    assert (df["account_created"] < "2022").all() and (df["after_reading"] == "").all()
    assert funnel["search hits"] == 10 and funnel["kept"] == 2
    assert funnel["not a maintainer (association)"] == 1 and funnel["bot"] == 1
    assert funnel["agent footer / AI co-author"] == 2 and funnel["under 50 words"] == 1
    assert funnel["account created 2022 or later"] == 1 and funnel["account lookup failed"] == 1
    assert funnel["over per-author / per-repo cap"] == 1
    # 2 quarters x 2 kinds; page 2 not requested because page 1 came back short
    assert len(s.queries) == 4 and all(q.startswith("repo:golang/go is:") for q in s.queries)
    assert "created:2025-04-01..2025-06-30" in s.queries[2]
    assert "gopherbot" not in s.users and "bob" not in s.users  # only surviving candidates are looked up


def test_collect_needs_token(monkeypatch):
    monkeypatch.setattr(t8, "_token", lambda: None)
    try:
        t8.collect(repos=["golang/go"], token=None, session=FakeSession([]))
    except SystemExit as e:
        assert "GITHUB_TOKEN" in str(e)
    else:
        raise AssertionError("expected SystemExit")


def test_verdict():
    assert t8.verdict(299, 0) == "INCONCLUSIVE"
    assert t8.verdict(300, 9) == "PASS"    # exactly 3.0%
    assert t8.verdict(300, 10) == "FAIL"


class FakeScorer:
    meta = {"families": ["a"], "threshold": 0.5}

    def score_texts(self, texts, threshold=None):
        return [Score(0.9 if "seamless" in t else 0.1, "seamless" in t, 0.5, None, None, {"a": 1.0}) for t in texts]


def _df(n, n_flag):
    rows = []
    for i in range(n):
        rows.append({"id": f"rust-lang/rust#{i}", "repo": "rust-lang/rust" if i % 2 else "python/cpython",
                     "kind": "pr" if i % 3 else "issue", "author": f"u{i % 7}", "url": "u", "title": "t",
                     "body": ("seamless " if i < n_flag else "plain ") * 60,
                     "created_at": "2026-02-01T00:00:00Z" if i % 4 else "2025-02-01T00:00:00Z",
                     "n_words": 61 if i % 5 else 250, "after_reading": ""})
    return pd.DataFrame(rows)


def test_report_headline_and_after_reading():
    df = _df(320, 16)
    df.loc[0, "after_reading"] = "reads like an LLM summary"
    d = t8.score(df, FakeScorer())
    md = t8.report(d, 0.5, {"search hits": 900, "kept": 320})
    head = md.split("\n## ")[0]
    assert "**FAIL.** 16 of 320" in head and "5.00%" in head
    assert "| repo: python/cpython |" in md and "| year: 2025 |" in md and "| 200+ words |" in md
    assert "## How the sample was built" in md and "| search hits | 900 |" in md
    assert "## Flagged items (16)" in md
    after = md.split("## After reading")[1]
    assert "15 of 319 flagged" in after and "reads like an LLM summary" in after
    # an after-reading note never changes the verdict line
    assert "**FAIL.**" in md and "PASS" not in head


def test_report_pass_and_inconclusive():
    assert "**PASS.**" in t8.report(t8.score(_df(300, 3), FakeScorer()), 0.5)
    md = t8.report(t8.score(_df(100, 0), FakeScorer()), 0.5)
    assert "**INCONCLUSIVE.**" in md and "After reading" not in md


def test_run_from_csv(tmp_path, monkeypatch):
    import json

    import telltale.inference as inf

    monkeypatch.setattr(inf, "OnnxScorer", lambda d: FakeScorer())
    _df(310, 2).to_csv(tmp_path / "t8_collected.csv", index=False)
    (tmp_path / "t8_funnel.json").write_text(json.dumps({"kept": 310}))
    p = t8.run("unused", "x/y", out_dir=str(tmp_path / "out"), from_csv=str(tmp_path / "t8_collected.csv"))
    md = p.read_text()
    assert "**PASS.** 2 of 310" in md and "| kept | 310 |" in md
    assert (tmp_path / "out" / "t8_scored.csv").exists()
