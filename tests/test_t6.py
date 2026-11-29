import pandas as pd

from telltale.eval import t6
from telltale.inference import Score


class FakeResp:
    def __init__(self, items, code=200):
        self.status_code, self._items, self.text = code, items, ""

    def json(self):
        return {"items": self._items}


def _item(repo, n, title, body, login="someone", pr=True):
    it = {"repository_url": f"https://api.github.com/repos/{repo}", "number": n, "title": title, "body": body,
          "user": {"login": login}, "created_at": "2025-06-01T00:00:00Z",
          "html_url": f"https://github.com/{repo}/pull/{n}"}
    if pr:
        it["pull_request"] = {}
    return it


class FakeSession:
    def __init__(self):
        self.queries = []

    def get(self, url, params, headers, timeout):
        q = params["q"]
        self.queries.append(q)
        if "copilot" in q:
            return FakeResp([
                _item("a/one", 1, "Add retry logic to fetcher", "This PR adds robust retry logic with exponential "
                      "backoff.\n\n💡 You can make Copilot smarter by setting up custom instructions"),
                _item("a/one", 2, "Second from same repo", "should be capped by per-repo limit of one item here"),
                _item("python/cpython", 3, "Training repo", "must be dropped because it is a training repo"),
                _item("b/two", 4, "[WIP] Fix thing", "Thanks for assigning this issue to me. I'm starting"),
            ])
        return FakeResp([_item("servo/servo", 9, "Fix layout", "Fixes a layout bug in flex items I hit today.",
                               login="dependabot[bot]"),
                         _item("servo/servo", 10, "Fix layout of tables", "The table code was off by one; this fixes it.")])


def test_strip_signatures():
    b, n = t6.strip_signatures("Real text.\n\n🤖 Generated with [Claude Code](https://claude.ai/code)\n\n"
                               "Co-Authored-By: Claude <noreply@anthropic.com>")
    assert b == "Real text." and n == 2


def test_collect_filters_and_caps():
    s = FakeSession()
    srcs = [t6.Source("copilot-agent", 1, "is:pr author:app/copilot-swe-agent", 5, "x"),
            t6.Source("servo-pr", 0, "is:pr repo:servo/servo", 5, "y")]
    df = t6.collect(sources=srcs, token="t", session=s, pause=0)
    assert set(df["id"]) == {"a/one#1", "servo/servo#10"}
    assert "Copilot smarter" not in df.loc[df["id"] == "a/one#1", "body"].iloc[0]
    assert all("-repo:python/cpython" in q and "created:>=2025-01-01" in q for q in s.queries)


class FakeScorer:
    meta = {"families": ["a", "b"], "threshold": 0.5}

    def score_texts(self, texts, threshold=None):
        out = []
        for t in texts:
            p = 0.9 if "robust" in t or "seamless" in t else 0.1
            out.append(Score(p, p >= 0.5, 0.5, None, None, {"a": 0.7, "b": 0.3}))
        return out


def test_score_metrics_and_report():
    df = pd.DataFrame([
        {"id": "x#1", "source": "s1", "label": 1, "repo": "x", "kind": "pr", "url": "u", "title": "t",
         "body": "robust " * 60, "n_words": 61, "verdict": "slop"},
        {"id": "x#2", "source": "s1", "label": 1, "repo": "x", "kind": "pr", "url": "u", "title": "t",
         "body": "plain", "n_words": 2, "verdict": "slop"},
        {"id": "y#1", "source": "s2", "label": 0, "repo": "y", "kind": "issue", "url": "u", "title": "t",
         "body": "seamless words", "n_words": 3, "verdict": "human"},
        {"id": "y#2", "source": "s2", "label": 0, "repo": "y", "kind": "issue", "url": "u", "title": "t",
         "body": "ok", "n_words": 2, "verdict": "unsure"},
    ])
    d = t6.score(df, FakeScorer())
    m = t6.metrics(d)
    assert (m["n"], m["tp"], m["fp"], m["fn"]) == (3, 1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    md = t6.report(d, 0.5)
    assert "False positives (human, flagged) (1)" in md and "y#1" in md and "y#2" not in md.split("## False")[1]
