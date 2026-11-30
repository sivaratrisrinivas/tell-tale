import pandas as pd
import pytest

from telltale.data import recent

WORDS = ("The layout code computes the inline size before the floats are placed, so a float that arrives late "
         "pushes the line box and the text overlaps it. I moved the float placement first and added a reftest "
         "that covers both writing modes.")


class FakeResp:
    def __init__(self, data, code=200):
        self.status_code, self._data, self.text = code, data, ""

    def json(self):
        return self._data


def _hit(repo, n, login="alice", body=WORDS, created="2025-02-01T00:00:00Z", pr=True):
    it = {"repository_url": f"https://api.github.com/repos/{repo}", "number": n, "title": f"Fix layout {n}",
          "body": body, "user": {"login": login}, "created_at": created, "labels": [{"name": "A-layout"}]}
    if pr:
        it["pull_request"] = {}
    return it


class FakeSession:
    def __init__(self, hits):
        self.hits, self.queries = hits, []

    def get(self, url, params, headers, timeout):
        q = params["q"]
        self.queries.append(q)
        kind = "pr" if "is:pr" in q else "issue"
        if "created:2025-01-01" in q and params["page"] == 1:
            return FakeResp({"items": [h for h in self.hits if ("pull_request" in h) == (kind == "pr")]})
        return FakeResp({"items": []})


@pytest.fixture
def cfg(tmp_path):
    p = tmp_path / "recent.yaml"
    p.write_text("""until: "2025-03-31"
min_body_words: 30
max_per_repo: 100
max_per_author: 3
pages: 2
splits: {train: 0.8, val: 0.1, recent_test: 0.1}
seed: 1
sources:
  - {name: servo, query: "repo:servo/servo", since: "2025-01-01"}
""")
    return str(p)


def test_collect_filters_leaks_dupes_and_caps(cfg):
    hits = [_hit("servo/servo", i, body=WORDS + f" Case {i}: {'x' * i} {i * 7} {i * 13} unique tail {i}.")
            for i in range(1, 5)]                                                   # alice: 4, capped to 3
    hits += [_hit("servo/servo", 10, login="bob", body=WORDS.replace("float", "table") + " Extra details here.")]
    hits += [_hit("servo/servo", 11, login="carl", body=WORDS + " " + WORDS)]       # near-dup of the base text
    hits += [_hit("servo/servo", 20, login="dependabot[bot]", body=WORDS + " bump")]  # bot
    hits += [_hit("servo/servo", 21, login="dan", body=WORDS + "\n\nGenerated with [Claude Code](https://claude.ai/code)")]
    hits += [_hit("servo/servo", 22, login="erin", body="Too short.")]                # under 30 words
    hits += [_hit("servo/servo", 23, login="fay", body=WORDS + " old one", created="2024-12-31T00:00:00Z")]
    hits += [_hit("servo/servo", 24, login="gus", body=WORDS.replace("layout", "paint") + " T6 item.")]
    hits += [_hit("python/cpython", 25, login="hal", body=WORDS + " wrong repo")]     # training repo
    s = FakeSession(hits)
    df = recent.collect(cfg, token="t", session=s, pause=0, exclude={"servo/servo#24"}, out=None)
    ids = set(df["id"])
    assert "servo/servo#24" not in ids and "python/cpython#25" not in ids
    assert not ids & {"servo/servo#20", "servo/servo#21", "servo/servo#22", "servo/servo#23"}
    assert (df["author"] == "alice").sum() == 3 and "servo/servo#10" in ids
    assert set(df["split"]) <= {"train", "val", "recent_test"} and (df["source"] == "servo").all()
    assert all(q.startswith("repo:servo/servo is:") for q in s.queries)


def test_leak_ids_reads_t6_and_t8(tmp_path):
    (tmp_path / "t6.csv").write_text("id,label\nservo/servo#1,0\n")
    (tmp_path / "t8.csv").write_text("id,repo\ngolang/go#5,golang/go\n")
    assert recent.leak_ids(str(tmp_path / "t6*.csv"), str(tmp_path / "t8.csv")) == {"servo/servo#1", "golang/go#5"}


def test_shipped_t6_csv_ids_are_excluded_by_default():
    ids = recent.leak_ids()
    assert any(i.startswith("servo/servo#") for i in ids)


def _human():
    return pd.DataFrame({"id": ["a#1", "a#2", "a#3"], "split": ["train", "val", "test"], "title": ["T"] * 3,
                         "body": ["x y z"] * 3, "repo": ["a"] * 3, "kind": ["pr"] * 3})


def test_build_table_adds_recent_with_mirrors_and_guards():
    from telltale.train.dataset import build_table, guard_no_test_leak

    rec = pd.DataFrame({"id": ["s#1", "s#2", "s#3"], "split": ["train", "val", "recent_test"], "title": ["R"] * 3,
                        "body": ["new text"] * 3, "repo": ["s"] * 3, "kind": ["issue"] * 3, "source": ["servo"] * 3})
    mir = pd.DataFrame({"source_id": ["s#1", "s#3"], "title": ["M"] * 2, "body": ["m"] * 2, "repo": ["s"] * 2,
                        "kind": ["issue"] * 2, "family": ["qwen"] * 2, "reject": [None, None]})
    t = build_table(_human(), mir, ["qwen"], recent=rec)
    guard_no_test_leak(t)
    r = t[t["origin"].str.startswith("recent")]
    assert sorted(zip(r["source_id"], r["split"], r["label"])) == [
        ("s#1", "train", 0), ("s#1", "train", 1), ("s#2", "val", 0), ("s#3", "recent_test", 0),
        ("s#3", "recent_test", 1)]
    assert set(t.loc[t["split"] == "test", "source_id"]) == {"a#3"}   # T1 unchanged
    with pytest.raises(AssertionError):
        build_table(_human(), mir, ["qwen"], recent=rec.assign(id=["a#1", "s#2", "s#3"]))


def test_mined_ids_only_from_mirrored_rounds(tmp_path):
    from telltale.train.hard_negatives import all_mined_ids

    (tmp_path / "round1_ids.csv").write_text("id,p_machine\nx#1,0.9\n")
    (tmp_path / "round2_ids.csv").write_text("id,p_machine\nx#2,0.9\n")
    assert all_mined_ids(tmp_path) == {"x#1", "x#2"}
    assert all_mined_ids(tmp_path, rounds={1}) == {"x#1"}


def test_evaluate_reports_recent_rows():
    from telltale.eval.report import evaluate, to_markdown
    from telltale.inference import Score

    class Scorer:
        meta = {"families": ["qwen"], "threshold": 0.5}

        def score_texts(self, texts, threshold=None):
            return [Score(0.9 if "machine" in t else 0.1, "machine" in t, 0.5, None, None, {"qwen": 1.0})
                    for t in texts]

    rows = []
    for split in ("test", "recent_test"):
        for i in range(10):
            rows.append({"text": "human words" if i < 9 or split == "test" else "machine flagged human", "label": 0,
                         "family": -1, "family_name": "", "split": split, "source_id": f"{split}{i}", "repo": "r",
                         "kind": "pr", "n_words": 60, "origin": "human"})
            rows.append({"text": "machine words", "label": 1, "family": 0, "family_name": "qwen", "split": split,
                         "source_id": f"{split}{i}", "repo": "r", "kind": "pr", "n_words": 60, "origin": "mirror"})
    res = evaluate(Scorer(), pd.DataFrame(rows), ["qwen"])
    assert res["sets"]["T1"]["fpr"] == 0 and res["sets"]["T1r"] == {"fpr": 0.1, "n": 10}
    assert res["sets"]["T2r"]["tpr"] == 1.0
    md = to_markdown(res)
    assert "| T1r | recent human, no-AI-policy projects: FPR | 10.00% | 10 |" in md and "| T2r |" in md
