"""finalize.py: majority vote, team decisions, the per-person checks and the findings.

Fake labellers with known behaviour (perfect, noisy, left/right swapped) mean every number in the
report has a known right answer or direction."""
import json

import pytest

from sundial.labeling.finalize import decide, finalize, progress
from sundial.labeling.labelset import load_key
from sundial.labeling.store import LabelLog
from tests.conftest import simulate

PEOPLE = ("adithya", "aryaman", "prerana")


@pytest.mark.parametrize("labels,expected", [
    (["left", "left", "left"], ("left", "unanimous")),
    (["left", "left", "none"], ("left", "majority")),
    (["none", "unclear", "conflict"], ("other", "majority_other")),
    (["left", "unclear", "none"], ("other", "majority_other")),
    (["left", "right", "none"], (None, "needs_team_decision")),
    (["left", "right"], (None, "needs_team_decision")),
    ([], (None, "unlabelled")),
])
def test_decide(labels, expected):
    assert decide(labels) == expected


def test_team_decision_overrides():
    assert decide(["left", "left", "left"], "none") == ("none", "team_decision")


def run(label_set, tmp_path, **kw):
    return finalize(label_set[0], label_set[1], tmp_path / "final", **kw), tmp_path / "final"


def test_three_perfect_labellers(label_set, truth, tmp_path):
    for p in PEOPLE:
        simulate(label_set[1], p, truth)
    r, out = run(label_set, tmp_path)
    assert r["kappa"] == pytest.approx(1.0) and r["all_same_simple"] == 1.0
    assert r["decided_by"] == {"unanimous": 120}
    assert all(s["matches_others"] == 1 and s["repeats_same"] == s["n_repeats"] == 10 for s in r["person"].values())
    assert all(c["status"] == "PASS" for c in r["checks"])
    # the reported accuracy equals the drawn truth, computed independently here
    key = load_key(label_set[0])
    directed = [i for i, v in key.items() if v["kind"] == "original" and v["direction"]]
    expected = sum(truth[i] == key[i]["direction"] for i in directed) / len(directed)
    assert r["sd35"]["directed"]["share"] == pytest.approx(expected)
    assert r["sd35"]["n_overcast"] == 0  # v2 prompts have no overcast group
    rows = [json.loads(l) for l in (out / "final_labels.jsonl").read_text().splitlines()]
    assert len(rows) == 120 and all(x["final_label"] == truth[x["label_id"]] for x in rows)


def test_a_left_right_swap_is_caught(label_set, truth, tmp_path):
    simulate(label_set[1], "adithya", truth)
    simulate(label_set[1], "aryaman", truth)
    simulate(label_set[1], "prerana", truth, swap=True)
    r, _ = run(label_set, tmp_path)
    assert r["person"]["prerana"]["matches_others"] < 0.6
    assert r["person"]["prerana"]["repeats_same"] == 10  # consistent, just wrong: repeats cannot see it
    status = {c["check"]: c["status"] for c in r["checks"]}
    assert status["prerana matches the other two (where they agree)"] == "FAIL"
    assert status["adithya matches the other two (where they agree)"] == "PASS"
    assert "needs_team_decision" not in r["decided_by"]  # the majority outvotes the swap


def test_noise_lowers_agreement_and_creates_team_decisions(label_set, truth, tmp_path):
    for p in PEOPLE:
        simulate(label_set[1], p, truth, noise=0.35, seed=3)
    r, out = run(label_set, tmp_path)
    assert 0 < r["kappa"] < 0.9
    todo = json.loads((out / "to_adjudicate.json").read_text())
    assert todo and len(todo) == r["decided_by"]["needs_team_decision"]
    log = LabelLog(label_set[1] / "adjudication.jsonl")
    for d in todo:
        log.label(d["image_id"], truth[d["image_id"]])
    r2, out2 = run(label_set, tmp_path)
    assert "needs_team_decision" not in r2["decided_by"] and r2["decided_by"]["team_decision"] == len(todo)
    assert json.loads((out2 / "to_adjudicate.json").read_text()) == []


def test_unfinished_labelling(label_set, truth, tmp_path):
    simulate(label_set[1], "adithya", truth)
    simulate(label_set[1], "aryaman", truth, only=set(sorted(truth)[:100]))
    with pytest.raises(ValueError, match="not everyone has finished"):
        run(label_set, tmp_path)
    r, _ = run(label_set, tmp_path, allow_incomplete=True)
    assert r["unfinished"] == {"aryaman": "100/130"}
    assert "Preview only" in (tmp_path / "final" / "report.md").read_text()
    with pytest.raises(ValueError, match="no labels yet"):
        run(label_set, tmp_path, people=list(PEOPLE))


def test_needs_two_people(label_set, truth, tmp_path):
    simulate(label_set[1], "adithya", truth)
    with pytest.raises(ValueError, match="at least 2"):
        run(label_set, tmp_path)


def test_rerun_resets_outputs_and_never_touches_labels(label_set, truth, tmp_path):
    for p in PEOPLE:
        simulate(label_set[1], p, truth)
    before = {f.name: f.read_bytes() for f in label_set[1].iterdir()}
    _, out = run(label_set, tmp_path)
    (out / "stale.txt").write_text("old")
    run(label_set, tmp_path)
    assert not (out / "stale.txt").exists()
    assert {f.name: f.read_bytes() for f in label_set[1].iterdir()} == before


def test_report_reads_plainly(label_set, truth, tmp_path):
    for p, n in zip(PEOPLE, (0.0, 0.1, 0.1)):
        simulate(label_set[1], p, truth, noise=n)
    _, out = run(label_set, tmp_path)
    text = (out / "report.md").read_text()
    for s in ("## Summary", "## How to read this", "## 1. Do we agree?", "## 2. Checks", "## 3. Each person",
              "## 4. Final labels", "## 5. What this says about the images", "adithya & aryaman", "Likely between"):
        assert s in text, s


def test_progress(label_set, truth):
    simulate(label_set[1], "adithya", truth, only=set(sorted(truth)[:50]))
    p = progress(*label_set)["adithya"]
    assert p["done"] == 50 and p["total"] == 130 and p["median_sec"] == 2.0