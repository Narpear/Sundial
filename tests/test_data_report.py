"""data_report.py and scripts/build_prompts.py. Each check is shown to pass on the real data and to
FAIL on deliberately broken data: a check that cannot fail protects nothing."""
import copy
import json
import sys
from pathlib import Path

from sundial.data_report import build_report, checks, n_words, split_table, write_report

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_prompts import build  # noqa: E402


def result(rows, name_start):
    return next(c for c in checks(rows) if c["check"].startswith(name_start))["passed"]


def test_all_checks_pass_on_the_real_data(rows):
    assert all(c["passed"] for c in checks(rows))


def test_check_catches_a_wrong_stored_direction(rows):
    rows = copy.deepcopy(rows)
    next(r for r in rows if r["direction"] == "left")["direction"] = "right"
    assert not result(rows, "Every prompt's sentence")


def test_check_catches_imbalance(rows):
    rows = [r for r in rows if not (r["split"] == "train" and r["direction"] == "left" and r["scene"] == "on a dirt road")]
    assert not result(rows, "Light from the left and from the right")


def test_check_catches_a_new_object_in_training(rows):
    rows = copy.deepcopy(rows)
    next(r for r in rows if r["split"] == "train")["objects"] = ["cat"]
    assert not result(rows, "Nothing from the test_new")


def test_check_catches_duplicates(rows):
    rows = copy.deepcopy(rows) + [dict(rows[0])]
    assert not result(rows, "No prompt appears twice") and not result(rows, "Every prompt has its own id")


def test_check_catches_long_prompts(rows):
    rows = copy.deepcopy(rows)
    rows[0]["prompt"] += " very" * 60
    assert not result(rows, "Every prompt is at most")


def test_check_catches_missing_training_combinations(rows):
    rows = [r for r in rows if r["id"] != "train-00000"]
    assert not result(rows, "Training uses every object")


def test_word_count():
    assert n_words("a photo of a car, sunlight coming from the left") == 10


def test_split_table(rows):
    t = {s["split"]: s for s in split_table(rows)}
    assert t["train"] == {"split": "train", "what": t["train"]["what"], "prompts": 2304, "left": 1152,
                          "right": 1152, "no_direction": 0}
    assert t["control_overcast"]["no_direction"] == 144


def test_report_contents(rows, tmp_path):
    rep = build_report(rows, rows[:10], {"direction_dropout": 0.0, "n_test": 96})
    assert rep["all_checks_pass"] and rep["objects"]["times_each_in_train"] == [96]
    assert len(rep["examples"]) == 20  # one per wording
    write_report(rep, tmp_path / "r.md", tmp_path / "r.json")
    text = (tmp_path / "r.md").read_text()
    for s in ("## 1. The splits", "## 2. One example per wording", "## 3. What varies",
              "## 4. What the training run reads", "## 5. Checks", "All checks pass"):
        assert s in text
    assert json.loads((tmp_path / "r.json").read_text())["n_prompts"] == len(rows)


# ---- the build script

def test_build_resets_and_writes_everything(tmp_path):
    out = tmp_path / "prompts"
    out.mkdir()
    (out / "stale.txt").write_text("old")
    build(out)
    assert not (out / "stale.txt").exists()
    for f in ("prompts.jsonl", "report.md", "report.json", "flow_grpo/train_metadata.jsonl",
              "flow_grpo/test_metadata.jsonl", "flow_grpo/composition.json"):
        assert (out / f).exists(), f


def test_build_is_byte_identical_twice(tmp_path):
    build(tmp_path / "a")
    build(tmp_path / "b")
    for f in ("prompts.jsonl", "flow_grpo/train_metadata.jsonl", "flow_grpo/test_metadata.jsonl"):
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes()


def test_training_files(tmp_path):
    build(tmp_path / "p")
    lines = lambda f: [json.loads(l) for l in (tmp_path / "p/flow_grpo" / f).read_text().splitlines()]
    assert len(lines("train_metadata.jsonl")) == 2304 and len(lines("test_metadata.jsonl")) == 96
    build(tmp_path / "d", dropout=0.25)
    train = [json.loads(l) for l in (tmp_path / "d/flow_grpo/train_metadata.jsonl").read_text().splitlines()]
    assert len(train) == 3072 and sum(r["direction"] is None for r in train) == 768  # 768 / 3072 = 25%
