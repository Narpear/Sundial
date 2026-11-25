"""The build checks catch broken data, and the build script writes the expected files."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

from sundial.data.report import build_report, checks, render, write_report
from sundial.data.prompts import build_all

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def good():
    return build_all()


def failed(rows):
    return {c["name"] for c in checks(rows) if not c["passed"]}


def test_real_build_passes_every_check(good):
    assert failed(good) == set()


def test_duplicate_prompt_is_caught(good):
    rows = copy.deepcopy(good)
    rows[1]["prompt"] = rows[0]["prompt"]
    assert "no prompt appears twice" in failed(rows)


def test_held_out_value_in_training_is_caught(good):
    rows = copy.deepcopy(good)
    r = next(r for r in rows if r["split"] == "train" and r["n_objects"] == 1)
    r["objects"] = ["zebra"]
    assert "training uses no held-out value" in failed(rows)


def test_held_out_pair_in_training_is_caught(good):
    from sundial.data.prompts import HELD_PAIRS
    rows = copy.deepcopy(good)
    o, s = sorted(HELD_PAIRS)[0]
    r = next(r for r in rows if r["split"] == "train" and r["n_objects"] == 1)
    r["objects"], r["scene"] = [o], s
    assert "training uses no held-out object-scene pair" in failed(rows)


def test_wrong_direction_is_caught(good):
    rows = copy.deepcopy(good)
    r = next(r for r in rows if r["direction"] == "left")
    r["direction"] = "right"
    assert "the sentence says the stored direction" in failed(rows)


def test_imbalance_and_size_are_caught(good):
    rows = [r for r in good if not (r["block"] == "new_scene" and r["split"] == "test" and r["direction"] == "left")]
    f = failed(rows)
    assert "directional blocks are balanced" in f and "sizes are as designed" in f


def test_report_renders(good, tmp_path):
    R = build_report(good)
    write_report(R, tmp_path)
    md = (tmp_path / "report.md").read_text()
    assert "all pass" in md and "`ood_nodir`" in md
    assert json.loads((tmp_path / "report.json").read_text())["n_prompts"] == 4200
    assert render(R) == md


def test_build_script_writes_all_files_and_resets_the_folder(tmp_path):
    spec = importlib.util.spec_from_file_location("bp", ROOT / "scripts/data/build_prompts.py")
    bp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bp)
    out = tmp_path / "prompts"
    out.mkdir()
    (out / "stale.txt").write_text("old")
    bp.build(out)
    names = {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()}
    assert names == {"prompts.jsonl", "train.jsonl", "val.jsonl", "test.jsonl", "report.md", "report.json",
                     "flow_grpo/train_metadata.jsonl", "flow_grpo/test_metadata.jsonl"}
    count = lambda p: len((out / p).read_text().splitlines())  # noqa: E731
    assert (count("train.jsonl"), count("val.jsonl"), count("test.jsonl")) == (3000, 240, 960)
    assert (out / "flow_grpo/test_metadata.jsonl").read_text() == (out / "val.jsonl").read_text()