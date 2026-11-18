"""Scoring the verifier against human labels: the split, the metrics, and the whole run on fake data."""
from __future__ import annotations

import json
import math

import pytest

from sundial.verifier import evaluate as E

W = 512


def fake_final(n_per=8):
    rows = []
    for split in ("train", "control_overcast"):
        for label in ("left", "right", "none", "unclear"):
            for i in range(n_per):
                rows.append(dict(label_id=f"{split[:3]}-{label}-{i}", split=split, final_label=label,
                                 direction=None))
    return rows


def pairs_for(label, flipped=False):
    """A record whose geometry says `label` (shadow on the opposite side), or nothing for other."""
    if label not in ("left", "right"):
        return []
    side = label if not flipped else E.SWAP[label]
    sx = 400 if side == "left" else 100           # light from the left -> shadow to the right
    return [dict(obj_score=0.9, sh_score=0.9, obj_area=0.02, sh_area=0.01, obj_bbox=[230, 200, 270, 400],
                 obj_centre=[250, 300], contact=[250, 400], sh_centre=[sx, 405], sh_bbox=[sx - 30, 400, sx + 30, 410])]


def write_fake(tmp_path, rows, verifier=None):
    verifier = verifier or {}
    final = tmp_path / "final.jsonl"
    final.write_text("".join(json.dumps(r) + "\n" for r in rows))
    pairs = tmp_path / "pairs.jsonl"
    with open(pairs, "w") as f:
        for r in rows:
            v = verifier.get(r["label_id"], r["final_label"])
            for flipped in (False, True):
                f.write(json.dumps(dict(image_id=r["label_id"], flipped=flipped, hw=[W, W], n_instances=2,
                                        pairs=pairs_for(v, flipped))) + "\n")
    return final, pairs


def test_split_is_stratified_disjoint_and_stable():
    rows = [dict(r, human=E.three_way(r["final_label"])) for r in fake_final()]
    a, b = E.split_halves(rows, seed=0)
    assert len(a) == len(b) == len(rows) // 2
    assert not {r["label_id"] for r in a} & {r["label_id"] for r in b}
    for key in {(r["split"], r["human"]) for r in rows}:
        na = sum((r["split"], r["human"]) == key for r in a)
        nb = sum((r["split"], r["human"]) == key for r in b)
        assert abs(na - nb) <= 1
    assert [r["label_id"] for r in E.split_halves(rows, 0)[0]] == [r["label_id"] for r in a]
    assert [r["label_id"] for r in E.split_halves(rows, 1)[0]] != [r["label_id"] for r in a]


def test_metrics_count_a_call_on_other_as_wrong():
    human = ["left", "right", "other", "other", "left"]
    pred = ["left", "right", "left", "other", "other"]
    m = E.metrics(human, pred)
    assert m["n_calls"] == 3 and m["n_correct"] == 2
    assert m["lr_acc"] == pytest.approx(2 / 3)       # strict: the call on "other" is wrong
    assert m["lr_acc_both"] == 1.0                  # lenient: both gave a side
    assert m["other_rate"] == pytest.approx(2 / 5)
    assert m["coverage"] == pytest.approx(2 / 3)
    assert m["confusion"]["other"]["left"] == 1


def test_perfect_verifier_passes(tmp_path):
    final, pairs = write_fake(tmp_path, fake_final())
    R = E.evaluate(final, pairs, stability_seeds=[])
    assert R["test"]["kappa"] == pytest.approx(1.0)
    assert R["test"]["lr_acc"] == 1.0
    assert R["mirror"]["rate"] == 1.0
    assert R["decision"]["proceed"]
    assert R["overcast"]["verifier_lr"] == R["overcast"]["human_lr"] == 16


def test_swapped_verifier_fails_and_shows_in_the_bias_check(tmp_path):
    rows = fake_final()
    swapped = {r["label_id"]: E.SWAP[r["final_label"]] for r in rows if r["final_label"] in ("left", "right")}
    final, pairs = write_fake(tmp_path, rows, swapped)
    R = E.evaluate(final, pairs, stability_seeds=[])
    assert R["test"]["lr_acc"] == 0.0
    assert not R["decision"]["proceed"]
    assert R["side"]["left"]["called_opposite"] == 1.0
    assert R["n_wrong_side"] == 32


def test_verifier_that_fires_on_every_other_image_fails_on_accuracy(tmp_path):
    rows = fake_final()
    fires = {r["label_id"]: "left" for r in rows if r["final_label"] in ("none", "unclear")}
    final, pairs = write_fake(tmp_path, rows, fires)
    R = E.evaluate(final, pairs, stability_seeds=[])
    assert R["test"]["lr_acc_both"] == 1.0          # never the wrong side...
    assert R["test"]["lr_acc"] == pytest.approx(0.5)  # ...but half its calls are on "other" images
    assert not R["decision"]["acc_ok"]
    assert R["n_call_on_other"] == 32


def test_missing_ssis_output_is_an_error(tmp_path):
    rows = fake_final()
    final, pairs = write_fake(tmp_path, rows)
    pairs.write_text("".join(l + "\n" for l in pairs.read_text().splitlines()[2:]))
    with pytest.raises(ValueError, match="no SSIS output"):
        E.evaluate(final, pairs, stability_seeds=[])


def test_report_renders(tmp_path):
    final, pairs = write_fake(tmp_path, fake_final())
    R = E.evaluate(final, pairs, stability_seeds=[1])
    E.write(R, tmp_path / "out", "fake")
    md = (tmp_path / "out" / "report.md").read_text()
    assert "Decision: PROCEED" in md and "nan" not in md.lower()
    assert len((tmp_path / "out" / "predictions.jsonl").read_text().splitlines()) == 64
    assert not math.isnan(json.loads((tmp_path / "out" / "report.json").read_text())["test"]["kappa"])
