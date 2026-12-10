"""The reward-vs-labels evaluation on a small made-up set."""
import json

import pytest

from sundial.evaluation.reward_vs_labels import OUTPUT_FILES, evaluate, ranks, spearman, vote_score, write


def test_vote_score():
    assert vote_score(["right", "right", "right"]) == 1
    assert vote_score(["left", "none", "unclear"]) == pytest.approx(-1 / 3)
    assert vote_score([]) == 0


def test_ranks_share_ties_and_spearman():
    assert ranks([3, 1, 1, 2]) == [3, 0.5, 0.5, 2]
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1)
    assert spearman([1, 1], [1, 2]) is None  # no variation


def _pair(dx):
    return {"obj_score": 0.9, "sh_score": 0.9, "obj_bbox": [80, 50, 119, 150], "obj_centre": [100, 100],
            "sh_centre": [100 + dx, 160], "sh_area": 500}


def make_files(tmp_path):
    # (id, votes, direction, expects_shadow, shadow dx in pixels or None)
    spec = [("a", ["left"] * 3, "left", True, 40),          # light left -> shadow right: agrees
            ("b", ["right"] * 3, "right", True, -40),       # agrees
            ("c", ["left"] * 3, "left", True, None),        # SSIS finds nothing: a miss
            ("d", ["left", "left", "none"], "left", True, 20),
            ("e", ["none"] * 3, None, False, 2),            # no direction, blob under the object
            ("f", ["none"] * 3, None, False, None)]
    pairs, finals = [], []
    for i, votes, d, sh, dx in spec:
        pairs.append({"image_id": i, "flipped": False, "pairs": [] if dx is None else [_pair(dx)]})
        pairs.append({"image_id": i, "flipped": True, "pairs": [] if dx is None else [_pair(-dx)]})
        labels = dict(zip(("p1", "p2", "p3"), votes))
        final = max(set(votes), key=votes.count)
        finals.append({"label_id": f"label-{i}", "source_image_id": i, "labels": labels, "final_label": final, "direction": d,
                       "split": "val", "expects_shadow": sh})
    pp, fp = tmp_path / "pairs.jsonl", tmp_path / "final_labels.jsonl"
    pp.write_text("".join(json.dumps(r) + "\n" for r in pairs))
    fp.write_text("".join(json.dumps(r) + "\n" for r in finals))
    return pp, fp


def test_evaluate_counts(tmp_path):
    R = evaluate(*make_files(tmp_path))
    c1, c2 = R["checks"]
    assert c1["value"] == pytest.approx(2 / 3) and c1["status"] == "FAIL"   # a, b agree; c is a miss
    assert "no shadow in 1" in c1["detail"]
    assert c2["value"] > 0.6 and c2["status"] == "PASS"
    assert R["n_images"] == 6 and R["n_directed"] == 4
    assert R["mirror"]["flips"] == R["mirror"]["n"] == 4
    assert R["detection"] == {"we_saw_side": 4, "shadow_found_when_we_saw_side": 3, "we_saw_no_side": 2,
                              "no_shadow_found_when_we_saw_none": 1}
    assert R["r_dir_by_final_label"]["follows the prompt"]["n"] == 3
    assert not R["passed"]


def test_missing_ssis_output_is_an_error(tmp_path):
    pp, fp = make_files(tmp_path)
    pp.write_text(pp.read_text().split("\n", 2)[2])  # drop image "a"
    with pytest.raises(ValueError, match="no SSIS output"):
        evaluate(pp, fp)


def test_write_never_touches_other_files(tmp_path):
    pp, fp = make_files(tmp_path)
    R = evaluate(pp, fp)
    out = tmp_path  # same folder as the inputs and someone else's files
    (out / "report.md").write_text("someone else's report")
    (out / "direction_reward_report.md").write_text("old version of ours")
    write(R, out)
    assert (out / "report.md").read_text() == "someone else's report"
    assert pp.exists() and fp.exists()
    assert "DOES NOT PASS" in (out / "direction_reward_report.md").read_text()
    assert {p.name for p in out.iterdir()} == {"pairs.jsonl", "final_labels.jsonl", "report.md", *OUTPUT_FILES}