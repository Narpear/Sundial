"""scripts/evaluation/compare_runs.py, evaluate_run.py and sundial/evaluation/scoring.py: outcomes, statistics and pairing on hand-made data with known answers."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from sundial.reward.direction import direction_reward

from sundial.evaluation import scoring as E


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / f"scripts/evaluation/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pair(dx, score=0.9):
    """An object 100 px wide at x 200-300 whose shadow centre sits dx px to the right of its centre."""
    return dict(obj_score=score, sh_score=score, obj_bbox=[200, 100, 299, 300], obj_centre=[250, 200],
                sh_centre=[250 + dx, 305], sh_area=500)


def row(target, pairs, prompt="p", seed=0, phrasing="light"):
    return dict(target=target, direction=target, pairs=pairs, pairs_flipped=None, prompt=prompt, seed=seed,
                phrasing=phrasing)


@pytest.mark.parametrize("target,pairs,expected", [
    ("left", [pair(80)], "correct"),        # shadow right -> light from the left
    ("right", [pair(80)], "wrong"),
    ("left", [pair(5)], "no_side"),         # offset 0.05 is inside the dead zone
    ("left", [pair(80, score=0.2)], "no_shadow"),
    ("left", [], "no_shadow"),
])
def test_outcomes(target, pairs, expected):
    r = E.score_rows([row(target, pairs)], dead_zone=0.1)[0]
    assert r["outcome"] == expected
    assert r["reward"] == direction_reward(pairs, target)["reward"]   # the training reward, unchanged


def test_mcnemar_exact():
    assert E.mcnemar_exact(0, 0) == 1.0
    assert E.mcnemar_exact(0, 6) == pytest.approx(2 / 64)
    assert E.mcnemar_exact(3, 3) == 1.0


def test_wilson_contains_the_rate():
    lo, hi = E.wilson(30, 100)
    assert lo < 0.3 < hi and 0.2 < lo and hi < 0.4


def test_paired_counts_wins_and_outcome_changes():
    a = E.score_rows([row("left", [pair(-80)], prompt=str(i)) for i in range(4)], 0.1)     # all wrong
    b = E.score_rows([row("left", [pair(80)], prompt=str(i)) for i in range(3)]
                     + [row("left", [pair(-80)], prompt="3")], 0.1)                          # 3 fixed
    p = E.paired(a, b)
    assert p["n_pairs"] == 4 and (p["win"], p["tie"], p["loss"]) == (3, 1, 0)
    assert p["side_only_second_correct"] == 3 and p["side_only_first_correct"] == 0
    assert p["outcome_changed"] == 0.75


def write_run(root, name, manifest, dx):
    d = root / name
    d.mkdir()
    (d / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in manifest))
    (d / "pairs.jsonl").write_text("".join(json.dumps(dict(image_id=m["image_id"], flipped=f, pairs=[pair(-dx if f else dx)]))
                                           + "\n" for m in manifest for f in (False, True)))


def row_of(k, **extra):
    return dict(image_id=f"i{k}", prompt=f"p{k}", seed=0, direction="left", phrasing="light", split="s", objects=["o"]) | extra


def test_end_to_end(tmp_path, monkeypatch):
    for name, dx in (("ref", -80), ("new", 80)):
        write_run(tmp_path, name, [row_of(k) for k in range(5)], dx)
    monkeypatch.setattr("sys.argv", ["x", "--runs", "ref", "new", "--results", str(tmp_path), "--out", str(tmp_path / "out")])
    script("compare_runs").main()
    s = json.loads((tmp_path / "out/summary.json").read_text())
    assert s["methods"]["ref"]["overall"]["wrong_rate"] == 1.0
    assert s["methods"]["new"]["overall"]["correct_rate"] == 1.0
    assert s["methods"]["new"]["mirror"]["rate"] == 1.0
    assert s["paired"]["new_vs_ref"]["win"] == 5 and (tmp_path / "out/report.md").exists()


def test_evaluate_one_run(tmp_path, monkeypatch):
    write_run(tmp_path, "r", [row_of(k) for k in range(3)], 80)
    monkeypatch.setattr("sys.argv", ["x", "--run", "r", "--results", str(tmp_path)])
    script("evaluate_run").main()
    assert len((tmp_path / "r/scores.csv").read_text().splitlines()) == 4
    assert json.loads((tmp_path / "r/summary.json").read_text())["overall"]["correct_rate"] == 1.0
    assert "Paired" not in (tmp_path / "r/report.md").read_text()


def test_missing_ssis_output_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="modal_ssis.py --run nope"):
        E.load_run("nope", tmp_path)


def test_pairs_on_the_original_prompt_when_the_direction_was_removed(tmp_path):
    write_run(tmp_path, "ref", [row_of(0, prompt="a cat, light from the left")], 80)
    write_run(tmp_path, "new", [row_of(0, prompt="a cat", prompt_original="a cat, light from the left")], 80)
    a, b = (E.score_rows(E.load_run(n, tmp_path), 0.1) for n in ("ref", "new"))
    assert E.paired(a, b)["n_pairs"] == 1 and b[0]["prompt_used"] == "a cat"


def test_committed_results_load():
    results = Path(__file__).resolve().parents[1] / "results"
    runs = [d.name for d in results.iterdir() if (d / "pairs.jsonl").exists()]
    assert {"val_sd35", "test_sd35", "test_sd35_lgtm"} <= set(runs)
    assert all(E.load_run(r, results) for r in runs)
