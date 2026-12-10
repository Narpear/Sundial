"""R_pref's scaling and text (standard library); the PickScore model itself needs torch and is not run here."""
import math

import pytest

from sundial.reward.preference import fit_norm, load_norm, r_pref, save_norm, scoring_text


def test_text_names_objects_and_scene_without_lighting():
    assert scoring_text(["bench"], "in a grassy field") == "a photo of a bench in a grassy field"
    assert scoring_text(["apple", "umbrella"], "on a desk") == "a photo of an apple and an umbrella on a desk"
    assert scoring_text(["cat", "dog", "bus"]) == "a photo of a cat, a dog and a bus"
    with pytest.raises(ValueError):
        scoring_text([])


def test_sd_is_pooled_within_prompts_when_there_are_seeds():
    # prompts differ a lot (10 vs 20) but each varies by +-1 across its seeds: sd must be ~1, not ~5
    n = fit_norm({"p1": [9.0, 11.0], "p2": [19.0, 21.0]})
    assert n["kind"] == "within_prompt"
    assert n["sd"] == pytest.approx(math.sqrt(2))   # (1 + 1 + 1 + 1) / (1 + 1) degrees of freedom
    assert n["mean"] == pytest.approx(15.0)


def test_one_seed_per_prompt_falls_back_to_overall_sd():
    n = fit_norm({"p1": [10.0], "p2": [20.0]})
    assert n["kind"] == "overall" and n["sd"] == pytest.approx(math.sqrt(50))


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        fit_norm({"p1": [1.0]})
    with pytest.raises(ValueError):
        fit_norm({"p1": [2.0, 2.0]})


def test_r_pref_clip_defaults_and_legacy():
    norm = {"mean": 20.0, "sd": 0.5}
    assert r_pref(20.0, norm) == 0.0
    assert r_pref(17.5, norm) == -3.0        # z = -5 -> -3
    assert r_pref(21.0, norm) == 0.5         # z = +2 -> 0.5
    assert r_pref(19.75, norm) == -0.5       # inside the clip: z itself
    assert r_pref(17.5, norm, -1.0, 1.0) == -1.0 and r_pref(21.0, norm, -1.0, 1.0) == 1.0


def test_norm_records_its_source():
    n = fit_norm({"p1": [1.0, 2.0]}, source={"run": "train_sd35", "models": ["SD3.5-Medium (untuned)"]})
    assert n["source"]["run"] == "train_sd35" and n["n_images"] == 2 and n["n_prompts"] == 1


def test_norm_round_trip(tmp_path):
    n = fit_norm({"p1": [1.0, 2.0], "p2": [3.0, 5.0]})
    save_norm(n, tmp_path / "norm.json")
    assert load_norm(tmp_path / "norm.json") == n
    with pytest.raises(FileNotFoundError):
        load_norm(tmp_path / "missing.json")
