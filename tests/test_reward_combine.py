"""The gate, the weights and the config checks; the full reward from pairs."""
import warnings

import pytest

from sundial.reward.combine import combine, reward
from sundial.reward.config import RewardConfig, check_ordering, expected_ordering
from sundial.reward.direction import NO_SHADOW

CFG = RewardConfig(alpha=0.8, beta=0.5, gamma=0.1, cons_mode="v2")   # v2 tests; v3 below


def pairs(*ad):
    return [{"obj_score": 0.9, "sh_score": 0.9, "obj_bbox": [-50, 0, 49, 100], "obj_centre": [0.0, 50],
             "sh_centre": [100 * d, 110], "sh_area": a} for a, d in ad]


def test_empty_pairs_take_the_gate_path():
    norm = {"mean": 20.0, "sd": 1.0}
    r = reward([], "left", pickscore=19.0, norm=norm, cfg=CFG)          # z = -1
    assert not r["shadow_found"]
    assert r["reward"] == pytest.approx(NO_SHADOW + CFG.gamma * -1.0)  # -1 + gamma * R_pref
    assert r["terms"]["cons"] == 0.0


def test_weighted_sum_when_a_shadow_is_found():
    r = combine(True, r_dir=0.6, r_cons=1.0, r_pref=0.5, cfg=CFG)
    assert r["terms"] == pytest.approx({"dir": 0.48, "cons": 0.5, "pref": 0.05})
    assert r["reward"] == pytest.approx(1.03)


def test_no_side_prompt_gets_only_consistency_and_quality():
    assert combine(True, r_dir=None, r_cons=0.8, r_pref=None, cfg=CFG)["reward"] == pytest.approx(0.4)


def test_full_reward_from_pairs_v2_and_legacy():
    agree, clash = pairs((100, 0.8), (100, 0.6)), pairs((100, 0.8), (100, -0.8))
    assert reward(agree, "left", cfg=CFG)["reward"] > reward(clash, "left", cfg=CFG)["reward"]
    one = pairs((100, 0.8))                                            # light from the left: correct
    assert reward(one, "left", cfg=CFG)["r_cons"] == 0.0
    legacy = RewardConfig.legacy(alpha=0.8, beta=0.5, gamma=0.1)
    assert reward(one, "left", cfg=legacy)["r_cons"] == 1.0


def test_r_pref_clip_is_penalty_heavy():
    norm = {"mean": 0.0, "sd": 1.0}
    assert reward(pairs((100, 0.8)), "left", pickscore=-5.0, norm=norm, cfg=CFG)["r_pref"] == -3.0
    assert reward(pairs((100, 0.8)), "left", pickscore=2.0, norm=norm, cfg=CFG)["r_pref"] == 0.5
    legacy = RewardConfig.legacy(alpha=0.8)
    assert reward(pairs((100, 0.8)), "left", pickscore=-5.0, norm=norm, cfg=legacy)["r_pref"] == -1.0


def test_alpha_of_one_or_more_warns_and_breaks_the_ordering():
    with pytest.warns(UserWarning, match="alpha"):
        cfg = RewardConfig(alpha=1.0)
    ok, text = check_ordering(cfg)
    assert not ok and "wrong -1.00" in text and "none -1.00" in text
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        good = RewardConfig(alpha=0.8)
    assert check_ordering(good)[0]
    o = expected_ordering(good)
    assert o["correct"] > o["soft"] > o["wrong"] > o["none"]


def test_bad_config_raises():
    with pytest.raises(ValueError):
        RewardConfig(cons_mode="v9", warn=False)
    with pytest.raises(ValueError):
        RewardConfig(pref_clip_low=0.5, pref_clip_high=1.0, warn=False)


# ------------------------------------------------------------------ R_cons v3 (the default)
V3 = RewardConfig(alpha=0.8, beta=0.5, gamma=0.1)


def test_v3_is_the_default():
    assert RewardConfig(warn=False).cons_mode == "v3"


def test_v3_one_object_prompt_has_no_cons_term():
    r = reward(pairs((100, 0.8), (100, -0.8)), "left", cfg=V3, n_objects=1)   # clash, but one object asked
    assert r["r_cons"] == 1.0 and r["terms"]["cons"] == 0.0


def test_v3_two_objects_one_shadow_is_not_penalized():
    r = reward(pairs((100, 0.8)), "left", cfg=V3, n_objects=2)
    assert r["r_cons"] == 1.0 and r["terms"]["cons"] == 0.0
    assert r["reward"] == pytest.approx(0.8)


def test_v3_penalizes_only_conflicts():
    agree = reward(pairs((100, 0.8), (100, 0.6)), "left", cfg=V3, n_objects=2)
    clash = reward(pairs((100, 0.8), (100, -0.8)), "left", cfg=V3, n_objects=2)
    assert agree["terms"]["cons"] == pytest.approx(0.0, abs=0.03)
    assert clash["terms"]["cons"] == pytest.approx(0.5 * (clash["r_cons"] - 1))
    assert clash["terms"]["cons"] < -0.4


def test_v3_no_side_prompt_with_consistent_shadow_scores_zero():
    assert combine(True, r_dir=None, r_cons=1.0, r_pref=None, cfg=V3)["reward"] == pytest.approx(0.0)
    assert combine(False, r_dir=None, r_cons=1.0, r_pref=None, cfg=V3)["reward"] == pytest.approx(NO_SHADOW)


def test_v3_ordering():
    assert check_ordering(V3)[0]
