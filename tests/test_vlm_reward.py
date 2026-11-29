import pytest

pytest.importorskip("numpy")
pytest.importorskip("PIL")

from sundial.reward.config import RewardConfig
from sundial.train.vlm_reward_fn import vlm_reward

NORM = {"mean": 20.0, "sd": 1.0}
CFG = RewardConfig(warn=False)


def test_right_side_scores_up():
    good = vlm_reward(0.8, "right", 20.0, NORM, CFG)    # light from the right, prompt asks right
    bad = vlm_reward(0.8, "left", 20.0, NORM, CFG)
    assert good["reward"] == pytest.approx(CFG.alpha * 0.8)
    assert bad["reward"] == pytest.approx(-CFG.alpha * 0.8)


def test_no_direction_is_preference_only():
    r = vlm_reward(0.9, None, 21.0, NORM, CFG)
    assert r["r_vlm"] is None
    assert r["reward"] == pytest.approx(CFG.gamma * min(1.0, CFG.pref_clip_high))


def test_preference_penalty_is_clipped():
    r = vlm_reward(0.0, "left", 10.0, NORM, CFG)        # z = -10 -> clipped at the low end
    assert r["r_pref"] == pytest.approx(CFG.pref_clip_low)
