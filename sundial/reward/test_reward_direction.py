"""The direction reward (R_dir) on hand-made object-shadow pairs (no SSIS needed)."""
import pytest

from sundial.reward.direction import (NO_SHADOW, direction_reward, light_score, pair_offset, r_dir,
                                      shadow_offset, trusted)


def pair(obj_x=100, width=40, sh_dx=40, sh_area=500, obj_score=0.9, sh_score=0.9):
    """An object centred at obj_x, `width` pixels wide, whose shadow centre is sh_dx pixels to the right."""
    return {"obj_score": obj_score, "sh_score": sh_score,
            "obj_bbox": [obj_x - width // 2, 50, obj_x - width // 2 + width - 1, 150],
            "obj_centre": [obj_x, 100], "sh_centre": [obj_x + sh_dx, 160], "sh_area": sh_area}


def test_offset_is_in_object_widths():
    assert pair_offset(pair(width=40, sh_dx=40)) == pytest.approx(1.0)
    assert pair_offset(pair(width=40, sh_dx=-20)) == pytest.approx(-0.5)
    assert pair_offset(pair(width=80, sh_dx=40)) == pytest.approx(0.5)  # same shift, wider object: less clear


def test_light_is_opposite_the_shadow():
    assert light_score(1.0) == -1.0   # shadow to the right -> light from the left
    assert light_score(-0.3) == pytest.approx(0.3)
    assert light_score(None) == 0.0
    assert light_score(5.0) == -1.0   # capped


def test_r_dir_sign_and_cap():
    assert r_dir(0.6, "left") == pytest.approx(0.6)     # light from left, shadow right: correct
    assert r_dir(0.6, "right") == pytest.approx(-0.6)   # wrong side
    assert r_dir(-3.0, "right") == 1.0                   # capped at +1
    with pytest.raises(ValueError):
        r_dir(0.5, "up")


def test_blob_under_object_scores_about_zero():
    out = direction_reward([pair(sh_dx=2)], "left")
    assert out["shadow_found"] and abs(out["reward"]) < 0.1


def test_untrusted_pairs_are_ignored():
    assert trusted([pair(obj_score=0.4), pair(sh_score=0.49), pair()]) == [pair()]
    out = direction_reward([pair(sh_score=0.3)], "left")
    assert out["reward"] == NO_SHADOW and not out["shadow_found"] and out["n_pairs"] == 1 and out["n_used"] == 0


def test_no_pairs_gets_the_gate():
    assert direction_reward([], "right")["reward"] == NO_SHADOW
    assert direction_reward([], None)["reward"] == NO_SHADOW


def test_no_direction_prompt_only_needs_a_shadow():
    out = direction_reward([pair(sh_dx=40)], None)
    assert out["reward"] == 0.0 and out["r_dir"] is None and out["shadow_found"]


def test_pairs_are_weighted_by_shadow_area():
    big_right = pair(sh_dx=40, sh_area=900)   # offset +1
    small_left = pair(sh_dx=-40, sh_area=100)  # offset -1
    assert shadow_offset([big_right, small_left]) == pytest.approx(0.8)


def test_mirroring_flips_the_reward():
    a = direction_reward([pair(sh_dx=30)], "left")["reward"]
    b = direction_reward([pair(sh_dx=-30)], "left")["reward"]
    assert a == pytest.approx(-b) and a > 0