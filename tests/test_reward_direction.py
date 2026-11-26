"""The direction reward on hand-made object-shadow pairs (no SSIS needed)."""
import pytest

from sundial.reward.direction import (NO_SHADOW, TAU, direction_reward, light_score, pair_offset, r_dir,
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
    assert r_dir(0.6, "left") == 1.0      # light from left, shadow clearly right: correct
    assert r_dir(0.6, "right") == -1.0    # clearly the wrong side
    assert r_dir(-3.0, "right") == 1.0    # capped at +1
    with pytest.raises(ValueError):
        r_dir(0.5, "up")
    with pytest.raises(ValueError):
        r_dir(0.5, "left", tau=0)


def test_only_the_side_counts_not_the_length():
    assert TAU == 0.15
    for d in (0.15, 0.5, 1.2, 5.0):           # a short and a very long shadow on the right side
        assert r_dir(d, "left") == 1.0
        assert r_dir(-d, "left") == -1.0


def test_below_tau_the_reward_is_proportional():
    assert r_dir(0.02, "left") == pytest.approx(0.02 / 0.15)
    assert r_dir(0.075, "right") == pytest.approx(-0.5)
    assert r_dir(0.0, "left") == 0.0
    assert r_dir(0.1, "left", tau=0.1) == 1.0   # tau can be changed


def test_blob_under_object_scores_about_zero():
    out = direction_reward([pair(width=40, sh_dx=1)], "left")   # offset 0.025
    assert out["shadow_found"] and out["reward"] == pytest.approx(0.025 / 0.15)
    assert direction_reward([pair(sh_dx=0)], "left")["reward"] == 0.0


def test_untrusted_pairs_are_ignored():
    assert trusted([pair(obj_score=0.2), pair(sh_score=0.29), pair()]) == [pair()]
    out = direction_reward([pair(sh_score=0.2)], "left")
    assert out["reward"] == NO_SHADOW and not out["shadow_found"] and out["n_pairs"] == 1 and out["n_used"] == 0


def test_no_pairs_gets_the_gate_when_a_direction_is_asked():
    assert direction_reward([], "right")["reward"] == NO_SHADOW
    assert direction_reward([], "left")["reward"] == NO_SHADOW


def test_no_direction_prompt_is_always_zero():
    with_shadow = direction_reward([pair(sh_dx=40)], None)
    assert with_shadow["reward"] == 0.0 and with_shadow["r_dir"] is None and with_shadow["shadow_found"]
    no_shadow = direction_reward([], None)          # overcast / diffuse: not punished
    assert no_shadow["reward"] == 0.0 and not no_shadow["shadow_found"]


def test_pairs_are_weighted_by_shadow_area():
    big_right = pair(sh_dx=40, sh_area=900)   # offset +1
    small_left = pair(sh_dx=-40, sh_area=100)  # offset -1
    assert shadow_offset([big_right, small_left]) == pytest.approx(0.8)


def test_mirroring_flips_the_reward():
    for dx in (3, 30):                         # below and above TAU
        a = direction_reward([pair(sh_dx=dx)], "left")["reward"]
        b = direction_reward([pair(sh_dx=-dx)], "left")["reward"]
        assert a == pytest.approx(-b) and a > 0


def test_light_score_is_not_scaled_by_tau():
    assert light_score(-0.3) == pytest.approx(0.3)   # analysis keeps the graded lean


def test_mirror_fallback_is_used_only_when_the_image_has_no_trusted_pair():
    from sundial.reward.direction import measured_offset, unmirror
    W = 512
    # shadow 40 px to the RIGHT in the original = 40 px to the LEFT in the mirror
    mirrored = {"obj_score": 0.9, "sh_score": 0.9, "obj_bbox": [W - 120, 50, W - 81, 150],
                "obj_centre": [W - 1 - 100, 100], "sh_centre": [W - 1 - 140, 160], "sh_area": 500}
    back = unmirror(mirrored, W)
    assert back["obj_centre"][0] == 100 and back["sh_centre"][0] == 140 and back["obj_bbox"][0] == 80
    assert measured_offset([], [mirrored], W) == pytest.approx(1.0)
    assert measured_offset([pair(sh_dx=-20)], [mirrored], W) == pytest.approx(-0.5)  # original wins
    assert measured_offset([], None) is None
    with pytest.raises(ValueError):
        measured_offset([], [mirrored])
    assert direction_reward([], "left", mirror_pairs=[mirrored], width=W)["reward"] == pytest.approx(1.0)