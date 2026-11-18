"""The left/right/other rule on hand-made SSIS pairs with a known answer (512 x 512 image)."""
from __future__ import annotations

import pytest

from sundial.verifier.rule import Params, classify, mirror

W = H = 512


def pair(obj_bbox, sh_centre, obj_score=0.9, sh_score=0.8, sh_area=0.01, contact=None, obj_centre=None):
    x0, y0, x1, y1 = obj_bbox
    return dict(
        obj_score=obj_score, sh_score=sh_score, obj_area=0.05, sh_area=sh_area,
        obj_bbox=list(obj_bbox), obj_centre=obj_centre or [(x0 + x1) / 2, (y0 + y1) / 2],
        contact=contact or [(x0 + x1) / 2, float(y1)],
        sh_centre=list(sh_centre), sh_bbox=[sh_centre[0] - 20, sh_centre[1] - 5, sh_centre[0] + 20, sh_centre[1] + 5],
    )


def rec(*pairs):
    return dict(hw=[H, W], pairs=list(pairs))


POST = (240, 200, 270, 400)               # a post standing on the ground at y = 400, x ~ 255
SHADOW_RIGHT = (360, 405)                 # shadow falls to the right -> light from the left
SHADOW_LEFT = (150, 405)


def test_shadow_right_means_light_from_left():
    r = classify(rec(pair(POST, SHADOW_RIGHT)))
    assert r["label"] == "left" and r["reason"] == "ok"
    assert r["light"][0] < -0.95


def test_shadow_left_means_light_from_right():
    assert classify(rec(pair(POST, SHADOW_LEFT)))["label"] == "right"


def test_mirror_flips_the_side():
    r = rec(pair(POST, SHADOW_RIGHT))
    assert classify(r)["label"] == "left"
    assert classify(mirror(r))["label"] == "right"
    assert classify(mirror(mirror(r)))["label"] == "left"


def test_no_pairs_is_other():
    assert classify(rec()) == dict(n_pairs=0, n_used=0, light=None, resultant=None, label="other", reason="no_pair")


@pytest.mark.parametrize("kw", [dict(sh_score=0.1), dict(obj_score=0.2), dict(sh_area=0.0001)])
def test_weak_or_tiny_pair_is_ignored(kw):
    assert classify(rec(pair(POST, SHADOW_RIGHT, **kw)))["reason"] == "no_pair"


def test_shadow_right_under_the_foot_is_ignored():
    # 5 px from the foot < 2% of 512 px
    assert classify(rec(pair(POST, (258, 403))))["reason"] == "no_pair"


def test_near_vertical_shadow_is_other_only_with_min_horiz():
    behind = pair(POST, (275, 330))       # shadow mostly toward the back, slightly right
    assert classify(rec(behind))["label"] == "left"
    r = classify(rec(behind), Params(min_horiz=0.3))
    assert r["label"] == "other" and r["reason"] == "vertical"


def test_disagreeing_pairs_are_other_only_with_min_agree():
    a = pair(POST, SHADOW_RIGHT, obj_score=0.9, sh_score=0.9)
    b = pair((100, 200, 130, 400), (10, 405), obj_score=0.9, sh_score=0.9)   # shadow to the left
    assert classify(rec(a, b), Params(min_agree=0.5))["reason"] == "disagree"


def test_confident_pair_outweighs_weak_pair():
    a = pair(POST, SHADOW_RIGHT, obj_score=0.95, sh_score=0.95)
    b = pair((100, 200, 130, 400), (10, 405), obj_score=0.35, sh_score=0.35)
    r = classify(rec(a, b))
    assert r["n_used"] == 2 and r["label"] == "left"


def test_wraparound_is_handled():
    # two shadows ~10 degrees above and below "to the right": light from ~180 degrees, never ~0
    a = pair((50, 100, 70, 200), (180, 180))
    b = pair((50, 300, 70, 400), (180, 420))
    r = classify(rec(a, b), Params(min_agree=0.9))
    assert r["label"] == "left" and r["resultant"] > 0.9


def test_centre_contact_fixes_a_wide_object():
    # a bench from x 100 to 400 whose bottom band is only its left leg (contact at x 110).
    # Shadow centre at x 200: right of the leg, so the band rule says light from the left;
    # left of the bench's centre (x 250), so the centre rule says light from the right.
    bench2 = pair((100, 300, 400, 400), (200, 410), contact=[110.0, 400.0], obj_centre=[250.0, 340.0])
    assert classify(rec(bench2), Params(contact="band"))["label"] == "left"
    assert classify(rec(bench2), Params(contact="centre"))["label"] == "right"


def test_blob_under_object_is_ignored_only_with_shape_check():
    truck = (100, 200, 400, 400)                      # 301 px wide
    blob = pair(truck, (290, 415))                    # centre 40 px right of the foot (13% of the width)
    cast = pair(truck, (450, 415))                    # 200 px right of the foot (66%)
    assert classify(rec(blob))["label"] == "left"
    assert classify(rec(blob), Params(min_rel_offset=0.3))["reason"] == "no_pair"
    assert classify(rec(cast), Params(min_rel_offset=0.3))["label"] == "left"


def test_unknown_contact_mode_raises():
    with pytest.raises(ValueError):
        classify(rec(pair(POST, SHADOW_RIGHT)), Params(contact="feet"))
