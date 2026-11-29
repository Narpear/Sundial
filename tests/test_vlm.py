import pytest

from sundial.reward.vlm import PASSES, combine, normalize, r_vlm, to_light_frame


def test_normalize():
    assert normalize(0.2, 0.1, 0.1) == pytest.approx((0.5, 0.25, 0.25))
    assert normalize(0, 0, 0) == pytest.approx((1 / 3, 1 / 3, 1 / 3))


def test_light_frame_swaps():
    t = (0.7, 0.2, 0.1)   # the model said "left"
    assert to_light_frame(t, "light", False) == t                  # light from the left
    assert to_light_frame(t, "shadow", False) == (0.2, 0.7, 0.1)   # shadow left = light right
    assert to_light_frame(t, "light", True) == (0.2, 0.7, 0.1)     # left in the mirror = right in the original
    assert to_light_frame(t, "shadow", True) == t                  # two swaps


def test_consistent_answers_give_a_clear_score():
    # a real light from the left, seen correctly by all four passes
    raw = {("light", False): (0.9, 0.1, 0), ("shadow", False): (0.1, 0.9, 0),
           ("light", True): (0.1, 0.9, 0), ("shadow", True): (0.9, 0.1, 0)}
    c = combine([to_light_frame(raw[p], *p) for p in PASSES])
    assert c["vlm_side"] == "left" and c["light_score"] == pytest.approx(-0.8) and c["shadow_found"]


def test_favourite_side_cancels():
    # a model that always says "left", whatever it sees: the mirror passes cancel it
    raw = (0.9, 0.1, 0)
    c = combine([to_light_frame(raw, q, m) for q, m in PASSES])
    assert c["light_score"] == pytest.approx(0)


def test_reward_sign():
    assert r_vlm(0.6, "right") == pytest.approx(0.6)
    assert r_vlm(0.6, "left") == pytest.approx(-0.6)
    assert r_vlm(0.6, None) is None
    with pytest.raises(ValueError):
        r_vlm(0.1, "top")
