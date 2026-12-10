"""R_cons on hand-made pairs given as (shadow area a, offset d in object widths); no SSIS needed."""
import pytest

from sundial.reward.consistency import CONS_EPS_FRAC, r_cons, r_cons_legacy, r_cons_v2


def pairs(*ad, score=0.9):
    """One trusted pair per (a, d): a 100 px wide object at x = 0 whose shadow centre sits d widths to the side."""
    return [{"obj_score": score, "sh_score": score, "obj_bbox": [-50, 0, 49, 100], "obj_centre": [0.0, 50],
             "sh_centre": [100 * d, 110], "sh_area": a} for a, d in ad]


# ---- the cases in the task table
def test_single_pair_gives_zero():
    assert r_cons_v2(pairs((100, 0.8))) == 0.0


def test_two_agreeing_give_about_one():
    assert r_cons_v2(pairs((100, 0.8), (50, 0.6))) >= 0.95


@pytest.mark.xfail(strict=True, reason="with the specified formula and cons_eps_frac = 0.05 this gives 0.059, not <= 0.05")
def test_two_opposing_equal_give_about_zero_TABLE():
    assert r_cons_v2(pairs((100, 0.8), (100, -0.8))) <= 0.05


@pytest.mark.xfail(strict=True, reason="with the specified formula and cons_eps_frac = 0.05 this gives 0.833, not >= 0.9")
def test_two_near_zero_opposing_are_not_punished_TABLE():
    assert r_cons_v2(pairs((100, 0.01), (100, -0.01))) >= 0.9


def test_the_two_table_thresholds_cannot_both_hold_for_any_eps():
    # opposing (+-0.8, area 100 each): 1 - 160/(160+eps) <= 0.05  <=>  eps <= 8.42  (eps_frac <= 0.042)
    # near-zero (+-0.01):              1 - 2/(2+eps)     >= 0.9   <=>  eps >= 18    (eps_frac >= 0.09)
    for k in range(1, 401):
        f = k / 1000
        both = (r_cons_v2(pairs((100, 0.8), (100, -0.8)), eps_frac=f) <= 0.05
                and r_cons_v2(pairs((100, 0.01), (100, -0.01)), eps_frac=f) >= 0.9)
        assert not both


def test_what_the_formula_gives_for_those_two_cases():
    assert r_cons_v2(pairs((100, 0.8), (100, -0.8))) == pytest.approx(1 - 160 / 170)   # 0.059
    assert r_cons_v2(pairs((100, 0.01), (100, -0.01))) == pytest.approx(1 - 2 / 12)    # 0.833
    # the ordering the term exists for still holds: tiny opposite offsets >> clearly opposite shadows
    assert r_cons_v2(pairs((100, 0.01), (100, -0.01))) > 10 * r_cons_v2(pairs((100, 0.8), (100, -0.8)))


def test_all_zero_offsets_give_one_and_no_nan():
    v = r_cons_v2(pairs((100, 0.0), (100, 0.0)))
    assert v == 1.0 and v == v


def test_legacy_flag_reproduces_the_old_formula():
    assert r_cons(pairs((100, 0.8)), mode="legacy") == 1.0
    assert r_cons_legacy(pairs((100, 0.8), (100, -0.8))) == pytest.approx(0.0)
    assert r_cons_legacy(pairs((100, 0.01), (100, -0.01))) == pytest.approx(0.0)   # the flaw v2 fixes


# ---- other properties
def test_in_range_and_mirror_invariant():
    for ad in [((100, 0.8), (50, -0.3)), ((10, 2.0), (300, -0.05), (40, 0.4)), ((100, -0.5), (100, -0.5))]:
        v = r_cons_v2(pairs(*ad))
        assert 0.0 <= v <= 1.0
        assert v == pytest.approx(r_cons_v2(pairs(*[(a, -d) for a, d in ad])))


def test_untrusted_pairs_do_not_count():
    two = pairs((100, 0.8)) + pairs((100, -0.8), score=0.2)
    assert r_cons_v2(two) == 0.0            # only one trusted pair


def test_unknown_mode_raises_and_default_eps():
    with pytest.raises(ValueError):
        r_cons(pairs((1, 1), (1, 1)), mode="new")
    assert CONS_EPS_FRAC == 0.05


def test_v3_neutral_when_nothing_to_compare():
    from sundial.reward.consistency import r_cons_v3
    assert r_cons_v3(pairs((100, 0.8)), n_objects=2) == 1.0
    assert r_cons_v3([], n_objects=2) == 1.0
    assert r_cons_v3(pairs((100, 0.8), (100, -0.8)), n_objects=1) == 1.0
    assert r_cons_v3(pairs((100, 0.8), (100, -0.8)), n_objects=2) == r_cons_v2(pairs((100, 0.8), (100, -0.8)))
    assert r_cons_v3(pairs((100, 0.8), (100, -0.8))) == r_cons_v2(pairs((100, 0.8), (100, -0.8)))  # unknown count
