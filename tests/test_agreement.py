"""agreement.py: kappa and intervals, checked against published or hand-computed values."""
import math

import pytest

from sundial.labeling.agreement import (cohen_kappa, counts_table, fleiss_kappa, interpret,
                                        raw_agreement, wilson_ci)

# Fleiss (1971)-style worked example used in most textbooks and on Wikipedia:
# 10 items, 14 raters, 5 categories -> kappa 0.210, P_bar 0.378, P_e 0.213
TEXTBOOK = [[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
            [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]]


def test_fleiss_matches_the_textbook_example():
    r = fleiss_kappa(TEXTBOOK)
    assert r["kappa"] == pytest.approx(0.210, abs=5e-4)
    assert r["p_observed"] == pytest.approx(0.378, abs=5e-4)
    assert r["p_chance"] == pytest.approx(0.213, abs=5e-4)


def test_fleiss_perfect_and_chance_level():
    assert fleiss_kappa([[3, 0], [0, 3], [3, 0]])["kappa"] == pytest.approx(1.0)
    # every item split 2/1 in alternating directions: worse than chance
    assert fleiss_kappa([[2, 1], [1, 2], [2, 1], [1, 2]])["kappa"] < 0


def test_fleiss_equals_cohen_like_reasoning_for_two_raters():
    # two raters, 4 items: agree on 2 -> P_bar 0.5; categories balanced -> P_e 0.5 -> kappa 0
    r = fleiss_kappa(counts_table([["a", "a"], ["b", "b"], ["a", "b"], ["b", "a"]], ["a", "b"]))
    assert r["p_observed"] == 0.5 and r["kappa"] == pytest.approx(0.0)


def test_fleiss_per_category():
    r = fleiss_kappa([[3, 0, 0], [0, 3, 0], [0, 2, 1], [0, 1, 2]])
    a, b, c = r["per_category"]
    assert a == pytest.approx(1.0)  # everyone always agrees on category a
    assert b < 1 and c < 1
    assert math.isnan(fleiss_kappa([[2, 0], [2, 0]])["per_category"][1])  # never used -> undefined


def test_fleiss_needs_equal_raters():
    with pytest.raises(ValueError):
        fleiss_kappa([[2, 1], [1, 1]])
    assert math.isnan(fleiss_kappa([])["kappa"])


def test_counts_table():
    assert counts_table([["a", "b", "a"]], ["a", "b", "c"]) == [[2, 1, 0]]


def test_cohen_by_hand():
    assert cohen_kappa(["a", "b"], ["a", "b"]) == 1
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0)
    # po = 0.8, pe = 0.6*0.6 + 0.4*0.4 = 0.52 -> (0.8-0.52)/(0.48)
    a = ["x"] * 6 + ["y"] * 4
    b = ["x"] * 5 + ["y"] + ["x"] + ["y"] * 3
    assert cohen_kappa(a, b) == pytest.approx((0.8 - 0.52) / 0.48)
    assert math.isnan(cohen_kappa([], []))


def test_raw_agreement():
    assert raw_agreement(["a", "b"], ["a", "c"]) == 0.5


def test_wilson():
    lo, hi = wilson_ci(50, 100)
    assert lo == pytest.approx(0.404, abs=1e-3) and hi == pytest.approx(0.596, abs=1e-3)
    assert wilson_ci(0, 10)[0] == 0.0 and wilson_ci(10, 10)[1] == 1.0
    assert all(math.isnan(x) for x in wilson_ci(0, 0))


@pytest.mark.parametrize("k,word", [(-0.1, "worse than chance"), (0.1, "slight"), (0.3, "fair"),
                                    (0.5, "moderate"), (0.7, "substantial"), (0.9, "almost perfect")])
def test_interpret(k, word):
    assert interpret(k) == word
