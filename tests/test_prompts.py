"""The prompt set: factors, held-out values, blocks, sizes and the train/val/test split."""
import collections

import pytest

from sundial.data import prompts as P

BY = collections.defaultdict(list)


@pytest.fixture(scope="module")
def all_rows():
    rows = P.build_all()
    BY.clear()
    for r in rows:
        BY[(r["split"], r["block"])].append(r)
    return rows


def test_sizes(all_rows):
    c = collections.Counter(r["split"] for r in all_rows)
    assert c == {"train": sum(P.TRAIN_SIZES.values()), "val": P.N_VAL * len(P.TEST_BLOCKS),
                 "test": P.N_TEST * len(P.TEST_BLOCKS)}
    assert len(all_rows) == 4200


def test_build_is_deterministic(all_rows):
    assert P.build_all() == all_rows
    assert P.build_all(seed=1) != all_rows


def test_every_prompt_is_unique(all_rows):
    assert len({r["prompt"] for r in all_rows}) == len(all_rows)
    assert len({r["id"] for r in all_rows}) == len(all_rows)


def test_about_a_quarter_of_each_factor_is_held_out():
    for d in (P.OBJECTS, P.SCENES, P.SOURCES, P.DIR_WORDINGS, P.NODIR_WORDINGS):
        share = len(P.held(d)) / len(d)
        assert 0.2 <= share <= 0.4


def test_held_out_pairs_are_spread_and_leave_every_object_and_scene_in_training():
    per_scene = collections.Counter(s for _, s in P.HELD_PAIRS)
    per_object = collections.Counter(o for o, _ in P.HELD_PAIRS)
    assert len(P.HELD_PAIRS) == P.N_HELD_PAIRS and set(per_scene.values()) == {4}
    assert max(per_object.values()) <= 2
    assert all(o in P.seen(P.OBJECTS) and s in P.seen(P.SCENES) for o, s in P.HELD_PAIRS)


def test_training_never_sees_held_out_values_or_pairs(all_rows):
    for r in all_rows:
        if r["split"] == "train":
            assert r["unseen"] == [], r
            assert not any((o, r["scene"]) in P.HELD_PAIRS for o in r["objects"])


def test_val_and_test_have_the_same_blocks_and_no_shared_prompt(all_rows):
    val = {r["prompt"] for r in all_rows if r["split"] == "val"}
    test = {r["prompt"] for r in all_rows if r["split"] == "test"}
    assert not val & test
    assert {r["block"] for r in all_rows if r["split"] == "val"} == set(P.TEST_BLOCKS)


@pytest.mark.parametrize("block,unseen", [("id_single", ["combination"]), ("new_object", ["object"]),
                                          ("new_scene", ["scene"]), ("new_source", ["source"]),
                                          ("new_wording", ["wording"]),
                                          ("all_new", ["object", "scene", "source", "wording"])])
def test_single_factor_blocks(all_rows, block, unseen):
    for split in ("val", "test"):
        assert all(r["unseen"] == unseen for r in BY[(split, block)])


def test_id_blocks_use_only_held_out_pairs(all_rows):
    for b in ("id_single", "id_pairs", "id_nodir"):
        for r in BY[("test", b)] + BY[("val", b)]:
            assert all((o, r["scene"]) in P.HELD_PAIRS for o in r["objects"])


def test_ood_nodir_is_a_third_each(all_rows):
    for split, n in (("test", 32), ("val", 8)):
        c = collections.Counter(tuple(r["unseen"]) for r in BY[(split, "ood_nodir")])
        assert c == {("object",): n, ("scene",): n, ("wording",): n}


def test_pairs_blocks_have_two_different_objects(all_rows):
    for (split, b), rs in BY.items():
        if "pairs" in b:
            assert all(r["n_objects"] == 2 and len(set(r["objects"])) == 2 for r in rs)


def test_direction_and_phrasing_are_balanced_in_every_directional_block(all_rows):
    for (split, b), rs in BY.items():
        if rs[0]["direction"] is None:
            assert all(r["direction"] is None and r["source"] is None for r in rs)
            continue
        c = collections.Counter((r["direction"], r["phrasing"]) for r in rs)
        assert len(set(c.values())) == 1 and len(c) == 4, (split, b, c)


def test_no_direction_prompts_name_no_light(all_rows):
    for r in all_rows:
        if r["direction"] is None:
            assert not any(s in r["prompt"] for s in P.SOURCES) and " lit " not in r["prompt"]


def test_stored_direction_matches_the_sentence(all_rows):
    for r in all_rows:
        assert P.direction_from_text(r["prompt"]) == r["direction"], r["prompt"]


def test_make_prompt_shadow_wording_names_the_opposite_side():
    r = P.make_prompt(["cow"], "on a dirt road", "S1", "left", "the sun")
    assert r["prompt"] == "a cow on a dirt road under the sun, its shadow falls to the right"
    assert r["direction"] == "left" and r["phrasing"] == "shadow"
    two = P.make_prompt(["cow", "bench"], "on a dirt road", "S1", "left", "a lamp")
    assert two["prompt"] == "a cow and a bench on a dirt road under a lamp, their shadows fall to the right"


def test_articles():
    assert P.with_article("apple") == "an apple" and P.with_article("cow") == "a cow"
    assert P.with_article("scissors") == "a pair of scissors"


@pytest.mark.parametrize("prompt,expected", [
    ("a cow on a dirt road, lit by the sun from the left", "left"),
    ("a cow on a dirt road, with a lamp on the right", "right"),
    ("a cow on a dirt road lit by a lamp, with its shadow on the right", "left"),
    ("a cow on a dirt road under a lamp, the shadows point to the left", "right"),
    ("a photo of a cow on a dirt road", None),
])
def test_direction_from_text(prompt, expected):
    assert P.direction_from_text(prompt) == expected


def test_direction_from_text_rejects_conflicts_and_unknown_phrases():
    with pytest.raises(ValueError):
        P.direction_from_text("lit by the sun from the left, its shadow falls to the left")
    with pytest.raises(ValueError):
        P.direction_from_text("a car parked on the left of a road")


def test_balanced_sample_spreads_over_cells():
    rows = [{"direction": d, "template": t} for d in ("left", "right") for t in "ab" for _ in range(10)]
    out = P.balanced_sample(rows, 8, seed=0)
    assert collections.Counter((r["direction"], r["template"]) for r in out) == {
        ("left", "a"): 2, ("left", "b"): 2, ("right", "a"): 2, ("right", "b"): 2}