"""prompts.py: the prompt set has the sizes, balance and separation the experiments rely on."""
import collections

import pytest

from sundial import prompts as P

ROWS = P.build_all()
BY = collections.defaultdict(list)
for r in ROWS:
    BY[r["split"]].append(r)


def test_every_split_exists_and_is_described():
    assert set(BY) == set(P.SPLITS)


def test_training_split_is_every_combination():
    assert len(BY["train"]) == 24 * 6 * 8 * 2 == 2304


def test_no_duplicate_prompts_or_ids():
    assert len({r["prompt"] for r in ROWS}) == len(ROWS)
    assert len({r["id"] for r in ROWS}) == len(ROWS)


def test_new_things_never_appear_in_training():
    train = [r for r in ROWS if r["split"].startswith("train")]
    assert not {o for r in train for o in r["objects"]} & set(P.NEW_OBJECTS + P.INDOOR_OBJECTS)
    assert not {r["scene"] for r in train} & set(P.NEW_SCENES + P.INDOOR_SCENES)
    assert not {r["template"] for r in train} & (set(P.NEW_WORDINGS) | set(P.INDOOR_WORDINGS))


def test_training_wordings_are_varied():
    """Not every training prompt says 'sunlight': the model should learn the idea, not one phrase."""
    train = BY["train"]
    assert len({r["template"] for r in train}) == 8
    assert sum("sun" not in r["prompt"] for r in train) >= len(train) / 2


def test_every_prompt_asks_for_at_most_one_light():
    """Our reward assumes one light; no prompt may ask for several."""
    for r in ROWS:
        assert not any(w in r["prompt"] for w in ("lights", "lamps", "two light", "several light")), r["prompt"]


def test_indoor_split_uses_one_lamp():
    assert all(("single lamp" in r["prompt"] or "one lamp" in r["prompt"]) for r in BY["test_indoor"])
    assert len(BY["test_indoor"]) == 8 * 4 * 2 * 2


def test_left_and_right_are_balanced_in_every_split():
    for split, rs in BY.items():
        c = collections.Counter(r["direction"] for r in rs)
        assert c["left"] == c["right"], split


def test_light_and_shadow_wordings_are_balanced_in_training():
    c = collections.Counter((r["phrasing"], r["direction"]) for r in BY["train"])
    assert set(c.values()) == {576}


def test_shadow_wording_stores_the_side_of_the_light():
    r = next(r for r in ROWS if r["template"] == "S1" and r["direction"] == "left")
    assert "shadow falls to the right" in r["prompt"]


def test_no_direction_and_overcast_splits_name_no_side():
    for s in ("train_no_direction", "train_no_direction_pairs", "test_no_direction_pairs", "control_overcast"):
        assert all(r["direction"] is None and " left" not in r["prompt"] and " right" not in r["prompt"]
                   for r in BY[s]), s
    assert all(not r["expects_shadow"] and "overcast" in r["prompt"] for r in BY["control_overcast"])
    assert all(r["expects_shadow"] for r in BY["train"])


def test_pairs_have_two_different_objects():
    for s in ("train_pairs", "test_pairs", "train_no_direction_pairs", "test_no_direction_pairs"):
        assert all(len(r["objects"]) == 2 and r["objects"][0] != r["objects"][1] for r in BY[s]), s


def test_articles():
    assert P.with_article("elephant") == "an elephant" and P.with_article("bus") == "a bus"


def test_direction_dropout():
    pool = BY["train_no_direction"] + BY["train_no_direction_pairs"]
    mixed = P.direction_dropout(BY["train"], pool, 0.25, seed=0)
    assert len(mixed) == 3072 and sum(r["direction"] is None for r in mixed) == 768  # 768 / 3072 = 25%
    assert mixed[:2304] == BY["train"]  # nothing removed
    assert P.direction_dropout(BY["train"], pool, 0.0, 0) == BY["train"]
    with pytest.raises(ValueError):
        P.direction_dropout(BY["train"], pool, 0.9, 0)  # pool too small
    with pytest.raises(ValueError):
        P.direction_dropout(BY["train"], BY["train"], 0.1, 0)  # pool has directions


def test_balanced_sample():
    s = P.balanced_sample(BY["train"], 32, seed=0)
    assert len(s) == 32 and set(collections.Counter((r["direction"], r["template"]) for r in s).values()) == {2}


def test_build_is_deterministic():
    assert P.build_all() == ROWS


# ---- reading the direction back out of the sentence

def test_every_sentence_matches_its_stored_direction():
    for r in ROWS:
        assert P.direction_from_text(r["prompt"]) == r["direction"], r["id"]


@pytest.mark.parametrize("prompt,expected", [
    ("a photo of a car on a beach, sunlight coming from the left", "left"),
    ("a car on a beach, its shadow falls to the left", "right"),
    ("a car on a beach in bright sunlight, casting a shadow toward the right", "left"),
    ("a photo of a car on a sunny day", None),
    ("a cup on a desk, lit by a single lamp on the right", "right"),
    ("a car on a beach, with its shadow on the left", "right"),
    ("a photo of a car on a beach, lit from the left", "left"),
])
def test_direction_from_text(prompt, expected):
    assert P.direction_from_text(prompt) == expected


def test_direction_from_text_rejects_conflicts_and_unknown_phrases():
    with pytest.raises(ValueError):
        P.direction_from_text("sunlight coming from the left, its shadow falls to the left")
    with pytest.raises(ValueError):
        P.direction_from_text("a car parked on the left of a road")
