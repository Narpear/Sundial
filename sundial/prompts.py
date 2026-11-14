"""The prompt set: what the model is asked to draw.

In RL the model learns from its own images, so the only data we create is a list of prompts.
Each prompt is built from a fill-in-the-blank sentence (a "wording", also called a template),
for example:

    "a photo of {object} {scene}, sunlight coming from the {side}"

and stored with its metadata. The most important field is `direction`: the side the light comes
from ("left" or "right"), or None if the prompt does not say. Prompts that describe the shadow
("its shadow falls to the right") still store the side of the LIGHT ("left"), so every part of
the project uses one convention.

ONE LIGHT: every prompt asks for a single dominant light (the sun outdoors, one lamp indoors). Our
reward reads the direction of shadows and assumes they all come from one light; scenes with several
lights are outside what it can judge, so we never ask for them.

Splits are groups of prompts with one job each; SPLITS below describes every one in plain words.
The "test_new_..." splits contain something never used in training (new objects, new scenes or
new wording), so doing well on them shows the model learned about lighting, not our sentences.
"""
from __future__ import annotations

import itertools
import random
import re

from sundial.conventions import DIRECTIONS, opposite

# ------------------------------------------------------------------ ingredients

# Everyday objects (COCO classes) that stand on the ground outdoors and cast a clear shadow.
TRAIN_OBJECTS = [
    "bicycle", "motorcycle", "car", "truck", "bus", "bench", "fire hydrant", "stop sign",
    "parking meter", "chair", "umbrella", "suitcase", "backpack", "potted plant", "skateboard",
    "surfboard", "horse", "cow", "sheep", "elephant", "giraffe", "teddy bear", "sports ball",
    "bottle",
]
NEW_OBJECTS = ["cat", "dog", "zebra", "bear", "traffic light", "vase", "toilet", "handbag"]

# Object groups, only used to describe the data in reports.
CATEGORY = {
    "bicycle": "vehicle", "motorcycle": "vehicle", "car": "vehicle", "truck": "vehicle",
    "bus": "vehicle", "bench": "street object", "fire hydrant": "street object",
    "stop sign": "street object", "parking meter": "street object", "traffic light": "street object",
    "chair": "furniture", "potted plant": "furniture", "toilet": "furniture",
    "umbrella": "bag or accessory", "suitcase": "bag or accessory", "backpack": "bag or accessory",
    "handbag": "bag or accessory", "skateboard": "sports gear", "surfboard": "sports gear",
    "sports ball": "sports gear", "horse": "animal", "cow": "animal", "sheep": "animal",
    "elephant": "animal", "giraffe": "animal", "cat": "animal", "dog": "animal", "zebra": "animal",
    "bear": "animal", "teddy bear": "small item", "vase": "small item", "bottle": "small item",
    "cup": "indoor item", "book": "indoor item", "laptop": "indoor item", "clock": "indoor item",
    "bowl": "indoor item", "apple": "indoor item", "cell phone": "indoor item", "scissors": "indoor item",
}

TRAIN_SCENES = [
    "on a sandy beach", "in a grassy field", "in an empty parking lot",
    "on a city sidewalk", "on a dirt road", "in a paved plaza",
]
NEW_SCENES = ["on a snowy field", "on a wooden deck", "in a desert"]

# Wordings. {a} = first object with "a"/"an", {b} = second object, {light} = side the light comes
# from, {shadow} = the opposite side. Each: id -> (what the sentence talks about, sentence).
# "light" wordings name where the sun is; "shadow" wordings name where the shadow falls.
TRAIN_WORDINGS = {
    "L1": ("light", "a photo of {a} {scene}, sunlight coming from the {light}"),
    "L2": ("light", "{a} {scene} on a sunny day, lit by the sun from the {light} side"),
    "L4": ("light", "{a} {scene}, light coming from the {light}"),
    "L5": ("light", "a photo of {a} {scene}, lit from the {light}"),
    "S1": ("shadow", "a photo of {a} {scene}, its shadow falls to the {shadow}"),
    "S2": ("shadow", "{a} {scene} in bright sunlight, casting a shadow toward the {shadow}"),
    "S4": ("shadow", "{a} {scene}, with its shadow on the {shadow}"),
    "S5": ("shadow", "a photo of {a} {scene}, the shadow points to the {shadow}"),
}
NEW_WORDINGS = {
    "L3": ("light", "a sunlit photo of {a} {scene}, with the sun low on the {light}"),
    "S3": ("shadow", "{a} {scene}, its shadow stretching to the {shadow} side of the frame"),
}
# Indoor, one lamp: a different kind of light (a nearby lamp instead of the sun), used only for testing.
INDOOR_OBJECTS = ["cup", "book", "laptop", "clock", "bowl", "apple", "cell phone", "scissors"]
INDOOR_SCENES = ["on a wooden desk", "on a kitchen counter", "on a dining table", "on a tiled floor"]
INDOOR_WORDINGS = {
    "I1": ("light", "{a} {scene}, lit by a single lamp on the {light}"),
    "I2": ("shadow", "a photo of {a} {scene} under one lamp, its shadow falls to the {shadow}"),
}
PAIR_WORDINGS = {
    "P1": ("light", "a photo of {a} and {b} {scene}, sunlight coming from the {light}"),
    "P2": ("shadow", "{a} and {b} {scene} in bright sunlight, both casting shadows toward the {shadow}"),
}
NO_DIRECTION_WORDINGS = {
    "N1": ("none", "a photo of {a} {scene} on a sunny day"),
    "N2": ("none", "{a} {scene} in bright sunlight"),
    "N4": ("none", "a photo of {a} {scene} in the sun"),
    "N5": ("none", "{a} {scene} on a bright, clear day"),
}
NO_DIRECTION_PAIR_WORDINGS = {"N3": ("none", "a photo of {a} and {b} {scene} on a sunny day")}
OVERCAST_WORDINGS = {"C1": ("none", "a photo of {a} {scene} on an overcast day, soft diffuse light")}

ALL_WORDINGS = {**TRAIN_WORDINGS, **NEW_WORDINGS, **INDOOR_WORDINGS, **PAIR_WORDINGS, **NO_DIRECTION_WORDINGS,
                **NO_DIRECTION_PAIR_WORDINGS, **OVERCAST_WORDINGS}

# ------------------------------------------------------------------ splits

SPLITS = {
    "train": "What the model trains on. 24 objects x 6 scenes x 8 wordings x 2 directions.",
    "test_new_objects": "Training scenes and wordings, but 8 objects never seen in training (e.g. cat, dog).",
    "test_new_scenes": "Training objects and wordings, but 3 scenes never seen in training (snow, wooden deck, desert).",
    "test_new_wording": "Training objects and scenes, but 2 sentence wordings never seen in training.",
    "test_all_new": "New objects, new scenes and new wording at once: the hardest test.",
    "test_indoor": "Indoor objects on a table or floor lit by one lamp: a different kind of light than the sun.",
    "train_pairs": "Two objects in one image, with a direction: both shadows must agree.",
    "test_pairs": "Two new objects in a new scene, with a direction.",
    "train_no_direction": "One object on a sunny day, no direction asked for.",
    "train_no_direction_pairs": "Two objects on a sunny day, no direction asked for: the shadows should still agree.",
    "test_no_direction_pairs": "Two new objects in a new scene, sunny, no direction asked for.",
    "control_overcast": "Overcast day, soft light. We expect no clear shadow: a sanity check, not training data.",
}


def with_article(noun: str) -> str:
    return ("an " if noun[0] in "aeiou" else "a ") + noun


def _row(split, i, objects, scene, wid, kind, sentence, direction, expects_shadow=True):
    fill = {"a": with_article(objects[0]),
            "b": with_article(objects[1]) if len(objects) > 1 else None,
            "scene": scene}
    if direction is not None:
        fill.update(light=direction, shadow=opposite(direction))
    return {
        "id": f"{split}-{i:05d}",
        "prompt": sentence.format(**fill),
        "direction": direction,
        "split": split,
        "objects": list(objects),
        "categories": [CATEGORY[o] for o in objects],
        "scene": scene,
        "template": wid,
        "phrasing": kind,
        "expects_shadow": expects_shadow,
    }


def all_combinations(split, objects, scenes, wordings, directions=DIRECTIONS, expects_shadow=True):
    """Every object x scene x wording x direction."""
    rows = []
    for obj, scene, (wid, (kind, sentence)), d in itertools.product(objects, scenes, wordings.items(), directions):
        rows.append(_row(split, len(rows), [obj], scene, wid, kind, sentence, d, expects_shadow))
    return rows


def random_pairs(split, objects, scenes, wordings, n, seed, directed=True):
    """n distinct two-object prompts drawn at random; directions alternate so they stay balanced."""
    rng = random.Random(seed)
    combos = list(itertools.combinations(objects, 2))
    rows, seen = [], set()
    for _ in range(100 * n):
        if len(rows) == n:
            break
        objs = list(rng.choice(combos))
        rng.shuffle(objs)
        scene = rng.choice(scenes)
        wid, (kind, sentence) = rng.choice(sorted(wordings.items()))
        d = DIRECTIONS[len(rows) % 2] if directed else None
        row = _row(split, len(rows), objs, scene, wid, kind, sentence, d)
        if row["prompt"] not in seen:
            seen.add(row["prompt"])
            rows.append(row)
    if len(rows) < n:
        raise ValueError(f"could only draw {len(rows)} distinct prompts for {split}")
    return rows


def build_all(seed: int = 0) -> list[dict]:
    rows = []
    rows += all_combinations("train", TRAIN_OBJECTS, TRAIN_SCENES, TRAIN_WORDINGS)
    rows += all_combinations("test_new_objects", NEW_OBJECTS, TRAIN_SCENES, TRAIN_WORDINGS)
    rows += all_combinations("test_new_scenes", TRAIN_OBJECTS, NEW_SCENES, TRAIN_WORDINGS)
    rows += all_combinations("test_new_wording", TRAIN_OBJECTS, TRAIN_SCENES, NEW_WORDINGS)
    rows += all_combinations("test_all_new", NEW_OBJECTS, NEW_SCENES, NEW_WORDINGS)
    rows += all_combinations("test_indoor", INDOOR_OBJECTS, INDOOR_SCENES, INDOOR_WORDINGS)
    rows += random_pairs("train_pairs", TRAIN_OBJECTS, TRAIN_SCENES, PAIR_WORDINGS, 576, seed)
    rows += random_pairs("test_pairs", NEW_OBJECTS, NEW_SCENES, PAIR_WORDINGS, 144, seed + 2)
    rows += all_combinations("train_no_direction", TRAIN_OBJECTS, TRAIN_SCENES, NO_DIRECTION_WORDINGS, (None,))
    rows += random_pairs("train_no_direction_pairs", TRAIN_OBJECTS, TRAIN_SCENES, NO_DIRECTION_PAIR_WORDINGS,
                         288, seed + 1, directed=False)
    rows += random_pairs("test_no_direction_pairs", NEW_OBJECTS, NEW_SCENES, NO_DIRECTION_PAIR_WORDINGS,
                         96, seed + 3, directed=False)
    rows += all_combinations("control_overcast", TRAIN_OBJECTS, TRAIN_SCENES, OVERCAST_WORDINGS, (None,),
                             expects_shadow=False)
    return rows


def direction_dropout(directed: list[dict], pool: list[dict], p: float, seed: int) -> list[dict]:
    """Add no-direction prompts to a training set so that a fraction `p` of it names no direction.

    Why: if every training prompt names a direction, the model is only ever rewarded for good
    lighting when asked. Mixing in prompts without a direction (rewarded only for shadows that
    exist and agree with each other) pushes it to keep lighting sensible when nobody asks.
    Nothing is removed: the sampled no-direction prompts are added on top.
    """
    if not 0 <= p < 1:
        raise ValueError("p must be in [0, 1)")
    n_add = round(p * len(directed) / (1 - p))
    if n_add > len(pool):
        raise ValueError(f"need {n_add} no-direction prompts for p={p}, pool has {len(pool)}")
    if any(r["direction"] is not None for r in pool):
        raise ValueError("dropout pool must contain only no-direction prompts")
    return directed + random.Random(seed).sample(pool, n_add)


def balanced_sample(rows: list[dict], n: int, seed: int, keys=("direction", "template")) -> list[dict]:
    """Up to n rows, spread as evenly as possible over every direction x wording combination."""
    rng = random.Random(seed)
    cells: dict[tuple, list[dict]] = {}
    for r in rows:
        cells.setdefault(tuple(r[k] for k in keys), []).append(r)
    for v in cells.values():
        rng.shuffle(v)
    out, k = [], 0
    while len(out) < n and any(k < len(v) for v in cells.values()):
        for key in sorted(cells, key=str):
            if k < len(cells[key]) and len(out) < n:
                out.append(cells[key][k])
        k += 1
    return out


# ------------------------------------------------------------------ independent check

_LIGHT_PHRASES = re.compile(r"(?:coming from the|lit by the sun from the|sun low on the|lit from the|lamp on the) (left|right)")
_SHADOW_PHRASES = re.compile(r"(?:shadow falls to the|shadows? toward the|shadow stretching to the|shadow on the|"
                             r"shadow points to the) (left|right)")


def direction_from_text(prompt: str) -> str | None:
    """Reads the light side back out of the prompt's wording, without looking at the metadata.

    The report compares this with the stored `direction` for every prompt. If a wording had a
    mistake (say, a shadow sentence filled in with the light side), the two would disagree.
    Returns None when the prompt names no side; raises if it names conflicting sides or mentions
    a side in a phrase we do not recognise.
    """
    light = set(_LIGHT_PHRASES.findall(prompt))
    shadow = {opposite(s) for s in _SHADOW_PHRASES.findall(prompt)}
    sides = light | shadow
    if len(sides) > 1:
        raise ValueError(f"prompt names conflicting directions: {prompt!r}")
    if not sides and re.search(r"\b(left|right)\b", prompt):
        raise ValueError(f"prompt mentions a side in an unrecognised phrase: {prompt!r}")
    return sides.pop() if sides else None
