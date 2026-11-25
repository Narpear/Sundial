"""The prompt set: what the model is asked to draw, and how it is split. Standard library only.

In RL the model learns from its own images, so the only data we create is prompts. Every prompt is a
combination of independent FACTORS:

    object(s)  x  scene  x  light source  x  wording  x  direction (left / right / none)

Any combination is allowed (a giraffe on a kitchen counter under a lamp is fine): we test physics,
not plausibility. The `direction` field is the side the LIGHT comes from; prompts that name the
shadow side ("its shadow falls to the right") still store the light side ("left").

HOW GENERALIZATION IS MEASURED
About a quarter of the values of each factor are HELD OUT: they never appear in training. On top of
that, 48 object-scene pairs made only of seen values are held out too ("giraffe + dirt road" never
appears in training, although giraffes and dirt roads do). Test blocks then change one thing at a
time (see BLOCKS):
    ID  (in-distribution): seen values, but in held-out object-scene pairs
    OOD (out-of-distribution): an unseen object, scene, light source or wording, or all of them
Validation has the same blocks, smaller, with no prompt in common with test.

NO-DIRECTION PROMPTS name no light source at all ("a photo of a bench in a grassy field"), so a
sunny or an overcast image are both valid; they are judged on physical consistency only.

The whole set is generated at exactly the sizes below, so every prompt has a role.
"""
from __future__ import annotations

import random
import re

from sundial.data.conventions import opposite

SEED = 0

# ------------------------------------------------------------------ factors (False = seen, True = held out)

OBJECTS = {  # name -> (kind, held_out). The kind is only used to describe the data.
    "cow": ("animal", False), "elephant": ("animal", False), "giraffe": ("animal", False),
    "horse": ("animal", False), "sheep": ("animal", False), "cat": ("animal", False), "bear": ("animal", False),
    "teddy bear": ("animal", False), "zebra": ("animal", True), "dog": ("animal", True),
    "car": ("vehicle", False), "bus": ("vehicle", False), "truck": ("vehicle", False),
    "bicycle": ("vehicle", False), "motorcycle": ("vehicle", True),
    "bench": ("street object", False), "fire hydrant": ("street object", False),
    "parking meter": ("street object", False), "stop sign": ("street object", False),
    "traffic light": ("street object", True),
    "chair": ("furniture", False), "potted plant": ("furniture", False), "toilet": ("furniture", True),
    "backpack": ("bag or gear", False), "suitcase": ("bag or gear", False), "umbrella": ("bag or gear", False),
    "surfboard": ("bag or gear", False), "skateboard": ("bag or gear", False),
    "sports ball": ("bag or gear", False), "handbag": ("bag or gear", True),
    "bottle": ("small item", False), "cup": ("small item", False), "bowl": ("small item", False),
    "book": ("small item", False), "apple": ("small item", False), "cell phone": ("small item", False),
    "vase": ("small item", True), "clock": ("small item", True), "laptop": ("small item", True),
    "scissors": ("small item", True),
}

SCENES = {  # phrase -> (setting, held_out)
    "on a sandy beach": ("outdoor", False), "on a city sidewalk": ("outdoor", False),
    "in a grassy field": ("outdoor", False), "on a dirt road": ("outdoor", False),
    "in a paved plaza": ("outdoor", False), "in an empty parking lot": ("outdoor", False),
    "on a wooden deck": ("outdoor", False), "on a snowy field": ("outdoor", True), "in a desert": ("outdoor", True),
    "on a wooden desk": ("indoor", False), "on a dining table": ("indoor", False),
    "on a tiled floor": ("indoor", False), "on a living room rug": ("indoor", False),
    "on an office floor": ("indoor", False), "on a kitchen counter": ("indoor", True),
    "on a bedroom carpet": ("indoor", True),
}

SOURCES = {"the sun": False, "a lamp": False, "a spotlight": False, "a flashlight": True, "a lantern": True}

# Wordings that name a side. {obj}: "a cow" or "a cow and a bench"; {side}: the light side for
# "light" wordings, the shadow side for "shadow" wordings. (singular, plural) forms.
DIR_WORDINGS = {  # id -> (phrasing, singular, plural, held_out)
    "L1": ("light", "{obj} {scene}, lit by {source} from the {side}", None, False),
    "L2": ("light", "{obj} {scene}, with {source} on the {side}", None, False),
    "L3": ("light", "{obj} {scene}, light from {source} coming from the {side}", None, False),
    "L4": ("light", "a photo of {obj} {scene}, {source} shining from the {side}", None, False),
    "L5": ("light", "{obj} {scene}, {source} low on the {side}", None, True),
    "S1": ("shadow", "{obj} {scene} under {source}, its shadow falls to the {side}",
           "{obj} {scene} under {source}, their shadows fall to the {side}", False),
    "S2": ("shadow", "a photo of {obj} {scene} lit by {source}, casting a shadow to the {side}",
           "a photo of {obj} {scene} lit by {source}, casting shadows to the {side}", False),
    "S3": ("shadow", "{obj} {scene} under {source}, the shadow points to the {side}",
           "{obj} {scene} under {source}, the shadows point to the {side}", False),
    "S4": ("shadow", "{obj} {scene} lit by {source}, with its shadow on the {side}",
           "{obj} {scene} lit by {source}, with their shadows on the {side}", False),
    "S5": ("shadow", "{obj} {scene} lit by {source}, its shadow stretching to the {side} of the frame",
           "{obj} {scene} lit by {source}, their shadows stretching to the {side} of the frame", True),
}

# Wordings with no direction and no light source: sunny or overcast are both valid answers.
NODIR_WORDINGS = {  # id -> (template, held_out)
    "N1": ("a photo of {obj} {scene}", False),
    "N2": ("{obj} {scene}", False),
    "N3": ("a picture of {obj} {scene}", False),
    "N4": ("an image showing {obj} {scene}", True),
}

N_HELD_PAIRS = 48  # seen object-scene pairs kept out of training, for the in-distribution test

# ------------------------------------------------------------------ blocks and sizes

N_TEST, N_VAL = 96, 24  # per test/validation block

BLOCKS = {  # name -> (group, plain description)
    "train_single": ("train", "one object, light from left or right"),
    "train_pairs": ("train", "two objects, light from left or right"),
    "train_nodir_single": ("train", "one object, no direction"),
    "train_nodir_pairs": ("train", "two objects, no direction"),
    "id_single": ("ID", "seen words, held-out object-scene pair; one object"),
    "id_pairs": ("ID", "seen words, held-out object-scene pairs; two objects"),
    "id_nodir": ("ID", "seen words, held-out object-scene pair; no direction"),
    "new_object": ("OOD", "unseen object; everything else seen"),
    "new_scene": ("OOD", "unseen scene; everything else seen"),
    "new_source": ("OOD", "unseen light source; everything else seen"),
    "new_wording": ("OOD", "unseen wording; everything else seen"),
    "all_new": ("OOD", "unseen object, scene, light source and wording"),
    "ood_pairs": ("OOD", "two unseen objects; everything else seen"),
    "ood_nodir": ("OOD", "no direction; unseen object, scene or wording (a third each)"),
}
TRAIN_SIZES = {"train_single": 2160, "train_pairs": 240, "train_nodir_single": 480, "train_nodir_pairs": 120}
TEST_BLOCKS = [b for b, (g, _) in BLOCKS.items() if g != "train"]


def seen(d: dict) -> list[str]:
    return [k for k, v in d.items() if not (v if isinstance(v, bool) else v[-1])]


def held(d: dict) -> list[str]:
    return [k for k, v in d.items() if (v if isinstance(v, bool) else v[-1])]


PLURAL_NOUNS = {"scissors": "a pair of scissors"}


def with_article(noun: str) -> str:
    if noun in PLURAL_NOUNS:
        return PLURAL_NOUNS[noun]
    return ("an " if noun[0] in "aeiou" else "a ") + noun


def held_out_pairs(seed: int = SEED, n: int = N_HELD_PAIRS) -> set[tuple[str, str]]:
    """n seen (object, scene) pairs, spread evenly: each seen scene gets n / #scenes objects, and no
    object is held out more than twice, so every object and scene keeps most pairs in training."""
    rng = random.Random(seed + 7)
    objs, scenes = seen(OBJECTS), seen(SCENES)
    count = {o: 0 for o in objs}
    pairs = set()
    per_scene = n // len(scenes)
    for s in scenes:
        order = sorted(objs, key=lambda o: (count[o], rng.random()))
        for o in order[:per_scene]:
            pairs.add((o, s))
            count[o] += 1
    return pairs


# ------------------------------------------------------------------ making prompts

def make_prompt(objects: list[str], scene: str, wording: str, direction: str | None, source: str | None) -> dict:
    """One prompt row (without split/block/id) from its factors."""
    obj = " and ".join(with_article(o) for o in objects)
    if direction is None:
        text, phrasing = NODIR_WORDINGS[wording][0].format(obj=obj, scene=scene), "none"
    else:
        phrasing, singular, plural, _ = DIR_WORDINGS[wording]
        tpl = plural if (len(objects) > 1 and plural) else singular
        side = direction if phrasing == "light" else opposite(direction)
        text = tpl.format(obj=obj, scene=scene, source=source, side=side)
    return {"prompt": text, "direction": direction, "phrasing": phrasing, "wording": wording, "template": wording,
            "objects": list(objects), "scene": scene, "setting": SCENES[scene][0], "source": source,
            "n_objects": len(objects), "expects_shadow": True if direction else None,
            "unseen": unseen_factors(objects, scene, wording, source)}


def unseen_factors(objects, scene, wording, source) -> list[str]:
    """Which factors of a prompt are held out ('object', 'scene', 'source', 'wording'), plus
    'combination' if all values are seen but an object-scene pair is held out."""
    out = []
    if any(OBJECTS[o][1] for o in objects):
        out.append("object")
    if SCENES[scene][1]:
        out.append("scene")
    if source is not None and SOURCES[source]:
        out.append("source")
    if (DIR_WORDINGS[wording][3] if wording in DIR_WORDINGS else NODIR_WORDINGS[wording][1]):
        out.append("wording")
    if not out and any((o, scene) in HELD_PAIRS for o in objects):
        out.append("combination")
    return out


HELD_PAIRS = held_out_pairs()


def _balanced(values: list, n: int, rng: random.Random) -> list:
    """n items from values, each used as equally often as possible, in random order."""
    vals = list(values)
    rng.shuffle(vals)
    out = (vals * (n // len(vals) + 1))[:n]
    rng.shuffle(out)
    return out


def _spec(block: str):
    """What each block draws from: (object choices, n objects, scene choices, source choices,
    wording choices, directional?, extra test on the object-scene pairs)."""
    O_s, O_h, S_s, S_h = seen(OBJECTS), held(OBJECTS), seen(SCENES), held(SCENES)
    L_s, L_h = seen(SOURCES), held(SOURCES)
    W_s = [w for w in seen(DIR_WORDINGS)]
    W_h = [w for w in held(DIR_WORDINGS)]
    N_s, N_h = seen(NODIR_WORDINGS), held(NODIR_WORDINGS)
    not_held = lambda objs, s: all((o, s) not in HELD_PAIRS for o in objs)  # noqa: E731
    all_held = lambda objs, s: all((o, s) in HELD_PAIRS for o in objs)  # noqa: E731
    anything = lambda objs, s: True  # noqa: E731
    return {
        "train_single": (O_s, 1, S_s, L_s, W_s, True, not_held),
        "train_pairs": (O_s, 2, S_s, L_s, W_s, True, not_held),
        "train_nodir_single": (O_s, 1, S_s, None, N_s, False, not_held),
        "train_nodir_pairs": (O_s, 2, S_s, None, N_s, False, not_held),
        "id_single": (O_s, 1, S_s, L_s, W_s, True, all_held),
        "id_pairs": (O_s, 2, S_s, L_s, W_s, True, all_held),
        "id_nodir": (O_s, 1, S_s, None, N_s, False, all_held),
        "new_object": (O_h, 1, S_s, L_s, W_s, True, anything),
        "new_scene": (O_s, 1, S_h, L_s, W_s, True, anything),
        "new_source": (O_s, 1, S_s, L_h, W_s, True, not_held),
        "new_wording": (O_s, 1, S_s, L_s, W_h, True, not_held),
        "all_new": (O_h, 1, S_h, L_h, W_h, True, anything),
        "ood_pairs": (O_h, 2, S_s, L_s, W_s, True, anything),
        # ood_nodir is three sub-blocks, see make_block
        "ood_nodir:object": (O_h, 1, S_s, None, N_s, False, anything),
        "ood_nodir:scene": (O_s, 1, S_h, None, N_s, False, anything),
        "ood_nodir:wording": (O_s, 1, S_s, None, N_h, False, not_held),
    }[block]


def _draw(block: str, n: int, rng: random.Random, taken: set[str]) -> list[dict]:
    """n distinct prompts for one block. Direction x phrasing is exactly balanced; objects, scenes,
    sources and wordings are spread as evenly as the block's rules allow."""
    objs, k, scenes, sources, wordings, directional, ok = _spec(block)
    if directional:
        if n % 4:
            raise ValueError(f"{block}: size {n} must be a multiple of 4 to balance direction x phrasing")
        cells = [(d, p) for d in ("left", "right") for p in ("light", "shadow")] * (n // 4)
        rng.shuffle(cells)
        by_phr = {p: [w for w in wordings if DIR_WORDINGS[w][0] == p] for p in ("light", "shadow")}
        w_cols = {p: _balanced(by_phr[p], n, rng) for p in by_phr}
    else:
        cells = [(None, "none")] * n
    obj_col = [_balanced(objs, n, rng) for _ in range(k)]
    scene_col = _balanced(scenes, n, rng)
    src_col = _balanced(sources, n, rng) if sources else [None] * n
    nod_col = _balanced(wordings, n, rng) if not directional else None
    rows = []
    for i, (d, p) in enumerate(cells):
        o = [obj_col[j][i] for j in range(k)]
        s, src = scene_col[i], src_col[i]
        w = w_cols[p][i] if directional else nod_col[i]
        for attempt in range(10_000):
            if len(set(o)) == k and ok(o, s):
                row = make_prompt(o, s, w, d, src)
                if row["prompt"] not in taken:
                    break
            # redraw the free factors of this row, keeping direction and phrasing
            o = rng.sample(objs, k)
            s = rng.choice(scenes)
            src = rng.choice(sources) if sources else None
            w = rng.choice(by_phr[p]) if directional else rng.choice(wordings)
        else:
            raise RuntimeError(f"{block}: could not find {n} distinct prompts")
        taken.add(row["prompt"])
        rows.append(row)
    return rows


def build_all(seed: int = SEED) -> list[dict]:
    """Every prompt, with split ('train' / 'val' / 'test'), block and id. Deterministic for a seed."""
    rng = random.Random(seed)
    taken: set[str] = set()
    out = []

    def add(rows, split, block):
        for i, r in enumerate(rows):
            out.append({"id": f"{split}-{block}-{i:04d}", "split": split, "block": block,
                        "group": BLOCKS[block][0], **r})

    for block, n in TRAIN_SIZES.items():
        add(_draw(block, n, rng, taken), "train", block)
    for block in TEST_BLOCKS:
        n = N_TEST + N_VAL
        if block == "ood_nodir":
            rows = []
            for sub, m in zip(("object", "scene", "wording"), (40, 40, 40)):
                rows += _draw(f"ood_nodir:{sub}", m, rng, taken)
        else:
            rows = _draw(block, n, rng, taken)
        test, val = split_test_val(rows, N_VAL, rng)
        add(test, "test", block)
        add(val, "val", block)
    return out


def split_test_val(rows: list[dict], n_val: int, rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Validation keeps the block's balance: an equal share of every direction x phrasing cell
    (and of each sub-block for ood_nodir)."""
    cells: dict[tuple, list[dict]] = {}
    for r in rows:
        cells.setdefault((r["direction"], r["phrasing"], tuple(r["unseen"])), []).append(r)
    val, frac = [], n_val / len(rows)
    for key in sorted(cells, key=str):
        c = cells[key]
        rng.shuffle(c)
        val += c[:round(len(c) * frac)]
    val_ids = {id(r) for r in val}
    return [r for r in rows if id(r) not in val_ids], val


def balanced_sample(rows: list[dict], n: int, seed: int, keys=("direction", "template")) -> list[dict]:
    """Up to n rows, spread as evenly as possible over the combinations of `keys`."""
    rng = random.Random(seed)
    cells: dict[tuple, list[dict]] = {}
    for r in rows:
        cells.setdefault(tuple(r.get(k) for k in keys), []).append(r)
    for v in cells.values():
        rng.shuffle(v)
    out, k = [], 0
    while len(out) < n and any(k < len(v) for v in cells.values()):
        for key in sorted(cells, key=str):
            if k < len(cells[key]) and len(out) < n:
                out.append(cells[key][k])
        k += 1
    return out


# ------------------------------------------------------------------ independent check of the text

_SRC = "|".join(re.escape(s) for s in SOURCES)
_LIGHT = re.compile(rf"(?:lit by (?:{_SRC}) from|with (?:{_SRC}) on|coming from|shining from|low on) the (left|right)")
_SHADOW = re.compile(r"(?:shadows? (?:falls?|points?) to|casting (?:a )?shadows? to|shadows? on|"
                     r"shadows? stretching to) the (left|right)")


def direction_from_text(prompt: str) -> str | None:
    """Reads the light side back from the sentence alone (a check that the stored direction is right).
    Returns None if the sentence names no side; raises if it names two or contradicts itself."""
    light = {m.group(1) for m in _LIGHT.finditer(prompt)}
    shadow = {opposite(m.group(1)) for m in _SHADOW.finditer(prompt)}
    found = light | shadow
    if len(found) > 1:
        raise ValueError(f"conflicting directions in {prompt!r}")
    if found:
        return found.pop()
    if re.search(r"\b(left|right)\b", prompt):
        raise ValueError(f"unrecognised direction phrase in {prompt!r}")
    return None