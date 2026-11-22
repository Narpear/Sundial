"""What we label, and how the blind label set is built. Standard library only.

WHAT GETS LABELLED
200 untuned SD3.5-Medium images, one per prompt (LABEL_SET_SPEC below). Most come from training
prompts, 16 from each kind of test (including indoor scenes with one lamp), 16 with two objects,
20 with no direction asked, and 20 overcast images where we expect no clear shadow.
Within each split, left and right (and each wording) are equally represented.
A separate PRACTICE set of 12 (never overlapping the main set) is for a calibration round:
label it together, discuss, agree on the rules. Its labels are not used.

HOW THE SET IS KEPT BLIND
Every image gets a new random-looking id, so file names reveal nothing. key.json maps each id to
its prompt and requested direction; the labeling app never sends key.json to the browser.

HIDDEN REPEATS (quality control)
10 of the 200 images appear a second time under a different id, far away in the order. If someone
labels an image and its repeat differently, their labels are less consistent. Repeats are left out
of the agreement numbers and the final labels.

key.json also stores each image's SHA-256 fingerprint, so the labeling app can confirm that all
three of us are labelling exactly the same image files (they are shared as a zip, not via git).
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import shutil
from pathlib import Path

from sundial.prompts import BLOCKS, TEST_BLOCKS, balanced_sample

# Default label set for checking the reward on the v2 prompts: 12 validation prompts from every
# test block (never test prompts, which stay untouched), plus a 12-image practice round from training.
# Keys are "<split>/<block>". (base200, labelled earlier, came from the v1 prompt pool and keeps its own key.json.)
LABEL_SET_SPEC = {f"val/{b}": 12 for b in TEST_BLOCKS}
PRACTICE_SPEC = {"train/train_single": 12}

KEY_FIELDS = ("prompt_id", "prompt", "direction", "split", "block", "template", "phrasing", "objects",
              "scene", "setting", "source", "expects_shadow", "seed")


def group_of(r: dict) -> str:
    """'<split>/<block>' for v2 prompts; just the split name for v1 prompts (base200)."""
    return f"{r['split']}/{r['block']}" if r.get("block") else r["split"]


def stable_int(*parts) -> int:
    """A number derived from text, the same on every computer (unlike Python's hash())."""
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def select_label_prompts(rows: list[dict], spec: dict = LABEL_SET_SPEC, practice: dict = PRACTICE_SPEC,
                         seed: int = 0) -> list[dict]:
    """Prompt rows tagged purpose "main" or "practice"; the two never share a prompt."""
    by = collections.defaultdict(list)
    for r in rows:
        by[group_of(r)].append(r)
    chosen: list[dict] = []
    for purpose, sp in (("main", spec), ("practice", practice)):
        for split, n in sp.items():
            taken = {r["id"] for r in chosen}
            pool = [r for r in by[split] if r["id"] not in taken]
            if len(pool) < n:
                raise ValueError(f"group {split} has {len(pool)} prompts left, need {n}")
            chosen += [dict(r, purpose=purpose) for r in balanced_sample(pool, n, seed + stable_int(split, purpose),
                                                                         keys=("direction", "phrasing"))]
    return chosen


def label_id(set_name: str, source_image_id: str, kind: str) -> str:
    return hashlib.sha1(f"{set_name}|{source_image_id}|{kind}".encode()).hexdigest()[:12]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def labels_exist(labels_dir: Path) -> bool:
    d = Path(labels_dir)
    return d.exists() and any(p.suffix == ".jsonl" and p.stat().st_size > 0 for p in d.iterdir())


def build_label_set(run_dir: Path, out_dir: Path, set_name: str, purpose: str = "main", n_repeats: int = 10,
                    seed: int = 0, labels_dir: Path | None = None, force: bool = False) -> dict:
    """Copies the run's images for `purpose` into a blind label set, rebuilding it from scratch.

    Refuses if labels already exist for this set (rebuilding could change what they refer to).
    Ids are deterministic, so force=True is safe only if the run and settings are unchanged."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    if labels_dir is not None and labels_exist(labels_dir) and not force:
        raise FileExistsError(f"labels already exist in {labels_dir}; refusing to rebuild {set_name}")
    manifest = [json.loads(l) for l in (run_dir / "manifest.jsonl").read_text().splitlines() if l.strip()]
    originals = [m for m in manifest if m.get("purpose", "main") == purpose]
    if not originals:
        raise ValueError(f"no images with purpose {purpose!r} in {run_dir}")
    if n_repeats > len(originals):
        raise ValueError(f"cannot repeat {n_repeats} of {len(originals)} images")
    repeats = random.Random(seed).sample(originals, n_repeats)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "images").mkdir(parents=True)
    key = {}
    for kind, items in (("original", originals), ("repeat", repeats)):
        for m in items:
            lid = label_id(set_name, m["image_id"], kind)
            dst = out_dir / "images" / f"{lid}.png"
            shutil.copyfile(run_dir / m["path"], dst)
            key[lid] = {"kind": kind, "source_image_id": m["image_id"],
                        "source_label_id": label_id(set_name, m["image_id"], "original"),
                        **{f: m.get(f) for f in KEY_FIELDS}, "sha256": sha256_file(dst)}
    info = {"set_name": set_name, "purpose": purpose, "source_run": str(run_dir), "seed": seed,
            "n_images": len(key), "n_original": len(originals), "n_repeat": n_repeats,
            "model": originals[0].get("model", "unknown")}
    (out_dir / "key.json").write_text(json.dumps(key, indent=1, sort_keys=True))
    (out_dir / "set.json").write_text(json.dumps(info, indent=2))
    write_set_report(out_dir, key, info)
    return info


def load_key(set_dir: Path) -> dict:
    return json.loads((Path(set_dir) / "key.json").read_text())


def write_set_report(out_dir: Path, key: dict, info: dict) -> None:
    """data/labelsets/<set>/report.md: what is in the set, in plain words."""
    orig = [v for v in key.values() if v["kind"] == "original"]
    by = collections.defaultdict(list)
    for v in orig:
        by[group_of(v)].append(v)
    L = [f"# Label set `{info['set_name']}`", "",
         f"**{info['n_images']} images to label**: {info['n_original']} different images plus "
         f"{info['n_repeat']} hidden repeats (the same image shown twice, to check consistency). "
         f"Made by: {info['model']}. Purpose: {info['purpose']}.", "",
         "Please do not open `key.json` until you have finished labelling: it contains the prompts.", "",
         "## What the images were asked to show", ""]
    L += ["| Group | What it is | Images | Light asked from the left | ... from the right | No direction asked |",
          "| --- | --- | --- | --- | --- | --- |"]
    for s in sorted(by):
        v = by[s]
        what = BLOCKS.get(s.split("/")[-1], ("", ""))[1]
        L.append(f"| `{s}` | {what} | {len(v)} | {sum(x['direction'] == 'left' for x in v)} | "
                 f"{sum(x['direction'] == 'right' for x in v)} | {sum(x['direction'] is None for x in v)} |")
    light = sum(v["phrasing"] == "light" for v in orig)
    shadow = sum(v["phrasing"] == "shadow" for v in orig)
    L += ["", f"Of the prompts with a direction, {light} name where the light is and {shadow} name where the "
          "shadow falls, so we can compare whether SD3.5 handles the two kinds of sentence differently.",
          "", f"{len({o for v in orig for o in v['objects']})} different objects and "
          f"{len({v['scene'] for v in orig})} different scenes appear."]
    (Path(out_dir) / "report.md").write_text("\n".join(L) + "\n")