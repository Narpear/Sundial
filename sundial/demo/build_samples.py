"""Sample prompts for the poster demo, with the images both models made for them on the test set.

The samples are test prompts (data/prompts/test.jsonl) where SUNDIAL put the shadow on the correct side by SSIS
on both test seeds and the untuned model did not on either (117 such prompts; one to two picked per test block).
They are chosen to show the effect, not a random draw: the poster's numbers are the test-set rates.

Reads sundial_eval.zip (the team's evaluation bundle) without unpacking it; writes runs/demo/samples/ (JPEGs,
git-ignored) and runs/demo/samples.json. No GPU needed, so the samples work with the Modal app asleep.

  python -m sundial.demo.build_samples [--zip sundial_eval.zip]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/demo"
SEED = 1000
MODELS = {"untuned": "untrained", "sundial": "sftrl_ssis_s300"}
BLOCK_LABEL = {"id_single": "Seen setting", "id_pairs": "Two objects", "new_object": "New object",
               "new_scene": "New scene", "new_source": "New light source", "new_wording": "New wording",
               "all_new": "Everything new", "ood_pairs": "New pair"}
SAMPLES = [
    "a fire hydrant in an empty parking lot lit by a lamp, its shadow stretching to the right of the frame",
    "a bottle on an office floor lit by a flashlight, with its shadow on the right",
    "a dog and a vase on a tiled floor under the sun, their shadows fall to the left",
    "a photo of a giraffe in an empty parking lot, the sun shining from the left",
    "a vase on a dirt road lit by a spotlight, with its shadow on the left",
    "a photo of an elephant and a teddy bear in an empty parking lot lit by a lamp, casting shadows to the right",
    "a backpack on a tiled floor, a lamp low on the left",
    "a motorcycle on a snowy field, a lantern low on the right",
]


def side(offset: str, direction: str) -> str:
    """SSIS outcome as in the evaluation: correct / wrong at 0.3 object widths, else unclear."""
    if not offset:
        return "no shadow found"
    o = float(offset) * (1 if direction == "left" else -1)
    return "correct" if o >= 0.3 else "wrong" if o <= -0.3 else "unclear"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, default=ROOT / "sundial_eval.zip")
    a = ap.parse_args()
    z = zipfile.ZipFile(a.zip)
    prompts = {json.loads(l)["prompt"]: json.loads(l) for l in (ROOT / "data/prompts/test.jsonl").open()}
    (OUT / "samples").mkdir(parents=True, exist_ok=True)
    from PIL import Image
    found = {}
    for key, folder in MODELS.items():
        base = f"sundial_eval/test/{folder}/"
        man = [json.loads(l) for l in z.read(base + "manifest.jsonl").decode().splitlines()]
        sc = {r["image_id"]: r for r in csv.DictReader(io.StringIO(z.read(base + "scores.csv").decode()))}
        for m in man:
            if m["prompt"] in SAMPLES and m["seed"] == SEED:
                found[(m["prompt"], key)] = (base + m["path"], side(sc[m["image_id"]]["offset"], m["direction"]))
    out = []
    for i, p in enumerate(SAMPLES):
        meta = prompts[p]
        row = {"prompt": p, "seed": SEED, "direction": meta["direction"], "phrasing": meta["phrasing"],
               "block": BLOCK_LABEL.get(meta["block"], meta["block"]), "objects": meta["objects"]}
        for key in MODELS:
            src, outcome = found[(p, key)]
            name = f"s{i:02d}_{key}.jpg"
            Image.open(io.BytesIO(z.read(src))).convert("RGB").save(OUT / "samples" / name, quality=92)
            row[key] = f"/samples/{name}"
            row[f"{key}_ssis"] = outcome
        out.append(row)
        print(f"{row['block']:16s} untuned {row['untuned_ssis']:8s} sundial {row['sundial_ssis']:8s} {p}")
    (OUT / "samples.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {len(out)} samples to {OUT}")


if __name__ == "__main__":
    main()
