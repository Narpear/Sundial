"""Bring an older baseline evaluation (results/<run>/: manifest.jsonl + pairs.jsonl, e.g. LGTM) into the evaluation
bundle layout read by scripts/evaluation/eval_*.py, rescoring every image with today's rule.

    python scripts/evaluation/import_baseline.py --results results/test_sd35_lgtm --out sundial_eval/test/lgtm

Writes <out>/ (prompts with a direction) and <out>/../nodir/<name>/ (prompts without): manifest.jsonl (ids
<prompt id>-n<seed>, the original prompt with its direction words), pairs.jsonl and scores.csv. The offset is
recomputed from the raw SSIS pairs (confidence 0.3, mirrored image used when the original has no trusted pair), the
same as every other model. PickScore is taken from --pickscore (JSON lines with image_id, pickscore) if given.
Images are linked from --images (a folder of <image_id>.png) if given; without images the model is still in every
table and test, but not in example grids.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sundial.reward.direction import measured_offset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--images", type=Path, default=None)
    ap.add_argument("--pickscore", type=Path, default=None)
    a = ap.parse_args()
    man = [json.loads(l) for l in (a.results / "manifest.jsonl").open()]
    pairs = {}
    for p in map(json.loads, (a.results / "pairs.jsonl").open()):
        pairs.setdefault(p["image_id"], {})[bool(p.get("flipped"))] = p
    ps = {}
    if a.pickscore:
        ps = {r["image_id"]: r["pickscore"] for r in map(json.loads, a.pickscore.open())}
    sets = {False: a.out, True: a.out.parent / "nodir" / a.out.name}
    rows = {False: [], True: []}
    for m in man:
        rows[not m.get("direction")].append(m)
    for nodir, folder in sets.items():
        (folder / "images").mkdir(parents=True, exist_ok=True)
        mo, po, so = [], [], []
        for m in rows[nodir]:
            iid = m["image_id"]
            p = pairs.get(iid, {})
            orig, flip = p.get(False), p.get(True)
            off = measured_offset(orig["pairs"] if orig else [], flip["pairs"] if flip else None,
                                  (orig or flip or {"hw": [512, 512]})["hw"][1])
            prompt = m.get("prompt_original") or m.get("prompt")
            mo.append({"image_id": iid, "id": f"{m['prompt_id']}-n{m['seed']}", "prompt": prompt,
                       "direction": m.get("direction"), "path": f"images/{iid}.png", "seed": m["seed"]})
            po.append({"image_id": iid, "hw": (orig or {}).get("hw"), "pairs": (orig or {}).get("pairs", []),
                       "mirror_pairs": (flip or {}).get("pairs")})
            so.append({"image_id": iid, "direction": m.get("direction") or "",
                       "offset": "" if off is None else f"{off:.4f}",
                       "pickscore": f"{ps[iid]:.4f}" if iid in ps else ""})
            if a.images and (a.images / f"{iid}.png").exists() and not (folder / "images" / f"{iid}.png").exists():
                os.symlink((a.images / f"{iid}.png").resolve(), folder / "images" / f"{iid}.png")
        (folder / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mo))
        (folder / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in po))
        with (folder / "scores.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["image_id", "direction", "offset", "pickscore"])
            w.writeheader()
            w.writerows(so)
        print(f"{folder}: {len(mo)} images")


if __name__ == "__main__":
    main()
