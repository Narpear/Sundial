"""Draw what SSIS and the rule see, to check by eye: object masks blue, shadow masks red, foot point
white, foot -> shadow-centre line, verifier's light arrow yellow (pointing toward the light).
Needs numpy + Pillow (not part of the stdlib-only data env; any Python with them works).

  python scripts/verifier_overlays.py --images data/labelsets/base200/images --run runs/verifier/base200 \
      [--report data/verifier/base200/report.json] [--ids a b c] [--sheet sheet.png]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sundial.verifier.rule import Params, classify, foot  # noqa: E402


def load_masks(npz):
    z = np.load(npz)
    H, W = (int(x) for x in z["hw"])
    n = len(z["cls"])
    return z["cls"], np.unpackbits(z["masks"], count=n * H * W).reshape(n, H, W).astype(bool)


def draw(img_path, npz, record, params, caption=""):
    im = Image.open(img_path).convert("RGB")
    if record["flipped"]:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    base = np.asarray(im).astype(float)
    over = base.copy()
    cls, masks = load_masks(npz)
    for c, m in zip(cls, masks):
        col = np.array([40, 90, 255]) if c == 0 else np.array([255, 40, 40])
        over[m] = 0.45 * base[m] + 0.55 * col
    out = Image.fromarray(over.astype(np.uint8))
    d = ImageDraw.Draw(out)
    res = classify(record, params)
    for p in record["pairs"]:
        f = foot(p, params.contact)
        d.ellipse([f[0] - 4, f[1] - 4, f[0] + 4, f[1] + 4], outline="white", width=2)
        d.line([tuple(f), tuple(p["sh_centre"])], fill="white", width=2)
        d.text((p["obj_bbox"][0], max(0, p["obj_bbox"][1] - 11)),
               f"{p['obj_score']:.2f}/{p['sh_score']:.2f}", fill="yellow")
    if res["light"] and record["pairs"]:
        f = foot(record["pairs"][0], params.contact)
        L = 0.2 * im.size[0]
        e = (f[0] + res["light"][0] * L, f[1] + res["light"][1] * L)
        d.line([tuple(f), e], fill=(255, 220, 0), width=4)
        a = math.atan2(res["light"][1], res["light"][0])
        for s in (1, -1):
            d.line([e, (e[0] + 12 * math.cos(a + math.pi + s * 0.45), e[1] + 12 * math.sin(a + math.pi + s * 0.45))],
                   fill=(255, 220, 0), width=4)
    d.rectangle([0, im.size[1] - 30, im.size[0], im.size[1]], fill="black")
    d.text((4, im.size[1] - 28), f"verifier={res['label']} ({res['reason']}) used {res['n_used']}/{res['n_pairs']}",
           fill="white")
    d.text((4, im.size[1] - 14), caption[:80], fill=(200, 200, 200))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--run", required=True, type=Path, help="runs/verifier/<set> (pairs.jsonl + raw/)")
    ap.add_argument("--report", type=Path, help="report.json: use its tuned thresholds and captions")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--flips", action="store_true", help="also draw the mirrored images")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--sheet", type=Path, help="also write a contact sheet of the drawn images")
    ap.add_argument("--cols", type=int, default=4)
    args = ap.parse_args()
    params, human = Params(), {}
    if args.report:
        params = Params(**json.loads(args.report.read_text())["params"])
        for line in (args.report.parent / "predictions.jsonl").read_text().splitlines():
            r = json.loads(line)
            human[r["label_id"]] = r
    out = args.out or args.run / "overlays"
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for line in (args.run / "pairs.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if rec["flipped"] and not args.flips:
            continue
        if args.ids and rec["image_id"] not in args.ids:
            continue
        img = next(args.images.glob(rec["image_id"] + ".*"))
        tag = "__flip" if rec["flipped"] else ""
        h = human.get(rec["image_id"])
        cap = f"{rec['image_id']}{tag}" + (f"  human={h['final_label']} ({h['split']})" if h else "")
        o = draw(img, args.run / "raw" / f"{rec['image_id']}{tag}.npz", rec, params, cap)
        o.save(out / f"{rec['image_id']}{tag}.jpg", quality=88)
        tiles.append(o)
    print(f"{len(tiles)} overlays -> {out}")
    if args.sheet and tiles:
        s = 320
        rows = math.ceil(len(tiles) / args.cols)
        sheet = Image.new("RGB", (args.cols * s, rows * s), "white")
        for i, t in enumerate(tiles):
            sheet.paste(t.resize((s, s)), ((i % args.cols) * s, (i // args.cols) * s))
        sheet.save(args.sheet, quality=85)
        print(f"sheet -> {args.sheet}")


if __name__ == "__main__":
    main()
