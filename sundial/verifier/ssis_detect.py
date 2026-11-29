"""Run SSISv2 on a folder of images (and their mirrors) and save every object-shadow pair.

Runs inside the SSIS environment only (Modal image in modal_ssis.py). It needs
torch, detectron2, AdelaiDet (SSIS), OpenCV and numpy, so nothing else in the repo imports it.
It makes NO left/right decision: sundial/reward/direction.py scores the saved pairs, so the reward can
change without running SSIS again.

Writes to --out:
  pairs.jsonl      one line per image (and per mirror, "flipped": true):
                   {"image_id", "flipped", "hw": [H, W], "n_instances", "pairs": [...]}
                   Each pair has, in pixel coordinates (x right, y down, origin top-left):
                     obj_score, sh_score         SSIS instance scores
                     obj_area, sh_area           mask area as a fraction of the image
                     obj_centre, sh_centre       mask centroids [x, y]
                     obj_bbox, sh_bbox           [x0, y0, x1, y1]
                     contact                     mean of object-mask pixels in the bottom 10% of its bbox
                     obj_offset, sh_offset       SSIS association offsets (logged, not used by the reward)
  raw/<id>.npz     masks + classes, for drawing overlays (not needed by the reward)
  stats.json       timing, GPU, versions

  python sundial/verifier/ssis_detect.py --ssis-root /opt/SSIS --images DIR --out DIR --flip
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

OBJECT, SHADOW = 0, 1  # SOBA category order (checked on the SSIS demo photos in the smoke test, T0)
BAND_FRAC = 0.10
CKPT = "tools/output/SSISv2_MS_R_101_bifpn_with_offset_class_maskiouv2_da_bl/model_ssisv2_final.pth"


def build_predictor(ssis_root: Path, score_th: float):
    sys.path.insert(0, str(ssis_root))
    from adet.config import get_cfg
    from detectron2.engine.defaults import DefaultPredictor

    cfg = get_cfg()
    cfg.merge_from_file(str(ssis_root / "configs/SSIS/MS_R_101_BiFPN_SSISv2_demo.yaml"))
    cfg.MODEL.WEIGHTS = str(ssis_root / CKPT)
    # the official demo's thresholds; the real confidence cut is applied later, in sundial/reward/direction.py
    cfg.MODEL.FCOS.INFERENCE_TH_TEST = score_th
    cfg.MODEL.RETINANET.SCORE_THRESH_TEST = score_th
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = score_th
    cfg.freeze()
    return DefaultPredictor(cfg), cfg


def _np(x):
    return x.cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _bbox(m):
    ys, xs = np.nonzero(m)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def _centre(m):
    ys, xs = np.nonzero(m)
    return [float(xs.mean()), float(ys.mean())]


def contact_point(m, band_frac=BAND_FRAC):
    ys, xs = np.nonzero(m)
    y0, y1 = ys.min(), ys.max()
    sel = ys >= y1 - band_frac * (y1 - y0 + 1)
    return [float(xs[sel].mean()), float(ys[sel].mean())]


def extract_pairs(cls, score, assoc, offset, masks):
    """SSIS instances -> list of pair dicts (one object + one shadow sharing an association id)."""
    H, W = masks.shape[1:] if len(masks) else (1, 1)
    out = []
    for pid in sorted(set(int(a) for a in assoc)):
        idx = np.nonzero(assoc == pid)[0]
        c = cls[idx]
        if len(idx) != 2 or sorted(c.tolist()) != [OBJECT, SHADOW]:
            continue  # SSIS should always pair one object with one shadow; skip anything else
        o, s = idx[c == OBJECT][0], idx[c == SHADOW][0]
        om, sm = masks[o], masks[s]
        if om.sum() == 0 or sm.sum() == 0:
            continue
        out.append(dict(
            pair=pid,
            obj_score=round(float(score[o]), 4), sh_score=round(float(score[s]), 4),
            obj_area=round(float(om.sum()) / (H * W), 6), sh_area=round(float(sm.sum()) / (H * W), 6),
            obj_centre=_centre(om), sh_centre=_centre(sm),
            obj_bbox=_bbox(om), sh_bbox=_bbox(sm),
            contact=contact_point(om),
            obj_offset=[float(v) for v in offset[o]], sh_offset=[float(v) for v in offset[s]],
        ))
    return out


def detect(pred, im):
    """SSIS on one BGR image -> (record, raw): record = {"hw", "n_instances", "pairs"} (as in pairs.jsonl),
    raw = (cls, score, assoc, masks) for the overlay files. Used by main() and by the training service."""
    with torch.no_grad():
        inst = pred(im)[0]["instances"]  # SSIS returns None when it finds nothing
    inst = inst.to("cpu") if inst is not None else None
    n = len(inst) if inst is not None else 0
    H, W = im.shape[:2]
    if n:
        cls = _np(inst.pred_classes).astype(int)
        score = _np(inst.scores).astype(float)
        assoc = np.asarray(inst.pred_associations, dtype=int)
        offset = _np(inst.offset).astype(float)
        masks = _np(inst.pred_masks).astype(bool)
    else:
        cls = assoc = np.zeros(0, int)
        score = np.zeros(0)
        offset = np.zeros((0, 2))
        masks = np.zeros((0, H, W), bool)
    record = dict(hw=[H, W], n_instances=n, pairs=extract_pairs(cls, score, assoc, offset, masks))
    return record, (cls, score, assoc, masks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssis-root", required=True, type=Path)
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--flip", action="store_true", help="also run on the horizontal mirror of each image")
    ap.add_argument("--score-th", type=float, default=0.1)
    args = ap.parse_args()

    (args.out / "raw").mkdir(parents=True, exist_ok=True)
    pred, cfg = build_predictor(args.ssis_root.resolve(), args.score_th)
    paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not paths:
        sys.exit(f"no images in {args.images}")

    with torch.no_grad():
        pred(cv2.imread(str(paths[0])))  # warm-up, not timed
    times = []
    with open(args.out / "pairs.jsonl", "w") as f:
        for p in paths:
            img = cv2.imread(str(p))  # BGR, as the official demo
            variants = [(False, img)] + ([(True, img[:, ::-1].copy())] if args.flip else [])
            for flipped, im in variants:
                torch.cuda.synchronize()
                t = time.time()
                record, (cls, score, assoc, masks) = detect(pred, im)
                torch.cuda.synchronize()
                times.append(time.time() - t)
                H, W = record["hw"]
                f.write(json.dumps(dict(image_id=p.stem, flipped=flipped, **record)) + "\n")
                np.savez_compressed(args.out / "raw" / f"{p.stem}{'__flip' if flipped else ''}.npz",
                                    cls=cls, score=score, pair=assoc, hw=np.array([H, W]),
                                    masks=np.packbits(masks.ravel()))
    stats = dict(n_calls=len(times), sec_per_image=float(np.mean(times)), gpu=torch.cuda.get_device_name(0),
                 peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9, score_th=args.score_th,
                 min_size_test=cfg.INPUT.MIN_SIZE_TEST, torch=torch.__version__)
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
