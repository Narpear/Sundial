"""The SUNDIAL reward in the form Flow-GRPO calls (replaces flow_grpo.rewards.multi_score).

Per batch: images -> PNG -> SSIS (image + mirror): the Modal service, or a local server on the same GPU when
SUNDIAL_SSIS_URL is set (sundial/verifier/ssis_server.py, used on NCSA Delta) -> PickScore here (against
"a photo of <objects> <scene>", preference.scoring_text) -> sundial/reward/combine.py with RewardConfig. Returns Flow-GRPO's ({"avg": rewards, <component>: values}, {}). Components that
do not apply to an image are -10, which Flow-GRPO's eval logging skips.

Evaluation calls (only_strict=False) also save every image, its SSIS output and a manifest line under
SUNDIAL_EVAL_DIR/step_<global step>/ in the format of results/<run>/ (manifest.jsonl + pairs.jsonl), so
scripts/evaluation/evaluate_run.py can score each checkpoint exactly like the baselines.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from sundial.reward.combine import reward as lighting_reward
from sundial.reward.config import RewardConfig
from sundial.reward.preference import PickScorer, load_norm, scoring_text

NA = -10.0  # Flow-GRPO's "not applicable" marker in eval logs


def _to_pil(images):
    import torch
    if isinstance(images, torch.Tensor):
        arr = (images.float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy().transpose(0, 2, 3, 1)
        return [Image.fromarray(a) for a in arr]
    return list(images)


def _png(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


class LocalSSIS:
    """Client for sundial/verifier/ssis_server.py; same interface as the Modal service (.detect.remote)."""

    def __init__(self, url: str, timeout: float = 600):
        self.url, self.timeout = url.rstrip("/"), timeout
        self.detect = self   # so callers can write ssis.detect.remote(pngs), as with Modal

    def remote(self, pngs: list[bytes]) -> list[dict]:
        import base64
        import urllib.request
        body = json.dumps({"pngs": [base64.b64encode(b).decode() for b in pngs]}).encode()
        req = urllib.request.Request(self.url + "/detect", data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"SSIS server error: {e.read().decode(errors='replace')}") from e
        if len(out["results"]) != len(pngs):
            raise RuntimeError(f"SSIS server returned {len(out['results'])} results for {len(pngs)} images")
        return out["results"]


def ssis_client():
    url = os.environ.get("SUNDIAL_SSIS_URL")
    if url:
        return LocalSSIS(url)
    import modal
    return modal.Cls.from_name("sundial-verifier", "SSISService")()


def make_reward_fn(device, weights: dict | None = None):
    """Flow-GRPO's reward_fn(images, prompts, metadata, ref_images=None, only_strict=True)."""
    cfg = RewardConfig(**(weights or {}))   # defaults: config.py (alpha 0.8, beta 0.5, gamma 0.1, R_cons v3, ...)
    norm = load_norm(Path(os.environ.get("SUNDIAL_PICKSCORE_NORM", "data/reward/pickscore_norm.json")))
    pick = PickScorer(device=str(device))
    ssis = ssis_client()
    eval_dir = Path(os.environ.get("SUNDIAL_EVAL_DIR", "/tmp/sundial_eval"))
    state = {"eval_name": "eval"}
    log_path = Path(os.environ.get("SUNDIAL_TRAIN_LOG", "/tmp/sundial_train_rewards.jsonl"))

    def _fn(images, prompts, metadata, ref_images=None, only_strict=True):
        pils = _to_pil(images)
        detections = ssis.detect.remote([_png(im) for im in pils])
        picks = pick(pils, [scoring_text(md["objects"], md.get("scene")) for md in metadata])
        rows = []
        for det, ps, md in zip(detections, picks, metadata):
            r = lighting_reward(det["pairs"], md.get("direction"), ps, norm, cfg,
                                mirror_pairs=det["mirror_pairs"], width=det["hw"][1],
                                n_objects=md.get("n_objects", len(md.get("objects", [])) or None))
            r.pop("config")
            r["gated"] = not r["shadow_found"]
            rows.append(r)
        out = {
            "avg": [r["reward"] for r in rows],
            "r_dir": [NA if r["r_dir"] is None else r["r_dir"] for r in rows],
            "r_cons": [r["r_cons"] for r in rows],
            "r_pref": [r["r_pref"] for r in rows],
            "shadow_found": [0.0 if r["gated"] else 1.0 for r in rows],
            "pickscore": list(picks),
        }
        if only_strict:  # training batch: one line per image, with the raw SSIS output, so any other
            # reward formulation can be re-scored offline on exactly these samples
            state["batch"] = state.get("batch", -1) + 1
            img_dir = log_path.parent / "train_images"
            save_images = os.environ.get("SUNDIAL_SAVE_TRAIN_IMAGES") == "1"
            if save_images:
                img_dir.mkdir(parents=True, exist_ok=True)
            with log_path.open("a") as f:
                for k, (im, det, md, p, r, ps) in enumerate(zip(pils, detections, metadata, prompts, rows, picks)):
                    sample_id = f"b{state['batch']:05d}_{k}"
                    if save_images:
                        im.save(img_dir / f"{sample_id}.png")
                    f.write(json.dumps({
                        "batch": state["batch"], "sample": sample_id, "prompt_id": md.get("id"), "prompt": p,
                        "block": md.get("block"), "direction": md.get("direction"),
                        "n_objects": md.get("n_objects"), "pickscore": ps, **r,
                        "hw": det["hw"], "pairs": det["pairs"], "mirror_pairs": det["mirror_pairs"],
                    }) + "\n")
        else:  # evaluation batch: keep everything, in the results/<run>/ format
            d = eval_dir / state["eval_name"]
            (d / "images").mkdir(parents=True, exist_ok=True)
            with (d / "manifest.jsonl").open("a") as fm, (d / "pairs.jsonl").open("a") as fp:
                for im, det, md, p, r in zip(pils, detections, metadata, prompts, rows):
                    image_id = f"{md['id']}_s0"
                    im.save(d / "images" / f"{image_id}.png")
                    fm.write(json.dumps({**md, "prompt_id": md["id"], "image_id": image_id, "prompt": p,
                                         "path": f"images/{image_id}.png", "model": "SD3.5-M + SUNDIAL LoRA",
                                         "reward": r["reward"], "r_dir": r["r_dir"], "r_cons": r["r_cons"],
                                         "r_pref": r["r_pref"]}) + "\n")
                    fp.write(json.dumps({"image_id": image_id, "flipped": False, "hw": det["hw"],
                                         "pairs": det["pairs"]}) + "\n")
                    fp.write(json.dumps({"image_id": image_id, "flipped": True, "hw": det["hw"],
                                         "pairs": det["mirror_pairs"]}) + "\n")
        return out, {}

    def set_eval_name(name: str):
        """Folder for the next evaluation's outputs (the training wrapper sets it to the global step)."""
        state["eval_name"] = name

    def set_batch(n: int):
        """After a resume: continue the batch numbering of train_rewards.jsonl."""
        state["batch"] = n

    _fn.set_eval_name = set_eval_name
    _fn.set_batch = set_batch
    return _fn
