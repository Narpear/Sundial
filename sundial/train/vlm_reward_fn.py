"""The VLM-judge reward in the form Flow-GRPO calls (the RQ2 baseline; replaces sundial/train/reward_fn.py).

Same structure as the SSIS reward (sundial/reward/combine.py), with the VLM as the judge:

    VLM sees no shadow (P(none) > P(left) and P(right)):   R = NO_SHADOW (-1) + gamma * R_pref   (the gate)
    otherwise, prompt asks for a side:                       R = alpha * r_vlm  + gamma * R_pref
    otherwise, prompt asks for none:                         R =                  gamma * R_pref

r_vlm (sundial/reward/vlm.py) is the VLM's light side, + when it is on the requested side, in [-1, 1]. alpha,
gamma, the gate value and R_pref (PickScore standardized against the untuned model, clipped) are exactly those
of the SSIS run (RewardConfig defaults, so --weights overrides work the same). The only term left out is R_cons:
the VLM gives one answer per image, not one per shadow. The VLM rarely answers "none" (on val_sd35 it saw a
shadow on 89% of the images where people saw none), so its gate fires far less often than SSIS's; that is a
property of the judge, kept on purpose. SSIS is not used during this run; the checkpoints are scored with SSIS
afterwards, like every other model.

The VLM runs as a local server (sundial/reward/vlm_server.py) at SUNDIAL_VLM_URL.
"""
from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path

from sundial.reward.config import RewardConfig
from sundial.reward.direction import NO_SHADOW
from sundial.reward.preference import PickScorer, load_norm, r_pref as standardize, scoring_text
from sundial.reward.vlm import r_vlm
from sundial.train.reward_fn import NA, _png, _to_pil


class VLMClient:
    def __init__(self, url: str, timeout: float = 900):
        self.url, self.timeout = url.rstrip("/"), timeout

    def score(self, pngs: list[bytes]) -> list[dict]:
        body = json.dumps({"pngs": [base64.b64encode(b).decode() for b in pngs]}).encode()
        req = urllib.request.Request(self.url + "/score", data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"VLM server error: {e.read().decode(errors='replace')}") from e
        if len(out["results"]) != len(pngs):
            raise RuntimeError(f"VLM server returned {len(out['results'])} results for {len(pngs)} images")
        return out["results"]


def vlm_reward(light_score: float, direction: str | None, pickscore: float | None, norm: dict | None,
               cfg: RewardConfig, shadow_found: bool = True) -> dict:
    """The number training uses for one image (standard library; tested in tests/test_vlm_reward.py).
    shadow_found: the VLM's own call (vlm.combine: max(P left, P right) > P none); False -> the gate."""
    d = r_vlm(light_score, direction) if shadow_found else None
    p = None if pickscore is None else standardize(pickscore, norm, cfg.pref_clip_low, cfg.pref_clip_high)
    pref = 0.0 if p is None else cfg.gamma * p
    if not shadow_found:
        terms = {"dir": NO_SHADOW, "pref": pref}
    else:
        terms = {"dir": 0.0 if d is None else cfg.alpha * d, "pref": pref}
    return {"reward": sum(terms.values()), "terms": terms, "r_vlm": d, "r_pref": p, "shadow_found": shadow_found}


def make_vlm_reward_fn(device, weights: dict | None = None):
    """Flow-GRPO's reward_fn(images, prompts, metadata, ref_images=None, only_strict=True)."""
    cfg = RewardConfig(**(weights or {}))
    norm = load_norm(Path(os.environ.get("SUNDIAL_PICKSCORE_NORM", "data/reward/pickscore_norm.json")))
    pick = PickScorer(device=str(device))
    vlm = VLMClient(os.environ["SUNDIAL_VLM_URL"])
    eval_dir = Path(os.environ.get("SUNDIAL_EVAL_DIR", "/tmp/sundial_eval"))
    log_path = Path(os.environ.get("SUNDIAL_TRAIN_LOG", "/tmp/sundial_train_rewards.jsonl"))
    state = {"eval_name": "eval", "batch": int(os.environ.get("SUNDIAL_START_BATCH", "0")) - 1}

    def _fn(images, prompts, metadata, ref_images=None, only_strict=True):
        pils = _to_pil(images)
        judged = vlm.score([_png(im) for im in pils])
        picks = pick(pils, [scoring_text(md["objects"], md.get("scene")) for md in metadata])
        rows = [vlm_reward(j["light_score"], md.get("direction"), ps, norm, cfg, j["shadow_found"])
                for j, ps, md in zip(judged, picks, metadata)]
        out = {
            "avg": [r["reward"] for r in rows],
            "r_vlm": [NA if r["r_vlm"] is None else r["r_vlm"] for r in rows],
            "r_pref": [r["r_pref"] for r in rows],
            "vlm_shadow_found": [1.0 if j["shadow_found"] else 0.0 for j in judged],
            "pickscore": list(picks),
        }
        if only_strict:   # training batch: one line per image
            state["batch"] += 1
            with log_path.open("a") as f:
                for k, (md, p, r, j, ps) in enumerate(zip(metadata, prompts, rows, judged, picks)):
                    f.write(json.dumps({
                        "batch": state["batch"], "sample": f"b{state['batch']:05d}_{k}", "prompt_id": md.get("id"),
                        "prompt": p, "block": md.get("block"), "direction": md.get("direction"),
                        "n_objects": md.get("n_objects"), "pickscore": ps, **r, "vlm": j}) + "\n")
        else:             # evaluation batch: images + manifest, scored with SSIS afterwards
            d = eval_dir / state["eval_name"]
            (d / "images").mkdir(parents=True, exist_ok=True)
            with (d / "manifest.jsonl").open("a") as fm:
                for im, md, p, r, j in zip(pils, metadata, prompts, rows, judged):
                    image_id = f"{md['id']}_s0"
                    im.save(d / "images" / f"{image_id}.png")
                    fm.write(json.dumps({**md, "prompt_id": md["id"], "image_id": image_id, "prompt": p,
                                         "path": f"images/{image_id}.png", "model": "SD3.5-M + VLM-judge LoRA",
                                         "reward": r["reward"], "r_vlm": r["r_vlm"], "r_pref": r["r_pref"],
                                         "vlm": j}) + "\n")
        return out, {}

    def set_eval_name(name: str):
        state["eval_name"] = name

    def set_batch(n: int):
        """After a resume: continue the batch numbering of train_rewards.jsonl."""
        state["batch"] = n

    _fn.set_eval_name = set_eval_name
    _fn.set_batch = set_batch
    return _fn
