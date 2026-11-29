"""Check the VLM-judge reward (sundial/reward/vlm.py) against our human labels, on a Modal L40S.

    modal run sundial/reward/modal_vlm.py --limit 8          # quick trial
    modal run sundial/reward/modal_vlm.py                    # all 240 labelled val images (Qwen2.5-VL, default)
    modal run sundial/reward/modal_vlm.py --model qwen3      # the same with Qwen3-VL-8B

Reads data/final/<set>/final_labels.jsonl and the images in data/labelsets/<set>/images/<label_id>.png.
Writes results/vlm_judge/<set>/<model>/scores.jsonl (labels + VLM output per image) and report.md.
"""
import io
import json
import time
from pathlib import Path

import modal

_here = Path(__file__).resolve()
ROOT = _here.parents[2] if len(_here.parents) > 2 else Path("/root")
CACHE = "/cache"

app = modal.App("sundial-vlm-judge")
cache = modal.Volume.from_name("sundial-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", extra_index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("transformers==4.57.1", "accelerate==1.10.1", "pillow", "huggingface_hub")
    .env({"HF_HOME": f"{CACHE}/hf"})
    .add_local_dir(ROOT / "sundial", "/root/sundial", ignore=["**/__pycache__"])
)


@app.function(image=image, gpu="L40S", volumes={CACHE: cache}, timeout=2 * 3600)
def score_remote(pngs: list, model: str) -> dict:
    from PIL import Image
    from sundial.reward.vlm import VLMJudge
    t0 = time.time()
    judge = VLMJudge(model)
    load_s = time.time() - t0
    imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in pngs]
    t1 = time.time()
    scores = judge.score(imgs)
    cache.commit()
    return {"scores": scores, "load_s": load_s, "sec_per_image": (time.time() - t1) / max(len(imgs), 1),
            "model_id": judge.model_id}


# ------------------------------------------------------------------ metrics (run locally)

def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r, i = [0.0] * len(v), 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = sum((a - mx) ** 2 for a in rx) ** 0.5
    sy = sum((b - my) ** 2 for b in ry) ** 0.5
    return cov / (sx * sy) if sx and sy else float("nan")


def pct(a, b):
    return f"{100 * a / b:.0f}% ({a}/{b})" if b else "n/a"


def report(rows: list, set_name: str, load_s: float, sec: float, model_id: str) -> str:
    from sundial.reward.vlm import r_vlm
    seen = [r for r in rows if r["final_label"] in ("left", "right")]
    unanimous = [r for r in seen if r.get("decided_by") == "unanimous"]
    directed = [r for r in rows if r["direction"] in ("left", "right")]
    judged = [r for r in directed if r["final_label"] in ("left", "right", "none")]
    agree = sum(r["vlm"]["vlm_side"] == r["final_label"] for r in seen)
    agree_u = sum(r["vlm"]["vlm_side"] == r["final_label"] for r in unanimous)
    follows = sum((r_vlm(r["vlm"]["light_score"], r["direction"]) > 0.1) == (r["final_label"] == r["direction"])
                  for r in judged)
    votes = [sum(v == r["direction"] for v in r["labels"].values()) / len(r["labels"]) for r in directed]
    rho = spearman([r_vlm(r["vlm"]["light_score"], r["direction"]) for r in directed], votes)
    none_h = [r for r in rows if r["final_label"] == "none"]
    lines = [
        f"# VLM judge ({model_id}) vs human labels: {set_name}", "",
        "4 questions per image (light / shadow wording, original / mirrored), averaged; "
        "light_score = P(right) - P(left).", "",
        "| Check | Result |", "| --- | --- |",
        f"| Side agrees with people, unanimous images | {pct(agree_u, len(unanimous))} |",
        f"| Side agrees with people, all images where the majority saw a side | {pct(agree, len(seen))} |",
        f"| r_vlm > 0.1 matches 'people say prompt followed' (left/right prompts, label left/right/none) "
        f"| {pct(follows, len(judged))} |",
        f"| Spearman: r_vlm vs share of annotators who saw the requested side ({len(directed)} prompts) | {rho:.2f} |",
        f"| Says 'shadow' where people said none | {pct(sum(r['vlm']['shadow_found'] for r in none_h), len(none_h))} |",
        f"| Speed on L40S (4 questions) | {sec:.2f} s per image; model load {load_s:.0f} s |", "",
        "SSIS on the same images: 88% on the unanimous images (data/verifier/val_sd35/).",
    ]
    return "\n".join(lines) + "\n"


@app.local_entrypoint()
def main(model: str = "qwen2.5", labelset: str = "val_sd35", limit: int = 0):
    rows = [json.loads(l) for l in (ROOT / "data/final" / labelset / "final_labels.jsonl").read_text().splitlines()
            if l.strip()]
    rows = rows[:limit] if limit else rows
    img_dir = ROOT / "data/labelsets" / labelset / "images"
    missing = [r["label_id"] for r in rows if not (img_dir / f"{r['label_id']}.png").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} images missing in {img_dir} (unzip the labelling set there first)")
    print(f"scoring {len(rows)} images (4 questions each) from {labelset} with {model} on Modal ...")
    res = score_remote.remote([(img_dir / f"{r['label_id']}.png").read_bytes() for r in rows], model)
    for r, s in zip(rows, res["scores"]):
        r["vlm"] = s
    out = ROOT / "results/vlm_judge" / labelset / f"{model}_4pass"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "scores.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    text = report(rows, labelset, res["load_s"], res["sec_per_image"], res["model_id"])
    (out / "report.md").write_text(text)
    print(text)
    print(f"-> {out}")
