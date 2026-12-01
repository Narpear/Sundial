"""Score the evaluation bundle with the VLM judge on Modal: many L40S GPUs in parallel, full precision (bf16).

    modal run scripts/evaluation/modal_vlm_bundle.py                                   # test + val, every model
    modal run scripts/evaluation/modal_vlm_bundle.py --split test --models sft_v2,untrained
    modal run scripts/evaluation/modal_vlm_bundle.py --limit 16                         # quick trial (one chunk)

Same judge as the VLM training reward: sundial.reward.vlm.VLMJudge (Qwen2.5-VL-7B in bf16, 4 questions per image,
averaged). Writes <bundle>/<split>/<model>/vlm.jsonl, the file read by sundial/evaluation/bundle.py; folders that
already have every image scored are skipped. Images go up in chunks of --chunk and are scored by up to --gpus
containers at once (about 0.4 s per image per GPU). scripts/evaluation/vlm_judge_bundle.py is the local
(4-bit, 8 GB GPU) version of the same thing.
"""
import json
import time
from pathlib import Path

import modal

_here = Path(__file__).resolve()
ROOT = _here.parents[2] if len(_here.parents) > 2 else Path("/root")
CACHE = "/cache"
MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"

app = modal.App("sundial-vlm-bundle")
cache = modal.Volume.from_name("sundial-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", extra_index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("transformers==4.57.1", "accelerate==1.10.1", "pillow", "huggingface_hub")
    .env({"HF_HOME": f"{CACHE}/hf"})
    .add_local_dir(ROOT / "sundial", "/root/sundial", ignore=["**/__pycache__"])
)


@app.function(image=image, volumes={CACHE: cache}, timeout=3600)
def prefetch():
    """Download the weights into the shared volume once, before the GPUs start."""
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL)
    cache.commit()


@app.cls(image=image, gpu="L40S", volumes={CACHE: cache}, timeout=3600)
class Judge:
    @modal.enter()
    def load(self):
        from sundial.reward.vlm import VLMJudge
        self.judge = VLMJudge("qwen2.5")

    @modal.method()
    def score(self, chunk: dict) -> dict:
        import io

        from PIL import Image
        t = time.time()
        imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in chunk["pngs"]]
        res = self.judge.score(imgs)
        return {"folder": chunk["folder"], "ids": chunk["ids"], "scores": res,
                "sec_per_image": (time.time() - t) / max(len(imgs), 1)}


def folders(bundle: Path, splits, models):
    for split in splits:
        base = bundle / split
        for d in sorted(p for p in base.iterdir() if p.is_dir() and p.name != "nodir"):
            if (not models or d.name in models) and (d / "manifest.jsonl").exists() and (d / "images").exists():
                yield d


@app.local_entrypoint()
def main(bundle: str = "sundial_eval", split: str = "test,val", models: str = "", chunk: int = 64,
         gpus: int = 10, limit: int = 0):
    bundle = (ROOT / bundle) if not Path(bundle).is_absolute() else Path(bundle)
    want = set(filter(None, models.split(",")))
    todo = []          # (folder, [manifest rows not yet scored])
    for d in folders(bundle, split.split(","), want):
        man = [json.loads(l) for l in (d / "manifest.jsonl").open()]
        out = d / "vlm.jsonl"
        done = {json.loads(l)["image_id"] for l in out.open()} if out.exists() else set()
        rest = [m for m in man if m["image_id"] not in done and (d / m["path"]).exists()]
        if rest:
            todo.append((d, rest))
    n = sum(len(r) for _, r in todo)
    if limit:
        todo, n = [(todo[0][0], todo[0][1][:limit])], min(limit, len(todo[0][1]))
    print(f"{n} images to score in {len(todo)} folders:")
    for d, r in todo:
        print(f"  {d.relative_to(bundle)}: {len(r)}")
    if not n:
        return

    def chunks():
        for d, rows in todo:
            for i in range(0, len(rows), chunk):
                part = rows[i:i + chunk]
                yield {"folder": str(d), "ids": [m["image_id"] for m in part],
                       "pngs": [(d / m["path"]).read_bytes() for m in part]}

    prefetch.remote()
    t0, got = time.time(), 0
    judge = Judge.with_options(max_containers=gpus)()
    for res in judge.score.map(chunks(), order_outputs=False):
        with (Path(res["folder"]) / "vlm.jsonl").open("a") as f:
            for i, s in zip(res["ids"], res["scores"]):
                f.write(json.dumps({"image_id": i, **s, "judge": "bf16"}) + "\n")
        got += len(res["ids"])
        el = time.time() - t0
        print(f"{got}/{n} images, {el / 60:.1f} min, {res['sec_per_image']:.2f} s per image per GPU, "
              f"done {Path(res['folder']).relative_to(bundle)} chunk", flush=True)
    print(f"finished {got} images in {(time.time() - t0) / 60:.1f} min")
