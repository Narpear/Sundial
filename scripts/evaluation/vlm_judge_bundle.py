"""Score images with the VLM judge (Qwen2.5-VL-7B, 4 passes), on a local GPU, for the evaluation bundle.

    # every model folder of the test set in the bundle (writes <folder>/vlm.jsonl next to scores.csv):
    python scripts/evaluation/vlm_judge_bundle.py --root sundial_eval --split test
    python scripts/evaluation/vlm_judge_bundle.py --root sundial_eval --split test --models sft_v2 sftrl_ssis_s300
    # calibration: the 240 human-labelled validation images, compared with the full-precision judge's scores:
    python scripts/evaluation/vlm_judge_bundle.py --calibrate

The questions, the four passes (light / shadow question x original / mirrored image), the probability reading and
the averaging are exactly those of the training reward (sundial/reward/vlm.py, imported from there). The only
difference: --4bit (default) loads the model in 4-bit NF4 so it fits an 8 GB GPU; the reward runs it in bf16.
--calibrate measures how often the two agree.

Per image, vlm.jsonl holds: image_id, p_left / p_right / p_none (averaged, light frame), light_score =
P(right) - P(left), vlm_side, shadow_found, and the four raw triples. Resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sundial.reward.vlm import ANSWERS, PASSES, QUESTIONS, combine, normalize, to_light_frame  # noqa: E402

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"


class LocalJudge:
    """sundial.reward.vlm.VLMJudge, loadable in 4-bit with the transformers version of this repo's environment."""

    def __init__(self, four_bit: bool = True, size: int = 512):
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
        self.torch, self.size = torch, size
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16) if four_bit else None
        self.processor = AutoProcessor.from_pretrained(MODEL)
        self.processor.tokenizer.padding_side = "left"
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL, torch_dtype=torch.bfloat16, quantization_config=quant, device_map="cuda").eval()
        tok = self.processor.tokenizer
        self.ids = {a: sorted({tok.encode(w, add_special_tokens=False)[0] for w in (a, a.capitalize())})
                    for a in ANSWERS}
        self.chat = {q: self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}],
            tokenize=False, add_generation_prompt=True) for q, text in QUESTIONS.items()}

    def _triples(self, images, questions):
        torch = self.torch
        inputs = self.processor(text=[self.chat[q] for q in questions], images=images, padding=True,
                                return_tensors="pt").to("cuda")
        with torch.no_grad():
            probs = torch.softmax(self.model(**inputs).logits[:, -1, :].float(), dim=-1)
        cols = [probs[:, self.ids[a]].sum(-1).tolist() for a in ANSWERS]
        return [normalize(*t) for t in zip(*cols)]

    def score(self, images, batch_size: int = 2):
        """Same as VLMJudge.score: 4 passes per image, averaged in the light frame."""
        from PIL import ImageOps
        out = []
        for i in range(0, len(images), batch_size):
            chunk = [im.convert("RGB").resize((self.size, self.size)) for im in images[i:i + batch_size]]
            mirrored = [ImageOps.mirror(im) for im in chunk]
            ims, qs, meta = [], [], []
            for q, mir in PASSES:
                ims += mirrored if mir else chunk
                qs += [q] * len(chunk)
                meta += [(q, mir)] * len(chunk)
            triples = self._triples(ims, qs)
            n = len(chunk)
            for k in range(n):
                raw = [triples[p * n + k] for p in range(len(PASSES))]
                light = [to_light_frame(raw[p], *meta[p * n + k]) for p in range(len(PASSES))]
                out.append({**combine(light), "raw": [list(t) for t in raw]})
        return out


def score_folder(judge, folder: Path, batch: int):
    from PIL import Image
    man = [json.loads(l) for l in (folder / "manifest.jsonl").open()]
    out = folder / "vlm.jsonl"
    done = {json.loads(l)["image_id"] for l in out.open()} if out.exists() else set()
    todo = [m for m in man if m["image_id"] not in done and (folder / m["path"]).exists()]
    if not todo:
        print(f"{folder}: done ({len(done)} images)", flush=True)
        return
    t0 = time.time()
    with out.open("a") as f:
        for i in range(0, len(todo), 16):
            part = todo[i:i + 16]
            res = judge.score([Image.open(folder / m["path"]) for m in part], batch_size=batch)
            for m, r in zip(part, res):
                f.write(json.dumps({"image_id": m["image_id"], **r}) + "\n")
            f.flush()
            n = i + len(part)
            print(f"{folder}: {len(done) + n}/{len(man)} images, {(time.time() - t0) / n:.2f} s per image",
                  flush=True)


def calibrate(judge, batch: int):
    """4-bit (here) vs bf16 (results/vlm_judge/...): same 240 labelled validation images."""
    from PIL import Image
    ref = [json.loads(l) for l in (ROOT / "results/vlm_judge/val_sd35/qwen2.5_4pass/scores.jsonl").open()]
    imgs = ROOT / "runs/val_sd35/images"
    rows = [r for r in ref if (imgs / f"{r['source_image_id']}.png").exists()]
    res = []
    for i in range(0, len(rows), 16):
        res += judge.score([Image.open(imgs / f"{r['source_image_id']}.png") for r in rows[i:i + 16]], batch)
        print(f"calibration: {len(res)}/{len(rows)}", flush=True)
    a = [r["vlm"]["light_score"] for r in rows]
    b = [x["light_score"] for x in res]
    same = sum((x > 0) == (y > 0) for x, y in zip(a, b))
    clear = [(x, y, r) for x, y, r in zip(a, b, rows) if r.get("decided_by") == "unanimous"
             and r.get("final_label") in ("left", "right")]
    ok16 = sum((x > 0) == (r["final_label"] == "right") for x, _, r in clear)
    ok4 = sum((y > 0) == (r["final_label"] == "right") for _, y, r in clear)
    ma, mb = st.mean(a), st.mean(b)
    corr = (sum((x - ma) * (y - mb) for x, y in zip(a, b))
            / (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5)
    print(f"\n4-bit vs bf16 on {len(rows)} validation images: same light side on {same} ({same / len(rows):.0%}), "
          f"correlation of light_score {corr:.3f}")
    print(f"agreement with people on the {len(clear)} unanimous images: bf16 {ok16}/{len(clear)}, "
          f"4-bit {ok4}/{len(clear)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT / "sundial_eval")
    ap.add_argument("--split", default="test")
    ap.add_argument("--models", nargs="*", default=None, help="folder names (default: all in the split)")
    ap.add_argument("--batch", type=int, default=2, help="images per forward pass (x4 questions)")
    ap.add_argument("--bf16", action="store_true", help="full precision (needs ~16 GB)")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--with-nodir", action="store_true",
                    help="also score prompts without a direction (the VLM almost always says there is a shadow, "
                         "so this adds little; off by default)")
    a = ap.parse_args()
    judge = LocalJudge(four_bit=not a.bf16)
    if a.calibrate:
        calibrate(judge, a.batch)
        return
    base = a.root / a.split
    names = a.models or sorted(p.name for p in base.iterdir() if p.is_dir() and p.name != "nodir")
    for name in names:
        for folder in (base / name,) + ((base / "nodir" / name,) if a.with_nodir else ()):
            if (folder / "manifest.jsonl").exists():
                score_folder(judge, folder, a.batch)


if __name__ == "__main__":
    main()
