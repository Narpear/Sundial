"""The validation evaluation, runnable on any GPU machine (AWS, Delta, a Modal container).

The same protocol on every machine (and as the earlier Modal evaluations), so results from any machine go in the
same comparison table:
  prompts  the validation prompts (data/prompts/flow_grpo/test_metadata.jsonl): 192 with a direction, 48 without
  seeds    one image per prompt; seed 1000 + i for the i-th prompt with a direction, 2000 + i without
  sampler  Flow-GRPO's evaluation sampler (pipeline_with_logprob, 40 steps, guidance 4.5, 512 px, noise_level 0,
           empty negative prompt, text max_sequence_length 128)
  scoring  SSIS (sundial.train.reward_fn.ssis_client: the local server if SUNDIAL_SSIS_URL is set, else Modal),
           offset = sundial.reward.direction.measured_offset; plus raw PickScore against "a photo of <objects> <scene>"
Output per model: <out>/<tag>/ (prompts with a direction) and <out>/nodir/<tag>/, each with images/,
manifest.jsonl, pairs.jsonl, scores.csv (image_id, direction, offset, pickscore); <out>/prompts.jsonl and
<out>/nodir/prompts.jsonl. scripts/train/sft_val.py and compare_models.py read this layout.
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

MODEL = "stabilityai/stable-diffusion-3.5-medium"
SAMPLER = dict(num_inference_steps=40, guidance_scale=4.5, height=512, width=512, noise_level=0)
MAX_SEQ = 128
PROMPTS = Path(__file__).resolve().parents[2] / "data/prompts/flow_grpo/test_metadata.jsonl"


def val_rows(prompts_file: Path = PROMPTS, nodir: bool = False) -> list[dict]:
    """The evaluation rows; id ...-n<seed> (one fixed seed per prompt)."""
    rows = [json.loads(l) for l in Path(prompts_file).open()]
    if nodir:
        rows = [r for r in rows if not r.get("direction")]
        return [{**r, "id": f"{r['id']}-n{2000 + i}"} for i, r in enumerate(rows)]
    rows = [r for r in rows if r.get("direction") in ("left", "right")]
    return [{**r, "id": f"{r['id']}-n{1000 + i}"} for i, r in enumerate(rows)]


TEST_PROMPTS = Path(__file__).resolve().parents[2] / "data/prompts/test.jsonl"
TEST_SEEDS = (1000, 1001)


def test_rows(prompts_file: Path = TEST_PROMPTS, nodir: bool = False, seeds=TEST_SEEDS) -> list[dict]:
    """The test set as in the earlier baselines (runs/test_sd35): every prompt with seeds 1000 and 1001.
    id ...-n<seed>. 768 prompts with a direction (1,536 images), 192 without (384 images)."""
    rows = [json.loads(l) for l in Path(prompts_file).open()]
    rows = [r for r in rows if bool(r.get("direction")) != nodir]
    return [{**r, "id": f"{r['id']}-n{s}"} for r in rows for s in seeds]


def seed_of(row: dict) -> int:
    return int(row["id"].rsplit("-n", 1)[1])


def load_pipeline():
    import torch
    from diffusers import StableDiffusion3Pipeline
    pipe = StableDiffusion3Pipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
    pipe.vae.to(dtype=torch.float32)          # as Flow-GRPO
    pipe.vae.enable_slicing()                 # decode one image at a time: same images, lower peak memory
    pipe.set_progress_bar_config(disable=True)
    return pipe


def set_model(pipe, sft: str | None = None, lora: str | None = None):
    """Fresh untrained transformer, then optionally the SFT LoRA merged in, then optionally a LoRA on top
    (an RL checkpoint trained from that SFT model, as in run_flow_grpo.py's SUNDIAL_INIT_LORA)."""
    import torch
    from diffusers import SD3Transformer2DModel
    from peft import PeftModel
    pipe.transformer = None
    torch.cuda.empty_cache()
    tr = SD3Transformer2DModel.from_pretrained(MODEL, subfolder="transformer", torch_dtype=torch.bfloat16).to("cuda")
    if sft:
        tr = PeftModel.from_pretrained(tr, sft).merge_and_unload()
    if lora:
        tr = PeftModel.from_pretrained(tr, lora)
    tr.eval()
    pipe.transformer = tr


def _embed(pipe, prompts):
    import torch
    from flow_grpo.diffusers_patch.train_dreambooth_lora_sd3 import encode_prompt
    with torch.no_grad():
        pe, pp = encode_prompt([pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3],
                               [pipe.tokenizer, pipe.tokenizer_2, pipe.tokenizer_3], prompts, MAX_SEQ)
    return pe.to("cuda"), pp.to("cuda")


def generate(pipe, prompts, seeds, batch=16):
    """One generator per image, so results don't depend on batching."""
    import torch
    from PIL import Image
    from flow_grpo.diffusers_patch.sd3_pipeline_with_logprob import pipeline_with_logprob
    neg_pe, neg_pp = _embed(pipe, [""])
    out = []
    for i in range(0, len(prompts), batch):
        ps, ss = prompts[i:i + batch], seeds[i:i + batch]
        pe, pp = _embed(pipe, ps)
        gens = [torch.Generator("cuda").manual_seed(int(s)) for s in ss]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ims, _, _ = pipeline_with_logprob(pipe, prompt_embeds=pe, pooled_prompt_embeds=pp,
                                              negative_prompt_embeds=neg_pe.repeat(len(ps), 1, 1),
                                              negative_pooled_prompt_embeds=neg_pp.repeat(len(ps), 1),
                                              generator=gens, output_type="pt", **SAMPLER)
        for im in ims:
            arr = (im.float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
            out.append(Image.fromarray(arr))
        print(f"[eval]   {len(out)}/{len(prompts)} images", flush=True)
    return out


def _png(im) -> bytes:
    b = io.BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


def evaluate(pipe, rows, folder, ssis, pick=None):
    """Generate rows, score with SSIS (and PickScore if `pick`), write the layout described at the top."""
    from sundial.reward.direction import measured_offset
    from sundial.reward.preference import scoring_text
    folder = Path(folder)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    seeds = [seed_of(r) for r in rows]
    ims = generate(pipe, [r["prompt"] for r in rows], seeds)
    det = [x for i in range(0, len(ims), 32) for x in ssis.detect.remote([_png(im) for im in ims[i:i + 32]])]
    ps = pick(ims, [scoring_text(r["objects"], r.get("scene")) for r in rows]) if pick else [None] * len(ims)
    man, prs, sc = [], [], []
    for i, (r, im, x, p) in enumerate(zip(rows, ims, det, ps)):
        iid = f"img_{i:04d}"
        im.save(folder / "images" / f"{iid}.png")
        off = measured_offset(x["pairs"], x["mirror_pairs"], x["hw"][1])
        man.append({"image_id": iid, "id": r["id"], "prompt": r["prompt"], "direction": r.get("direction"),
                    "path": f"images/{iid}.png", "seed": seeds[i]})
        prs.append({"image_id": iid, **x})
        sc.append({"image_id": iid, "direction": r.get("direction") or "", "offset": "" if off is None else
                   f"{off:.4f}", "pickscore": "" if p is None else f"{float(p):.4f}"})
    (folder / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in man))
    (folder / "pairs.jsonl").write_text("".join(json.dumps(m) + "\n" for m in prs))
    with (folder / "scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "direction", "offset", "pickscore"])
        w.writeheader()
        w.writerows(sc)
