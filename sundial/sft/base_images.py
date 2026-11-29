"""Untuned SD3.5-Medium images of the training prompts for the SFT dataset: jobs, scores, contact sheets.

Standard library only, except the contact sheets (Pillow). The Modal app that runs it is modal_base_images.py.

    jobs            1 seed (1000) per training prompt: images/<prompt id>_s0.jpg
    check_prompts   refuses anything that is not a training prompt, or that matches a val/test/base200 prompt
    write_sheets    2x2 contact sheets, image_id only: sheets_dir/ (prompts with a side), sheets_nodir/ (no side)

Manifest: image_id, filename, seed_index, seed, every field of the training prompt, pickscore. No SSIS.
"""
from __future__ import annotations

import json
from pathlib import Path

BASE_SEED = 1000
SETTINGS = dict(model="stabilityai/stable-diffusion-3.5-medium", method="untuned", size=512, steps=40, guidance=4.5,
                dtype="bf16", noise="CPU generator per image, torch.Generator('cpu').manual_seed(seed)",
                text_encoding="one prompt at a time (batch 1), so an image depends only on (prompt, seed)",
                seed=BASE_SEED, seeds_per_prompt=1, mirrored=False, format="jpg", jpg_quality=90,
                pickscore="yuvalkirstain/PickScore_v1 on the saved JPG vs scoring_text(objects, scene)")
TILE, GRID = 512, 2  # contact sheets: 2x2 tiles of 512 px = 1024 x 1024


def read_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


# ------------------------------------------------------------------------------------------ prompts and jobs
def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def check_prompts(rows: list[dict], held_out: list[dict]) -> None:
    """Refuse to go on if any row is not a training prompt or shares an id or a sentence with `held_out`
    (the val, test and base200 prompts)."""
    bad = [r["id"] for r in rows if r.get("split") != "train" or not str(r["id"]).startswith("train-")]
    if bad:
        raise SystemExit(f"{len(bad)} prompts are not training prompts, e.g. {bad[:3]}")
    ids = {str(h.get("id", h.get("prompt_id"))) for h in held_out}
    texts = {_norm(h["prompt"]) for h in held_out}
    clash = [r["id"] for r in rows if r["id"] in ids or _norm(r["prompt"]) in texts]
    if clash:
        raise SystemExit(f"{len(clash)} training prompts match a val/test/base200 prompt, e.g. {clash[:3]}")
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("duplicate prompt ids")


def build_jobs(rows: list[dict]) -> list[dict]:
    """One job per prompt (seed index 0 = seed BASE_SEED), in prompt-file order. image_id = <prompt id>_s0."""
    return [{"image_id": f"{r['id']}_s0", "filename": f"images/{r['id']}_s0.jpg", "seed_index": 0,
             "seed": BASE_SEED, "row": r} for r in rows]


def pilot_rows(rows: list[dict], per_block: int = 5) -> list[dict]:
    """per_block prompts from each block, evenly spaced through it."""
    out = []
    for b in dict.fromkeys(r["block"] for r in rows):
        rs = [r for r in rows if r["block"] == b]
        out += [rs[i * len(rs) // per_block] for i in range(min(per_block, len(rs)))]
    return out


def shard(jobs: list[dict], n: int) -> list[list[dict]]:
    """Split jobs into at most n contiguous groups of about the same size."""
    size = -(-len(jobs) // max(n, 1))
    return [jobs[i:i + size] for i in range(0, len(jobs), size)]


# ------------------------------------------------------------------------------------------ manifest
def manifest_rows(jobs: list[dict], pickscores: dict[str, float]) -> list[dict]:
    """One manifest row per job: ids, every field of the training prompt, PickScore."""
    missing = [j["image_id"] for j in jobs if j["image_id"] not in pickscores]
    if missing:
        raise SystemExit(f"{len(missing)} images have no PickScore, e.g. {missing[:3]}")
    return [{"image_id": j["image_id"], "filename": j["filename"], "seed_index": j["seed_index"], "seed": j["seed"],
             **j["row"], "pickscore": pickscores[j["image_id"]]} for j in jobs]


# ------------------------------------------------------------------------------------------ contact sheets
SHEET_DIRS = {"sheets_dir": True, "sheets_nodir": False}  # folder -> prompts that ask for a side?


def sheet_layout(jobs: list[dict]) -> dict[str, list[list[str]]]:
    """image_ids per sheet, 4 to a sheet in manifest order, per folder: sheets_dir (prompts with a side) and
    sheets_nodir (no side)."""
    per = GRID * GRID
    out = {}
    for folder, sided in SHEET_DIRS.items():
        ids = [j["image_id"] for j in jobs if (j["row"]["direction"] is not None) == sided]
        out[folder] = [ids[i:i + per] for i in range(0, len(ids), per)]
    return out


def make_sheet(paths: list[Path], ids: list[str]):
    """A 1024 x 1024 sheet: up to 4 images at 512 px, each with its image_id on a dark band (no prompt text)."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=22)
    canvas = Image.new("RGB", (TILE * GRID, TILE * GRID), (128, 128, 128))
    for k, (p, name) in enumerate(zip(paths, ids)):
        x, y = (k % GRID) * TILE, (k // GRID) * TILE
        im = Image.open(p).convert("RGB")
        canvas.paste(im if im.size == (TILE, TILE) else im.resize((TILE, TILE)), (x, y))
        d = ImageDraw.Draw(canvas)
        d.rectangle([x, y, x + TILE - 1, y + 32], fill=(0, 0, 0))
        d.text((x + 8, y + 4), name, fill=(255, 255, 255), font=font)
    d = ImageDraw.Draw(canvas)  # thin separators between tiles
    d.line([(TILE, 0), (TILE, 2 * TILE)], fill=(255, 255, 255), width=2)
    d.line([(0, TILE), (2 * TILE, TILE)], fill=(255, 255, 255), width=2)
    return canvas


def write_sheets(run_dir: Path, jobs: list[dict]) -> dict[str, int]:
    """sheets_dir/ and sheets_nodir/ with sheet_<n>.jpg (n from 1 in each folder, 4 digits), and sheets_index.csv:
    sheet (path from run_dir), tile_0..tile_3 (row-major). Returns the number of sheets per folder."""
    import csv
    files = {j["image_id"]: Path(run_dir) / j["filename"] for j in jobs}
    counts = {}
    with open(Path(run_dir) / "sheets_index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sheet"] + [f"tile_{k}" for k in range(GRID * GRID)])
        for folder, layout in sheet_layout(jobs).items():
            out = Path(run_dir) / folder
            out.mkdir(parents=True, exist_ok=True)
            for n, ids in enumerate(layout, 1):
                name = f"sheet_{n:04d}.jpg"
                make_sheet([files[i] for i in ids], ids).save(out / name, quality=90)
                w.writerow([f"{folder}/{name}"] + ids + [""] * (GRID * GRID - len(ids)))
            counts[folder] = len(layout)
    return counts
