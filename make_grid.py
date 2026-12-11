"""Build a full-resolution comparison grid from the sundial_eval test bundle.

Usage (from the repo root):
  # 1) find prompts: prints prompt ids whose text contains ALL the keywords, with each model's verdict
  python make_grid.py search bottle flashlight
  # 2) build the grid from chosen prompt ids; ID:SEED picks a seed per row (default --seed)
  python make_grid.py grid --seed 1000 --ids test-id_single-0012 test-new_object-0040 ... --out grid_vlm

Borders follow SSISv2 (same rule as the paper): blue = correct (s*d >= 0.3),
orange = wrong (s*d <= -0.3), grey = neither / no shadow.
"""
import argparse, csv, json, os, sys
from PIL import Image, ImageDraw, ImageFont

ROOT = "sundial_eval/test"
MODELS = [  # (folder, column header)
    ("untrained", "SD3.5-M"),
    ("rl_only_s300", "RL only"),
    ("sft_v2", "SFT"),
    ("sftrl_ssis_s300", "SUNDIAL (SSISv2)"),
    ("sftrl_vlm", "SFT + RL (VLM)"),
]
BLUE, ORANGE, GREY = (59, 125, 216), (232, 116, 59), (170, 170, 170)


def set_rl_step(step):
    global MODELS
    MODELS = [(f"rl_only_s{step}", f"RL only (step {step})") if m.startswith("rl_only") else (m, h)
              for m, h in MODELS]


def load(model):
    d = os.path.join(ROOT, model)
    man = {}
    with open(os.path.join(d, "manifest.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            pid = r["id"].rsplit("-n", 1)[0]
            man[(pid, int(r["seed"]))] = r
    off = {}
    with open(os.path.join(d, "scores.csv")) as f:
        for r in csv.DictReader(f):
            off[r["image_id"]] = r["offset"]
    return d, man, off


def verdict(row, off):
    o = off.get(row["image_id"], "")
    if o in ("", "nan", "None"):
        return "none"
    s = 1 if row["direction"] == "left" else -1
    sd = s * float(o)
    return "correct" if sd >= 0.3 else "wrong" if sd <= -0.3 else "none"


def font(size, bold=False):
    names = (["Times New Roman Bold.ttf", "DejaVuSerif-Bold.ttf"] if bold
             else ["Times New Roman.ttf", "DejaVuSerif.ttf"])
    dirs = ["/System/Library/Fonts/Supplemental", "/Library/Fonts",
            "/usr/share/fonts/truetype/dejavu", ""]
    for n in names:
        for d in dirs:
            p = os.path.join(d, n)
            if os.path.exists(p):
                return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def draw_prompt(draw, text, box_w, x, y, size):
    """Word-wrapped prompt in quotes, with left/right in bold."""
    reg, bold = font(size), font(size, True)
    words = ("“" + text + "”").split(" ")
    line_h = int(size * 1.25)
    cx, cy = x, y
    for w in words:
        core = w.strip("“”,.").lower()
        f = bold if core in ("left", "right") else reg
        ww = draw.textlength(w + " ", font=f)
        if cx + ww > x + box_w and cx > x:
            cx, cy = x, cy + line_h
        draw.text((cx, cy), w, font=f, fill="black")
        cx += ww
    return cy + line_h


def search(keywords):
    data = {m: load(m) for m, _ in MODELS}
    _, man0, _ = data[MODELS[0][0]]
    seen = set()
    for (pid, seed), r in sorted(man0.items()):
        if pid in seen and seed != 1000:
            pass
        if all(k.lower() in r["prompt"].lower() for k in keywords):
            vs = []
            for m, _ in MODELS:
                _, man, off = data[m]
                rr = man.get((pid, seed))
                vs.append(verdict(rr, off)[0].upper() if rr else "-")
            print(f"{pid}  seed {seed}  [{' '.join(vs)}]  {r['prompt']}")
    print("\nColumns:", ", ".join(h for _, h in MODELS), " (C=correct, W=wrong, N=neither)")


def grid(ids, default_seed, out, tile=512, border=14):
    data = {m: load(m) for m, _ in MODELS}
    label_w, head_h, gap = 620, 90, 12
    W = label_w + len(MODELS) * (tile + gap)
    H = head_h + len(ids) * (tile + gap)
    canvas = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(canvas)
    hf = font(44, True)
    for j, (_, h) in enumerate(MODELS):
        x = label_w + j * (tile + gap)
        tw = dr.textlength(h, font=hf)
        dr.text((x + (tile - tw) / 2, 20), h, font=hf, fill="black")
    for i, pid in enumerate(ids):
        pid, seed = (pid.split(":")[0], int(pid.split(":")[1])) if ":" in pid else (pid, default_seed)
        y = head_h + i * (tile + gap)
        prompt = None
        for j, (m, _) in enumerate(MODELS):
            d, man, off = data[m]
            r = man.get((pid, seed))
            if r is None:
                sys.exit(f"{pid} seed {seed} not found in {m}")
            prompt = prompt or r["prompt"]
            im = Image.open(os.path.join(d, r["path"])).convert("RGB").resize((tile, tile))
            col = {"correct": BLUE, "wrong": ORANGE, "none": GREY}[verdict(r, off)]
            x = label_w + j * (tile + gap)
            dr.rectangle([x, y, x + tile - 1, y + tile - 1], fill=col)
            canvas.paste(im.resize((tile - 2 * border, tile - 2 * border)), (x + border, y + border))
        b = pid.split("-")[1]
        block = {"id_single": "ID, one object", "id_pairs": "ID, two objects",
                 "new_object": "new object", "new_scene": "new scene",
                 "new_source": "new light source", "new_wording": "new wording",
                 "all_new": "all new", "ood_pairs": "two new objects"}.get(b, b.replace("_", " "))
        ty = draw_prompt(dr, prompt, label_w - 40, 10, y + tile // 2 - 90, 38)
        dr.text((10, ty), f"[{block}]", font=font(34), fill="black")
    canvas.save(out + ".png")
    canvas.save(out + ".pdf", resolution=300)
    print("wrote", out + ".png", "and", out + ".pdf", canvas.size)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search"); s.add_argument("keywords", nargs="+")
    g = sub.add_parser("grid"); g.add_argument("--ids", nargs="+", required=True)
    g.add_argument("--seed", type=int, default=1000); g.add_argument("--out", default="grid_vlm")
    for p in (s, g):
        p.add_argument("--rl-step", type=int, default=300, help="RL-only checkpoint folder: rl_only_s<step>")
    a = ap.parse_args()
    set_rl_step(a.rl_step)
    search(a.keywords) if a.cmd == "search" else grid(a.ids, a.seed, a.out)
