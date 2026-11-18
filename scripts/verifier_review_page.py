"""One HTML page to look through the verifier's answers next to ours, grouped by kind of mistake.
Pure Python. Run after `make verifier-eval` and `make verifier-overlays`:

    python scripts/verifier_review_page.py --set base200
    open runs/verifier/base200/review.html

The page links to the images on disk (runs/ and data/labelsets/), so open it on this machine.
"""
from __future__ import annotations

import argparse
import collections
import html
import json
import os
from pathlib import Path

GROUPS = [
    ("wrong_side", "Wrong side", "We saw light from one side; SSIS said the other side."),
    ("side_on_other", "Gave a side where we saw none",
     "We said none / unclear / conflict, but SSIS gave left or right. This is the main failure."),
    ("missed", "Missed a side we saw", "We said left or right, but SSIS said other (found no shadow it trusts)."),
    ("correct_side", "Correct side", "We and SSIS gave the same side."),
    ("correct_other", "Both said other", "Neither we nor SSIS saw a clear side."),
]
REASON = {
    "ok": "used the shadow(s) found",
    "no_pair": "found no object-shadow pair it trusts",
    "vertical": "shadow points toward / away from the camera, so no side",
    "disagree": "shadows point different ways",
}


def group_of(human3, ssis):
    if ssis == "other":
        return "correct_other" if human3 == "other" else "missed"
    if human3 == "other":
        return "side_on_other"
    return "correct_side" if human3 == ssis else "wrong_side"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="base200")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    vdir = root / "data/verifier" / args.set
    run = root / "runs/verifier" / args.set
    out = run / "review.html"
    preds = [json.loads(l) for l in (vdir / "predictions.jsonl").read_text().splitlines()]
    final = {json.loads(l)["label_id"]: json.loads(l) for l in
             (root / "data/final" / args.set / "final_labels.jsonl").read_text().splitlines()}
    pairs = {}
    for l in (vdir / "pairs.jsonl").read_text().splitlines():
        r = json.loads(l)
        if not r["flipped"]:
            pairs[r["image_id"]] = r
    report = json.loads((vdir / "report.json").read_text())
    conf_th = report["params"]["conf_th"]

    def rel(p):
        return os.path.relpath(p, out.parent)

    cards = collections.defaultdict(list)
    for p in preds:
        f = final[p["label_id"]]
        g = group_of(p["human"], p["verifier"])
        people = " ".join(f'<span class="lab {html.escape(v)}">{html.escape(k)}: {html.escape(v)}</span>'
                          for k, v in sorted(f["labels"].items()))
        prs = pairs[p["label_id"]]["pairs"]
        scores = ", ".join(f"{min(q['obj_score'], q['sh_score']):.2f}" for q in prs) or "none"
        ov = run / "overlays" / f"{p['label_id']}.jpg"
        img = root / "data/labelsets" / args.set / "images" / f"{p['label_id']}.png"
        cards[g].append(f"""
<div class="card" data-group="{g}" data-half="{p['half']}" data-split="{html.escape(p['split'])}">
  <div class="imgs">
    <figure><img loading="lazy" src="{rel(img)}"><figcaption>image</figcaption></figure>
    <figure><img loading="lazy" src="{rel(ov)}"><figcaption>what SSIS saw</figcaption></figure>
  </div>
  <div class="verdict"><span>Us: <b class="ans {p['human']}">{p['final_label']}</b></span>
       <span>SSIS: <b class="ans {p['verifier']}">{p['verifier']}</b></span></div>
  <div class="why">SSIS {REASON.get(p['reason'], p['reason'])}. Pairs found: {len(prs)}
       (confidence {scores}; it trusts &ge; {conf_th}).</div>
  <div class="people">{people}</div>
  <div class="prompt">“{html.escape(f['prompt'])}”</div>
  <div class="meta">{html.escape(p['split'])} · {p['half']} half · id {p['label_id']}</div>
</div>""")

    t = report["test"]
    sections = []
    for g, title, desc in GROUPS:
        sections.append(f'<section data-group="{g}"><h2>{title} <span class="n">({len(cards[g])})</span></h2>'
                        f'<p class="desc">{desc}</p><div class="grid">{"".join(cards[g])}</div></section>')
    buttons = "".join(f'<button data-show="{g}">{title} ({len(cards[g])})</button>' for g, title, _ in GROUPS)
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>SSIS vs our labels: {args.set}</title>
<style>
body{{font-family:-apple-system,system-ui,sans-serif;margin:0;background:#f4f4f2;color:#222}}
header{{background:#fff;padding:16px 24px;border-bottom:1px solid #ddd;position:sticky;top:0;z-index:2}}
h1{{font-size:20px;margin:0 0 6px}} h2{{font-size:18px;margin:28px 24px 4px}} .n{{color:#888;font-weight:normal}}
.desc{{margin:0 24px 12px;color:#555}} .summary{{color:#444;font-size:14px;line-height:1.5}}
.legend{{font-size:13px;color:#555;margin-top:6px}}
.controls{{margin-top:10px;display:flex;gap:6px;flex-wrap:wrap;align-items:center}}
button{{border:1px solid #bbb;background:#fafafa;border-radius:14px;padding:4px 12px;cursor:pointer;font-size:13px}}
button.on{{background:#222;color:#fff;border-color:#222}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:14px;padding:0 24px}}
.card{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px}}
.imgs{{display:flex;gap:6px}} figure{{margin:0;flex:1}} figure img{{width:100%;border-radius:4px;display:block}}
figcaption{{font-size:11px;color:#888;text-align:center}}
.verdict{{display:flex;gap:18px;margin:8px 0 4px;font-size:15px}}
.ans{{padding:1px 8px;border-radius:4px}} .ans.left{{background:#dbe8ff}} .ans.right{{background:#ffe3cc}}
.ans.other,.ans.none,.ans.unclear,.ans.conflict{{background:#e6e6e6}}
.why{{font-size:13px;color:#444}} .people{{margin:6px 0;display:flex;gap:4px;flex-wrap:wrap}}
.lab{{font-size:12px;padding:1px 6px;border-radius:3px;background:#eee}}
.lab.left{{background:#dbe8ff}} .lab.right{{background:#ffe3cc}}
.prompt{{font-size:12px;color:#555;font-style:italic}} .meta{{font-size:11px;color:#999;margin-top:4px}}
.hidden{{display:none}}
</style></head><body>
<header>
<h1>SSIS verifier vs our labels ({args.set}, 200 images)</h1>
<div class="summary">On the held-out half: kappa <b>{t['kappa']:.2f}</b> (bar 0.6), left/right calls correct
<b>{100 * t['lr_acc']:.0f}%</b> (bar 85%). When we and SSIS both gave a side, it was right
<b>{100 * t['lr_acc_both']:.0f}%</b> of the time: almost every mistake is about <i>whether</i> there is a readable shadow,
not <i>which side</i>.</div>
<div class="legend">Right-hand picture: blue = objects, red = shadows SSIS found, white line = from the object's foot to the
shadow's centre, yellow arrow = where SSIS thinks the light comes from. Numbers above an object = object/shadow confidence.</div>
<div class="controls">Show: <button data-show="all" class="on">All</button>{buttons}
&nbsp; Half: <button data-half="all" class="on">both</button><button data-half="test">held-out only</button>
<button data-half="tune">tune only</button></div>
</header>
{"".join(sections)}
<script>
let g='all',h='all';
function apply(){{
  document.querySelectorAll('section').forEach(s=>s.classList.toggle('hidden',g!=='all'&&s.dataset.group!==g));
  document.querySelectorAll('.card').forEach(c=>c.classList.toggle('hidden',h!=='all'&&c.dataset.half!==h));
}}
document.querySelectorAll('button[data-show]').forEach(b=>b.onclick=()=>{{g=b.dataset.show;
  document.querySelectorAll('button[data-show]').forEach(x=>x.classList.toggle('on',x===b));apply();}});
document.querySelectorAll('button[data-half]').forEach(b=>b.onclick=()=>{{h=b.dataset.half;
  document.querySelectorAll('button[data-half]').forEach(x=>x.classList.toggle('on',x===b));apply();}});
</script></body></html>"""
    out.write_text(page)
    print(f"{len(preds)} images -> {out}")
    print({title: len(cards[g]) for g, title, _ in GROUPS})


if __name__ == "__main__":
    main()
