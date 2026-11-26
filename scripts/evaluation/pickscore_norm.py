"""PickScore every image of an untuned run, and fit R_pref's scale from it (sundial-train env: torch, transformers).

    python scripts/evaluation/pickscore_norm.py --run train_sd35                 # writes the norm R_pref uses
    python scripts/evaluation/pickscore_norm.py --run test_sd35 --no-norm        # only score a run

Reads runs/<run>/manifest.jsonl and images/. Resumable: stop it any time and run the same command again. Writes results/<run>/pickscore.jsonl (raw score per image) and,
unless --no-norm, data/reward/pickscore_norm.json (mean, sd). Fit the norm on UNTUNED images of TRAINING
prompts, ideally 2+ seeds per prompt (sd is then pooled within prompts; see sundial/reward/preference.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sundial.reward.preference import NORM_PATH, PickScorer, fit_norm, save_norm, scoring_text  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="folder name in runs/ (and results/)")
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--norm", type=Path, default=NORM_PATH)
    ap.add_argument("--no-norm", action="store_true", help="score only; do not write the norm")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", type=Path, default=None, help="scores file (default results/<run>/pickscore.jsonl)")
    args = ap.parse_args()

    from PIL import Image

    run_dir = args.runs / args.run
    rows = [json.loads(l) for l in (run_dir / "manifest.jsonl").read_text().splitlines() if l.strip()]
    texts = {m["image_id"]: scoring_text(m["objects"], m.get("scene")) for m in rows}
    out = args.out or args.results / args.run / "pickscore.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    # resumable: scores are appended after every chunk; images already in `out` are skipped
    done = {}
    if out.exists():
        for l in out.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done[r["image_id"]] = r["pickscore"]
    todo = [m for m in rows if m["image_id"] not in done]
    print(f"{len(done)} already scored in {out}, {len(todo)} to go", flush=True)
    if todo:
        scorer = PickScorer()
        for i in range(0, len(todo), 64):  # open images in chunks, not all at once
            chunk = todo[i:i + 64]
            ims = [Image.open(run_dir / m["path"]).convert("RGB") for m in chunk]
            scores = scorer(ims, [texts[m["image_id"]] for m in chunk], batch_size=args.batch_size)
            with open(out, "a") as f:
                for m, sc in zip(chunk, scores):
                    f.write(json.dumps({"image_id": m["image_id"], "text": texts[m["image_id"]], "pickscore": sc}) + "\n")
                    done[m["image_id"]] = sc
            print(f"{len(done)}/{len(rows)}", flush=True)
    raw = [done[m["image_id"]] for m in rows]
    print(f"scores -> {out}")
    if not args.no_norm:
        by_prompt = defaultdict(list)
        for m, s in zip(rows, raw):
            by_prompt[m["prompt_id"]].append(s)
        models = sorted({str(m.get("model")) for m in rows})
        splits = sorted({str(m.get("split")) for m in rows})
        if any("lora" in x.lower() or "lgtm" in x.lower() or "tuned" in x.lower().replace("untuned", "") for x in models):
            raise SystemExit(f"the norm must come from untuned base-model images; this run is {models}")
        if splits != ["train"]:
            print(f"WARNING: the norm should come from training prompts; this run has splits {splits}")
        source = {"run": args.run, "models": models, "splits": splits, "prompts_files": sorted(
            {str(m.get("prompts_file")) for m in rows}), "seeds": sorted({m.get("seed") for m in rows})}
        norm = fit_norm(by_prompt, source)
        save_norm(norm, args.norm)
        print(f"norm -> {args.norm}: mean {norm['mean']:.3f}, sd {norm['sd']:.3f} ({norm['kind']})")


if __name__ == "__main__":
    main()
