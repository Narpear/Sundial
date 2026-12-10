"""Validation prompts without vs with the SFT LoRA (same seed per prompt): does SFT make shadows follow the word?

    python scripts/train/sft_val.py --name sft_v1_val

Reads runs/<name>/<before>/ and <after>/ (written by scripts/train/eval_val.py). Prints, for each model: how often a shadow
is found, how often it falls clearly sideways (>= 0.3 object widths), and among those how often it is on the
correct side; the left-right gap (mean offset of "light from the left" prompts minus "from the right", object
widths); and paired tests over prompts (same seed, only the LoRA differs).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics as st
from pathlib import Path

CLEAR = 0.3


def load(folder: Path) -> dict:
    man = {m["image_id"]: m for m in map(json.loads, (folder / "manifest.jsonl").open())}
    out = {}
    for r in csv.DictReader((folder / "scores.csv").open()):
        m = man[r["image_id"]]
        out[m["id"]] = {"direction": m["direction"], "prompt": m["prompt"],
                        "offset": None if r["offset"] == "" else float(r["offset"]),
                        "pickscore": float(r["pickscore"]) if r.get("pickscore") else None}
    return out


def signed(row) -> float | None:
    """Offset in the requested direction (+ = correct side), clipped to +-1; None = no shadow."""
    o = row["offset"]
    if o is None:
        return None
    return max(-1.0, min(1.0, o if row["direction"] == "left" else -o))


def summary(rows: dict) -> dict:
    n = len(rows)
    found = [r for r in rows.values() if r["offset"] is not None]
    side = [r for r in found if abs(r["offset"]) >= CLEAR]
    ok = sum(signed(r) > 0 for r in side)
    left = [max(-1, min(1, r["offset"])) for r in found if r["direction"] == "left"]
    right = [max(-1, min(1, r["offset"])) for r in found if r["direction"] == "right"]
    return {"n": n, "shadow": len(found) / n, "sideways": len(side) / n, "correct_of_sideways": ok / max(len(side), 1),
            "correct": ok / n, "wrong": (len(side) - ok) / n, "gap": st.mean(left) - st.mean(right)}


def sign_flip_p(diffs, reps=20000, seed=0):
    rng = random.Random(seed)
    obs = st.mean(diffs)
    hits = sum(st.mean([d * rng.choice((1, -1)) for d in diffs]) >= obs for _ in range(reps))
    return hits / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="sft_v1_val")
    ap.add_argument("--before", default="base", help="folder in runs/<name>/ to compare from")
    ap.add_argument("--after", default="sft", help="folder in runs/<name>/ to compare to (e.g. rl_80)")
    a = ap.parse_args()
    run = Path("runs") / a.name
    base, sft = load(run / a.before), load(run / a.after)
    for label, rows in ((a.before, base), (a.after, sft)):
        s = summary(rows)
        print(f"{label:10s} n={s['n']}  shadow {s['shadow']:.0%}  sideways {s['sideways']:.0%}  "
              f"correct {s['correct']:.0%} / wrong {s['wrong']:.0%}  "
              f"(correct when sideways {s['correct_of_sideways']:.0%})  gap {s['gap']:+.2f}")
    # paired over prompts: signed offset (no shadow = 0)
    keys = sorted(set(base) & set(sft))
    d = [(signed(sft[k]) or 0.0) - (signed(base[k]) or 0.0) for k in keys]
    ps = [(base[k]["pickscore"], sft[k]["pickscore"]) for k in keys
          if base[k]["pickscore"] is not None and sft[k]["pickscore"] is not None]
    if ps:
        dp = [b - a_ for a_, b in ps]
        print(f"PickScore: {a.before} {st.mean(x for x, _ in ps):.2f}, {a.after} {st.mean(y for _, y in ps):.2f}, "
              f"paired change {st.mean(dp):+.3f} (n={len(ps)})")
    print(f"paired, per prompt: {a.after} vs {a.before} moved the shadow toward the correct side by {st.mean(d):+.2f} object widths "
          f"on average; better {sum(x > 0 for x in d)}, worse {sum(x < 0 for x in d)}, "
          f"one-sided sign-flip p = {sign_flip_p(d):.4f}")
    def cat(r):
        o = signed(r)
        return "none" if o is None else ("correct" if o >= CLEAR else "wrong" if o <= -CLEAR else "no side")
    flips = {}
    for k in keys:
        t = (cat(base[k]), cat(sft[k]))
        flips[t] = flips.get(t, 0) + 1
    print("wrong -> correct:", flips.get(("wrong", "correct"), 0), "  correct -> wrong:",
          flips.get(("correct", "wrong"), 0))
    phr = {r["id"]: r.get("phrasing") for r in map(json.loads, (run / "prompts.jsonl").open())}
    for ph in ("light", "shadow"):
        sel = [k for k in keys if phr.get(k) == ph]
        dd = [(signed(sft[k]) or 0.0) - (signed(base[k]) or 0.0) for k in sel]
        print(f"  '{ph}' phrasing ({len(sel)} prompts): mean change {st.mean(dd):+.2f}")


if __name__ == "__main__":
    main()
