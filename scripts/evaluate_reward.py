"""Check the direction reward against our labels (standard library only; any env).

    python scripts/evaluate_reward.py --pairs data/verifier/base200/pairs.jsonl

Reads the saved SSIS pairs (one JSON line per image, with "image_id", "flipped" and "pairs") and
data/final/<set>/final_labels.jsonl. Writes three files into data/verifier/<set>/ (direction_reward_report.md,
direction_reward_report.json, direction_reward_per_image.jsonl), overwriting only those three: other files
in the folder are never touched. See sundial/reward/evaluate.py for the checks.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sundial.reward.direction import MIN_SCORE  # noqa: E402
from sundial.reward.evaluate import evaluate, write  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=True, help="saved SSIS pairs (jsonl)")
    ap.add_argument("--set", default="base200")
    ap.add_argument("--min-score", type=float, default=MIN_SCORE)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    finals = Path("data/final") / args.set / "final_labels.jsonl"
    if not finals.exists():
        sys.exit(f"{finals} not found: run `make finalize` first")
    if not args.pairs.exists():
        sys.exit(f"{args.pairs} not found")
    out = args.out or Path("data/verifier") / args.set
    R = evaluate(args.pairs, finals, args.min_score)
    written = write(R, out)
    for c in R["checks"]:
        print(f"{c['status']:4s}  {c['check']}: {c['detail']}")
    print("wrote " + ", ".join(str(p) for p in written))


if __name__ == "__main__":
    main()