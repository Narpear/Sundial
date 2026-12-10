"""Check the direction reward against our labels (standard library only; any env).

    python scripts/evaluation/reward_vs_labels.py --run val_sd35

Reads results/<run>/pairs.jsonl and data/final/<run>/final_labels.jsonl (the label set has the run's name).
Writes three files into results/<run>/ (direction_reward_report.md,
direction_reward_report.json, direction_reward_per_image.jsonl), overwriting only those three: other files
in the folder are never touched. See sundial/evaluation/reward_vs_labels.py for the checks.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sundial.reward.direction import MIN_SCORE  # noqa: E402
from sundial.evaluation.reward_vs_labels import evaluate, write  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="val_sd35")
    ap.add_argument("--min-score", type=float, default=MIN_SCORE)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-mirror-retry", action="store_true", help="score the original image only")
    args = ap.parse_args()
    finals = Path("data/final") / args.run / "final_labels.jsonl"
    if not finals.exists():
        sys.exit(f"{finals} not found: run scripts/labeling/finalize_labels.py --set {args.run} first")
    pairs = Path("results") / args.run / "pairs.jsonl"
    if not pairs.exists():
        sys.exit(f"{pairs} not found: run `modal run sundial/verifier/modal_ssis.py --run {args.run}` first")
    out = args.out or Path("results") / args.run
    R = evaluate(pairs, finals, args.min_score, mirror_retry=not args.no_mirror_retry)
    written = write(R, out)
    for c in R["checks"]:
        print(f"{c['status']:4s}  {c['check']}: {c['detail']}")
    print("wrote " + ", ".join(str(p) for p in written))


if __name__ == "__main__":
    main()