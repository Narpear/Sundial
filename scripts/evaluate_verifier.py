"""Score the SSIS left/right/other rule against our final labels (tune on one half, report on the other).
Pure Python. Needs data/verifier/<set>/pairs.jsonl from `make ssis`.

    python scripts/evaluate_verifier.py --set base200

Writes data/verifier/<set>/report.md, report.json, predictions.jsonl.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sundial.verifier.evaluate import evaluate, write  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="base200")
    ap.add_argument("--seed", type=int, default=0, help="seed of the tune/test split")
    args = ap.parse_args()
    out = Path("data/verifier") / args.set
    try:
        R = evaluate(Path("data/final") / args.set / "final_labels.jsonl", out / "pairs.jsonl", args.seed)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(str(e))
    write(R, out, args.set)
    t = R["test"]
    print(f"thresholds (tuned on {R['n_tune']}): {R['params']}")
    print(f"held-out {R['n_test']}: kappa {t['kappa']:.2f}  left/right {t['lr_acc']:.0%} "
          f"({t['n_correct']}/{t['n_calls']})  other {t['other_rate']:.0%}")
    print("decision:", "PROCEED" if R["decision"]["proceed"] else "DOES NOT PASS")
    print(f"report -> {out / 'report.md'}")


if __name__ == "__main__":
    main()
