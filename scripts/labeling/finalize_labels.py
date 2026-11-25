"""Agreement statistics, majority-vote final labels, and the data findings. Rewrites
data/final/<set>/ from scratch; never modifies the labels themselves.

    python scripts/labeling/finalize_labels.py --set val_sd35
    python scripts/labeling/finalize_labels.py --set val_sd35 --people alice,bob,carol
    python scripts/labeling/finalize_labels.py --set val_sd35 --allow-incomplete     # preview while labelling

Writes data/final/<set>/final_labels.jsonl, to_adjudicate.json, report.md, report.json.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sundial.labeling.finalize import finalize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="val_sd35")
    ap.add_argument("--people", default=None, help="comma-separated names; default = everyone with a label file")
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args()
    out = Path("data/final") / args.set
    try:
        r = finalize(Path("data/labelsets") / args.set, Path("data/labels") / args.set, out,
                     args.people.split(",") if args.people else None, args.allow_incomplete)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(str(e))
    print(f"people: {', '.join(r['people'])}; kappa {r['kappa']:.2f} ({r['kappa_reading']})")
    print(f"final labels: {r['decided_by']}")
    for c in r["checks"]:
        print(f"  [{c['status']}] {c['check']}")
    if r["n_needs_team_decision"]:
        print(f"{r['n_needs_team_decision']} images need a team decision: python scripts/labeling/label.py --set {args.set} --adjudicate")
    print(f"report -> {out / 'report.md'}")


if __name__ == "__main__":
    main()
