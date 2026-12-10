"""Who has labelled how much (reads the label files; writes nothing).

    python scripts/labeling/label_status.py --set val_sd35
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sundial.labeling.finalize import progress  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="val_sd35")
    args = ap.parse_args()
    set_dir, labels_dir = Path("data/labelsets") / args.set, Path("data/labels") / args.set
    if not (set_dir / "key.json").exists():
        sys.exit(f"no label set {set_dir}")
    prog = progress(set_dir, labels_dir)
    if not prog:
        print(f"No labels yet in {labels_dir}.")
        return
    print(f"{'labeler':12s} {'done':>9s} {'median s':>9s}  last label           unreadable lines")
    for who, p in prog.items():
        med = f"{p['median_sec']:.1f}" if p["median_sec"] is not None else "-"
        print(f"{who:12s} {p['done']:4d}/{p['total']:<4d} {med:>9s}  {p['last_ts'] or '-':20s} {p['unreadable_lines']}")


if __name__ == "__main__":
    main()
