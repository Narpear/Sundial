"""Build a blind label set from generated images. Rebuilds the set folder from scratch.

    python scripts/build_label_set.py                                        # main set: base200
    python scripts/build_label_set.py --set practice --purpose practice --repeats 0
    python scripts/build_label_set.py --run runs/demo_label_images --set demo --force

Writes data/labelsets/<set>/: images/ (share as a zip, not via git), key.json, set.json, report.md.
Refuses to rebuild a set that already has labels in data/labels/<set>/ unless --force.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sundial.labeling.labelset import build_label_set  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=Path("runs/label_images"))
    ap.add_argument("--set", default="base200")
    ap.add_argument("--purpose", default="main", choices=["main", "practice"])
    ap.add_argument("--repeats", type=int, default=10, help="hidden repeats for the consistency check")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = Path("data/labelsets") / args.set
    try:
        info = build_label_set(args.run, out, args.set, args.purpose, args.repeats,
                               labels_dir=Path("data/labels") / args.set, force=args.force)
    except (FileExistsError, ValueError, FileNotFoundError) as e:
        sys.exit(str(e))
    print(f"{info['n_images']} images ({info['n_original']} + {info['n_repeat']} hidden repeats) -> {out}")
    print(f"report -> {out / 'report.md'}")


if __name__ == "__main__":
    main()
