"""Build the prompt set and its report. Deletes and rewrites the output folder every time.

    python scripts/build_prompts.py                                     # the main prompt set
    python scripts/build_prompts.py --direction-dropout 0.25 --out data/prompts_dropout25

Writes:
    <out>/prompts.jsonl                    every prompt, one per line
    <out>/report.md (+ report.json)        what is in it, in plain words, and the checks
    <out>/flow_grpo/train_metadata.jsonl   the prompts the training run reads
    <out>/flow_grpo/test_metadata.jsonl    96 test prompts the training run checks as it goes
    <out>/flow_grpo/composition.json       what went into the training file

Stops with an error if any check fails. The same seed always gives identical files.
"""
from __future__ import annotations

import argparse
import collections
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sundial.data_report import build_report, write_report  # noqa: E402
from sundial.prompts import balanced_sample, build_all, direction_dropout  # noqa: E402

TEST_SPLITS = ("test_new_objects", "test_new_scenes", "test_new_wording")


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")


def build(out: Path, seed: int = 0, dropout: float = 0.0) -> dict:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rows = build_all(seed)
    write_jsonl(out / "prompts.jsonl", rows)
    by = collections.defaultdict(list)
    for r in rows:
        by[r["split"]].append(r)

    pool = by["train_no_direction"] + by["train_no_direction_pairs"]
    train = direction_dropout(by["train"], pool, dropout, seed + 100)
    test = [r for i, s in enumerate(TEST_SPLITS) for r in balanced_sample(by[s], 32, seed + 10 + i)]
    write_jsonl(out / "flow_grpo" / "train_metadata.jsonl", train)
    write_jsonl(out / "flow_grpo" / "test_metadata.jsonl", test)
    composition = {"direction_dropout": dropout, "n_test": len(test), "seed": seed,
                   "train_by_split": dict(collections.Counter(r["split"] for r in train))}
    (out / "flow_grpo" / "composition.json").write_text(json.dumps(composition, indent=2, sort_keys=True))

    report = build_report(rows, train, composition)
    write_report(report, out / "report.md", out / "report.json")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/prompts"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--direction-dropout", type=float, default=0.0,
                    help="share of the training file with no direction (0 = off)")
    args = ap.parse_args()
    report = build(args.out, args.seed, args.direction_dropout)
    for s in report["splits"]:
        print(f"{s['split']:26s} {s['prompts']:5d} prompts")
    print(f"report -> {args.out / 'report.md'}")
    failed = [c["check"] for c in report["checks"] if not c["passed"]]
    if failed:
        sys.exit("CHECKS FAILED:\n  " + "\n  ".join(failed))
    print("all checks pass")


if __name__ == "__main__":
    main()
