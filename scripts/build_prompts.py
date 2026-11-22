"""Build the prompt set and its train / validation / test files (standard library only; any env).

    python scripts/build_prompts.py            # or: make prompts

Deletes and rewrites data/prompts/:
    prompts.jsonl                 every prompt, with split (train/val/test) and block
    train.jsonl, val.jsonl, test.jsonl
    flow_grpo/train_metadata.jsonl   = train.jsonl  (what Flow-GRPO trains on)
    flow_grpo/test_metadata.jsonl    = val.jsonl    (what Flow-GRPO scores during training; never the test set)
    report.md, report.json        sizes, balance, checks, examples
Exits with an error if any check fails. See DATA.md for the design.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sundial.data_report import build_report, write_report  # noqa: E402
from sundial.prompts import SEED, build_all  # noqa: E402


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")


def build(out: Path, seed: int = SEED) -> dict:
    rows = build_all(seed)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    write_jsonl(out / "prompts.jsonl", rows)
    by = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    for s, rs in by.items():
        write_jsonl(out / f"{s}.jsonl", rs)
    write_jsonl(out / "flow_grpo" / "train_metadata.jsonl", by["train"])
    write_jsonl(out / "flow_grpo" / "test_metadata.jsonl", by["val"])
    report = build_report(rows)
    write_report(report, out)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/prompts"))
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    R = build(a.out, a.seed)
    print(f"{R['n_prompts']} prompts: {R['splits']} -> {a.out}")
    failed = [c for c in R["checks"] if not c["passed"]]
    for c in R["checks"]:
        print(f"  {'PASS' if c['passed'] else 'FAIL'}  {c['name']}" + ("" if c["passed"] else f": {c['problems']}"))
    if failed:
        sys.exit(f"{len(failed)} check(s) failed; see {a.out / 'report.md'}")


if __name__ == "__main__":
    main()