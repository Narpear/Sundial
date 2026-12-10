"""Score runs with the direction reward (plain Python, no GPU or images).

    python scripts/evaluation/evaluate_run.py --run test_sd35
    python scripts/evaluation/evaluate_run.py --run val_sd35 test_sd35
    python scripts/evaluation/evaluate_run.py                  # every run in results/

Reads results/<run>/manifest.jsonl and pairs.jsonl (from modal_ssis.py). Writes into the same folder:
scores.csv (one line per image), summary.json, report.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sundial.evaluation.scoring import RESULTS, describe, load_run, render, score_rows, write_scores  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", help="run names; default: every run in --results")
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--dead-zone", type=float, default=0.1,
                    help="|R_dir| must exceed this to count as a side (reporting only, not the reward)")
    a = ap.parse_args()
    runs = a.run or sorted(d.name for d in a.results.iterdir() if (d / "pairs.jsonl").exists())
    for run in runs:
        out = a.results / run
        rows = score_rows(load_run(run, a.results), a.dead_zone)
        report = {"title": f"run `{run}`", "dead_zone": a.dead_zone, "methods": {run: describe(rows)}, "paired": {}}
        write_scores(rows, out / "scores.csv")
        (out / "summary.json").write_text(json.dumps(report["methods"][run], indent=1))
        (out / "report.md").write_text(render(report, [run]))
        s = report["methods"][run]["overall"]
        print(f"{run}: reward {s['mean_reward']:+.3f}, correct side {s['correct_rate']:.0%}, no shadow {s['no_shadow_rate']:.0%} -> {out}/report.md")


if __name__ == "__main__":
    main()
