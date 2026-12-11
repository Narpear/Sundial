# Evaluation

[← Main page](../../README.md) · the reward: [sundial/reward/](../../sundial/reward/README.md) · outputs: [results/](../../results/README.md)

These scripts score the **baseline runs** in `results/` (untuned, LGTM). The trained models are evaluated with the
`eval_*.py` scripts on the evaluation bundle: [BUNDLE_README.md](BUNDLE_README.md).

Reads `results/<run>/`, needs no GPU or images. Environment: `sundial-data`; figures need `pip install matplotlib`
(without it the tables are updated but old figures stay).

```bash
# score a run (or several, or every run in results/)
python scripts/evaluation/evaluate_run.py --run test_sd35
python scripts/evaluation/evaluate_run.py --run val_sd35 test_sd35
python scripts/evaluation/evaluate_run.py                                # every run

# against the human labels
python scripts/evaluation/verifier_kappa.py                                    # --run val_sd35 by default
python scripts/evaluation/reward_vs_labels.py                                  # same

# the stored comparison, test_sd35 vs test_sd35_lgtm: rewrites results/comparisons/test960_sd35/
python scripts/evaluation/compare_runs.py

# any runs
python scripts/evaluation/compare_runs.py --runs run_a run_b --out results/comparisons/my_name --labels run_a="Name A" run_b="Name B"

# one seed only
python scripts/evaluation/compare_runs.py --runs test_sd35 test_sd35_lgtm --seeds 1000 --out results/comparisons/test960_seed1000
```

| Script | Writes |
| --- | --- |
| `evaluate_run.py` | `results/<run>/scores.csv`, `summary.json`, `report.md` |
| `verifier_kappa.py` | `results/<run>/kappa.md` |
| `reward_vs_labels.py` | `results/<run>/direction_reward_*` |
| `compare_runs.py` | `--out`: `report.md`, `summary.json`, `figures/` |

**After changing the reward**, run `evaluate_run.py`, the label checks and `compare_runs.py`, all with no options. The first run in `--runs` is the
reference.

With `--runs` or `--seeds`, `--out` is required, so the stored comparison is not overwritten by accident.

**Seeds.** `test_sd35` has seeds 1000 and 1001, `test_sd35_lgtm` only 1000. Per-run tables use every image unless you
pass `--seeds 1000`; the paired table always uses only images with the same prompt and seed.

## A new run, start to end

```bash
python scripts/baselines/run_untuned.py --model sd35 --seeds 1 --out runs/my_run    # or LGTM + modal volume get
modal run sundial/verifier/modal_ssis.py --run my_run
python scripts/evaluation/evaluate_run.py --run my_run
python scripts/evaluation/compare_runs.py --runs test_sd35 my_run --out results/comparisons/my_comparison
git add results/my_run results/comparisons/my_comparison
```

## How to read a report

| Column | Meaning |
| --- | --- |
| Mean reward | over prompts that ask for a side; no shadow counts as -1 |
| Correct / wrong / no clear side | R_dir above 0.1 / below -0.1 / in between |
| No shadow | SSIS found no pair it trusts |
| Mirror flips | the measured offset changes sign on the mirrored image |
| McNemar p | paired test on "correct side" |

## Options

| Script | Options |
| --- | --- |
| `evaluate_run.py` | `--run a b …` (default: every run), `--results --dead-zone 0.1` |
| `compare_runs.py` | `--runs a b …` (default: the stored comparison), `--out --seeds --labels a="Name" … --plot-pairs --title --results --dead-zone 0.1` |
| `reward_vs_labels.py` | `--run val_sd35 --min-score 0.3 --no-mirror-retry --out` |
| `verifier_kappa.py` | `--run val_sd35` |

The dead zone (0.1) only sorts images into outcomes for the report; it is not part of the reward.
