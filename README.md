# Sundial

Teach SD3.5-Medium to put the light where the prompt asks, using a reward that *measures* the shadows in each
image (reinforcement learning with Flow-GRPO).

**Status.** Prompts, labels, untuned and LGTM images, SSIS and the reward terms (R_dir, R_cons, R_pref) work.
R_pref's norm is not fitted yet, and RL training is not built yet.

## Overall picture

```
data/prompts/ ──generate (GPU)──> runs/<run>/ ──SSIS (Modal)──> results/<run>/pairs.jsonl ──reward──> scores, report
                                       │                                                        ▲
                                       └──label (val images only)──> data/final/<set>/ ─────────┘ check the reward
                                                                                                  against people
```

| Step | Reads | Writes | Needs |
| --- | --- | --- | --- |
| 1. Prompts | factors in `sundial/data/prompts.py` | `data/prompts/` | any laptop |
| 2. Generate | `data/prompts/` | `runs/<run>/` (not in git) | NVIDIA GPU, or Modal for LGTM |
| 3. Label | `runs/<run>/` | `data/labelsets/`, `data/labels/`, `data/final/` | any laptop |
| 4. Verify (SSIS) | `runs/<run>/` | `results/<run>/pairs.jsonl`, `manifest.jsonl` | Modal account |
| 5. Reward and evaluation | `results/<run>/`, `data/final/` | `results/<run>/`, `results/comparisons/` | any laptop |

A **run** is one set of images. Its name is the same in `runs/` and `results/`. Step 5 needs no images: the SSIS
output of every run below is already in git, so **you can test reward changes right after cloning**.

## Documentation

| Page | Covers |
| --- | --- |
| [setup/](setup/README.md) | the environments, Hugging Face and Modal logins, running the tests |
| [scripts/data/](scripts/data/README.md) | building the prompts ([DATA.md](DATA.md) explains the design) |
| [scripts/baselines/](scripts/baselines/README.md) | generating images: untuned SD3.5 and SDXL, LGTM; all settings |
| [scripts/labeling/](scripts/labeling/README.md) | label sets, the labelling app, final labels |
| [sundial/verifier/](sundial/verifier/README.md) | running SSIS, the `pairs.jsonl` format |
| [sundial/reward/](sundial/reward/README.md) | the reward components and how to test each one |
| [scripts/evaluation/](scripts/evaluation/README.md) | scoring runs, comparing runs, checking against the labels |
| [results/](results/README.md) | the runs we have, their settings, and what each result file is |

## Quick start: test the reward (no GPU)

```bash
git clone <our repo> && cd sundial
conda env create -f setup/data.yml && conda activate sundial-data
python -m pytest -q                                                # under a minute; some tests are skipped without torch or Pillow
python scripts/evaluation/verifier_kappa.py --run val_sd35         # SSIS vs the human labels
python scripts/evaluation/reward_vs_labels.py --run val_sd35       # the reward vs the human labels
python scripts/evaluation/evaluate_run.py --run test_sd35          # the reward on the 960 test prompts
```

After changing the reward: `python scripts/evaluation/evaluate_run.py`, then `git diff results/` shows what moved.

## All commands

Run from the repo root. **With no options, every generation and evaluation script uses the settings of our runs.** Options and settings: the linked pages, or `--help` on any script (`modal run <file> --help`
for Modal).

| Command | What it does | Environment | Writes |
| --- | --- | --- | --- |
| **Setup** | [page](setup/README.md) | | |
| `conda env create -f setup/data.yml` (or `train.yml`) | create an environment | conda | |
| `python setup/check_env.py` | what is installed, GPU, logins | any | |
| `python -m pytest -q` | all tests | any | |
| **Data** | [page](scripts/data/README.md) | | |
| `python scripts/data/build_prompts.py` | rebuild the prompt set (frozen once training starts) | data | `data/prompts/` |
| **Generation** | [page](scripts/baselines/README.md) | | |
| `python scripts/baselines/run_untuned.py` | untuned SD3.5 or SDXL | train, GPU | `runs/<run>/` |
| `python scripts/baselines/lgtm_channel_sweep.py` | LGTM: which channel carries light | train, GPU | `runs/lgtm_sweep_*/` |
| `python scripts/baselines/lgtm_diagnose.py` | LGTM: what causes SDXL's blobs | train, GPU | `runs/lgtm_diagnose/` |
| `modal run sundial/baselines/modal_lgtm.py` | LGTM on SD3.5: probe, tune, final | Modal | volume `sundial-baselines` |
| `modal run sundial/baselines/modal_lgtm_sdxl.py` | LGTM on SDXL: probe, final | Modal | volume `sundial-baselines` |
| `modal volume get sundial-baselines runs/<run> runs/` | download a Modal run | Modal | `runs/<run>/` |
| **Labelling** | [page](scripts/labeling/README.md) | | |
| `python scripts/labeling/generate_label_images.py` | images for a small or demo label set | train, GPU (`--demo`: data) | `runs/label_images/` |
| `python scripts/labeling/build_label_set.py` | build a blind label set from a run | data | `data/labelsets/<set>/` |
| `python scripts/labeling/label.py` | label; `--adjudicate` to decide ties | data | `data/labels/<set>/` |
| `python scripts/labeling/label_status.py` | progress | data | |
| `python scripts/labeling/finalize_labels.py` | agreement and final labels | data | `data/final/<set>/` |
| **Verifier** | [page](sundial/verifier/README.md) | | |
| `modal run sundial/verifier/modal_ssis.py --run <run>` | SSIS on every image and its mirror | Modal | `results/<run>/` |
| **Reward and evaluation** | [reward](sundial/reward/README.md), [evaluation](scripts/evaluation/README.md) | | |
| `python scripts/evaluation/evaluate_run.py` | score every run, or `--run a b` | data | `results/<run>/` |
| `python scripts/evaluation/verifier_kappa.py` | SSIS vs human labels | data | `results/<run>/kappa.md` |
| `python scripts/evaluation/reward_vs_labels.py` | reward vs human labels | data | `results/<run>/direction_reward_*` |
| `python scripts/evaluation/compare_runs.py` | compare runs, with figures | data + matplotlib | `results/comparisons/<name>/` |

Environments: **data** = `sundial-data`, **train** = `sundial-train`, **Modal** = any environment with `modal` installed.

## Layout

```
setup/              environments
data/               prompts/  labelsets/ (what was shown)  labels/ (answers)  final/ (final labels, agreement)
sundial/            the library
  data/  labeling/  generate.py  baselines/  verifier/  reward/  evaluation/  train/ (placeholder)
scripts/            the commands: data/  labeling/  baselines/  evaluation/
runs/<run>/         images/, manifest.jsonl, SSIS masks (not in git; shared as zips)
results/<run>/      SSIS output and scores (in git); results/comparisons/<name>/
tests/              python -m pytest -q
third_party/        Flow-GRPO (added by setup/setup_train.sh)
```

## Rules that keep the data trustworthy

- **No script ever deletes labels** (`data/labels/`), and rebuilding a label set that has labels is refused.
- The test prompts are never labelled and never used to choose settings.
- Give new settings a new run name. Generation skips images that already exist and refuses a run made with other settings.
