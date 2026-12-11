# Sundial

Teach SD3.5-Medium to put the light where the prompt asks, using a reward that *measures* the shadows in each
image: a small SFT stage on relabelled images of the model's own, then reinforcement learning with Flow-GRPO.
CMU 10-623 course project.

**Result (test set, 1,536 images with a requested side, judged by SSISv2):** the shadow lands on the correct
side 45.4% of the time, against 21.7% for untuned SD3.5-M; wrong-side shadows drop from 11.9% to 5.7%, and PickScore
does not get worse (22.87 vs 22.59). The gain holds on held-out objects, scenes, light sources and wordings
(ID 46.1%, OOD 45.1%).

## Overall picture

```
data/prompts/ ──generate──> images ──SSIS──> pairs.jsonl ──reward──> scores, reports
     │                                                        ▲
     │                        human labels (val) ─────────────┘ check the reward against people
     │
     └─ train prompts ──> SFT data (relabel + mirror) ──> SFT LoRA ──> Flow-GRPO (SSIS or VLM reward) ──> RL LoRA
                                                                                                          │
                     tables, figures <── evaluation bundle sundial_eval/ (test + val images, scored) <────┘
```

| Step | Reads | Writes | Needs |
| --- | --- | --- | --- |
| 1. Prompts | factors in `sundial/data/prompts.py` | `data/prompts/` | any laptop |
| 2. Baselines | `data/prompts/` | `runs/<run>/` (not in git) | NVIDIA GPU, or Modal for LGTM |
| 3. Label | `runs/<run>/` | `data/labelsets/`, `data/labels/`, `data/final/` | any laptop |
| 4. Verify (SSIS) | `runs/<run>/` | `results/<run>/pairs.jsonl`, `manifest.jsonl` | Modal account |
| 5. Reward | `results/<run>/`, `data/final/` | `results/<run>/`, `results/comparisons/` | any laptop |
| 6. SFT | the SFT v2 dataset (zip) | LoRA on the Modal volume `sundial-train` | Modal (A100) |
| 7. RL | SFT LoRA, `data/prompts/flow_grpo/` | checkpoints, logs, validation images | Modal (A100), or one L40S on AWS / Delta |
| 8. Final evaluation | checkpoints | `sundial_eval/`, then `results/final_report/` | a GPU for the images; tables on any laptop |

A **run** is one set of images. Its name is the same in `runs/` and `results/`. Step 5 needs no images: the SSIS
output of the baseline runs is in git, so **you can test reward changes right after cloning**.

## Documentation

| Page | Covers |
| --- | --- |
| [setup/](setup/README.md) | the environments, Hugging Face and Modal logins, running the tests |
| [DATA.md](DATA.md) | the prompt design, the splits, the SFT dataset |
| [scripts/data/](scripts/data/README.md) | building the prompts |
| [scripts/baselines/](scripts/baselines/README.md) | generating images: untuned SD3.5 and SDXL, LGTM; all settings |
| [scripts/labeling/](scripts/labeling/README.md) | label sets, the labelling app, final labels |
| [sundial/verifier/](sundial/verifier/README.md) | running SSIS, the `pairs.jsonl` format |
| [sundial/reward/](sundial/reward/README.md) | the reward components (SSIS and VLM) and how to test each one |
| [cluster/RL_RUNBOOK.md](cluster/RL_RUNBOOK.md) | RL from the SFT model: settings, following a run, evaluation; on Modal, [AWS](cluster/aws/README.md) or [Delta](cluster/delta/README.md) |
| [scripts/evaluation/](scripts/evaluation/README.md) | scoring baseline runs, comparing runs, checking against the labels |
| [scripts/evaluation/BUNDLE_README.md](scripts/evaluation/BUNDLE_README.md) | the final evaluation: every model, tables, significance tests, figures |
| [results/](results/README.md) | the runs in git, their settings, and what each result file is |
| [sundial/demo/](sundial/demo/README.md) | the poster demo (untuned vs Sundial, side by side) |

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

## Quick start: the final tables and figures (no GPU)

Extract the evaluation bundle `sundial_eval.zip` (shared separately, not in git) into the repo root, then:

```bash
pip install -e .[eval]
python scripts/evaluation/eval_tables.py     # results/final_report/tables/
python scripts/evaluation/eval_plots.py      # results/final_report/plots/
python scripts/evaluation/eval_curves.py     # results/final_report/curves/
python scripts/evaluation/eval_visuals.py    # results/final_report/visuals/
```

## All commands

Run from the repo root. **With no options, every generation and evaluation script uses the settings of our runs.**
Options and settings: the linked pages, or `--help` on any script (`modal run <file> --help` for Modal).

| Command | What it does | Environment | Writes |
| --- | --- | --- | --- |
| **Setup** | [page](setup/README.md) | | |
| `conda env create -f setup/data.yml` (or `train.yml`) | create an environment | conda | |
| `python setup/check_env.py` | what is installed, GPU, logins | any | |
| `python -m pytest -q` | all tests | any | |
| **Data** | [page](scripts/data/README.md) | | |
| `python scripts/data/build_prompts.py` | rebuild the prompt set (frozen; do not change it) | data | `data/prompts/` |
| **Baselines** | [page](scripts/baselines/README.md) | | |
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
| `modal deploy sundial/verifier/modal_ssis.py` | the SSIS service that training and evaluation call (once per account) | Modal | |
| `modal run sundial/verifier/modal_ssis.py --run <run>` | SSIS on every image and its mirror | Modal | `results/<run>/` |
| **Reward** | [page](sundial/reward/README.md) | | |
| `python scripts/evaluation/evaluate_run.py` | score every run, or `--run a b` | data | `results/<run>/` |
| `python scripts/evaluation/verifier_kappa.py` | SSIS vs human labels | data | `results/<run>/kappa.md` |
| `python scripts/evaluation/reward_vs_labels.py` | reward vs human labels | data | `results/<run>/direction_reward_*` |
| `python scripts/evaluation/compare_runs.py` | compare runs, with figures | data + matplotlib | `results/comparisons/<name>/` |
| **SFT and RL** | [runbook](cluster/RL_RUNBOOK.md) | | |
| `modal run --detach sundial/train/modal_sft_v2.py` | SFT on the SFT v2 dataset (600 steps) | Modal | volume `sundial-train` |
| `modal run --detach sundial/train/modal_train.py --step rlsft --name <run> --init-lora <sft> --data full` | Flow-GRPO with the SSIS reward, from the SFT LoRA | Modal | volume `sundial-train` |
| `modal run --detach sundial/train/modal_train.py --step resume --name <run>` | continue a stopped RL run | Modal | volume `sundial-train` |
| `modal run --detach sundial/train/modal_train_vlm.py --step train --name <run> --init-lora <sft>` | Flow-GRPO with the VLM-judge reward | Modal | volume `sundial-train` |
| `python scripts/train/live.py <run>` | follow a run, one line per optimizer step | any | |
| **Final evaluation** | [page](scripts/evaluation/BUNDLE_README.md) | | |
| `python scripts/train/eval_val.py --split test --out sundial_eval/test --model <id>=<sft>+<rl>` | a model's test images, scored with SSIS and PickScore | train, GPU | `sundial_eval/test/<id>/` |
| `modal run --detach sundial/train/modal_eval_test.py --step eval ...` | the same on Modal | Modal | volume `sundial-train` |
| `modal run scripts/evaluation/modal_vlm_bundle.py` | the VLM judge on every bundle image | Modal | `sundial_eval/*/<id>/vlm.jsonl` |
| `python scripts/evaluation/eval_tables.py` (and `eval_plots`, `eval_curves`, `eval_visuals`) | tables, significance tests, figures | eval | `results/final_report/` |
| **Demo** | [page](sundial/demo/README.md) | | |
| `python -m sundial.demo.server` | untuned vs Sundial in the browser | any + Modal | `runs/demo/` |

Environments: **data** = `sundial-data`, **train** = `sundial-train`, **eval** = `pip install -e .[eval]`,
**Modal** = any environment with `modal` installed.

## Layout

```
setup/              environments
data/               prompts/  labelsets/ (what was shown)  labels/ (answers)  final/ (final labels, agreement)
                    reward/ (the PickScore norm used by R_pref)
sundial/            the library
  data/  labeling/  generate.py  baselines/  verifier/  reward/  evaluation/
  sft/              untuned images of the training prompts (the SFT dataset's raw material)
  train/            SFT, Flow-GRPO glue (reward functions, configs, resume), Modal wrappers, validation evaluation
  demo/             the poster demo
scripts/            the commands: data/  labeling/  baselines/  evaluation/  train/
cluster/            RL on AWS or NCSA Delta, and the RL runbook
runs/<run>/         images, checkpoints, training logs (not in git; shared as zips)
results/<run>/      SSIS output and scores of the baseline runs (in git); results/comparisons/<name>/
sundial_eval/       the final evaluation bundle (not in git; shared as sundial_eval.zip)
tests/              python -m pytest -q
third_party/        Flow-GRPO (added by setup/setup_train.sh)
make_grid.py        a full-resolution comparison grid from the bundle
```

## Rules that keep the data trustworthy

- **No script ever deletes labels** (`data/labels/`), and rebuilding a label set that has labels is refused.
- The test prompts are never labelled and never used to choose settings; checkpoints are chosen on validation.
- Give new settings a new run name. Generation skips images that already exist and refuses a run made with other settings.
