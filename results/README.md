# Results

[← Main page](../README.md) · commands: [scripts/evaluation/](../scripts/evaluation/README.md) · generation settings: [scripts/baselines/](../scripts/baselines/README.md)

One folder per run, with the same name as the images in `runs/` (not in git).

| File in `results/<run>/` | What |
| --- | --- |
| `manifest.jsonl` | one line per image: prompt, requested direction, seed, settings |
| `pairs.jsonl` | SSIS detections for every image and its mirror; the input to the reward |
| `scores.csv`, `summary.json`, `report.md` | the direction reward: per image, aggregated, readable |
| `kappa.md`, `direction_reward_*` | labelled runs only: SSIS and the reward vs the human labels |

| Run | Images (SD3.5 runs: 512 px, 40 steps, CFG 4.5, bf16) |
| --- | --- |
| `val_sd35` | SD3.5-M, 240 validation prompts, 1 seed; human labels in `data/final/val_sd35/` |
| `test_sd35` | SD3.5-M, 960 test prompts, 2 seeds (1000, 1001) |
| `test_sd35_lgtm` | SD3.5-M + LGTM (channel 7, strength 1, radius 0.25, point light, direction text removed), 960 test prompts, seed 1000 |
| `train_sd35` | SD3.5-M, the 3,000 training prompts, seed 1000: the raw images of the SFT dataset (manifest with PickScore; no SSIS) |

| Other folder | What |
| --- | --- |
| `comparisons/<name>/` | several runs compared (paired statistics and figures) |
| `sft_v2/` | the SFT model's settings, training log and validation report (steps 300-1200; step 600 is the one used) |
| `vlm_judge/val_sd35/` | the VLM judge (Qwen2.5-VL, 4 passes) vs the human labels: 93% on the 92 unanimous images |

The trained models (SFT, RL, ablations) are evaluated in the bundle `sundial_eval/`, not here:
[scripts/evaluation/BUNDLE_README.md](../scripts/evaluation/BUNDLE_README.md).

The manifest of `test_sd35_lgtm` was rebuilt from `data/prompts/test.jsonl` (`rebuilt_from`), so it holds prompts and
seeds but not the generation settings.

**After changing the reward**, run `python scripts/evaluation/evaluate_run.py`: it re-scores every run from
`pairs.jsonl`, with no GPU or images. Then redo the label checks and the comparison ([commands](../scripts/evaluation/README.md)).
