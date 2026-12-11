# sundial_eval: SUNDIAL evaluation results

All per-image results, images, final models and training logs for the SUNDIAL experiments, in one layout. Extract
this folder into the repo root (so that `sundial_eval/` sits next to `scripts/`), then regenerate every table,
significance test and figure on any computer, no GPU needed (Python 3.10+ with numpy, matplotlib and
pillow: `pip install -e .[eval]`). Each script reads `scripts/evaluation/final_eval.json` and takes seconds:

```
python scripts/evaluation/eval_tables.py    # tables/: every metric x every test subset, significance, per-prompt CSV
python scripts/evaluation/eval_plots.py     # plots/: outcome bars, paired-difference forest plot, subset dot plot
python scripts/evaluation/eval_curves.py    # curves/: training curves and validation curves of every training run
python scripts/evaluation/eval_visuals.py   # visuals/: image grids (teaser, random pages, fixed / broken, no direction)
```

The output goes to `results/final_report/`. Tables come as Markdown, CSV and LaTeX; figures as PNG (or JPEG) and PDF.
Subsets follow `DATA.md`: Overall, ID, OOD, the ID-OOD gap, each block, light / shadow wording, one / two objects.
Paired tests are over prompts (each prompt's seeds averaged): two-sided sign-flip p, Holm-adjusted across the
comparisons of a metric and subset, with 95% bootstrap intervals.

**The second judge (VLM).** The tables and plots grade with SSIS and, for every model that has a `vlm.jsonl`, also
with the VLM judge: Qwen2.5-VL-7B asked the light and the shadow question on the image and its mirror, exactly as
in the VLM training reward (`sundial/reward/vlm.py`). Producing `vlm.jsonl` needs a GPU (8 GB is enough in 4-bit,
about 3 s per image, resumable):

```
python scripts/evaluation/vlm_judge_bundle.py --split test                # every model folder without vlm.jsonl yet
python scripts/evaluation/vlm_judge_bundle.py --split val --models ...    # validation checkpoints (curves)
python scripts/evaluation/vlm_judge_bundle.py --calibrate                 # 4-bit vs full precision, vs human labels
```

## Layout

```
sundial_eval/
  test/<model>/        prompts WITH a direction: images/, manifest.jsonl, pairs.jsonl (raw SSIS), scores.csv,
                       vlm.jsonl (VLM judge, once scored)
  test/nodir/<model>/  prompts WITHOUT a direction, same files
  test/prompts.jsonl   the evaluation rows (id = <prompt id>-n<seed>)
  val/...              the same for the validation set
  models/              final LoRA adapters (PEFT, SD3.5-Medium transformer)
  training/<run>/      training logs: metrics.jsonl (per step), train_rewards.jsonl (per training image), job.txt
```

- **Test set:** 960 prompts (`data/prompts/test.jsonl`) × seeds 1000 and 1001. That's 768 prompts with a direction
  (1,536 images) and 192 without (384 images).
- **Validation set:** 240 prompts (`data/prompts/flow_grpo/test_metadata.jsonl`), one seed each: 1000 + i with a
  direction, 2000 + i without.
- **Sampler:** Flow-GRPO's evaluation sampler (40 steps, guidance 4.5, 512 px, no noise), with the same prompt and
  seed for every model.
- **Scoring:** SSIS, with confidence 0.3 and the mirrored image used when the original has no trusted pair. A shadow
  is on a side when it sits at least 0.3 object widths to that side. PickScore is raw PickScore against
  "a photo of <objects> <scene>".

## Models

| Folder | What | Test | Val |
|---|---|---|---|
| `untrained` | SD3.5-Medium, no fine-tuning | ✓ | ✓ |
| `lgtm` | LGTM (training-free baseline), imported from the earlier evaluation (`import_baseline.py`) | ✓ (seed 1000 only) | |
| `sft_v2` | SFT on AI-labelled, relabelled self-generated images (600 steps) | ✓ | ✓ |
| `sftrl_ssis_s<step>` | **Sundial:** SFT + Flow-GRPO with the SSIS reward (run `rlsft_v3`), checkpoints every 50 steps | step 300 | 50-300 |
| `sftrl_vlm` / `sftrl_vlm_s<step>` | SFT + Flow-GRPO with the VLM-judge reward (RQ2), same settings, checkpoints every 40 steps | step 300 | 40-300 |
| `rl_only_s<step>` | Flow-GRPO with the SSIS reward from the untrained model, same settings (run `rl_only_v1`) | steps 60 and 300 | 60-300 |
| `nopref_s<step>` | ablation: Sundial without R_pref (`WEIGHTS='{"gamma": 0}'`, run `rlsft_nopref_v1`) | step 300 | 50-300 |
| `norcons_s300` | ablation: Sundial without R_cons | step 300 | step 300 |

Checkpoints were chosen on validation by the paired shift of the shadow toward the correct side, compared with the
untrained model: step 300 for SFT + RL, step 60 for RL only (step 300 is also included, at the same compute). The
ablations and the VLM run use their final checkpoint (step 300). To include the ablations in the tables, add
`nopref_s300` and `norcons_s300` to `models` in `final_eval.json` (step 2 below).

**`models/`:**
- `sft_v2_step600`: the SFT LoRA.
- `sftrl_ssis_step300`: an RL LoRA **on top of** the SFT model. Merge `sft_v2_step600` into the transformer first,
  then load this LoRA (`sundial/train/val_eval.py`, `set_model`).
- `rl_only_step60` and `rl_only_step300`: RL LoRAs on the untrained model.
- The VLM and ablation LoRAs (also on top of `sft_v2_step600`) are shared as separate zips
  (`sftrl_vlm_model.zip`, `ablate_no_rcons_model.zip`).

## Adding a model

1. **Generate and score its test images,** on a GPU machine with the repo set up. This writes
   `sundial_eval/test/<id>/` and `sundial_eval/test/nodir/<id>/` in exactly this layout:
   ```
   python scripts/train/eval_val.py --split test --out sundial_eval/test --model <id>=<SFT LoRA>+<RL LoRA>
   ```
   - `<id>=<LoRA>` with a single LoRA is for models without SFT.
   - Use `--split val --out sundial_eval/val` for validation.
   - With `SUNDIAL_SSIS_URL` set, SSIS runs on a local server (`sundial/verifier/ssis_server.py`). Otherwise it runs
     on Modal (deploy `sundial/verifier/modal_ssis.py` first).
2. **Add a line** `{"id": "<id>", "label": "<name in tables>"}` to `models` in `scripts/evaluation/final_eval.json`,
   plus any comparisons you want in `comparisons`.
3. **Score it with the VLM judge** (`vlm_judge_bundle.py --models <id>`), then **re-run the `eval_*.py` scripts.**

Models missing from the bundle are skipped with a note, so the config can list planned models in advance.
