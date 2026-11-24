# test960: SD3.5-M base vs LGTM on the v2 test prompts, scored with the direction reward

All 960 prompts in `data/prompts/test.jsonl` (10 blocks of 96; see DATA.md), seed 1000, 512 px, 40 steps,
CFG 4.5, bf16. 768 prompts ask for a side (384 left, 384 right; 384 name the light, 384 the shadow);
192 ask for none (`id_nodir`, `ood_nodir`), which only the no-shadow gate scores.

## The image sets (images not in git)

| Set | What | Images | From |
| --- | --- | --- | --- |
| `sd35_base` | SD3.5-M, LGTM off | `runs/eval_images/test960/sd35_base/` | `data/sd35_base_test960_images.zip` (was `b5_sd35_test_base.zip`) |
| `sd35_lgtm` | SD3.5-M + LGTM: channel 7, strength 1.0, radius 0.25, point; **direction words removed from the prompt** (`prompt_original` kept) | `runs/eval_images/test960/sd35_lgtm/` | `data/sd35_lgtm_test960_images.zip` (was `b5_sd35_test_lgtm.zip`) |

Because LGTM also removed the direction words, "LGTM vs base" mixes two changes: LGTM itself, and a prompt
that no longer says where the light is. Pairing uses `prompt_original`, so each LGTM image is compared with
the base image of the same original prompt.

## Results

`sd35/`: `report.md`, `summary.json`, `per_image.csv`, `figures/` (PDF for the paper, PNG for slides).
`pairs/<set>.jsonl`: SSIS output for every image and its mirror. Masks: `runs/verifier/folders/<set>/`.
Rebuild: unzip the two zips into `runs/eval_images/test960/<set>/`, then `make eval-ssis` (Modal) and
`make eval-test960`.
