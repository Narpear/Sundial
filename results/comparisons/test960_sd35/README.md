# SD3.5-M vs SD3.5-M + LGTM on the 960 test prompts

`report.md` (tables), `summary.json`, `figures/` (PDF and PNG). Rebuild: the command in [scripts/evaluation/](../../../scripts/evaluation/README.md).

All prompts of `data/prompts/test.jsonl` (10 blocks of 96), 512 px, 40 steps, CFG 4.5. 768 prompts ask for a side (384
left, 384 right; 384 name the light, 384 the shadow); 192 ask for none (`id_nodir`, `ood_nodir`), which only the
no-shadow gate scores.

| Run | What |
| --- | --- |
| `test_sd35` | SD3.5-M, seeds 1000 and 1001 (reference) |
| `test_sd35_lgtm` | SD3.5-M + LGTM: channel 7, strength 1, radius 0.25, point light, direction text removed, seed 1000 |

LGTM also removed the direction words, so "LGTM vs untuned" mixes two changes: LGTM itself, and a prompt that no longer
says where the light is. Pairing uses the original prompt. Only seed 1000
is in both runs, so the paired comparison uses the 960 seed-1000 images; the per-run tables use every image of each run.
