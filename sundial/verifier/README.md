# SSIS verifier

[← Main page](../../README.md)

SSISv2 finds objects and their shadows. It runs on Modal (A10G) and only detects; the
[reward](../reward/README.md) decides what the detections mean. So a reward change never needs SSIS again.

## Commands

```bash
pip install modal && modal token new   # once
modal run sundial/verifier/modal_ssis.py --step demo           # SSIS's own demo photos -> runs/ssis_demo/
modal run sundial/verifier/modal_ssis.py --run test_sd35       # every image of runs/test_sd35/ and its mirror
```

The run refuses to start if the images and `manifest.jsonl` do not match. It sends images in chunks of 200 that run
in parallel. **It overwrites** `results/<run>/pairs.jsonl` and `manifest.jsonl`; use a new run name to keep the old ones.

You do not need it for the runs already in [results/](../../results/README.md).

| Output | What |
| --- | --- |
| `results/<run>/pairs.jsonl` | detections (in git) |
| `results/<run>/manifest.jsonl` | copy of the run's manifest (in git) |
| `runs/<run>/ssis/` | masks, timing, versions (not in git) |

## `pairs.jsonl`

Two lines per image: the original and its left-right mirror (`"flipped": true`).

| Field | Meaning |
| --- | --- |
| `image_id`, `flipped`, `hw`, `n_instances` | which image, its height and width, instances found |
| `pairs[].obj_score`, `sh_score` | SSIS confidence of the object and its shadow |
| `pairs[].obj_centre`, `sh_centre` | mask centres `[x, y]` in pixels, origin top left |
| `pairs[].obj_bbox`, `sh_bbox` | `[x0, y0, x1, y1]` |
| `pairs[].obj_area`, `sh_area` | mask area as a fraction of the image |
| `pairs[].contact` | where the object touches the ground (mean of its lowest pixels) |
| `pairs[].obj_offset`, `sh_offset` | SSIS's own association offsets (not used by the reward) |

## Settings

| Setting | Value | Where |
| --- | --- | --- |
| Detection threshold (kept in `pairs.jsonl`) | 0.1 | `ssis_detect.py --score-th` |
| Confidence used by the reward (object **and** shadow) | 0.3 (was 0.5) | `MIN_SCORE` in `sundial/reward/direction.py` |
| Mirror retry (mirrored image's pairs used when the image has none) | on | `measured_offset` in `sundial/reward/direction.py` |
| SSIS / detectron2 commit, checkpoint SHA-256 | `9a1cac2`, `247691a`, `1fed82fb…` | `modal_ssis.py` |

Because pairs down to 0.1 are saved, other cutoffs can be tried without running SSIS again.
Agreement with the human labels: [kappa.md](../../results/val_sd35/kappa.md).
