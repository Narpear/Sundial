# Data

[← Main page](README.md) · commands: [scripts/data/](scripts/data/README.md), [scripts/labeling/](scripts/labeling/README.md)

What the data is, where it comes from, and how it is split. The numbers below are produced by
`python scripts/data/build_prompts.py`, which also writes a full report with balance tables and checks:
`data/prompts/report.md`.

## What counts as data in this project

There is **no external image dataset**. RL training draws its own images and the reward scores them; the SFT
data is also made from the model's own images. So the data is:

| Kind | What | Where | Used for |
| --- | --- | --- | --- |
| **Prompts** | sentences with their requested lighting stored as a label | `data/prompts/` | training, validation, test |
| **Human labels** | three people's left / right / none / unclear / conflict for generated images | `data/labelsets/`, `data/labels/`, `data/final/` | checking that the reward agrees with people (never training) |
| **SFT dataset** | untuned SD3.5-M images of training prompts, checked, relabelled and mirrored (below) | `sft_dataset_v2.zip` (not in git); raw images: `results/train_sd35/` | the SFT stage |

## How prompts are made

Every prompt is a combination of independent **factors**:

> object(s) × scene × light source × wording × direction (left / right / none)

Any combination is allowed. A giraffe on a kitchen counter under a lamp is fine: we test physics
(where the shadow falls), not whether the scene is plausible. Every prompt stores its `direction` (the
side the **light** comes from), so the reward never has to read the sentence. Prompts that name the
shadow side ("its shadow falls to the right") still store the light side ("left").

**Prompts with no direction** name no light source at all ("a photo of a bench in a grassy field"):
a sunny or an overcast image are both valid answers. They are judged on physical consistency only
(do all shadows agree?), not on following a requested side.

**One light.** Directional prompts ask for a single light; the reward assumes one dominant light.

## The factors

About a quarter of every factor is **held out**: it never appears in training, only in testing.

| Factor | Seen in training | Held out (test only) |
| --- | --- | --- |
| **Objects (40)** | cow, elephant, giraffe, horse, sheep, cat, bear, teddy bear, car, bus, truck, bicycle, bench, fire hydrant, parking meter, stop sign, chair, potted plant, backpack, suitcase, umbrella, surfboard, skateboard, sports ball, bottle, cup, bowl, book, apple, cell phone | zebra, dog, motorcycle, traffic light, toilet, handbag, vase, clock, laptop, scissors |
| **Scenes (16)** | *outdoor:* sandy beach, city sidewalk, grassy field, dirt road, paved plaza, empty parking lot, wooden deck. *indoor:* wooden desk, dining table, tiled floor, living room rug, office floor | snowy field, desert, kitchen counter, bedroom carpet |
| **Light sources (5)** | the sun, a lamp, a spotlight | a flashlight, a lantern |
| **Wordings with a side (10)** | 4 name the light side, 4 name the shadow side (below) | 1 light-side, 1 shadow-side |
| **Wordings with no side (4)** | "a photo of {obj} {scene}", "{obj} {scene}", "a picture of {obj} {scene}" | "an image showing {obj} {scene}" |
| **Object-scene pairs** | all other seen pairs | 48 pairs made of seen values (the in-distribution test) |

**Wordings with a side** (`{side}` is the light side for light wordings, the shadow side for shadow wordings):

| Id | Names the | Wording | |
| --- | --- | --- | --- |
| L1 | light | "{obj} {scene}, lit by {source} from the {side}" | seen |
| L2 | light | "{obj} {scene}, with {source} on the {side}" | seen |
| L3 | light | "{obj} {scene}, light from {source} coming from the {side}" | seen |
| L4 | light | "a photo of {obj} {scene}, {source} shining from the {side}" | seen |
| L5 | light | "{obj} {scene}, {source} low on the {side}" | **held out** |
| S1 | shadow | "{obj} {scene} under {source}, its shadow falls to the {side}" | seen |
| S2 | shadow | "a photo of {obj} {scene} lit by {source}, casting a shadow to the {side}" | seen |
| S3 | shadow | "{obj} {scene} under {source}, the shadow points to the {side}" | seen |
| S4 | shadow | "{obj} {scene} lit by {source}, with its shadow on the {side}" | seen |
| S5 | shadow | "{obj} {scene} lit by {source}, its shadow stretching to the {side} of the frame" | **held out** |

Two-object prompts use "{a} and {b}" and plural forms ("their shadows fall to the right").

## The splits

All 4,200 prompts are generated at exactly these sizes, so every prompt has a role. No prompt appears
in two places.

| Part | Block | What it contains | Prompts |
| --- | --- | --- | --- |
| **Train** | `train_single` | one object, left or right | 2,160 |
| | `train_pairs` | two objects, left or right | 240 |
| | `train_nodir_single` | one object, no direction | 480 |
| | `train_nodir_pairs` | two objects, no direction | 120 |
| | **total** | 80% directional, 20% no direction | **3,000** |
| **Test: ID** | `id_single` | seen values, held-out object-scene pair | 96 |
| | `id_pairs` | seen values, two objects, held-out pairs | 96 |
| | `id_nodir` | seen values, held-out pair, no direction | 96 |
| **Test: OOD** | `new_object` | unseen object, everything else seen | 96 |
| | `new_scene` | unseen scene | 96 |
| | `new_source` | unseen light source | 96 |
| | `new_wording` | unseen wording | 96 |
| | `all_new` | unseen object, scene, light source and wording | 96 |
| | `ood_pairs` | two unseen objects | 96 |
| | `ood_nodir` | no direction; unseen object, scene or wording (a third each) | 96 |
| | **total** | 10 blocks | **960** |
| **Validation** | same 10 blocks | 24 each, no prompt shared with test | **240** |

Every directional block is exactly balanced: half left, half right, half light-worded, half
shadow-worded. Indoor and outdoor scenes are mixed throughout.

**ID vs OOD.** "ID" (in-distribution) prompts use only training words, but in combinations never
trained on: e.g. if "giraffe + dirt road" is held out, giraffes and dirt roads both appear in training,
just never together. This answers *did training work?* "OOD" (out-of-distribution) blocks each change
one factor to an unseen value, answering *does it generalize, and along which factor?*

## How each part is used

| Part | Used for | Never used for |
| --- | --- | --- |
| Train | Flow-GRPO, the SFT dataset | any reported number |
| Validation | watching training, choosing settings and checkpoints | final results |
| Test | final results, once per method, at the end | any decision. It is frozen before training starts. |
| Human labels | checking the reward against people | training or tuning on test prompts |

**Reporting.** Each test block separately; then ID overall (average of the 3 ID blocks), OOD overall
(average of the 7 OOD blocks), the overall test score (average of all 10 blocks, each weighted
equally), and the ID-OOD gap. Each block has 96 prompts × 2 seeds, so its accuracy is known to about
±7 points.

## Files (`data/prompts/`, committed)

| File | Contents |
| --- | --- |
| `prompts.jsonl` | every prompt, with `split` (train / val / test) and `block` |
| `train.jsonl`, `val.jsonl`, `test.jsonl` | the three parts |
| `flow_grpo/train_metadata.jsonl` | = `train.jsonl`, what Flow-GRPO trains on |
| `flow_grpo/test_metadata.jsonl` | = `val.jsonl`, what Flow-GRPO scores during training (never the test set) |
| `report.md`, `report.json` | factors, sizes, balance per block, checks, one example per block |

Fields of each prompt: `id`, `prompt`, `split`, `block`, `group` (train / ID / OOD), `direction`
(left / right / null), `phrasing` (light / shadow / none), `wording`, `objects`, `n_objects`, `scene`,
`setting` (outdoor / indoor), `source` (null for no direction), `unseen` (which factors are held out,
or "combination" for ID blocks), `expects_shadow` (true for directional, null for no direction).

## Checks (the build stops if any fails)

No prompt twice · ids unique · training uses no held-out value · training uses no held-out
object-scene pair · every seen value appears in training · each block holds out exactly what it says ·
directional blocks balanced · the sentence states the stored direction (read back from the text alone)
· sizes as designed. The unit tests in `tests/test_prompts.py` and `tests/test_data_report.py` check the
same things and that each check really catches a broken file.

## Human-labelled images

**val_sd35** (done): 240 untuned SD3.5-Medium images, one per **validation** prompt, labelled by three
people and adjudicated. Agreement and final labels: `data/final/val_sd35/report.md`. SSIS vs our labels:
`results/val_sd35/kappa.md`. Test prompts are never labelled before the final evaluation.

## SFT dataset (`sft_dataset_v2.zip`)

One untuned SD3.5-M image per training prompt (seed 1000, the `train_sd35` run, `sundial/sft/modal_base_images.py`).
Each (prompt, image) pair was checked visually with an AI assistant (not SSIS, so that the evaluation judge is not
also the data filter):

- the light matches the prompt: **kept**;
- the light is on the other side: the direction words are **swapped** and the pair is kept;
- two objects whose shadows disagree: **dropped**.

Every kept pair is also **mirrored** (image flipped, direction words swapped again), so each scene appears with both
words. Result: 1,282 pairs (481 kept images, their 481 mirrors, 320 prompts without a direction). Only training
prompts are used. `sundial/train/sft_data.py` is the earlier version of the same idea with SSIS as the checker (the
pilot `sft_v1`).
