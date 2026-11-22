# Prompt set (v2)

**4200 prompts**: 3000 train, 240 validation, 960 test. Prompts are 5-23 words long (mean 14.4). DATA.md explains the design.

**Checks: all pass**

## 1. Factors

| Factor | Seen (train) | Held out (test only) |
| --- | --- | --- |
| Objects (40) | cow, elephant, giraffe, horse, sheep, cat, bear, teddy bear, car, bus, truck, bicycle, bench, fire hydrant, parking meter, stop sign, chair, potted plant, backpack, suitcase, umbrella, surfboard, skateboard, sports ball, bottle, cup, bowl, book, apple, cell phone | zebra, dog, motorcycle, traffic light, toilet, handbag, vase, clock, laptop, scissors |
| Scenes (16) | on a sandy beach, on a city sidewalk, in a grassy field, on a dirt road, in a paved plaza, in an empty parking lot, on a wooden deck, on a wooden desk, on a dining table, on a tiled floor, on a living room rug, on an office floor | on a snowy field, in a desert, on a kitchen counter, on a bedroom carpet |
| Light sources (5) | the sun, a lamp, a spotlight | a flashlight, a lantern |
| Wordings with a side (10) | L1, L2, L3, L4, S1, S2, S3, S4 | L5, S5 |
| Wordings with no side (4) | N1, N2, N3 | N4 |
| Object-scene pairs | all other seen pairs | 48 seen pairs (ID test) |

## 2. Blocks

| Block | Group | What it tests | Train | Val | Test |
| --- | --- | --- | --- | --- | --- |
| `train_single` | train | one object, light from left or right | 2160 |  |  |
| `train_pairs` | train | two objects, light from left or right | 240 |  |  |
| `train_nodir_single` | train | one object, no direction | 480 |  |  |
| `train_nodir_pairs` | train | two objects, no direction | 120 |  |  |
| `id_single` | ID | seen words, held-out object-scene pair; one object |  | 24 | 96 |
| `id_pairs` | ID | seen words, held-out object-scene pairs; two objects |  | 24 | 96 |
| `id_nodir` | ID | seen words, held-out object-scene pair; no direction |  | 24 | 96 |
| `new_object` | OOD | unseen object; everything else seen |  | 24 | 96 |
| `new_scene` | OOD | unseen scene; everything else seen |  | 24 | 96 |
| `new_source` | OOD | unseen light source; everything else seen |  | 24 | 96 |
| `new_wording` | OOD | unseen wording; everything else seen |  | 24 | 96 |
| `all_new` | OOD | unseen object, scene, light source and wording |  | 24 | 96 |
| `ood_pairs` | OOD | two unseen objects; everything else seen |  | 24 | 96 |
| `ood_nodir` | OOD | no direction; unseen object, scene or wording (a third each) |  | 24 | 96 |

## 3. Balance

| Block | Split | Prompts | Left / right / none | Light- / shadow-worded | Outdoor / indoor | Objects | Scenes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `train_single` | train | 2160 | 1080 / 1080 / 0 | 1080 / 1080 | 1252 / 908 | 30 | 12 |
| `train_pairs` | train | 240 | 120 / 120 / 0 | 120 / 120 | 139 / 101 | 30 | 12 |
| `train_nodir_single` | train | 480 | 0 / 0 / 480 | 0 / 0 | 275 / 205 | 30 | 12 |
| `train_nodir_pairs` | train | 120 | 0 / 0 / 120 | 0 / 0 | 65 / 55 | 30 | 12 |
| `id_single` | val | 24 | 12 / 12 / 0 | 12 / 12 | 11 / 13 | 16 | 12 |
| `id_single` | test | 96 | 48 / 48 / 0 | 48 / 48 | 58 / 38 | 29 | 12 |
| `id_pairs` | val | 24 | 12 / 12 / 0 | 12 / 12 | 13 / 11 | 22 | 10 |
| `id_pairs` | test | 96 | 48 / 48 / 0 | 48 / 48 | 46 / 50 | 30 | 12 |
| `id_nodir` | val | 24 | 0 / 0 / 24 | 0 / 0 | 16 / 8 | 18 | 12 |
| `id_nodir` | test | 96 | 0 / 0 / 96 | 0 / 0 | 53 / 43 | 29 | 12 |
| `new_object` | val | 24 | 12 / 12 / 0 | 12 / 12 | 16 / 8 | 9 | 10 |
| `new_object` | test | 96 | 48 / 48 / 0 | 48 / 48 | 55 / 41 | 10 | 12 |
| `new_scene` | val | 24 | 12 / 12 / 0 | 12 / 12 | 8 / 16 | 19 | 4 |
| `new_scene` | test | 96 | 48 / 48 / 0 | 48 / 48 | 53 / 43 | 30 | 4 |
| `new_source` | val | 24 | 12 / 12 / 0 | 12 / 12 | 12 / 12 | 17 | 11 |
| `new_source` | test | 96 | 48 / 48 / 0 | 48 / 48 | 58 / 38 | 30 | 12 |
| `new_wording` | val | 24 | 12 / 12 / 0 | 12 / 12 | 12 / 12 | 17 | 11 |
| `new_wording` | test | 96 | 48 / 48 / 0 | 48 / 48 | 56 / 40 | 30 | 12 |
| `all_new` | val | 24 | 12 / 12 / 0 | 12 / 12 | 11 / 13 | 10 | 4 |
| `all_new` | test | 96 | 48 / 48 / 0 | 48 / 48 | 45 / 51 | 10 | 4 |
| `ood_pairs` | val | 24 | 12 / 12 / 0 | 12 / 12 | 15 / 9 | 10 | 12 |
| `ood_pairs` | test | 96 | 48 / 48 / 0 | 48 / 48 | 56 / 40 | 10 | 12 |
| `ood_nodir` | val | 24 | 0 / 0 / 24 | 0 / 0 | 16 / 8 | 20 | 12 |
| `ood_nodir` | test | 96 | 0 / 0 / 96 | 0 / 0 | 51 / 45 | 38 | 16 |

## 4. Checks

| Check | Why | Result |
| --- | --- | --- |
| no prompt appears twice | a prompt in two parts (e.g. train and test) would leak | PASS |
| ids are unique | files refer to prompts by id | PASS |
| training uses no held-out value | held-out objects, scenes, sources and wordings must stay unseen | PASS |
| training uses no held-out object-scene pair | otherwise the ID test would not be new | PASS |
| every seen value appears in training | a value that is never trained on is not 'seen' | PASS |
| each block holds out exactly what it says | so each test block measures one thing | PASS |
| directional blocks are balanced | left = right and light-worded = shadow-worded in every block | PASS |
| the sentence says the stored direction | the reward trusts the stored direction | PASS |
| sizes are as designed | every block has its planned size | PASS |

## 5. One example per block

- `train_single`: "a photo of a suitcase on a dining table lit by a spotlight, casting a shadow to the right"
- `train_pairs`: "a photo of a car and an umbrella in a paved plaza lit by a lamp, casting shadows to the left"
- `train_nodir_single`: "a backpack on a living room rug"
- `train_nodir_pairs`: "a picture of a giraffe and a backpack on a tiled floor"
- `id_single`: "a bus on a dirt road, lit by a spotlight from the left"
- `id_pairs`: "an apple and a backpack in a grassy field, light from the sun coming from the left"
- `id_nodir`: "a picture of a stop sign on a wooden desk"
- `new_object`: "a pair of scissors on a tiled floor, lit by the sun from the left"
- `new_scene`: "a photo of a bicycle on a kitchen counter lit by the sun, casting a shadow to the left"
- `new_source`: "a cell phone on a wooden deck, lit by a flashlight from the left"
- `new_wording`: "a bottle in a grassy field lit by the sun, its shadow stretching to the right of the frame"
- `all_new`: "a handbag on a kitchen counter, a flashlight low on the left"
- `ood_pairs`: "a photo of a traffic light and a motorcycle on a dining table lit by a spotlight, casting shadows to the right"
- `ood_nodir`: "a motorcycle on an office floor"
