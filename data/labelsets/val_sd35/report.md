# Label set `val_sd35`

**250 images to label**: 240 different images plus 10 hidden repeats (the same image shown twice, to check consistency). Made by: SD3.5-Medium (untuned). Purpose: main.

Please do not open `key.json` until you have finished labelling: it contains the prompts.

## What the images were asked to show

| Group | What it is | Images | Light asked from the left | ... from the right | No direction asked |
| --- | --- | --- | --- | --- | --- |
| `val/all_new` | unseen object, scene, light source and wording | 24 | 12 | 12 | 0 |
| `val/id_nodir` | seen words, held-out object-scene pair; no direction | 24 | 0 | 0 | 24 |
| `val/id_pairs` | seen words, held-out object-scene pairs; two objects | 24 | 12 | 12 | 0 |
| `val/id_single` | seen words, held-out object-scene pair; one object | 24 | 12 | 12 | 0 |
| `val/new_object` | unseen object; everything else seen | 24 | 12 | 12 | 0 |
| `val/new_scene` | unseen scene; everything else seen | 24 | 12 | 12 | 0 |
| `val/new_source` | unseen light source; everything else seen | 24 | 12 | 12 | 0 |
| `val/new_wording` | unseen wording; everything else seen | 24 | 12 | 12 | 0 |
| `val/ood_nodir` | no direction; unseen object, scene or wording (a third each) | 24 | 0 | 0 | 24 |
| `val/ood_pairs` | two unseen objects; everything else seen | 24 | 12 | 12 | 0 |

Of the prompts with a direction, 96 name where the light is and 96 name where the shadow falls, so we can compare whether SD3.5 handles the two kinds of sentence differently.

40 different objects and 16 different scenes appear.
