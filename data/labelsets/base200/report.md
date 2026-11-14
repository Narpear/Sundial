# Label set `base200`

**210 images to label**: 200 different images plus 10 hidden repeats (the same image shown twice, to check consistency). Made by: SD3.5-Medium (untuned). Purpose: main.

Please do not open `key.json` until you have finished labelling: it contains the prompts.

## What the images were asked to show

| Split | What it is | Images | Light asked from the left | ... from the right | No direction asked |
| --- | --- | --- | --- | --- | --- |
| `train` | What the model trains on. 24 objects x 6 scenes x 8 wordings x 2 directions. | 80 | 40 | 40 | 0 |
| `test_new_objects` | Training scenes and wordings, but 8 objects never seen in training (e.g. cat, dog). | 16 | 8 | 8 | 0 |
| `test_new_scenes` | Training objects and wordings, but 3 scenes never seen in training (snow, wooden deck, desert). | 16 | 8 | 8 | 0 |
| `test_new_wording` | Training objects and scenes, but 2 sentence wordings never seen in training. | 16 | 8 | 8 | 0 |
| `test_indoor` | Indoor objects on a table or floor lit by one lamp: a different kind of light than the sun. | 16 | 8 | 8 | 0 |
| `train_pairs` | Two objects in one image, with a direction: both shadows must agree. | 16 | 8 | 8 | 0 |
| `train_no_direction` | One object on a sunny day, no direction asked for. | 12 | 0 | 0 | 12 |
| `train_no_direction_pairs` | Two objects on a sunny day, no direction asked for: the shadows should still agree. | 8 | 0 | 0 | 8 |
| `control_overcast` | Overcast day, soft light. We expect no clear shadow: a sanity check, not training data. | 20 | 0 | 0 | 20 |

Of the prompts with a direction, 80 name where the light is and 80 name where the shadow falls, so we can compare whether SD3.5 handles the two kinds of sentence differently.

37 different objects and 13 different scenes appear.
