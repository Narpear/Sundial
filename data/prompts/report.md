# Prompt set

**6848 prompts in 12 splits. All checks pass.**

Every prompt is a short sentence asking for one or two everyday objects, usually with the side the light comes from. The model trains on the `train` split; the other splits test it or check the data.

**One light.** Every prompt asks for a single dominant light: the sun outdoors, or one lamp in `test_indoor`. Our reward reads shadow directions and assumes one light, so scenes with several lights are out of scope and never requested.

**Words used below.** *Direction*: the side of the image the sunlight comes from (left or right), or none if the prompt does not say. *Wording*: the sentence pattern a prompt is built from (L = it names where the light is, S = it names where the shadow falls, I = indoor with one lamp, P = two objects, N = no direction, C = overcast). *Split*: a group of prompts with one job.

## 1. The splits

| Split | What it is for | Prompts | Light from left | Light from right | No direction |
| --- | --- | --- | --- | --- | --- |
| `train` | What the model trains on. 24 objects x 6 scenes x 8 wordings x 2 directions. | 2304 | 1152 | 1152 | 0 |
| `test_new_objects` | Training scenes and wordings, but 8 objects never seen in training (e.g. cat, dog). | 768 | 384 | 384 | 0 |
| `test_new_scenes` | Training objects and wordings, but 3 scenes never seen in training (snow, wooden deck, desert). | 1152 | 576 | 576 | 0 |
| `test_new_wording` | Training objects and scenes, but 2 sentence wordings never seen in training. | 576 | 288 | 288 | 0 |
| `test_all_new` | New objects, new scenes and new wording at once: the hardest test. | 96 | 48 | 48 | 0 |
| `test_indoor` | Indoor objects on a table or floor lit by one lamp: a different kind of light than the sun. | 128 | 64 | 64 | 0 |
| `train_pairs` | Two objects in one image, with a direction: both shadows must agree. | 576 | 288 | 288 | 0 |
| `test_pairs` | Two new objects in a new scene, with a direction. | 144 | 72 | 72 | 0 |
| `train_no_direction` | One object on a sunny day, no direction asked for. | 576 | 0 | 0 | 576 |
| `train_no_direction_pairs` | Two objects on a sunny day, no direction asked for: the shadows should still agree. | 288 | 0 | 0 | 288 |
| `test_no_direction_pairs` | Two new objects in a new scene, sunny, no direction asked for. | 96 | 0 | 0 | 96 |
| `control_overcast` | Overcast day, soft light. We expect no clear shadow: a sanity check, not training data. | 144 | 0 | 0 | 144 |

## 2. One example per wording

| Wording | Split | Example prompt | Stored direction |
| --- | --- | --- | --- |
| L1 | `train` | a photo of a bicycle on a sandy beach, sunlight coming from the left | left |
| L2 | `train` | a bicycle on a sandy beach on a sunny day, lit by the sun from the left side | left |
| L4 | `train` | a bicycle on a sandy beach, light coming from the left | left |
| L5 | `train` | a photo of a bicycle on a sandy beach, lit from the left | left |
| S1 | `train` | a photo of a bicycle on a sandy beach, its shadow falls to the right | left |
| S2 | `train` | a bicycle on a sandy beach in bright sunlight, casting a shadow toward the right | left |
| S4 | `train` | a bicycle on a sandy beach, with its shadow on the right | left |
| S5 | `train` | a photo of a bicycle on a sandy beach, the shadow points to the right | left |
| L3 | `test_new_wording` | a sunlit photo of a bicycle on a sandy beach, with the sun low on the left | left |
| S3 | `test_new_wording` | a bicycle on a sandy beach, its shadow stretching to the right side of the frame | left |
| I1 | `test_indoor` | a cup on a wooden desk, lit by a single lamp on the left | left |
| I2 | `test_indoor` | a photo of a cup on a wooden desk under one lamp, its shadow falls to the right | left |
| P2 | `train_pairs` | an umbrella and a bottle on a sandy beach in bright sunlight, both casting shadows toward the right | left |
| P1 | `train_pairs` | a photo of a surfboard and a giraffe on a dirt road, sunlight coming from the left | left |
| N1 | `train_no_direction` | a photo of a bicycle on a sandy beach on a sunny day | none |
| N2 | `train_no_direction` | a bicycle on a sandy beach in bright sunlight | none |
| N4 | `train_no_direction` | a photo of a bicycle on a sandy beach in the sun | none |
| N5 | `train_no_direction` | a bicycle on a sandy beach on a bright, clear day | none |
| N3 | `train_no_direction_pairs` | a photo of a fire hydrant and a truck in an empty parking lot on a sunny day | none |
| C1 | `control_overcast` | a photo of a bicycle on a sandy beach on an overcast day, soft diffuse light | none |

Note the shadow wordings (S): "its shadow falls to the right" is stored as direction **left**, because the light is on the left. Direction always means the side of the light.

## 3. What varies

- **Objects in training (24)**, each used 96 times:
  - animal: horse, cow, sheep, elephant, giraffe
  - bag or accessory: umbrella, suitcase, backpack
  - furniture: chair, potted plant
  - small item: teddy bear, bottle
  - sports gear: skateboard, surfboard, sports ball
  - street object: bench, fire hydrant, stop sign, parking meter
  - vehicle: bicycle, motorcycle, car, truck, bus
- **New objects, only in tests (8)**: cat, dog, zebra, bear, traffic light, vase, toilet, handbag
- **Scenes in training (6)**: on a sandy beach, in a grassy field, in an empty parking lot, on a city sidewalk, on a dirt road, in a paved plaza
- **New scenes, only in tests (3)**: on a snowy field, on a wooden deck, in a desert
- **Indoor test (one lamp)**: objects cup, book, laptop, clock, bowl, apple, cell phone, scissors; scenes on a wooden desk, on a kitchen counter, on a dining table, on a tiled floor
- **Wordings**: 8 in training (half name the light, half the shadow; some say 'sunlight', some just 'light'), 2 only in tests, 2 for the indoor test.
- **Prompt length**: 9 to 21 words, typically 15.

How varied is this? Deliberately not very: every prompt comes from a handful of sentence patterns, so that we always know the intended direction. That is why the `test_new_...` splits exist: they show whether what the model learns carries over to objects, scenes and sentences it never trained on.

## 4. What the training run reads

`flow_grpo/train_metadata.jsonl`: 2304 prompts (2304 with a direction, 0 without). Direction dropout: 0.0. `flow_grpo/test_metadata.jsonl`: 96 test prompts the run checks as it trains.

## 5. Checks

| Check | Why it matters | Result |
| --- | --- | --- |
| Every prompt's sentence names the same side as its stored direction | Catches mistakes in the wordings, e.g. a shadow sentence filled in with the light side. | pass |
| Light from the left and from the right are equally common in every split | Otherwise a model could look good just by always putting the light on one side. | pass |
| Nothing from the test_new_... or test_indoor splits appears in any training split | Otherwise the 'new' tests would not be new, and would overstate how well the model generalizes. | pass |
| No prompt appears twice | A repeated prompt would count twice in training or in a test. | pass |
| Every prompt has its own id | Images and labels are linked to prompts by id. | pass |
| Every prompt is at most 45 words | SD3's text encoders cut off long prompts, and the direction is usually at the end. | pass |
| Training uses every object x scene x wording x direction exactly once | So no object, scene or wording gets more weight than another. | pass |
| Every object belongs to a group | The report groups objects to show what kinds of things we draw. | pass |
