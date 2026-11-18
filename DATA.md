# Data guide

What our data is, why it looks the way it does, and how to read the reports. The step-by-step
instructions are in `README.md`.

## The words we use

| Word | Meaning |
| --- | --- |
| **Direction** | The side of the image the light comes from: `left`, `right`, or none if the prompt does not say. Always the side of the *light*, never the shadow. |
| **Wording** | The sentence pattern a prompt is built from, e.g. *"a photo of {object} {scene}, lit from the {side}"*. Some wordings name where the light is, others where the shadow falls. |
| **Split** | A group of prompts with one job (section 2). |
| **Label** | What a person says about an image: `left`, `right`, `none` (no shadow to read), `unclear` (a shadow, but you cannot tell the side) or `conflict` (shadows disagree). |
| **Left / right / other** | The simple version of a label used for agreement and accuracy: none, unclear and conflict all count as *other*. |

## 1. What we assume: one light

Our reward will read which way the shadows point and compare that with the prompt. That only makes
sense when the scene has **one dominant light**: the sun outdoors, or a single lamp indoors. With
several lights an object casts several shadows, and with a nearby lamp shadows fan out in different
directions, both correct but impossible for our reward to judge. So every prompt asks for one
light, and the `conflict` label measures how often SD3.5 produces something else anyway.
The same assumption underlies the work we build on (LGTM evaluates left vs right; VISTAR combines
all shadows into one direction).

## 2. The prompt set

Every prompt is a short sentence asking for one or two everyday objects, usually with a light
direction. We build them from patterns so we always know the intended direction, which the reward
needs. To avoid teaching the model one phrase, training uses 8 wordings: half name the light, half
the shadow, and only some say "sunlight".

| Split | What it is for | Prompts |
| --- | --- | --- |
| `train` | What the model trains on: 24 objects x 6 scenes x 8 wordings x 2 directions | 2,304 |
| `test_new_objects` | Same as training but 8 objects it never trained on (cat, dog, ...) | 768 |
| `test_new_scenes` | Same as training but 3 scenes it never trained on (snow, deck, desert) | 1,152 |
| `test_new_wording` | Same as training but 2 sentence patterns it never trained on | 576 |
| `test_all_new` | New objects, scenes and wording at once: the hardest test | 96 |
| `test_indoor` | Indoor objects on a table or floor with one lamp: a different kind of light | 128 |
| `train_pairs` / `test_pairs` | Two objects with a direction: both shadows must agree | 576 / 144 |
| `train_no_direction`, `train_no_direction_pairs`, `test_no_direction_pairs` | Sunny, no direction asked: the lighting should still be consistent | 576 / 288 / 96 |
| `control_overcast` | Overcast, soft light: we expect no clear shadow (a sanity check) | 144 |

**Why the `test_...` splits?** If the model only did well on the exact objects, scenes and sentences
it trained on, it would have learned our prompts, not lighting. Each test split changes one thing.

**Direction dropout** (an option for a later experiment): `python scripts/build_prompts.py
--direction-dropout 0.25 --out data/prompts_dropout25` makes a training file where a quarter of the
prompts ask for no direction, so the model is also rewarded for consistent lighting when nobody
asks for a direction.

**Report: `data/prompts/report.md`.** The splits, one example per wording, what varies, and 8 checks
that must pass, each with one sentence on why. The most important check reads the side back out of
each sentence and compares it with the stored direction, which catches a wording that says
"shadow to the right" but is stored as light from the right.

## 3. The labelled images

**What:** 200 images from untuned SD3.5-Medium, one per prompt: 80 from training prompts, 16 from
each kind of test (new objects, new scenes, new wording, indoor), 16 with two objects, 20 with no
direction and 20 overcast. Plus 10 hidden repeats and a separate 12-image practice set.

**What they are for:**
1. How often does the untuned model already follow the requested direction? That is how much room
   training has, and the number for the midway report.
2. Later, the reference we check the automatic shadow detector against (target: it agrees with our
   labels at least 85% of the time).

**Why three people:** one person's mistakes would go unnoticed. Three let us measure agreement and
let the majority decide.

**Hidden repeats:** 10 images appear twice, far apart, under different names. Labelling them
differently shows up in the report as inconsistency. They are used for nothing else.

### How a final label is decided

1. At least 2 of 3 gave the same label: that is the final label.
2. Otherwise, if at least 2 of 3 saw no clear side (none, unclear or conflict in any mix): "other".
3. Otherwise (e.g. left, right, none): we decide together with `make adjudicate`.

### How we measure agreement

- **Share of images where all three gave the same answer** (left, right or other).
- **Kappa**: the same idea, corrected for the agreement you would get by luck. 1 is perfect, 0 is no
  better than guessing. Cohen's kappa compares two people; with three we use **Fleiss' kappa**, the
  standard version for three or more people. Our bar is **0.6** ("substantial"). Below 0.4 the labels
  are too noisy to use: redo the practice round and relabel.

Kappa says how far we can trust the labels; the majority rule picks them.

**Report: `data/final/base200/report.md`.** A five-line summary, then: do we agree, the checks (each
with what to do if it fails), each person, the final labels, and what the labels say about SD3.5:
how often it follows the requested direction, by split and by kind of sentence. Each rate comes with
a "likely between" range (the 95% confidence range), which is wide for small groups of 16 images.

## 4. What goes in git

| Path | What | In git? |
| --- | --- | --- |
| `data/prompts/` | prompt set + report | yes (frozen once training starts) |
| `data/labelsets/<set>/images/` | the images to label | no: shared as a zip, checked by fingerprint |
| `data/labelsets/<set>/key.json`, `set.json`, `report.md` | which image is which prompt | yes (do not open key.json before you finish) |
| `data/labels/<set>/<name>.jsonl` | each person's labels | **yes, commit after every session** |
| `data/final/<set>/` | final labels + report | yes |
| `data/verifier/<set>/` | SSIS pairs per image, the verifier's answers, its report | yes |
| `runs/`, `third_party/` | raw images; cloned code | no |

## 5. How the code is tested

`make test` runs 147 tests in about 10 seconds with only pytest installed. Each checks something with
a known right answer: the kappa code reproduces the standard textbook example (0.210); every prompt
check is shown to fail on deliberately broken data; the labelling app is tested through its real
web interface, including that it never sends prompts to the browser; and fake labellers (perfect,
noisy, left/right swapped) confirm that each check in the final report fires when it should.

Not covered automatically: generating with the real model (the tests must run without a GPU, so a
fake model stands in) and the environment setup scripts. `scripts/check_env.py` checks an
environment, and `make images` prints its progress so problems show up immediately.
