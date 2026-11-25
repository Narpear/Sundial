# Generating images

[← Main page](../../README.md)

Every run writes `images/<prompt id>_s<seed>.png` and `manifest.jsonl` (prompt, direction, seed). The local
scripts also record the settings in the manifest; LGTM on SD3.5 writes them to `settings.json`.

## Settings of our runs

| Run | Model | Prompts | Seeds | Size | Steps | CFG | Number type | Other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `val_sd35` | SD3.5-M | val, 240 | 1000 | 512 | 40 | 4.5 | bf16 | RTX 4060 |
| `test_sd35` | SD3.5-M | test, 960 | 1000, 1001 | 512 | 40 | 4.5 | bf16 | RTX 4060 |
| `test_sd35_lgtm` | SD3.5-M + LGTM | test, 960 | 1000 | 512 | 40 | 4.5 | bf16 | channel 7, strength 1, radius 0.25, point light, direction text removed, mask on the light side |
| `test_sdxl` | SDXL | test, 960 | 1000, 1001 | 1024 | 50 (DDIM) | 7.5 | fp16 | fp16-fix VAE |
| `test_sdxl_lgtm_r0.25_s0.2` | SDXL + LGTM | test, 960 | 1000 | 1024 | 50 (DDIM) | 7.5 | bf16 | channel 0, strength 0.2, radius 0.25, point light |

Not evaluated yet: the two SDXL runs. The stored `test_sd35_lgtm` manifest does not record its settings; the row above
is the agreed configuration.

## Untuned (local GPU, `sundial-train`)

```bash
python scripts/baselines/run_untuned.py                                    # test_sd35: 960 test prompts, 2 seeds (1,920 images, about 10 s each on an RTX 4060)
python scripts/baselines/run_untuned.py --prompts data/prompts/val.jsonl   # val_sd35: 240 validation prompts, 1 seed
python scripts/baselines/run_untuned.py --model sdxl                       # test_sdxl: 2 seeds
python scripts/baselines/run_untuned.py --model sdxl --dtype bf16 --seeds 1 --out runs/test_sdxl_bf16    # same noise as LGTM on SDXL
python scripts/baselines/run_untuned.py --limit 4 --out runs/trial         # quick look
```

Interrupted? Run the same command again: existing images are kept. A folder made with other settings is refused; use
another `--out`.

| Option | Default | |
| --- | --- | --- |
| `--model` | `sd35` | or `sdxl` |
| `--prompts` | `data/prompts/test.jsonl` | |
| `--out` | `runs/<prompt file>_<model>` | e.g. `runs/test_sd35` |
| `--overwrite` | off | **deletes `--out`** and starts again |
| `--seeds`, `--base-seed` | 2 for the test prompts, else 1; 1000 | images per prompt, first seed |
| `--size`, `--steps`, `--guidance` | sd35: 512, 40, 4.5; sdxl: 1024, 50, 7.5 | |
| `--dtype` | `auto` | sd35: bf16 if supported; sdxl: fp16 |
| `--limit` | all | first N prompts |
| `--t5-gpu-gb` | 4.5 | sd35: lower it if stage 1 runs out of GPU memory |
| `--offload` | off | sd35: if stage 2 runs out of GPU memory (slower) |

### Running on a small machine (8 GB GPU, limited RAM)

SD3.5's largest text encoder (T5, 9.5 GB) does not fit on an 8 GB GPU. All SD3.5 commands handle this automatically,
without dropping T5 (which would change the images):

| Part | What happens | Memory |
| --- | --- | --- |
| Stage 1: encode prompts | T5 is split by layers: the first ones on the GPU, the rest in RAM and moved over one at a time. Weights load one file at a time. Each distinct prompt is encoded once, then the encoders are unloaded | about 6 GB GPU; about 5 GB RAM (have 8 GB free) |
| Stage 2: make images | only the image model and decoder are loaded | about 7 GB GPU |
| SDXL | only the part in use sits on the GPU; the image is decoded in tiles | fits 8 GB |

| If | Then |
| --- | --- |
| Stage 1 runs out of GPU memory | `--t5-gpu-gb 3` (more of T5 in RAM) |
| Stage 1 runs out of RAM ("Killed") | close programs, or raise WSL's limit ([setup](../../setup/README.md)); if the GPU has room, raise `--t5-gpu-gb` |
| Stage 2 runs out of GPU memory | `--offload` (slower) |

Stage 1 prints the free RAM. In bf16 the T5 batch affects rounding, so for exactly the same images encode the same
prompts: no `--limit`, no partly finished run.

On Colab or Kaggle (free 16 GB GPU): clone the repo, `pip install diffusers==0.32.2 transformers==4.47.1
accelerate==1.2.1 sentencepiece protobuf`, set `HF_TOKEN`, and run the same commands.

## LGTM on SD3.5 (Modal)

LGTM (arXiv:2603.24086) multiplies one channel of the starting noise by `1 + s * m`. The mask `m` is 1 at the light
and fades to 0 at radius `r`; the light is a point at the middle of the requested edge. Prompts that ask for no side
keep the untouched noise.

```bash
modal run sundial/baselines/modal_lgtm.py --step probe            # which channel changes brightness (3 training prompts)
modal run sundial/baselines/modal_lgtm.py --step tune             # channel 7 at strengths 0.5, 1, 2 (8 training prompts)
modal run --detach sundial/baselines/modal_lgtm.py                # final configuration, 960 test prompts -> test_sd35_lgtm

modal volume get sundial-baselines runs/test_sd35_lgtm runs/      # download
modal volume get sundial-baselines lgtm runs/                     # probe and tune output
```

| Variation | Add to the final command |
| --- | --- |
| Inverted mask (side away from the light) | `--opposite` -> `test_sd35_lgtm_opp` |
| Other strength | `--strength 0.5 --name test_sd35_lgtm_s0.5` |
| Keep the direction text | `--direction-text --name test_sd35_lgtm_text` |
| Second seed | `--seed 1001 --name test_sd35_lgtm_s1001` |
| Quick look | `--limit 8 --name lgtm_trial` |

Existing images are skipped, and a run made with other settings is refused: new settings need a new `--name`.

| Option | Default (final configuration) |
| --- | --- |
| `--step` | `final` (or `probe`, `tune`) |
| `--channels` | 7 (counted from 0; several: `5,7`) |
| `--strength` (tune: `--strengths`) | 1 (0.5,1,2) |
| `--radius` (fraction of the width) | 0.25 |
| `--light-y` (0 top, 1 bottom) | 0.5 |
| `--direction-text` | off: the direction words are removed |
| `--opposite` | off |
| `--name` | `test_sd35_lgtm` |
| `--prompts`, `--limit` | `data/prompts/test.jsonl`, all (final only) |
| `--seed`, `--steps`, `--guidance` | 1000, 40, 4.5 (final only) |

## LGTM on SDXL (Modal)

```bash
modal run sundial/baselines/modal_lgtm_sdxl.py --step probe
modal run --detach sundial/baselines/modal_lgtm_sdxl.py           # final configuration -> test_sdxl_lgtm_r0.25_s0.2
modal volume get sundial-baselines runs/test_sdxl_lgtm_r0.25_s0.2 runs/
```

Channel, sampler and size follow the paper. The paper gives no radius or strength, and strength 1 produced noise
blobs. Defaults: `--step final --channel 0 --size 1024 --radius 0.25
--strength 0.2`.

To pair with untuned SDXL images use `runs/test_sdxl_bf16` (above): the same seed gives unrelated noise in fp16 and bf16.
It still decodes with a different VAE (fp16-fix) than the LGTM script.

## LGTM analysis (local GPU, `sundial-train`)

```bash
python scripts/baselines/lgtm_channel_sweep.py                    # SD3.5: boost each channel left, then right (128 images)
python scripts/baselines/lgtm_channel_sweep.py --model sdxl
python scripts/baselines/lgtm_diagnose.py                         # what causes SDXL's blobs (16 images)
```

Both refuse an existing `--out` unless you add `--overwrite`.

| Script | Options (default) |
| --- | --- |
| `lgtm_channel_sweep.py` | `--model sd35`, `--n-prompts 4`, `--steps 20`, `--seed 1000`, `--radius 0.25`, `--shape point`, `--strength 1`, `--out runs/lgtm_sweep_<model>_s<strength>` |
| `lgtm_diagnose.py` | `--prompts data/prompts/val.jsonl`, `--n 4`, `--seed 1000`, `--steps 50`, `--guidance 7.5`, `--channel 0`, `--strength 1`, `--shape point`, `--radius 0.25`, `--out runs/lgtm_diagnose` |

**Probe or sweep?** The probe scales a whole channel (x0.5, x2) and asks whether the image's brightness changes: the
paper's channel test. The sweep boosts one side with LGTM's mask and asks whether that side gets brighter: what LGTM
needs. Choose the channel with the sweep. A clearly negative score means the boosted side gets darker (see `--opposite`).

## Next

[SSIS](../../sundial/verifier/README.md), then [evaluation](../evaluation/README.md).
