# Sundial

Teach SD3.5-Medium to put the light where the prompt asks, using a reward that
*measures* the shadows in each image (reinforcement learning with Flow-GRPO).

**Where we are:** the data stage. This repo builds the prompt set and the human-labelled image set,
and has the environments ready for the training stage. What the data is and why it looks the way
it does: **`DATA.md`**.

```
sundial/prompts.py, data_report.py   the prompt set and its report
sundial/generate.py                  image generation (fits an 8 GB GPU)
sundial/labeling/                    label sets, the labelling app, agreement statistics, final labels
sundial/reward, verifier, train/     placeholders for the next stage (each says what will go there)
scripts/                             one script per step below
tests/                               unit tests (need only pytest)
data/                                prompts, label sets, everyone's labels, final labels
envs/                                the three conda environments and their setup scripts
third_party/                         Flow-GRPO and SSIS are cloned here later (not in git)
```

---

## Step by step

Steps 1-2 are for everyone. Steps 3-5 are done once, on the machine with the GPU. Steps 6-9 are
for all three of us. Every step is one `make` command; `make help` lists them.

### 1. Get the code and create your environment

```bash
git clone <our repo> && cd sundial
```

| Environment | Who needs it | Create it with |
| --- | --- | --- |
| `sundial-data` | everyone (labelling, reports, tests). No GPU. | `conda env create -f envs/data.yml` |
| `sundial-train` | the machine that generates images now, and trains later. NVIDIA GPU. | `conda env create -f envs/train.yml` |
| `sundial-verifier` | later, for the SSIS shadow detector. NVIDIA GPU. | `conda env create -f envs/verifier.yml`, then `bash envs/setup_verifier.sh` |

```bash
conda activate sundial-data            # or sundial-train on the GPU machine
python scripts/check_env.py            # lists what is installed; MISSING is fine for other envs' packages
```

Why three? SD3.5 and Flow-GRPO need recent PyTorch, while SSIS only works with the old PyTorch
1.10 and Python 3.8. They cannot share one environment, so the verifier gets its own.
For the training stage later: `bash envs/setup_train.sh` inside `sundial-train` adds Flow-GRPO.

### 2. Run the tests

```bash
make test                              # 147 tests, about 10 seconds
```

They need nothing but pytest and work in any of the environments. If one fails, stop and tell the
others: something about your setup differs. What the tests cover is at the end of `DATA.md`.

### 3. The prompt set (already in git)

`data/prompts/` is committed, so you normally skip this. Rebuild only if the prompts are changed:

```bash
make prompts                           # rebuilds data/prompts/ and stops if any check fails
```

Read **`data/prompts/report.md`**: the splits, one example sentence per wording, what varies, and the
checks.

### 4. Generate the images to label (GPU machine, once)

```bash
conda activate sundial-train
huggingface-cli login                  # first accept the license on the SD3.5-Medium Hugging Face page
python scripts/check_env.py            # must show your GPU and "logged in"
make images                            # 212 images -> runs/label_images/
```

- It runs in two stages (why: top of `sundial/generate.py`). The biggest text encoder (T5, 9.5 GB) does
  not fit on an 8 GB GPU, so it is split by layers: part on the GPU, the rest (about 5 GB) in RAM.
  Stage 1 prints your free RAM; you need about 8 GB free.
- On Windows with WSL, WSL only gets half your RAM by default. If the run dies with no error (or
  just "Killed"), that is running out of RAM: raise the limit in `%UserProfile%\.wslconfig`
  (`[wsl2]` then `memory=24GB`), run `wsl --shutdown`, and try again.
- It prints its speed and the time left from the first prompt on. The first run also downloads the
  model (~10 GB).

**On Colab or Kaggle (free 16 GB GPU, recommended unless you have a 12 GB+ GPU):**
1. Start a notebook with a GPU (Colab: Runtime > Change runtime type > T4 GPU; Kaggle: Settings >
   Accelerator > GPU T4 x2). Upload `sundial.zip` (or `git clone` the repo).
2. Run these cells (put your Hugging Face token in Colab "Secrets" / Kaggle "Add-ons > Secrets" as `HF_TOKEN`):
   ```
   !unzip -q sundial.zip && cd sundial
   %cd sundial
   !pip install -q diffusers==0.32.2 transformers==4.47.1 accelerate==1.2.1 sentencepiece protobuf
   import os; from google.colab import userdata; os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
   # Kaggle instead: from kaggle_secrets import UserSecretsClient; os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
   !python scripts/check_env.py
   !python scripts/generate_label_images.py
   !python scripts/build_label_set.py --set base200
   !python scripts/build_label_set.py --set practice --purpose practice --repeats 0
   !python -m zipfile -c labelsets.zip data/labelsets
   ```
3. Download `labelsets.zip`, unzip it into your repo folder (it fills `data/labelsets/`), then
   continue with `make pack` in step 5 (skip `make sets`, it is already done).
- Interrupted? `python scripts/generate_label_images.py --resume` continues where it stopped.
- Out of GPU memory in stage 2? Add `--offload` (slower).

### 5. Build the label sets and share them (GPU machine, once)

```bash
make sets                              # -> data/labelsets/base200 (210 images) and data/labelsets/practice (12)
make pack                              # -> data/base200_images.zip and data/practice_images.zip
```

1. Upload both zips to our shared drive.
2. Commit and push `data/labelsets/*/key.json`, `set.json` and `report.md` (the images are not in git).
3. Read `data/labelsets/base200/report.md` to see what the 200 images were asked to show.

### 6. Everyone: get the images

```bash
git pull
# download base200_images.zip and practice_images.zip from the drive into the data/ folder
make unpack
```

The labelling app checks every image's fingerprint against `key.json` when it starts, so it will
tell you if your images differ from everyone else's.

Want to try the app first? `make demo` then `make demo-label LABELER=yourname` (drawn images, not data).

### 7. Practice round, together (about 15 minutes)

```bash
make practice LABELER=yourname         # 12 images; use the same lowercase name every time
```

Then compare answers out loud and agree on the hard cases: faint shadows, shadows pointing at the
camera, several objects. If you add a rule, write it into the "How to decide" box in
`sundial/labeling/ui.html` and commit it, so it is fixed for all three of us.

### 8. Label, each person alone (about 15 minutes)

```bash
make label LABELER=yourname            # 210 images; opens in your browser
```

- **Question for every image: which side of the image is the light coming from?** Judge the shadow
  on the ground, not the shading on the object. First impression, a few seconds each.
- Keys: left arrow / right arrow, **N** none, **U** unclear, **C** conflict, **Z** undo.
- Every click is saved immediately. Stop with Ctrl+C any time; the same command continues.
- Do not talk about specific images until everyone has finished, and do not open `key.json`,
  `runs/` or each other's label files (they reveal the prompts).
- When done: commit and push `data/labels/base200/yourname.jsonl`.

### 9. Final labels, together

```bash
git pull
make status                            # has everyone finished?
make finalize                          # agreement + final labels -> data/final/base200/report.md
make adjudicate                        # only if the report says some images have no majority
make finalize                          # again, after adjudicating
```

Commit `data/final/base200/` and `data/labels/base200/adjudication.jsonl`.
Read **`data/final/base200/report.md`**: it starts with a five-line summary.
`make preview` shows the report before everyone has finished.

### 10. Check the SSIS shadow verifier against our labels (one person, Modal)

SSIS needs old PyTorch and a CUDA build, so it runs on Modal with the image and pins the smoke test
validated (`sundial/verifier/modal_app.py`). No local GPU needed; about $0.10 of GPU time.

```bash
pip install modal && modal token new   # once
make ssis-demo                         # SSIS's own demo photos: it runs and finds pairs
make ssis                              # all 210 images + mirrors -> data/verifier/base200/pairs.jsonl
make verifier-eval                     # tune on half, score on the other half -> data/verifier/base200/report.md
make verifier-overlays                 # masks + arrows drawn on every image -> runs/verifier/base200/overlays/
```

`make verifier-eval` needs only Python; `pairs.jsonl` is in git, so the others can rerun it without Modal.
Commit `data/verifier/base200/`.

---

## Rules that keep the data trustworthy

- Every script rebuilds its own output from scratch: nothing stale survives a rerun.
- **No script ever deletes labels** (`data/labels/`), and rebuilding a label set that already has
  labels is refused.
- `data/prompts/` is frozen once training starts.

## When something goes wrong

| Problem | Fix |
| --- | --- |
| `make: command not found` | Copy the command from the Makefile, e.g. `python scripts/label.py --set base200 --labeler you` |
| "images differ from key.json" | Re-download the zips and `make unpack` again |
| Port 8765 in use | `make label LABELER=you PORT=8766` |
| CUDA out of memory in stage 1 | `python scripts/generate_label_images.py --t5-gpu-gb 3` |
| CUDA out of memory in stage 2 | Close other GPU programs; add `--offload` |
| `make images` dies with no error, or "Killed" | Out of RAM: close programs; on WSL raise the memory limit (step 4) |
| "No CUDA GPU found" | Wrong environment, or no NVIDIA driver: run `python scripts/check_env.py` |
| A label file says "unreadable lines" in `make status` | Harmless: a line cut off by a crash is skipped; your other labels are intact |
