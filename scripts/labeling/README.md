# Labelling

[← Main page](../../README.md) · results: [val_sd35 report](../../data/final/val_sd35/report.md)

`val_sd35` is **done**: 240 validation images (plus 10 hidden repeats), three labellers, ties decided together.
`--set` defaults to `val_sd35`. Environment: `sundial-data`.

## Look at the existing labels

```bash
python scripts/labeling/label_status.py --set val_sd35                           # how much each person labelled
python -m zipfile -e data/val_sd35_images.zip data/labelsets/val_sd35/           # images, from the zip on the shared drive
```

| File | What |
| --- | --- |
| `data/final/<set>/final_labels.jsonl` | final label and every person's label per image |
| `data/final/<set>/report.md` | agreement and findings |
| `data/labels/<set>/<name>.jsonl`, `adjudication.jsonl` | raw answers |
| `data/labelsets/<set>/key.json` | which image is which prompt (do not open while labelling) |

## A new label set

| Step | Who | Command |
| --- | --- | --- |
| 1. Generate images | GPU machine | any run in `runs/<set>/` ([generation](../baselines/README.md)) |
| 2. Build the set | once | `python scripts/labeling/build_label_set.py --run runs/<set> --set <set>` |
| 3. Zip and share | once | `python -m zipfile -c data/<set>_images.zip data/labelsets/<set>/images`, upload it; commit `key.json`, `set.json`, `report.md` |
| 4. Get the images | everyone | `git pull`, put the zip in `data/`, `python -m zipfile -e data/<set>_images.zip data/labelsets/<set>/` |
| 5. Label, alone | everyone | `python scripts/labeling/label.py --set <set> --labeler yourname`, then commit `data/labels/<set>/yourname.jsonl` |
| 6. Check | together | `python scripts/labeling/label_status.py --set <set>`; early report: `python scripts/labeling/finalize_labels.py --set <set> --allow-incomplete` |
| 7. Final labels | together | `python scripts/labeling/finalize_labels.py --set <set>` |
| 8. Ties, if the report lists any | together | `python scripts/labeling/label.py --set <set> --adjudicate`, then step 7 again |

Commit `data/final/<set>/` and `data/labels/<set>/`. Name the set after its run, so the evaluation finds both.

Practice round (optional):

```bash
python scripts/labeling/generate_label_images.py       # GPU: 120 validation + 12 practice images in runs/label_images/
python scripts/labeling/build_label_set.py --run runs/label_images --set practice --purpose practice --repeats 0
python scripts/labeling/label.py --set practice --labeler yourname
```

## Labelling rules

- **Which side is the light coming from?** Judge the shadow on the ground, not the shading on the object.
- Keys: left / right arrow, **N** none, **U** unclear, **C** conflict, **Z** undo.
- Every click is saved. Stop with Ctrl+C; the same command continues. Use the same lowercase name every time.
- Until everyone has finished, do not discuss images or open `key.json`, `runs/` or others' label files.

## Try it without images

```bash
python scripts/labeling/generate_label_images.py --demo
python scripts/labeling/build_label_set.py --run runs/demo_label_images --set demo --force
python scripts/labeling/label.py --set demo --labeler you
rm -rf runs/demo_label_images data/labelsets/demo data/labels/demo data/final/demo      # clean up
```

## Options

| Script | Options |
| --- | --- |
| `build_label_set.py` | `--run --set --purpose main\|practice --repeats 10 --force` (`--force` rebuilds a set that has labels) |
| `label.py` | `--set --labeler --adjudicate --port 8765 --no-browser --skip-image-check` |
| `label_status.py` | `--set` |
| `finalize_labels.py` | `--set --people a,b,c --allow-incomplete` |
| `generate_label_images.py` | `--out --resume --demo --steps 40 --dtype --t5-gpu-gb --offload` (deletes its output unless `--resume`) |

## Problems

| Problem | Fix |
| --- | --- |
| "images differ from key.json" | download and unzip the zip again |
| Port 8765 in use | add `--port 8766` |
| "unreadable lines" in `label_status.py` | harmless: a line cut off by a crash is skipped |
