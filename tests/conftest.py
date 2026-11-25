"""Shared test fixtures. Tests use only the Python standard library and pytest: no numpy, no
Pillow, no torch, no GPU, no network. They run the same in either conda environment.

`rows`       the full prompt set
`selection`  the 132 prompts chosen for labelling (120 main + 12 practice)
`demo_run`   drawn stand-in images for those prompts; the manifest records what was drawn,
             which gives every image a known correct label
`label_set`  a fresh blind label set built from demo_run in a temp folder: (set_dir, labels_dir)
`truth`      the correct label for every image in label_set
`simulate`   writes a fake labeller's log: perfect, noisy, or with left and right swapped
"""
from __future__ import annotations

import json
import random

import pytest

from sundial.labeling.demo import make_demo_run
from sundial.labeling.labelset import build_label_set, load_key, select_label_prompts
from sundial.labeling.store import LabelLog
from sundial.data.prompts import build_all

SWAP = {"left": "right", "right": "left"}


@pytest.fixture(scope="session")
def rows():
    return build_all()


@pytest.fixture(scope="session")
def selection(rows):
    return select_label_prompts(rows)


@pytest.fixture(scope="session")
def demo_run(tmp_path_factory, selection):
    return make_demo_run(tmp_path_factory.mktemp("run") / "demo_run", selection)


@pytest.fixture
def label_set(tmp_path, demo_run):
    set_dir, labels_dir = tmp_path / "labelsets" / "demo", tmp_path / "labels" / "demo"
    build_label_set(demo_run, set_dir, "demo", labels_dir=labels_dir)
    return set_dir, labels_dir


def truth_for(set_dir, run_dir) -> dict[str, str]:
    drawn = {}
    for line in (run_dir / "manifest.jsonl").read_text().splitlines():
        m = json.loads(line)
        drawn[m["image_id"]] = m["demo_drawn"] or "none"
    return {lid: drawn[v["source_image_id"]] for lid, v in load_key(set_dir).items()}


@pytest.fixture
def truth(label_set, demo_run):
    return truth_for(label_set[0], demo_run)


def simulate(labels_dir, who, truth, noise=0.0, swap=False, only=None, seed=0):
    """Writes a label log for `who`. noise = chance of a random label; swap = left<->right always."""
    rng = random.Random(f"{who}-{seed}")
    log = LabelLog(labels_dir / f"{who}.jsonl")
    for i, lab in sorted(truth.items()):
        if only is not None and i not in only:
            continue
        if swap:
            lab = SWAP.get(lab, lab)
        if rng.random() < noise:
            lab = rng.choice(["left", "right", "none", "unclear", "conflict"])
        log.label(i, lab, 2.0)
