"""labelset.py and demo.py: what gets labelled, and how the blind set is built."""
import collections
import json
import struct
import zlib

import pytest

from sundial.labeling.demo import SHADOW, draw_scene
from sundial.labeling.labelset import (LABEL_SET_SPEC, PRACTICE_SPEC, build_label_set, label_id, load_key,
                                       select_label_prompts, sha256_file)


# ---- selection

def test_selection_sizes(selection):
    main = [r for r in selection if r["purpose"] == "main"]
    assert len(main) == sum(LABEL_SET_SPEC.values()) == 120
    assert len(selection) - len(main) == sum(PRACTICE_SPEC.values()) == 12
    assert collections.Counter(f"{r['split']}/{r['block']}" for r in main) == collections.Counter(LABEL_SET_SPEC)


def test_practice_never_overlaps_main(selection):
    main = {r["id"] for r in selection if r["purpose"] == "main"}
    assert not main & {r["id"] for r in selection if r["purpose"] == "practice"}


def test_selection_is_balanced_and_deterministic(rows, selection):
    for g in LABEL_SET_SPEC:  # 12 per validation block; directional blocks get 6 left and 6 right
        rs = [r for r in selection if r["purpose"] == "main" and f"{r['split']}/{r['block']}" == g]
        if rs[0]["direction"]:
            assert collections.Counter(r["direction"] for r in rs) == {"left": 6, "right": 6}
    assert select_label_prompts(rows) == selection


def test_selection_fails_clearly_when_a_split_is_too_small(rows):
    with pytest.raises(ValueError):
        select_label_prompts(rows, {"val/all_new": 10_000}, {})


# ---- building the set

def test_set_contents(label_set):
    set_dir, _ = label_set
    key = load_key(set_dir)
    assert collections.Counter(v["kind"] for v in key.values()) == {"original": 120, "repeat": 10}
    assert len(list((set_dir / "images").glob("*.png"))) == 130
    for lid, v in key.items():
        assert v["sha256"] == sha256_file(set_dir / "images" / f"{lid}.png")
        assert key[v["source_label_id"]]["kind"] == "original"


def test_repeats_are_exact_copies(label_set):
    set_dir, _ = label_set
    key = load_key(set_dir)
    for lid, v in key.items():
        if v["kind"] == "repeat":
            assert (set_dir / "images" / f"{lid}.png").read_bytes() == \
                   (set_dir / "images" / f"{v['source_label_id']}.png").read_bytes()


def test_ids_are_opaque_and_the_same_on_rebuild(label_set, demo_run, tmp_path):
    key = load_key(label_set[0])
    for lid, v in key.items():
        assert len(lid) == 12 and lid == label_id("demo", v["source_image_id"], v["kind"])
        assert v["prompt_id"] not in lid
    build_label_set(demo_run, tmp_path / "again", "demo")
    assert set(load_key(tmp_path / "again")) == set(key)


def test_refuses_to_rebuild_over_labels_and_never_deletes_them(label_set, demo_run):
    set_dir, labels_dir = label_set
    labels_dir.mkdir(parents=True)
    (labels_dir / "adithya.jsonl").write_text('{"type": "label"}\n')
    with pytest.raises(FileExistsError):
        build_label_set(demo_run, set_dir, "demo", labels_dir=labels_dir)
    build_label_set(demo_run, set_dir, "demo", labels_dir=labels_dir, force=True)
    assert (labels_dir / "adithya.jsonl").exists()


def test_rebuild_removes_stale_files(label_set, demo_run):
    set_dir, _ = label_set
    (set_dir / "images" / "stale.png").write_bytes(b"old")
    build_label_set(demo_run, set_dir, "demo")
    assert not (set_dir / "images" / "stale.png").exists()


def test_practice_set(demo_run, tmp_path):
    assert build_label_set(demo_run, tmp_path / "p", "practice", "practice", n_repeats=0)["n_images"] == 12
    with pytest.raises(ValueError):
        build_label_set(demo_run, tmp_path / "q", "q", "practice", n_repeats=50)


def test_set_report(label_set):
    text = (label_set[0] / "report.md").read_text()
    assert "130 images to label" in text and "`val/ood_nodir`" in text and "do not open `key.json`" in text


# ---- the drawn demo images

def test_demo_shadow_falls_away_from_the_light():
    for light in ("left", "right"):
        c = draw_scene(light, seed=3)
        xs = [x for y in range(c.h) for x in range(c.w) if c.get(x, y) == SHADOW]
        assert len(xs) > 50
        assert (sum(xs) / len(xs) > c.w / 2) == (light == "left")  # light left -> shadow right


def test_demo_no_shadow_cases():
    for c in (draw_scene(None, seed=1), draw_scene("left", overcast=True, seed=1)):
        assert not any(c.get(x, y) == SHADOW for y in range(c.h) for x in range(c.w))


def test_demo_png_is_valid():
    data = draw_scene("left", seed=0).png()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    assert (w, h) == (192, 192)
    idat = data.index(b"IDAT")
    length = struct.unpack(">I", data[idat - 4:idat])[0]
    raw = zlib.decompress(data[idat + 4: idat + 4 + length])
    assert len(raw) == h * (1 + 3 * w)  # every row: filter byte + RGB pixels


def test_demo_run_records_what_was_drawn(demo_run, selection):
    rows = [json.loads(l) for l in (demo_run / "manifest.jsonl").read_text().splitlines()]
    assert len(rows) == len(selection) == 132
    assert all((demo_run / m["path"]).exists() for m in rows)
    assert all(m["demo_drawn"] is None for m in rows if m["expects_shadow"] is False)
    follows = [m["demo_drawn"] == m["direction"] for m in rows if m["direction"]]
    assert 0.4 < sum(follows) / len(follows) < 0.8  # about 60%, as documented