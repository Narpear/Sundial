"""SFT base images: jobs, the held-out guard, sharding, the manifest, sheet layout (no GPU, no images)."""
import json
from pathlib import Path

import pytest

from sundial.sft.base_images import (BASE_SEED, build_jobs, check_prompts, manifest_rows, pilot_rows, shard,
                                     sheet_layout)

TRAIN = Path(__file__).resolve().parents[1] / "data/prompts/train.jsonl"


@pytest.fixture(scope="module")
def train():
    return [json.loads(l) for l in TRAIN.read_text().splitlines() if l.strip()]


def test_jobs_one_seed_each(train):
    jobs = build_jobs(train)
    assert len(jobs) == 3000
    assert all(j["seed_index"] == 0 and j["seed"] == BASE_SEED for j in jobs)
    j = jobs[0]
    assert j["image_id"] == f"{j['row']['id']}_s0" and j["filename"] == f"images/{j['row']['id']}_s0.jpg"
    assert len({j["image_id"] for j in jobs}) == len(jobs)


def test_pilot_covers_every_block(train):
    p = pilot_rows(train)
    assert len(p) == 20 and {r["block"] for r in p} == {r["block"] for r in train}
    assert len(build_jobs(p)) == 20


def test_guard_refuses_held_out(train):
    check_prompts(train, [{"id": "val-x", "prompt": "something else"}])
    with pytest.raises(SystemExit):
        check_prompts(train, [{"prompt_id": "old-1", "prompt": "  " + train[3]["prompt"].upper()}])
    with pytest.raises(SystemExit):
        check_prompts(train + [dict(train[0], id="test-new_object-0001", split="test")], [])


def test_shards_cover_every_job_once(train):
    jobs = build_jobs(train)
    groups = shard(jobs, 10)
    assert len(groups) == 10 and [j for g in groups for j in g] == jobs


def test_manifest_rows(train):
    jobs = build_jobs(pilot_rows(train))
    rows = manifest_rows(jobs, {j["image_id"]: 20.0 for j in jobs})
    r = rows[0]
    assert set(train[0]) <= set(r) and r["pickscore"] == 20.0
    assert [r[k] for k in ("image_id", "filename", "seed_index", "seed")] == [
        jobs[0][k] for k in ("image_id", "filename", "seed_index", "seed")]
    with pytest.raises(SystemExit):
        manifest_rows(jobs, {})


def test_sheets_split_by_direction(train):
    jobs = build_jobs(train)
    layout = sheet_layout(jobs)
    side = {r["id"] + "_s0": r["direction"] is not None for r in train}
    assert len(layout["sheets_dir"]) == 2400 // 4 and len(layout["sheets_nodir"]) == 600 // 4
    assert all(side[i] for s in layout["sheets_dir"] for i in s)
    assert not any(side[i] for s in layout["sheets_nodir"] for i in s)
    assert sum(len(s) for v in layout.values() for s in v) == 3000
