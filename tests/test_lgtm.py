"""LGTM helpers, sweep and diagnosis; and that they match the Modal LGTM runs. No GPU; torch optional."""
import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from sundial.baselines.lgtm import channel_scores, light_mask

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/baselines" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # importing a script must not need torch
    return mod


def test_line_mask_is_eq3_from_the_requested_edge():
    m = light_mask(4, 8, "left", radius=0.5)  # r = 4 latent pixels
    assert m[0][0] == 1.0 and m[0][2] == pytest.approx(0.5) and m[0][4] == 0.0 and m[0][7] == 0.0
    assert all(row == m[0] for row in m)  # a line light: same in every row


def test_right_mask_mirrors_left():
    left, right = light_mask(6, 10, "left", 0.7), light_mask(6, 10, "right", 0.7)
    assert all(l == r[::-1] for l, r in zip(left, right))


def test_point_mask_fades_with_distance_in_both_axes():
    m = light_mask(9, 9, "left", radius=0.5, shape="point")
    assert m[4][0] == 1.0                      # the light source: middle of the left edge
    assert m[0][0] < m[4][0] and m[4][1] < m[4][0]
    assert all(0.0 <= v <= 1.0 for row in m for v in row)


def test_mask_rejects_bad_input():
    for kw in ({"direction": "up"}, {"direction": "left", "shape": "ring"}, {"direction": "left", "radius": 0}):
        with pytest.raises(ValueError):
            light_mask(4, 4, **kw)


def test_channel_scores_rank_the_light_channel_first():
    asym = {(0, "left"): [10, 12, 8], (0, "right"): [-9, -11, -7],   # brighter on the boosted side
            (1, "left"): [1, -1, 0], (1, "right"): [0, 1, -1]}        # no effect
    ranked = channel_scores(asym)
    assert ranked[0]["channel"] == 0 and ranked[0]["score"] == pytest.approx(19)
    assert ranked[0]["prompts_agreeing"] == 1.0 and ranked[1]["channel"] == 1


def test_sweep_covers_every_channel_and_side():
    sw = load_script("lgtm_channel_sweep")
    jobs = sw.sweep_jobs([{"id": "p1", "prompt": "a"}, {"id": "p2", "prompt": "b"}], n_channels=16, seed=7)
    assert len(jobs) == 16 * 2 * 2 and len({j["image_id"] for j in jobs}) == len(jobs)
    assert {(j["channel"], j["direction"]) for j in jobs} == {(c, d) for c in range(16) for d in ("left", "right")}


def test_brightness_asymmetry():
    Image = pytest.importorskip("PIL.Image")  # only where Pillow is installed (train env)
    from sundial.baselines.lgtm import brightness_asymmetry
    img = Image.new("L", (4, 2))
    img.putdata([255, 255, 0, 0] * 2)
    assert brightness_asymmetry(img) == pytest.approx(255)


def test_strip_direction_clause_on_every_prompt():
    import json
    import re
    from sundial.baselines.lgtm import strip_direction_clause
    rows = [json.loads(l) for l in (ROOT / "data/prompts/prompts.jsonl").read_text().splitlines()]
    for r in rows:
        out = strip_direction_clause(r["prompt"])
        if r["direction"]:
            assert out and not re.search(r"\b(left|right)\b", out), r["prompt"]
        else:
            assert out == r["prompt"]
    assert strip_direction_clause("a photo of a bear on a sandy beach, sunlight coming from the left") == \
        "a photo of a bear on a sandy beach"


def test_diagnose_makes_four_matched_variants():
    dg = load_script("lgtm_diagnose")
    rows = [{"id": "t1", "prompt": "a cat on a deck, lit from the right", "direction": "right"}]
    jobs = dg.diagnose_jobs(rows, seed=1000)
    by = {j["variant"]: j for j in jobs}
    assert set(by) == {"A", "B", "C", "D"} and all(j["seed"] == 1000 for j in jobs)
    assert by["A"]["prompt"] == by["B"]["prompt"] == "a cat on a deck, lit from the right"
    assert by["C"]["prompt"] == by["D"]["prompt"] == "a cat on a deck"
    assert (by["B"]["lgtm"], by["D"]["lgtm"], by["A"]["lgtm"]) == (True, True, False)
    s = dg.summarize({("t1", "A"): 0.01, ("t1", "B"): 0.30, ("t1", "C"): 0.01, ("t1", "D"): 0.02})
    assert s["t1"]["with_light_phrase"] == pytest.approx(0.29) and s["t1"]["without_light_phrase"] == pytest.approx(0.01)


def test_saturated_fraction():
    Image = pytest.importorskip("PIL.Image")
    from sundial.baselines.lgtm import saturated_fraction
    img = Image.new("L", (4, 1))
    img.putdata([0, 255, 128, 128])  # left half all saturated, right half none
    assert saturated_fraction(img, "left") == 1.0 and saturated_fraction(img, "right") == 0.0


@pytest.mark.parametrize("name", ["modal_lgtm", "modal_lgtm_sdxl"])
@pytest.mark.parametrize("direction", ["left", "right"])
@pytest.mark.parametrize("radius,strength", [(0.25, 1.0), (1.0, 0.2)])
def test_helpers_match_the_modal_runs(monkeypatch, name, direction, radius, strength):
    torch = pytest.importorskip("torch")
    from sundial.baselines.lgtm import apply_lgtm
    monkeypatch.setitem(sys.modules, "modal", MagicMock())
    spec = importlib.util.spec_from_file_location(name, ROOT / "sundial/baselines" / f"{name}.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    z = torch.randn(1, 4, 64, 64, generator=torch.Generator().manual_seed(0))
    if name == "modal_lgtm":
        theirs = run.lgtm_noise(z, [2], run.light_mask(direction, radius, 0.5), strength)
    else:
        theirs = run.lgtm_noise(z, 2, run.light_mask(direction, 512, radius), strength)
    assert torch.allclose(apply_lgtm(z, direction, 2, radius, "point", strength), theirs, atol=1e-5)
