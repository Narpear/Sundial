"""LGTM baseline: the light mask, channel ranking, and the run scripts' settings (no GPU or torch needed)."""
import importlib.util
from pathlib import Path

import pytest

from sundial.generate import generate, named_jobs
from sundial.lgtm import channel_scores, light_mask

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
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


def test_named_jobs():
    rows = [{"id": "t-1", "prompt": "a", "direction": "left"}, {"id": "t-2", "prompt": "b", "direction": None}]
    jobs = named_jobs(rows, seeds=2, base_seed=1000)
    assert [j["image_id"] for j in jobs] == ["t-1_s1000", "t-1_s1001", "t-2_s1000", "t-2_s1001"]
    assert jobs[0]["direction"] == "left" and jobs[2]["direction"] is None


def test_run_baseline_defaults_follow_each_model():
    rb = load_script("run_baseline")
    x = rb.parse(["--model", "sdxl", "--lgtm"])
    assert (x.size, x.steps, x.guidance, x.channel) == (1024, 50, 7.5, 0)
    assert x.out == Path("runs/test96_sdxl_lgtm")
    y = rb.parse(["--model", "sd35"])
    assert (y.size, y.steps, y.guidance, y.out) == (512, 40, 4.5, Path("runs/test96_sd35"))
    z = rb.parse(["--model", "sd35", "--lgtm", "--channel", "3", "--size", "768", "--strength", "0.3", "--limit", "4"])
    assert z.channel == 3 and z.size == 768 and z.strength == 0.3 and z.limit == 4
    assert x.strength == 1.0 and x.limit is None


def test_sd35_lgtm_requires_a_channel():
    rb = load_script("run_baseline")
    with pytest.raises(SystemExit):
        rb.parse(["--model", "sd35", "--lgtm"])


def test_sweep_covers_every_channel_and_side():
    sw = load_script("lgtm_channel_sweep")
    jobs = sw.sweep_jobs([{"id": "p1", "prompt": "a"}, {"id": "p2", "prompt": "b"}], n_channels=16, seed=7)
    assert len(jobs) == 16 * 2 * 2 and len({j["image_id"] for j in jobs}) == len(jobs)
    assert {(j["channel"], j["direction"]) for j in jobs} == {(c, d) for c in range(16) for d in ("left", "right")}


def test_generate_passes_custom_starting_noise(tmp_path):
    calls = []

    class Img:
        def save(self, p):
            p.write_text("x")

    def pipe(**kw):
        calls.append(kw)

        class Out:
            images = [Img()]
        return Out()

    jobs = [{"prompt": "a", "image_id": "a_s1", "seed": 1, "direction": "left"}]
    generate(pipe, jobs, {"a": {"prompt": "a"}}, tmp_path, device="cpu", make_generator=str,
             make_latents=lambda j: f"noise-{j['seed']}-{j['direction']}")
    assert calls[0]["latents"] == "noise-1-left" and calls[0]["prompt"] == "a"


def test_brightness_asymmetry():
    Image = pytest.importorskip("PIL.Image")  # only where Pillow is installed (train env)
    from sundial.lgtm import brightness_asymmetry
    img = Image.new("L", (4, 2))
    img.putdata([255, 255, 0, 0] * 2)
    assert brightness_asymmetry(img) == pytest.approx(255)


def test_strip_direction_clause_on_every_prompt():
    import json
    import re
    from sundial.lgtm import strip_direction_clause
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
    from sundial.lgtm import saturated_fraction
    img = Image.new("L", (4, 1))
    img.putdata([0, 255, 128, 128])  # left half all saturated, right half none
    assert saturated_fraction(img, "left") == 1.0 and saturated_fraction(img, "right") == 0.0


def test_run_baseline_no_direction_text_flag():
    rb = load_script("run_baseline")
    assert rb.parse(["--model", "sdxl", "--lgtm", "--no-direction-text"]).no_direction_text