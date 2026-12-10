"""Baselines without a GPU, torch or Modal: untuned settings, starting noise hook, LGTM prompt choice."""
import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from sundial.generate import generate, named_jobs

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prompts(name):
    return [json.loads(l) for l in (ROOT / f"data/prompts/{name}.jsonl").read_text().splitlines()]


@pytest.fixture(params=["modal_lgtm", "modal_lgtm_sdxl"])
def lgtm(request, monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", MagicMock())
    return load(f"sundial/baselines/{request.param}.py")


def test_named_jobs():
    rows = [{"id": "t-1", "prompt": "a", "direction": "left"}, {"id": "t-2", "prompt": "b", "direction": None}]
    jobs = named_jobs(rows, seeds=2, base_seed=1000)
    assert [j["image_id"] for j in jobs] == ["t-1_s1000", "t-1_s1001", "t-2_s1000", "t-2_s1001"]
    assert jobs[0]["direction"] == "left" and jobs[2]["direction"] is None


def test_run_untuned_defaults_follow_each_model():
    rb = load("scripts/baselines/run_untuned.py")
    x, y = rb.parse(["--model", "sdxl"]), rb.parse(["--model", "sd35", "--limit", "4"])
    d, v = rb.parse([]), rb.parse(["--prompts", "data/prompts/val.jsonl"])
    assert (d.model, d.seeds, d.base_seed, str(d.out)) == ("sd35", 2, 1000, "runs/test_sd35")
    assert (v.seeds, str(v.out), str(x.out)) == (1, "runs/val_sd35", "runs/test_sdxl")
    assert (x.size, x.steps, x.guidance, x.limit) == (1024, 50, 7.5, None)
    assert (y.size, y.steps, y.guidance, y.limit) == (512, 40, 4.5, 4)


def test_generate_passes_custom_starting_noise(tmp_path):
    calls = []

    class Img:
        def save(self, p):
            p.write_text("x")

    def pipe(**kw):
        calls.append(kw)
        return MagicMock(images=[Img()])

    jobs = [{"prompt": "a", "image_id": "a_s1", "seed": 1, "direction": "left"}]
    generate(pipe, jobs, {"a": {"prompt": "a"}}, tmp_path, device="cpu", make_generator=str,
             make_latents=lambda j: f"noise-{j['seed']}")
    assert calls[0]["latents"] == "noise-1" and calls[0]["prompt"] == "a"


def test_lgtm_probes_on_training_prompts_only(lgtm):
    rows = lgtm.probe_prompts(prompts("prompts"))
    assert len(rows) == 3 and all(r["split"] == "train" and r["direction"] is None for r in rows)


def test_lgtm_tunes_on_balanced_training_prompts(lgtm):
    if not hasattr(lgtm, "tune_prompts"):
        pytest.skip("SD3.5 only")
    rows = lgtm.tune_prompts(prompts("prompts"))
    assert [r["direction"] for r in rows] == ["left"] * 4 + ["right"] * 4
    assert all(r["split"] == "train" for r in rows)


def test_lgtm_final_uses_the_test_set(lgtm):
    assert len(lgtm.load_jsonl(ROOT / lgtm.TEST_FILE)) == 960


def test_inverted_mask_is_optional_and_kept_apart(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", MagicMock())
    run = load("sundial/baselines/modal_lgtm.py")
    assert [run.mask_side(d, False) for d in ("left", "right")] == ["left", "right"]
    assert [run.mask_side(d, True) for d in ("left", "right")] == ["right", "left"]
    assert [run.run_name(o) for o in (False, True)] == ["test_sd35_lgtm", "test_sd35_lgtm_opp"]


def test_untuned_refuses_to_mix_settings(tmp_path):
    rb = load("scripts/baselines/run_untuned.py")
    rb.check_same_settings(tmp_path, {"steps": 40})
    (tmp_path / "manifest.jsonl").write_text(json.dumps({"steps": 40}) + "\n")
    rb.check_same_settings(tmp_path, {"steps": 40})
    with pytest.raises(SystemExit, match="other settings"):
        rb.check_same_settings(tmp_path, {"steps": 20})


def test_modal_lgtm_defaults_are_our_configuration():
    import ast
    def defaults(f):
        fn = next(n for n in ast.parse((ROOT / f).read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "main")
        return {a.arg: getattr(d, "value", None) for a, d in zip(fn.args.args, fn.args.defaults)}
    s, x = defaults("sundial/baselines/modal_lgtm.py"), defaults("sundial/baselines/modal_lgtm_sdxl.py")
    assert (s["step"], s["channels"], s["strength"], s["radius"], s["opposite"], s["direction_text"]) == (
        "final", "7", 1.0, 0.25, False, False)
    assert (x["step"], x["channel"], x["strength"], x["radius"]) == ("final", 0, 0.2, 0.25)
