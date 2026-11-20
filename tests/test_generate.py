"""generate.py, without a GPU: a fake pipeline stands in for SD3.5. This tests the bookkeeping
(ids, seeds, embeddings reaching the model, manifest, resuming). The real model is exercised by
running scripts/generate_label_images.py."""
import json

from sundial.generate import EMBEDDING_KEYS, build_jobs, generate, image_id

ROWS = [{"id": f"p{i}", "prompt": f"prompt {i}", "direction": "left", "split": "train", "template": "L1",
         "phrasing": "light", "objects": ["car"], "scene": "s", "expects_shadow": True, "purpose": "main"}
        for i in range(3)]


class FakeImage:
    def __init__(self, text):
        self.text = text

    def save(self, path):
        path.write_text(self.text)


class FakePipe:
    """Records what it was called with and 'draws' an image naming its embedding and seed."""

    def __init__(self):
        self.calls = []

    def __call__(self, **kw):
        self.calls.append(kw)

        class Out:
            images = [FakeImage(f"{kw['prompt_embeds']}|{kw['generator']}")]
        return Out()


def fake_embeddings(rows):
    return {r["prompt"]: {k: f"{k}:{r['prompt']}" for k in EMBEDDING_KEYS} for r in rows}


def test_image_ids_are_opaque_and_stable():
    a = image_id("run", "train-00001", 1000)
    assert a == image_id("run", "train-00001", 1000) and len(a) == 12 and "train" not in a
    assert a != image_id("other", "train-00001", 1000)


def test_jobs_carry_metadata():
    jobs = build_jobs(ROWS, seeds=2, base_seed=1000, run_tag="r")
    assert len(jobs) == 6 and {j["seed"] for j in jobs} == {1000, 1001} and len({j["image_id"] for j in jobs}) == 6
    assert jobs[0]["direction"] == "left" and jobs[0]["purpose"] == "main"


def test_generate_uses_each_prompts_embeddings_and_seed(tmp_path):
    jobs = build_jobs(ROWS, 1, 7, "r")
    pipe = FakePipe()
    n = generate(pipe, jobs, fake_embeddings(ROWS), tmp_path, steps=3, guidance=4.5, size=64, device="cpu",
                 meta={"model": "fake"}, make_generator=lambda s: f"seed{s}")
    assert n == 3
    for call in pipe.calls:
        assert set(EMBEDDING_KEYS) <= set(call) and call["num_inference_steps"] == 3 and call["height"] == 64
    manifest = [json.loads(l) for l in (tmp_path / "manifest.jsonl").read_text().splitlines()]
    assert len(manifest) == 3 and manifest[0]["model"] == "fake"
    for m in manifest:  # the right prompt's embedding and the right seed reached each image
        assert (tmp_path / m["path"]).read_text() == f"prompt_embeds:{m['prompt']}|seed{m['seed']}"


def test_generate_resumes(tmp_path):
    jobs = build_jobs(ROWS, 1, 7, "r")
    pipe = FakePipe()
    generate(pipe, jobs[:2], fake_embeddings(ROWS), tmp_path, make_generator=str, device="cpu")
    assert generate(pipe, jobs, fake_embeddings(ROWS), tmp_path, make_generator=str, device="cpu") == 1
    assert len(pipe.calls) == 3


def test_generate_images_script_jobs_are_named_by_prompt_and_seed():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("gi", Path(__file__).resolve().parents[1] / "scripts/generate_images.py")
    gi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gi)  # importing must not need torch
    jobs = gi.make_jobs(ROWS[:2], seeds=2, base_seed=1000)
    assert [j["image_id"] for j in jobs] == ["p0_s1000", "p0_s1001", "p1_s1000", "p1_s1001"]
    assert jobs[0]["direction"] == "left" and jobs[0]["prompt"] == "prompt 0"