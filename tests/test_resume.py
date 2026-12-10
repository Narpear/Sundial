"""Stopping and continuing an RL run: state bookkeeping, log trimming, the budget stop, moving between accounts."""
import importlib.util
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from sundial.train import resume as rs

ROOT = Path(__file__).resolve().parents[1]


def _state(run, epoch, name="state.pt"):
    d = run / "state" / f"epoch_{epoch:05d}"
    d.mkdir(parents=True)
    (d / name).write_text("x")


def test_newest_epoch_and_prune_ignore_half_written_states(tmp_path):
    assert rs.newest_epoch(tmp_path) is None
    for e in (10, 20, 30):
        _state(tmp_path, e)
    _state(tmp_path, 40, "state.pt.tmp")
    assert rs.newest_epoch(tmp_path) == 30
    rs.prune_states(tmp_path)
    assert sorted(p.name for p in (tmp_path / "state").iterdir()) == ["epoch_00020", "epoch_00030", "epoch_00040"]


def test_trim_logs_drops_what_is_done_again(tmp_path):
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps({"step": s}) + "\n" for s in range(8)) + '{"step": 8, "lo')
    (tmp_path / "train_rewards.jsonl").write_text("".join(json.dumps({"batch": b}) + "\n" for b in range(30)))
    for s in (0, 6):
        (tmp_path / "eval" / f"step_{s:05d}").mkdir(parents=True)
    rs.trim_logs(tmp_path, 3)   # epoch 3 starts at step 6, batch 24
    steps = [json.loads(l)["step"] for l in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    batches = [json.loads(l)["batch"] for l in (tmp_path / "train_rewards.jsonl").read_text().splitlines()]
    assert steps == list(range(6)) and batches == list(range(24))
    assert [p.name for p in (tmp_path / "eval").iterdir()] == ["step_00000"]


def test_should_stop_only_when_the_next_save_does_not_fit():
    assert not rs.should_stop([0, 100], None)
    assert not rs.should_stop([100], 110)
    assert not rs.should_stop([0, 100], 210)
    assert rs.should_stop([0, 100], 190)


def test_constants_match_the_rlsft_config():
    src = (ROOT / "third_party/flow_grpo/config/grpo.py")
    if not src.exists():
        pytest.skip("flow_grpo not cloned")
    body = src.read_text().split("def general_ocr_sd3_1gpu")[1].split("\ndef ")[0]
    assert "int(8/(gpu_number*" in body and "num_batches_per_epoch//2" in body
    assert (rs.BATCHES_PER_EPOCH, rs.STEPS_PER_EPOCH) == (8, 2)


def test_training_state_round_trip(tmp_path, monkeypatch):
    """Train, save, train on = load the state into a fresh model and train on."""
    torch = pytest.importorskip("torch")
    from sundial.train.run_flow_grpo_vlm import make_hooks
    cfg = SimpleNamespace(sample=SimpleNamespace(num_batches_per_epoch=8), eval_freq=150)
    sampler = SimpleNamespace(set_epoch=lambda e: None)

    def fresh(seed):
        torch.manual_seed(seed)
        m = torch.nn.Linear(4, 4)
        return m, torch.optim.AdamW(m.parameters(), lr=0.1)

    def train(m, o, n):
        for _ in range(n):
            o.zero_grad()
            m(torch.randn(8, 4)).pow(2).mean().backward()
            o.step()

    hooks = make_hooks(tmp_path, lambda epoch, config: None)
    m, o = fresh(0)
    train(m, o, 5)
    hooks["save"](m, o, 10, 20, cfg)
    train(m, o, 5)
    m2, o2 = fresh(1)
    monkeypatch.setenv("SUNDIAL_RESUME", "1")
    r = hooks["load"](m2, o2, sampler, cfg)
    assert (r["epoch"], r["global_step"]) == (10, 20)
    random.random()
    hooks["restore_rng"](r)
    train(m2, o2, 5)
    assert torch.equal(m.weight, m2.weight)


def _fake_modal(tmp_path, monkeypatch):
    """`modal volume ...` on local folders <tmp>/<profile>/."""
    import shutil
    spec = importlib.util.spec_from_file_location("move_run", ROOT / "scripts/train/move_run.py")
    mv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mv)
    monkeypatch.setattr(mv, "ROOT", tmp_path)

    def volume(cmd, *args, profile, check=True):
        args, vol = [x for x in args if x not in ("-f", "--json", mv.VOLUME)], tmp_path / profile
        out, code = "", 0
        if cmd == "ls":
            d = vol / args[0]
            code = 0 if d.exists() else 1
            out = json.dumps([{"filename": f"{args[0]}/{p.name}"} for p in d.iterdir()]) if d.exists() else "No such file"
        elif cmd == "get":
            s, d = vol / args[0], Path(args[1]) / Path(args[0]).name
            shutil.copytree(s, d) if s.is_dir() else shutil.copy(s, d)
        elif cmd == "put":
            shutil.copytree(args[0], vol / args[1], dirs_exist_ok=True)
        return SimpleNamespace(returncode=code, stdout=out, stderr="")

    monkeypatch.setattr(mv, "volume", volume)
    return mv


def test_move_run_copies_newest_state_and_never_goes_backwards(tmp_path, monkeypatch):
    mv = _fake_modal(tmp_path, monkeypatch)
    run = tmp_path / "a" / "r1"
    for e in (10, 20):
        _state(run, e)
    _state(run, 30, "state.pt.tmp")
    (run / "settings.json").write_text(json.dumps({"init_lora": "sft"}))
    (run / "metrics.jsonl").write_text("m")
    (tmp_path / "a/sft/lora").mkdir(parents=True)
    (tmp_path / "a/sft/lora/adapter_model.safetensors").write_text("w")
    (tmp_path / "b").mkdir()
    monkeypatch.setattr("sys.argv", ["move_run.py", "--name", "r1", "--src", "a", "--dst", "b"])
    mv.main()
    assert [p.name for p in (tmp_path / "b/r1/state").iterdir()] == ["epoch_00020"]
    assert (tmp_path / "b/r1/metrics.jsonl").exists() and (tmp_path / "b/sft/lora/adapter_model.safetensors").exists()
    with pytest.raises(SystemExit, match="nothing to copy"):
        mv.main()
    monkeypatch.setattr("sys.argv", ["move_run.py", "--name", "r1", "--src", "b", "--dst", "a"])
    _state(tmp_path / "b/r1", 40)
    mv.main()
    assert rs.newest_epoch(run) == 40
