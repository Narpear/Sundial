"""Copy an RL run (and the SFT LoRA it started from) to another Modal account, so it can be continued there.

    python scripts/train/move_run.py --name rlsft_nodir_v1 --src <profile> --dst <profile>
    modal profile activate <dst profile>
    modal run --detach sundial/train/modal_train.py --step resume --name rlsft_nodir_v1

Profiles: `modal profile list`. The run must be stopped first. Copies the newest saved state, the LoRA checkpoints,
logs and evaluations of the `sundial-train` volume through this computer; nothing is deleted from --src. Refuses if
--dst already has a state of this run that is as new or newer (copying back and forth is fine, never backwards).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VOLUME = "sundial-train"
SKIP = {"state", "accelerate", "wandb"}   # state: only the newest one is copied, below


def volume(cmd: str, *args: str, profile: str, check: bool = True) -> subprocess.CompletedProcess:
    r = subprocess.run(["modal", "volume", cmd, "--profile", profile, *args], capture_output=True, text=True)
    if check and r.returncode:
        raise SystemExit(f"modal volume {cmd} ({profile}) failed:\n{r.stdout}{r.stderr}")
    return r


def ls(path: str, profile: str) -> list[str]:
    """Names in a folder of the volume; [] only if the folder or volume does not exist."""
    r = volume("ls", VOLUME, path, "--json", profile=profile, check=False)
    if r.returncode:
        text = r.stdout + r.stderr
        if "No such file" in text or "not found" in text.lower():
            return []
        raise SystemExit(f"modal volume ls {path} ({profile}) failed:\n{text}")
    return [Path(e["filename"]).name for e in json.loads(r.stdout)]


def newest_state(name: str, profile: str) -> str | None:
    """The newest complete state folder, e.g. epoch_00070."""
    for d in sorted((d for d in ls(f"{name}/state", profile) if d.startswith("epoch_")), reverse=True):
        if "state.pt" in ls(f"{name}/state/{d}", profile):
            return d
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--src", required=True, help="Modal profile that has the run")
    ap.add_argument("--dst", required=True, help="Modal profile to copy it to")
    a = ap.parse_args()
    if a.src == a.dst:
        raise SystemExit("--src and --dst are the same profile")
    state, there = newest_state(a.name, a.src), newest_state(a.name, a.dst)
    if state is None:
        raise SystemExit(f"{a.name} has no saved state on {a.src}")
    if there and there >= state:
        raise SystemExit(f"{a.dst} already has {there} of {a.name}, {a.src} has {state}: nothing to copy")

    volume("create", VOLUME, profile=a.dst, check=False)   # fails harmlessly if it exists
    (ROOT / "runs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "runs", prefix="move_") as tmp:
        local = Path(tmp) / "run"
        (local / "state").mkdir(parents=True)
        print(f"downloading {a.name} ({state}) from {a.src}", flush=True)
        for item in ls(a.name, a.src):
            if item not in SKIP:
                volume("get", VOLUME, f"{a.name}/{item}", f"{local}/", profile=a.src)
        volume("get", VOLUME, f"{a.name}/state/{state}", f"{local}/state/", profile=a.src)
        if not (local / "state" / state / "state.pt").is_file() or not (local / "settings.json").is_file():
            raise SystemExit("the download is incomplete (no state.pt or settings.json); nothing was uploaded")

        sft = json.loads((local / "settings.json").read_text())["init_lora"]
        if sft and "adapter_model.safetensors" not in ls(f"{sft}/lora", a.dst):
            print(f"copying the SFT LoRA {sft}", flush=True)
            volume("get", VOLUME, f"{sft}/lora", f"{tmp}/", profile=a.src)
            volume("put", VOLUME, f"{tmp}/lora", f"{sft}/lora", profile=a.dst)
        # the state goes last: if the upload breaks off, --dst has no new state and this can simply be run again
        (local / "state").rename(Path(tmp) / "state")
        print(f"uploading to {a.dst}", flush=True)
        volume("put", "-f", VOLUME, str(local), a.name, profile=a.dst)
        volume("put", "-f", VOLUME, f"{tmp}/state", f"{a.name}/state", profile=a.dst)
    if newest_state(a.name, a.dst) != state:
        raise SystemExit(f"{state} did not arrive on {a.dst}")
    print(f"done. Continue on {a.dst} only:\n  modal profile activate {a.dst}\n"
          f"  modal run --detach sundial/train/modal_train.py --step resume --name {a.name}")


if __name__ == "__main__":
    main()
