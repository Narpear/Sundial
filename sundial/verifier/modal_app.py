"""Run SSISv2 on Modal (no local GPU or old-CUDA build needed). Same image, pins and build fixes as
the smoke test that validated SSIS (rl-lighting-smoke/smoke/env/modal_app.py, README there):
Python 3.11 + torch 2.0.1+cu117 on an A10G, SSIS @ 9a1cac2, detectron2 @ 247691a, SSISv2 checkpoint
SHA-256 1fed82fb...04c6.

One-time: `pip install modal && modal token new`.
  modal run sundial/verifier/modal_app.py --step demo                 # SSIS demo photos: does it run, classes right?
  modal run sundial/verifier/modal_app.py --step detect --set base200 # all label images + mirrors
  modal run sundial/verifier/modal_app.py --step folder --images runs/eval_images/test960/sd35_base \
      --out data/eval/test960/pairs/sd35_base.jsonl                     # any folder of images (+ mirrors)
Outputs land in runs/verifier/<set>/ (pairs.jsonl, raw/*.npz, stats.json); `make ssis` also copies
pairs.jsonl to data/verifier/<set>/ (small, committed).
"""
import io
import json
import subprocess
import tarfile
from pathlib import Path

import modal

_here = Path(__file__).resolve()
ROOT = _here.parents[2] if len(_here.parents) > 2 else Path("/root")  # repo root locally; unused remotely
VOL = "/vol"
SMOKE_VOL = "/smokevol"
SSIS_COMMIT = "9a1cac2"
D2_COMMIT = "247691a1c292654867deb35cabb27f18d75a1363"
CKPT_NAME = "model_ssisv2_final.pth"
CKPT_SHA256 = "1fed82fb4f79217ea9c730d55c8759a9fdc0c36429965a67dab09c9b1bf004c6"
CKPT_SUB = "tools/output/SSISv2_MS_R_101_bifpn_with_offset_class_maskiouv2_da_bl"
GDRIVE_FOLDER = "https://drive.google.com/drive/folders/1MKxyq3R6AUeyLai9i9XWzG2C_n5f0ppP"

app = modal.App("sundial-verifier")
vol = modal.Volume.from_name("sundial-verifier", create_if_missing=True)
smoke_vol = modal.Volume.from_name("rl-lighting-smoke", create_if_missing=True)  # holds the checkpoint already

ssis_base = (
    modal.Image.from_registry("nvidia/cuda:11.7.1-cudnn8-devel-ubuntu22.04", add_python="3.11")
    .env({"DEBIAN_FRONTEND": "noninteractive", "TZ": "Etc/UTC"})
    .apt_install("git", "build-essential", "ninja-build", "libgl1", "libglib2.0-0")
    .env({"FORCE_CUDA": "1", "TORCH_CUDA_ARCH_LIST": "8.0;8.6+PTX", "MAX_JOBS": "8",
          "CUDA_HOME": "/usr/local/cuda", "CC": "gcc", "CXX": "g++"})
    .pip_install("numpy==1.23.5", "Pillow<10", "setuptools<70", "wheel")
    .pip_install("torch==2.0.1+cu117", "torchvision==0.15.2+cu117",
                 extra_index_url="https://download.pytorch.org/whl/cu117")
    .pip_install("numpy==1.23.5", "cython", "opencv-python-headless", "scikit-image", "kornia==0.5.6", "pycocotools",
                 "gdown", "tqdm", "matplotlib", "Pillow<10")
    .run_commands(f"pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git@{D2_COMMIT}'")
    .run_commands("git clone https://github.com/stevewongv/InstanceShadowDetection /opt/ISD && cd /opt/ISD && git checkout 3e63c18"
                  " && cd /opt/ISD/PythonAPI && sed -i '/distutils: sources/d' pysobatools/_mask.pyx"
                  " && rm -f pysobatools/*.so pysobatools/_mask.c && pip install --no-build-isolation .")
    .pip_install("numpy==1.23.5", "termcolor>=1.1", "yacs>=0.1.6", "tabulate", "cloudpickle", "tensorboard",
                 "python-Levenshtein", "Polygon3", "shapely")
    .run_commands(f"git clone https://github.com/stevewongv/SSIS /opt/SSIS && cd /opt/SSIS && git checkout {SSIS_COMMIT}"
                  " && python setup.py build develop --no-deps")
)
ssis_image = (
    ssis_base
    .add_local_file(ROOT / "sundial/verifier/ssis_detect.py", "/root/ssis_detect.py")
    .add_local_dir(ROOT / "data/labelsets", "/root/labelsets", ignore=["**/.DS_Store", "demo"])
)


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(["bash", "-c", "set -euo pipefail; " + cmd], check=True)


def ensure_checkpoint():
    """Checkpoint on this app's volume; copied from the smoke-test volume, else from Google Drive."""
    ck = Path(f"{VOL}/ssis_ckpt/{CKPT_NAME}")
    if not ck.exists():
        ck.parent.mkdir(parents=True, exist_ok=True)
        src = Path(f"{SMOKE_VOL}/ssis_ckpt/{CKPT_NAME}")
        if src.exists():
            sh(f"cp {src} {ck}")
        else:
            sh(f"cd /tmp && python -c \"import gdown; fs=gdown.download_folder('{GDRIVE_FOLDER}', skip_download=True);"
               f" [gdown.download(id=f.id, output='{ck}') for f in fs if f.path.endswith('{CKPT_NAME}')]\"")
        vol.commit()
    sha = subprocess.run(["sha256sum", str(ck)], capture_output=True, text=True, check=True).stdout.split()[0]
    if sha != CKPT_SHA256:
        raise RuntimeError(f"checkpoint SHA-256 {sha} != expected {CKPT_SHA256}")
    dst = Path("/opt/SSIS") / CKPT_SUB / CKPT_NAME
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        dst.symlink_to(ck)


def tar_dir(d: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(d, arcname=".")
    return buf.getvalue()


def run_detect(images: str, out: str) -> bytes:
    ensure_checkpoint()
    sh("python -c \"import torch, detectron2, adet; print('torch', torch.__version__, torch.version.cuda,"
       " torch.cuda.get_device_name(0)); print('adet OK')\"")
    sh(f"rm -rf {out} && python /root/ssis_detect.py --ssis-root /opt/SSIS --images {images} --out {out} --flip")
    sh(f"pip freeze > {out}/pip_freeze.txt && git -C /opt/SSIS rev-parse HEAD > {out}/ssis_commit.txt")
    return tar_dir(Path(out))


@app.function(image=ssis_image, gpu="A10G", volumes={VOL: vol, SMOKE_VOL: smoke_vol}, timeout=1800)
def demo() -> bytes:
    return run_detect("/opt/SSIS/demo/samples", "/tmp/out_demo")


@app.function(image=ssis_image, gpu="A10G", volumes={VOL: vol, SMOKE_VOL: smoke_vol}, timeout=3600)
def detect(set_name: str) -> bytes:
    return run_detect(f"/root/labelsets/{set_name}/images", f"/tmp/out_{set_name}")


@app.function(image=ssis_image, gpu="A10G", volumes={VOL: vol, SMOKE_VOL: smoke_vol}, timeout=3600)
def detect_folder(images_tar: bytes) -> bytes:
    """Images sent from the laptop as a tar (any folder, e.g. evaluation sets that are not label sets)."""
    import tempfile
    work = Path(tempfile.mkdtemp())  # a fresh folder per call: Modal reuses containers across chunks
    with tarfile.open(fileobj=io.BytesIO(images_tar), mode="r:*") as t:
        t.extractall(work / "in", filter="data")
    return run_detect(str(work / "in"), str(work / "out"))


CHUNK = 200  # images per call: keeps each upload well under Modal's input size limit; chunks run in parallel


def run_folder(images: str, out: str):
    src = Path(images)
    src = src / "images" if (src / "images").is_dir() else src
    pngs = sorted(p for p in src.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not pngs:
        raise SystemExit(f"no images in {src}")
    tars = []
    for i in range(0, len(pngs), CHUNK):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as t:
            for p in pngs[i:i + CHUNK]:
                t.add(p, arcname=p.name)
        tars.append(buf.getvalue())
    print(f"sending {len(pngs)} images from {src} in {len(tars)} chunk(s)")
    out = Path(out)
    raw = ROOT / "runs/verifier/folders" / out.stem
    raw.mkdir(parents=True, exist_ok=True)
    recs = {}
    for k, data in enumerate(detect_folder.map(tars)):
        part = raw / f"chunk{k:02d}"
        part.mkdir(exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
            t.extractall(part, filter="data")
        for l in (part / "pairs.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                recs.setdefault((r["image_id"], r["flipped"]), l)
    want = {(p.stem, f) for p in pngs for f in (False, True)}  # each image and its mirror
    if set(recs) != want:
        raise SystemExit(f"SSIS output covers {len(set(recs) & want)} of {len(want)} images (+ mirrors)")
    lines = [recs[k] for k in sorted(want)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"masks -> {raw}\npairs -> {out}")


@app.local_entrypoint()
def main(step: str = "detect", set: str = "base200", images: str = "", out: str = ""):
    if step == "folder":
        return run_folder(images, out)
    name = "demo" if step == "demo" else set
    data = demo.remote() if step == "demo" else detect.remote(set)
    out = ROOT / "runs/verifier" / name
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
        t.extractall(out, filter="data")
    print(f"results -> {out}")
    if step != "demo":
        dst = ROOT / "data/verifier" / set
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "pairs.jsonl").write_bytes((out / "pairs.jsonl").read_bytes())
        print(f"pairs -> {dst / 'pairs.jsonl'}")
