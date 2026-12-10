"""SUNDIAL poster demo, local side: serves the page and forwards prompts to the Modal app (modal_demo.py).

  python -m sundial.demo.server                    # http://localhost:8051
  python -m sundial.demo.server --keep-warm        # during the poster session: GPU stays up (billed) until Ctrl-C
  python -m sundial.demo.server --host 0.0.0.0     # let another device on the same network open the page

Standard library only (plus the modal client). Modal credentials come from the profile (--profile, default
"andrew", the account the app is deployed on). Every result is saved under runs/demo/history/ and reused when the
same prompt and seed are asked again, so repeats are instant and nothing is generated twice. The sample prompts
(runs/demo/samples.json, from build_samples.py) need no GPU at all.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
DATA = ROOT / "runs/demo"
HIST = DATA / "history"
APP, CLS = "sundial-demo", "Demo"

state = {"gpu": "asleep", "since": time.time(), "error": None, "last_call": 0.0}
lock = threading.Lock()        # one generation at a time (the GPU runs one anyway); others wait their turn
_demo = None


def demo():
    global _demo
    if _demo is None:
        import modal
        _demo = modal.Cls.from_name(APP, CLS)()
    return _demo


def wake():
    """Start the GPU container in the background (the page calls this on load)."""
    if state["gpu"] in ("waking", "ready") and time.time() - state["last_call"] < 540:
        return
    state.update(gpu="waking", since=time.time(), error=None)

    def run():
        try:
            demo().ping.remote()
            state.update(gpu="ready", since=time.time(), last_call=time.time())
        except Exception as e:  # noqa: BLE001 - shown on the page
            state.update(gpu="error", error=f"{type(e).__name__}: {e}"[:300])
    threading.Thread(target=run, daemon=True).start()


def gpu_status() -> dict:
    s = dict(state)
    # the Modal container shuts down after 10 idle minutes (modal_demo.SCALEDOWN); mirror that here
    if s["gpu"] == "ready" and time.time() - s["last_call"] > 600 and not KEEP_WARM:
        state["gpu"] = s["gpu"] = "asleep"
    s["keep_warm"] = KEEP_WARM
    s.pop("last_call")
    return s


def key(prompt: str, seed: int) -> str:
    return hashlib.sha1(f"{prompt.strip()}\x00{seed}".encode()).hexdigest()[:12]


def history(limit: int = 24) -> list[dict]:
    rows = []
    for f in sorted(HIST.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
        rows.append(json.loads(f.read_text()))
    return rows


def generate(prompt: str, seed: int, fresh: bool = False) -> dict:
    k = key(prompt, seed)
    meta = HIST / f"{k}.json"
    if meta.exists() and not fresh:   # fresh: the sample prompts always run live
        row = json.loads(meta.read_text())
        meta.touch()
        return {**row, "cached": True}
    with lock:
        state.update(gpu="waking" if state["gpu"] != "ready" else "ready")
        t = time.time()
        r = demo().compare.remote(prompt, seed)
        state.update(gpu="ready", since=time.time(), last_call=time.time(), error=None)
    HIST.mkdir(parents=True, exist_ok=True)
    row = {"id": k, "prompt": r["prompt"], "seed": seed, "created": time.time(),
           "seconds": round(time.time() - t, 1)}
    for name in ("untuned", "sundial"):
        (HIST / f"{k}_{name}.png").write_bytes(r[name])
        row[name] = f"/history/{k}_{name}.png"
        row[f"{name}_seconds"] = r[f"{name}_seconds"]
    meta.write_text(json.dumps(row) + "\n")
    return {**row, "cached": False}


TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".png": "image/png",
         ".jpg": "image/jpeg", ".json": "application/json", ".svg": "image/svg+xml"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if "/api/status" not in (args[0] if args else ""):
            super().log_message(fmt, *args)

    def send(self, code: int, body: bytes, ctype: str = "application/json", cache: bool = False):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def json(self, obj, code: int = 200):
        self.send(code, json.dumps(obj).encode())

    def file(self, base: Path, rel: str):
        p = (base / rel).resolve()
        if not str(p).startswith(str(base.resolve())) or not p.is_file():
            return self.send(404, b"not found", "text/plain")
        self.send(200, p.read_bytes(), TYPES.get(p.suffix, "application/octet-stream"), cache=p.suffix in (".png", ".jpg"))

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            return self.file(STATIC, "index.html")
        if path == "/api/status":
            return self.json(gpu_status())
        if path == "/api/samples":
            f = DATA / "samples.json"
            return self.json(json.loads(f.read_text()) if f.exists() else [])
        if path == "/api/history":
            return self.json(history())
        if path.startswith("/samples/"):
            return self.file(DATA / "samples", path[len("/samples/"):])
        if path.startswith("/history/"):
            return self.file(HIST, path[len("/history/"):])
        return self.file(STATIC, path.lstrip("/"))

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self.json({"error": "bad JSON"}, 400)
        if self.path == "/api/wake":
            wake()
            return self.json(gpu_status())
        if self.path == "/api/generate":
            prompt = str(body.get("prompt", "")).strip()
            if not prompt:
                return self.json({"error": "Type a prompt first."}, 400)
            seed = body.get("seed")
            seed = random.randrange(10_000) if seed in (None, "") else int(seed) % 2**31
            try:
                return self.json(generate(prompt[:400], seed, bool(body.get("fresh"))))
            except Exception as e:  # noqa: BLE001 - shown on the page
                state.update(gpu="error", error=f"{type(e).__name__}: {e}"[:300])
                return self.json({"error": state["error"]}, 502)
        return self.json({"error": "not found"}, 404)


KEEP_WARM = False


def main():
    global KEEP_WARM
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8051)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--profile", default=os.environ.get("MODAL_PROFILE", "andrew"))
    ap.add_argument("--keep-warm", action="store_true",
                    help="keep one GPU container up while this server runs (billed the whole time)")
    a = ap.parse_args()
    os.environ["MODAL_PROFILE"] = a.profile
    KEEP_WARM = a.keep_warm
    if KEEP_WARM:
        demo().update_autoscaler(min_containers=1)
        print("[demo] keep-warm on: one GPU container stays up until you stop this server")
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"[demo] SUNDIAL demo on http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{a.port}"
          f"  (Modal profile {a.profile}; Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if KEEP_WARM:
            demo().update_autoscaler(min_containers=0)
            print("[demo] keep-warm off: the GPU shuts down after 10 idle minutes")


if __name__ == "__main__":
    main()
