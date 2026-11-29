"""SSIS as a local HTTP service, for training on a cluster GPU (NCSA Delta) instead of Modal.

SSIS needs its own old stack (torch 2.0.1 + CUDA 11.7 + detectron2), so it runs in its own Python environment,
as a separate process on the same GPU; training (sundial/train/reward_fn.py) calls it over localhost when
SUNDIAL_SSIS_URL is set. Same output as the Modal SSISService.detect: one {"hw", "pairs", "mirror_pairs"} per image.

    python sundial/verifier/ssis_server.py --ssis-root $SSIS_ROOT --port 8765

GET  /health  -> {"ok": true} once the model is loaded
POST /detect  body {"pngs": [base64 PNG, ...]} -> {"results": [{"hw", "pairs", "mirror_pairs"}, ...]}
Listens on 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def make_handler(detect_batch):
    lock = threading.Lock()   # one GPU model: serve requests one at a time

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"ok": True}) if self.path == "/health" else self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/detect":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                pngs = [base64.b64decode(s) for s in json.loads(self.rfile.read(n))["pngs"]]
                with lock:
                    results = detect_batch(pngs)
                self._send(200, {"results": results})
            except Exception as e:  # report to the client; training raises on it
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, *args):   # quiet: one line per batch would flood the job log
            pass

    return Handler


def ssis_detect_batch(ssis_root: Path, score_th: float = 0.1):
    """The real detector: PNG bytes -> {"hw", "pairs", "mirror_pairs"} (as modal_ssis.SSISService.detect)."""
    import cv2
    import numpy as np

    import ssis_detect
    pred, _ = ssis_detect.build_predictor(ssis_root, score_th)

    def run(pngs):
        out = []
        for b in pngs:
            im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)   # BGR, as the official demo
            rec, _ = ssis_detect.detect(pred, im)
            mir, _ = ssis_detect.detect(pred, im[:, ::-1].copy())
            out.append({"hw": rec["hw"], "pairs": rec["pairs"], "mirror_pairs": mir["pairs"]})
        return out
    return run


def serve(detect_batch, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(detect_batch))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssis-root", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--score-th", type=float, default=0.1)   # same as pairs.jsonl and the Modal service
    a = ap.parse_args()
    server = serve(ssis_detect_batch(a.ssis_root, a.score_th), a.port)
    print(f"[ssis] ready on 127.0.0.1:{a.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
