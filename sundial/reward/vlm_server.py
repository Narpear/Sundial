"""The VLM judge as a local HTTP service, on the same GPU as training.

Qwen2.5-VL needs transformers >= 4.57, but Flow-GRPO's training environment pins transformers 4.40, so the VLM
runs in its own Python environment as a separate process; sundial/train/vlm_reward_fn.py calls it over
localhost (the same pattern as sundial/verifier/ssis_server.py for SSIS).

    /opt/vlm/bin/python sundial/reward/vlm_server.py --model qwen2.5 --port 8766

GET  /health  -> {"ok": true} once the model is loaded
POST /score   body {"pngs": [base64 PNG, ...]} -> {"results": [vlm.combine() dict, ...]}
Listens on 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def make_handler(score_batch):
    lock = threading.Lock()   # one GPU model: one request at a time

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
            if self.path != "/score":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                pngs = [base64.b64decode(s) for s in json.loads(self.rfile.read(n))["pngs"]]
                with lock:
                    results = score_batch(pngs)
                self._send(200, {"results": results})
            except Exception as e:   # reported to the client; training raises on it
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, *args):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()
    from PIL import Image
    from sundial.reward.vlm import VLMJudge
    judge = VLMJudge(a.model)

    def score_batch(pngs):
        return judge.score([Image.open(io.BytesIO(b)) for b in pngs], batch_size=a.batch_size)

    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(score_batch))
    print(f"[vlm] {judge.model_id} ready on 127.0.0.1:{a.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
