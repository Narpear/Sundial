"""The labeling app: a local web server (Python standard library only) plus ui.html.

    python scripts/labeling/label.py --set val_sd35 --labeler yourname          # opens http://127.0.0.1:8765
    python scripts/labeling/label.py --set val_sd35 --adjudicate               # team review of disputed images

LABEL MODE (one person, independently)
- Images come in an order that is different for each labeler (seeded by the name), so the three of
  you do not see the same image at the same point; order effects then do not line up across people.
- Hidden repeats are placed at least `min_gap` images away from their originals, so you
  are not comparing them side by side from memory.
- Every click is saved to data/labels/<set>/<labeler>.jsonl before the next image appears. Stop any
  time; restarting with the same name continues where you left off.
- The browser only ever receives image ids and pixels: never prompts, directions or key.json.

ADJUDICATE MODE (the team together, after everyone has finished)
- Shows only the images `finalize_labels.py` could not settle by majority, with each person's
  label, and records the team's decision in data/labels/<set>/adjudication.jsonl.

On start the app checks every image's SHA-256 against key.json, so all three of you are certain
to label byte-identical images (they travel outside git).
"""
from __future__ import annotations

import json
import random
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from sundial.labeling import LABEL_HELP, LABELS
from sundial.labeling.labelset import load_key, sha256_file, stable_int
from sundial.labeling.store import ADJUDICATION, LabelLog, validate_labeler

UI = Path(__file__).with_name("ui.html")
_ID = re.compile(r"^[0-9a-f]{12}$")


def spaced_order(ids: list[str], source_of: dict[str, str], seed: int, min_gap: int = 20,
                 max_tries: int = 10000) -> list[str]:
    """A seeded shuffle in which every copy sits at least `min_gap` positions from its source.

    `source_of[id]` is the original an image was copied from (an original maps to itself)."""
    rng = random.Random(seed)
    order = sorted(ids)
    rng.shuffle(order)
    gap = min(min_gap, max(1, len(order) // 4))  # tiny sets cannot honour a large gap

    def bad_positions():
        pos = {i: k for k, i in enumerate(order)}
        out = []
        for i, k in pos.items():
            src = source_of.get(i, i)
            if src != i and src in pos and abs(pos[src] - k) < gap:
                out.append(k)
        return out

    for _ in range(max_tries):
        bad = bad_positions()
        if not bad:
            return order
        k = rng.choice(bad)
        j = rng.randrange(len(order))
        order[k], order[j] = order[j], order[k]
    raise RuntimeError("could not space copies apart; lower min_gap")


class LabelingApp:
    def __init__(self, set_dir: Path, labels_dir: Path, labeler: str | None, mode: str = "label",
                 to_adjudicate: Path | None = None, check_images: bool = True, min_gap: int = 20):
        self.set_dir, self.labels_dir, self.mode = Path(set_dir), Path(labels_dir), mode
        self.set_name = self.set_dir.name
        self.key = load_key(self.set_dir)
        self.img_dir = self.set_dir / "images"
        missing = [i for i in self.key if not (self.img_dir / f"{i}.png").exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images missing from {self.img_dir} (e.g. {missing[0]}). "
                                    "Unzip the shared images there first.")
        if check_images:
            wrong = [i for i, v in self.key.items() if sha256_file(self.img_dir / f"{i}.png") != v["sha256"]]
            if wrong:
                raise ValueError(f"{len(wrong)} images differ from key.json (e.g. {wrong[0]}): you are not "
                                 "labelling the same images as your teammates. Re-download the shared images.")
        self.others: dict[str, dict] = {}
        if mode == "label":
            self.labeler = validate_labeler(labeler)
            source_of = {i: v["source_label_id"] for i, v in self.key.items()}
            self.queue = spaced_order(list(self.key), source_of, stable_int(self.set_name, self.labeler), min_gap)
            self.log = LabelLog(self.labels_dir / f"{self.labeler}.jsonl")
        elif mode == "adjudicate":
            self.labeler = ADJUDICATION
            items = json.loads(Path(to_adjudicate).read_text())
            self.queue = [it["image_id"] for it in items]
            self.others = {it["image_id"]: it["labels"] for it in items}
            unknown = [i for i in self.queue if i not in self.key]
            if unknown:
                raise ValueError(f"{len(unknown)} disputed images are not in this set")
            self.log = LabelLog(self.labels_dir / f"{ADJUDICATION}.jsonl")
        else:
            raise ValueError(f"unknown mode {mode!r}")
        self.lock = threading.Lock()

    def state(self) -> dict:
        done = self.log.current()
        todo = [i for i in self.queue if i not in done]
        last = self.log.last_label()
        nxt = todo[0] if todo else None
        return {
            "mode": self.mode, "labeler": self.labeler, "set": self.set_name,
            "total": len(self.queue), "done": len(self.queue) - len(todo),
            "next": nxt, "upcoming": todo[1] if len(todo) > 1 else None,
            "others": self.others.get(nxt) if nxt else None,
            "last": {"image_id": last["image_id"], "label": last["label"]} if last else None,
            "labels": list(LABELS), "help": LABEL_HELP,
        }

    def label(self, image_id: str, label: str, sec: float | None) -> dict:
        if image_id not in self.queue:
            raise ValueError("image is not in this labeling queue")
        with self.lock:
            self.log.label(image_id, label, sec)
        return self.state()

    def undo(self) -> dict:
        with self.lock:
            if self.log.last_label() is not None:
                self.log.undo()
        return self.state()

    def image_path(self, image_id: str) -> Path | None:
        if _ID.match(image_id) and image_id in self.key:
            return self.img_dir / f"{image_id}.png"
        return None


def make_handler(app: LabelingApp):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self._send(200, UI.read_bytes(), "text/html; charset=utf-8")
            if path == "/api/state":
                return self._json(200, app.state())
            m = re.match(r"^/img/([0-9a-f]{12})\.png$", path)
            if m:
                p = app.image_path(m.group(1))
                if p is not None:
                    return self._send(200, p.read_bytes(), "image/png")
            self._json(404, {"error": "not found"})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > 10_000:
                    raise ValueError("request too large")
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/label":
                    return self._json(200, app.label(str(body.get("image_id")), str(body.get("label")), body.get("sec")))
                if self.path == "/api/undo":
                    return self._json(200, app.undo())
                self._json(404, {"error": "not found"})
            except (ValueError, json.JSONDecodeError) as e:
                self._json(400, {"error": str(e)})

    return Handler


def make_server(app: LabelingApp, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(app))
