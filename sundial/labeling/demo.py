"""Drawn stand-in images, so the labeling pipeline can be tried (and tested) without a GPU.

Writes the same folder layout as the real generation script. Each drawing follows the prompt's
direction 60% of the time, shows the opposite side 20% of the time and has no cast shadow 20% of
the time; overcast prompts never get a cast shadow. These are NOT data: never label them for real.

Standard library only: images are drawn into a pixel buffer and saved with a minimal PNG writer.
"""
from __future__ import annotations

import hashlib
import json
import random
import struct
import zlib
from pathlib import Path

from sundial.generate import image_id

SIZE = 192
SHADOW = (90, 85, 75)


class Canvas:
    def __init__(self, w: int, h: int, color=(0, 0, 0)):
        self.w, self.h = w, h
        self.px = [list(color) * w for _ in range(h)]  # one flat RGB row per y

    def set(self, x, y, c):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y][3 * x:3 * x + 3] = c

    def get(self, x, y):
        return tuple(self.px[y][3 * x:3 * x + 3])

    def rect(self, x0, y0, x1, y1, c):
        for y in range(max(0, y0), min(self.h, y1)):
            for x in range(max(0, x0), min(self.w, x1)):
                self.set(x, y, c)

    def ellipse(self, x0, y0, x1, y1, c):
        cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, max(1, (x1 - x0) / 2), max(1, (y1 - y0) / 2)
        for y in range(int(y0), int(y1) + 1):
            for x in range(int(x0), int(x1) + 1):
                if ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1:
                    self.set(x, y, c)

    def shadow(self, foot_left, foot_right, y, length, sign, thickness, c):
        """A cast shadow: a band leaving the object's foot toward `sign` (+1 right, -1 left),
        sloping slightly down as ground shadows do."""
        for k in range(length):
            for t in range(thickness):
                xs = range(foot_left, foot_right) if k == 0 else [foot_right + k if sign > 0 else foot_left - k]
                for x in xs:
                    self.set(x, y + t + k // 6, c)

    def png(self) -> bytes:
        raw = b"".join(b"\x00" + bytes(row) for row in self.px)

        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def draw_scene(light: str | None, n_objects: int = 1, overcast: bool = False, seed: int = 0) -> Canvas:
    rng = random.Random(seed)
    c = Canvas(SIZE, SIZE)
    c.rect(0, 0, SIZE, 115, (170, 175, 180) if overcast else (135, 185, 235))
    c.rect(0, 115, SIZE, SIZE, (150, 150, 140) if overcast else (205, 190, 150))
    if light in ("left", "right") and not overcast:
        sx = 24 if light == "left" else SIZE - 24
        c.ellipse(sx - 10, 14, sx + 10, 34, (250, 210, 60))
    for k in range(n_objects):
        x0 = int((k + 0.5) * SIZE / n_objects) - 10 + rng.randint(-5, 5)
        base = 150 + rng.randint(-6, 6)
        h = rng.randint(36, 60)
        if light in ("left", "right") and not overcast:
            sign = 1 if light == "left" else -1
            c.shadow(x0, x0 + 20, base - 2, rng.randint(30, 45), sign, 6, SHADOW)
        else:
            c.ellipse(x0 - 3, base - 2, x0 + 23, base + 3, (130, 128, 120))  # soft blob, no direction
        c.rect(x0, base - h, x0 + 20, base, (rng.randint(150, 230), rng.randint(40, 120), rng.randint(100, 220)))
    return c


def make_demo_run(out: Path, prompt_rows: list[dict], seed: int = 0) -> Path:
    """Writes <out>/images/*.png and <out>/manifest.jsonl for the given prompt rows.
    The manifest's extra field `demo_drawn` records what was actually drawn (the true label)."""
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for r in prompt_rows:
        s = int(hashlib.sha1(f"{seed}|{r['id']}".encode()).hexdigest()[:8], 16)
        rng = random.Random(s)
        overcast = r.get("expects_shadow") is False
        drawn = None
        if not overcast:
            want = r["direction"] or rng.choice(["left", "right"])
            u = rng.random()
            drawn = want if u < 0.6 else ({"left": "right", "right": "left"}[want] if u < 0.8 else None)
        iid = image_id("demo", r["id"], 1000)
        (out / "images" / f"{iid}.png").write_bytes(draw_scene(drawn, len(r["objects"]), overcast, s).png())
        rows.append({"prompt_id": r["id"], "image_id": iid, "seed": 1000, "path": f"images/{iid}.png",
                     **{k: r.get(k) for k in ("prompt", "direction", "split", "block", "template", "phrasing", "objects",
                                              "scene", "setting", "source", "expects_shadow", "purpose")},
                     "model": "demo (drawn)", "demo_drawn": drawn})
    with (out / "manifest.jsonl").open("w") as f:
        for m in rows:
            f.write(json.dumps(m) + "\n")
    return out