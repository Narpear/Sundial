"""server.py and ui.html: the labeling app, tested through its real HTTP interface.

What matters: labels reach disk; the browser never receives prompts, directions or key.json; each
person gets their own order with repeats far from their originals; a restart resumes; and the app
refuses to start if the images differ from everyone else's."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from sundial.labeling.labelset import load_key
from sundial.labeling.server import LabelingApp, make_server, spaced_order
from sundial.labeling.store import read_events



# ---- ordering

def _source_map(key):
    return {i: v["source_label_id"] for i, v in key.items()}


def test_order_is_a_permutation_deterministic_and_per_person(label_set):
    key = load_key(label_set[0])
    a1 = spaced_order(list(key), _source_map(key), seed=1)
    a2 = spaced_order(list(key), _source_map(key), seed=1)
    b = spaced_order(list(key), _source_map(key), seed=2)
    assert sorted(a1) == sorted(key) and a1 == a2 and a1 != b


def test_copies_are_spaced_from_their_originals(label_set):
    key = load_key(label_set[0])
    for seed in range(5):
        order = spaced_order(list(key), _source_map(key), seed=seed, min_gap=20)
        pos = {i: k for k, i in enumerate(order)}
        for i, v in key.items():
            if v["kind"] != "original":
                assert abs(pos[i] - pos[v["source_label_id"]]) >= 20


# ---- the app object

def test_app_labels_undo_and_resume(label_set):
    set_dir, labels_dir = label_set
    app = LabelingApp(set_dir, labels_dir, "alice")
    s = app.state()
    assert s["done"] == 0 and s["total"] == 210 and s["next"] and s["upcoming"]
    first = s["next"]
    s = app.label(first, "left", 1.0)
    assert s["done"] == 1 and s["next"] != first and s["last"] == {"image_id": first, "label": "left"}
    s = app.undo()
    assert s["done"] == 0 and s["next"] == first
    app.label(first, "right", 1.0)
    # restart: a new app with the same name continues where it stopped
    again = LabelingApp(set_dir, labels_dir, "alice")
    assert again.state()["done"] == 1 and again.queue == app.queue


def test_app_rejects_images_outside_the_queue_and_bad_ids(label_set):
    app = LabelingApp(*label_set, "alice")
    with pytest.raises(ValueError):
        app.label("000000000000", "left", 1)
    assert app.image_path("../key.json") is None and app.image_path("zzzzzzzzzzzz") is None


def test_app_refuses_modified_or_missing_images(label_set):
    set_dir, labels_dir = label_set
    img = next((set_dir / "images").glob("*.png"))
    img.write_bytes(img.read_bytes() + b"x")
    with pytest.raises(ValueError, match="not labelling the same images"):
        LabelingApp(set_dir, labels_dir, "alice")
    LabelingApp(set_dir, labels_dir, "alice", check_images=False)  # explicit override works
    img.unlink()
    with pytest.raises(FileNotFoundError):
        LabelingApp(set_dir, labels_dir, "alice", check_images=False)


def test_app_rejects_bad_names(label_set):
    with pytest.raises(ValueError):
        LabelingApp(*label_set, "Alice")


# ---- over HTTP

@pytest.fixture
def http(label_set):
    app = LabelingApp(*label_set, "alice")
    server = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path, body=None):
        data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
        req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            return r.status, r.headers.get("Content-Type"), r.read()
    yield app, call
    server.shutdown()


def _status(call, path, body=None):
    try:
        return call(path, body)[0]
    except urllib.error.HTTPError as e:
        return e.code


def test_http_page_state_and_images(http):
    app, call = http
    code, ctype, body = call("/")
    assert code == 200 and "text/html" in ctype and b"Sundial labeling" in body
    code, _, body = call("/api/state")
    state = json.loads(body)
    assert state["total"] == 210 and state["labels"] == ["left", "right", "none", "unclear", "conflict"]
    code, ctype, img = call(f"/img/{state['next']}.png")
    assert code == 200 and ctype == "image/png" and img[:8] == b"\x89PNG\r\n\x1a\n"


def test_http_never_leaks_prompts_or_the_key(http):
    app, call = http
    state = json.loads(call("/api/state")[2])
    text = json.dumps(state)
    for leak in ("prompt", "direction", "split", "template", "sha256"):
        assert f'"{leak}"' not in text
    for path in ("/key.json", "/data/labelsets/demo/key.json", "/img/../key.json", "/img/%2e%2e/key.json",
                 "/set.json", "/img/abc.png", "/api/nothing"):
        assert _status(call, path) == 404, path


def test_http_label_saves_to_disk_and_undo(http):
    app, call = http
    nxt = json.loads(call("/api/state")[2])["next"]
    s = json.loads(call("/api/label", {"image_id": nxt, "label": "none", "sec": 3.2})[2])
    assert s["done"] == 1
    events, _ = read_events(app.log.path)
    assert events[-1]["image_id"] == nxt and events[-1]["label"] == "none" and events[-1]["sec"] == 3.2
    s = json.loads(call("/api/undo", {})[2])
    assert s["done"] == 0 and read_events(app.log.path)[0][-1]["type"] == "undo"


def test_http_rejects_bad_requests(http):
    app, call = http
    nxt = json.loads(call("/api/state")[2])["next"]
    assert _status(call, "/api/label", {"image_id": nxt, "label": "sideways"}) == 400
    assert _status(call, "/api/label", {"image_id": "000000000000", "label": "left"}) == 400
    assert _status(call, "/api/label", b"not json") == 400
    assert _status(call, "/api/label", b"x" * 20000) == 400
    assert read_events(app.log.path)[0] == []  # nothing was written


def test_full_session_over_http(http):
    app, call = http
    s = json.loads(call("/api/state")[2])
    while s["next"]:
        s = json.loads(call("/api/label", {"image_id": s["next"], "label": "left", "sec": 1})[2])
    assert s["done"] == 210 and s["next"] is None
    assert len(app.log.current()) == 210


# ---- adjudication mode

def test_adjudicate_mode(label_set, tmp_path):
    set_dir, labels_dir = label_set
    disputed = list(load_key(set_dir))[:2]
    todo = tmp_path / "to_adjudicate.json"
    todo.write_text(json.dumps([{"image_id": i, "labels": {"a": "left", "b": "right", "c": "none"}} for i in disputed]))
    app = LabelingApp(set_dir, labels_dir, None, "adjudicate", todo)
    s = app.state()
    assert s["mode"] == "adjudicate" and s["total"] == 2 and s["others"] == {"a": "left", "b": "right", "c": "none"}
    app.label(s["next"], "none", 30)
    assert (labels_dir / "adjudication.jsonl").exists() and app.state()["done"] == 1
    todo.write_text(json.dumps([{"image_id": "ffffffffffff", "labels": {}}]))
    with pytest.raises(ValueError):
        LabelingApp(set_dir, labels_dir, None, "adjudicate", todo)


def test_ui_has_every_label_key_and_endpoint():
    from sundial.labeling.server import UI
    html = UI.read_text()
    for needle in ("/api/state", "/api/label", "/api/undo", "ArrowLeft", "ArrowRight", 'n: "none"',
                   'u: "unclear"', 'c: "conflict"', "Saved", "prefers-color-scheme"):
        assert needle in html, needle
