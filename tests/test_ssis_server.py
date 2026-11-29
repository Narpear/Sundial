"""The local SSIS server and the training-side client, with a fake detector (no GPU, no SSIS install)."""
import threading

import pytest

from sundial.verifier.ssis_server import serve


def _start(detect_batch):
    server = serve(detect_batch, 0)   # port 0: any free port
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_round_trip_keeps_order_and_bytes():
    seen = []

    def fake(pngs):
        seen.extend(pngs)
        return [{"hw": [len(b), 1], "pairs": [], "mirror_pairs": []} for b in pngs]

    server, url = _start(fake)
    try:
        pytest.importorskip("PIL")
        from sundial.train.reward_fn import LocalSSIS
        out = LocalSSIS(url).detect.remote([b"a", b"bbb", b""])
        assert [r["hw"][0] for r in out] == [1, 3, 0]
        assert seen == [b"a", b"bbb", b""]
    finally:
        server.shutdown()


def test_server_errors_reach_training():
    def broken(pngs):
        raise ValueError("bad image")

    server, url = _start(broken)
    try:
        pytest.importorskip("PIL")
        from sundial.train.reward_fn import LocalSSIS
        with pytest.raises(RuntimeError, match="bad image"):
            LocalSSIS(url).detect.remote([b"x"])
    finally:
        server.shutdown()


def test_health():
    import json
    import urllib.request
    server, url = _start(lambda p: [])
    try:
        assert json.loads(urllib.request.urlopen(url + "/health").read()) == {"ok": True}
    finally:
        server.shutdown()
