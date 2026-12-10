"""Start the labeling app. Labels are saved after every click; stop with Ctrl+C at any time.

    python scripts/labeling/label.py --set val_sd35 --labeler yourname
    python scripts/labeling/label.py --set practice --labeler yourname
    python scripts/labeling/label.py --set val_sd35 --adjudicate          # after finalize, as a team

Your name must be lowercase (letters, digits, _ or -), and the SAME every session: it names your
label file, data/labels/<set>/<name>.jsonl, and decides your image order.
"""
from __future__ import annotations

import argparse
import sys
import threading
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sundial.labeling.server import LabelingApp, make_server  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="val_sd35")
    ap.add_argument("--labeler", help="your name, lowercase, same every session")
    ap.add_argument("--adjudicate", action="store_true", help="team review of disputed images")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--skip-image-check", action="store_true", help="skip the SHA-256 check (not recommended)")
    args = ap.parse_args()

    set_dir = Path("data/labelsets") / args.set
    if not (set_dir / "key.json").exists():
        sys.exit(f"{set_dir} has no key.json: build the set first (scripts/labeling/build_label_set.py)")
    try:
        if args.adjudicate:
            todo = Path("data/final") / args.set / "to_adjudicate.json"
            if not todo.exists():
                sys.exit("no to_adjudicate.json: run scripts/labeling/finalize_labels.py first")
            app = LabelingApp(set_dir, Path("data/labels") / args.set, None, "adjudicate", todo,
                              check_images=not args.skip_image_check)
        else:
            if not args.labeler:
                sys.exit("--labeler is required (your lowercase name)")
            app = LabelingApp(set_dir, Path("data/labels") / args.set, args.labeler,
                              check_images=not args.skip_image_check)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(str(e))

    server = make_server(app, "127.0.0.1", args.port)
    url = f"http://127.0.0.1:{args.port}/"
    st = app.state()
    print(f"Labeling {args.set} as {app.labeler}: {st['done']}/{st['total']} done. Open {url}  (Ctrl+C to stop)")
    print(f"Labels are saved to {app.log.path}")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        st = app.state()
        print(f"\nStopped. {st['done']}/{st['total']} labelled; everything is saved.")


if __name__ == "__main__":
    main()
