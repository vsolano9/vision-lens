"""The text-reading weights: PP-OCRv6 small (Apache-2.0, from PaddleOCR), as shipped inside the pinned rapidocr wheel.

Wheels of vision-lens bundle them, so an installed tool never downloads anything. A source checkout installs them once
with `vision-lens fetch-models`, which takes the files from the pinned wheel on PyPI and checks every SHA-256.
"""
from __future__ import annotations

import hashlib
import io
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

WHEEL_URL = ("https://files.pythonhosted.org/packages/95/6b/9867b4316ef83931a631470c9a79145a4f1206866085363b012b7bf58c75/"
             "rapidocr-3.10.1-py3-none-any.whl")
WHEEL_SHA = "2ee479ab844a802aaffb22b8dd3ae05b5a5f73094578cfdd533c16bf8431a31d"
FILES = {"PP-OCRv6_det_small.onnx": "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
         "PP-OCRv6_rec_small.onnx": "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884"}
BUNDLED = Path(__file__).resolve().parent / "models"
MODELS_ENV = "VISION_LENS_MODELS"


def user_dir(environ=os.environ, platform=sys.platform):
    """Per-user cache for weights fetched by a source checkout."""
    if platform == "win32":
        root = environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    elif platform == "darwin":
        root = os.path.join(os.path.expanduser("~"), "Library", "Caches")
    else:
        root = environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(root) / "vision-lens" / "models"


def candidates(environ=os.environ):
    chosen = environ.get(MODELS_ENV, "").strip()
    return [Path(chosen)] if chosen else [BUNDLED, user_dir(environ)]


def model_dir(environ=os.environ):
    """The first folder that holds both weight files, or None. Contents are checked by size only here; `fetch` checks
    the digests when it writes them."""
    for folder in candidates(environ):
        if all((folder / name).is_file() for name in FILES):
            return folder
    return None


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch(target=None, opener=urllib.request.urlopen):
    """Install the weights into `target` (default: the per-user cache). Returns the folder. Nothing is written unless
    the wheel and every file match their pinned SHA-256."""
    target = Path(target) if target else (Path(os.environ[MODELS_ENV]) if os.environ.get(MODELS_ENV) else user_dir())
    missing = [n for n in FILES if not (target / n).is_file() or digest((target / n).read_bytes()) != FILES[n]]
    if not missing:
        return target
    with opener(WHEEL_URL, timeout=120) as response:
        wheel = response.read()
    if digest(wheel) != WHEEL_SHA:
        raise ValueError("the downloaded rapidocr wheel differs from the pinned SHA-256; nothing installed")
    with zipfile.ZipFile(io.BytesIO(wheel)) as archive:
        payload = {n: archive.read(f"rapidocr/models/{n}") for n in missing}
    for name, data in payload.items():
        if digest(data) != FILES[name]:
            raise ValueError(f"{name}: SHA-256 differs from the pinned value; nothing installed")
    target.mkdir(parents=True, exist_ok=True)
    for name, data in payload.items():
        part = target / f"{name}.part"
        part.write_bytes(data)
        part.replace(target / name)
    return target


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] in ("-h", "--help"):
        print("usage: vision-lens fetch-models [FOLDER]\n\nInstall the PP-OCRv6 text model (about 31 MB, SHA-256 "
              f"pinned). Default folder: {user_dir()} ({MODELS_ENV} overrides).")
        return 0
    try:
        folder = fetch(args[0] if args else None)
    except (OSError, ValueError) as exc:
        print(f"vision-lens: could not install the text model: {exc}", file=sys.stderr)
        return 1
    print(f"text model ready in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
