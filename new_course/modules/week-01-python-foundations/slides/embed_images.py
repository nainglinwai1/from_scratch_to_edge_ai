#!/usr/bin/env python3
"""Inline local images in the exported Marp HTML decks as data URIs.

Marp CLI's HTML conversion leaves ``<img src="...">`` paths relative to the
Marp Markdown source. Because the HTML exports live in ``export/`` (one level
below the Markdown), those relative paths would not resolve in a browser and
the decks would no longer be portable. This script resolves each local image
against this directory (``slides/``), base64-encodes it, and rewrites the
``src`` to a ``data:`` URI. It is idempotent and skips remote/data URIs.

Usage (from slides/):
    python3 embed_images.py export/session-1.html export/session-2.html
"""

from __future__ import annotations

import base64
import mimetypes
import re
import sys
from pathlib import Path

IMG_SRC_RE = re.compile(r'(<img\b[^>]*?\bsrc=")([^"]+)(")', re.IGNORECASE)


def embed_images(html_path: Path, base_dir: Path) -> int:
    """Rewrite local <img src> values in *html_path* to data URIs.

    Returns the number of newly embedded images. Missing files are reported
    and left untouched so the export can still be inspected.
    """
    html = html_path.read_text(encoding="utf-8")
    embedded = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal embedded
        prefix, src, suffix = match.groups()
        if src.startswith(("data:", "http://", "https://", "//")):
            return match.group(0)
        image_path = (base_dir / src).resolve()
        if not image_path.is_file():
            print(f"WARN: {html_path}: missing image {src!r} -> {image_path}", file=sys.stderr)
            return match.group(0)
        mime = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        embedded += 1
        return f"{prefix}data:{mime};base64,{encoded}{suffix}"

    updated = IMG_SRC_RE.sub(replace, html)
    html_path.write_text(updated, encoding="utf-8")
    return embedded


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    base_dir = Path(__file__).resolve().parent
    for arg in argv:
        path = Path(arg)
        if not path.is_file():
            print(f"ERROR: {path} not found", file=sys.stderr)
            return 1
        count = embed_images(path, base_dir)
        print(f"{path}: embedded {count} image(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
