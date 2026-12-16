"""Export labeled production scans for a game screenshot or a directory of frames."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

from farmbot import tactical_vision as tv
from farmbot.config import Config
from farmbot.game import normalize
from farmbot.vision52 import DML
from farmbot.vision52_overlay import render_buildings


def export(frame, scan, title, output=None):
    canvas, rows = render_buildings(frame, scan)
    if output:
        cv2.imencode(".png", canvas)[1].tofile(str(output))
    encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 94])[1]
    return dict(
        title=title,
        provider=scan.provider,
        fallback=scan.townhall_fallback,
        items=rows,
        w=canvas.shape[1],
        h=canvas.shape[0],
        original=base64.b64encode(
            cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
        ).decode("ascii"),
        src=base64.b64encode(encoded).decode("ascii"),
    )


def viewer(pages, destination):
    if not pages:
        raise ValueError("No screenshots to inspect")
    template = Path(__file__).with_name("vision52_viewer.html").read_text(encoding="utf-8")
    destination.write_text(
        template.replace("__SCANS__", json.dumps(pages).replace("<", "\\u003c")), encoding="utf-8"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--out", type=Path, default=Path("screens/buildings"))
    p.add_argument("--mode", choices=("live", "scout", "both"), default="scout")
    p.add_argument(
        "--normalize",
        action="store_true",
        help="Use the game's normalized size instead of native pixels",
    )
    p.add_argument("--require-dml", action="store_true")
    args = p.parse_args()
    files = [args.input] if args.input.is_file() else sorted(args.input.iterdir())
    args.out.mkdir(parents=True, exist_ok=True)
    ex = tv.visible_regions(Config().zone.exclude)
    pages = []
    for path in files:
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)
        if frame is None:
            raise ValueError(f"Unreadable image {path}")
        if args.normalize:
            frame = normalize(frame)
        for mode in ("scout", "live") if args.mode == "both" else (args.mode,):
            scan = tv.scan_base(frame, ex, scout=mode == "scout")
            if scan is None or scan.model_name != "v5_640":
                raise RuntimeError(f"Production V5.2 unavailable on {path}")
            if args.require_dml and scan.provider != DML:
                raise RuntimeError(f"DirectML unavailable on {path}")
            title = f"{path.name} / {mode} {scan.views}x"
            print(title, len(scan.detections), scan.provider)
            pages.append(export(frame, scan, title, args.out / f"{path.name}-{mode}.png"))
    viewer(pages, args.out / "index.html")


if __name__ == "__main__":
    main()
