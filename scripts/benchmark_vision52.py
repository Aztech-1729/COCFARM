"""Run against game-only captures. No emulator access or input events."""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from farmbot import tactical_vision as tv, vision52
from farmbot.config import Config
from farmbot.game import normalize
from farmbot.vision52 import DML


def run(folder, repeat, require_dml, legacy):
    frames = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in (".png", ".webp", ".jpg", ".jpeg"):
            im = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)
            if im is None:
                raise ValueError(f"Cannot read {path.name}")
            frames.append((path.name, normalize(im)))
    if not frames or repeat < 1:
        raise ValueError("Provide game-only images and a positive repeat count")
    if require_dml and DML not in ort.get_available_providers():
        raise RuntimeError("DirectML is unavailable. Check the Windows runtime installation.")
    exclude = tv.visible_regions(Config().zone.exclude)
    detector = vision52._get()
    if detector is None:
        raise RuntimeError("Vision unavailable")
    result = dict(
        overrides=detector.overrides,
        sha256=detector.digests,
        system=platform.platform(),
        runtime=ort.__version__,
        providers=ort.get_available_providers(),
        frames=len(frames),
        repeat=repeat,
        scans={},
    )
    modes = {"live": {}, "scout": {"scout": True}}
    if legacy:
        modes["v3"] = {"model_path": tv.default_model_path()}
    for mode, opts in modes.items():
        samples, details = [], {}
        for n in range(repeat + 1):
            for name, frame in frames:
                before = time.perf_counter()
                scan = tv.scan_base(frame, exclude, **opts)
                ms = (time.perf_counter() - before) * 1000
                if scan is None or (mode != "v3" and scan.model_name != "v5_640"):
                    raise RuntimeError(f"Requested {mode} scanner unavailable on {name}")
                if require_dml and mode != "v3" and scan.provider != DML:
                    raise RuntimeError("Unexpected CPU fallback")
                if n:
                    samples.append(ms)
                details[name] = scan.to_dict()
        result["scans"][mode] = dict(
            samples=len(samples),
            p50_ms=round(float(np.median(samples)), 2),
            p95_ms=round(float(np.percentile(samples, 95)), 2),
            last_scan=details,
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--require-dml", action="store_true")
    parser.add_argument("--require-r8", action="store_true", help="Fail on a missing or rejected R8 reader pair")
    parser.add_argument("--legacy", action="store_true", help="Also time an installed V3 model")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.environ["COCFARM_TACTICAL_MODEL"] = "v52"
    cv2.setNumThreads(1)
    report = run(args.folder, args.repeat, args.require_dml, args.legacy)
    if args.require_r8 and not {"detail_r8.onnx", "hall_r8.onnx"} <= set(report["overrides"]):
        parser.error("R8 readers are not both active. Check export compatibility and the R8 directory.")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        for name, row in report["scans"].items():
            print(name, row["samples"], "scans, p50", row["p50_ms"], "ms, p95", row["p95_ms"], "ms")
    else:
        print(json.dumps(report, indent=2))
