"""Compare raw V5.2 and tactical filters using the English COD Boxes test subset."""

import csv
import hashlib
import io
import json
import sys
import zipfile
from collections import defaultdict

import cv2
import numpy as np

from farmbot import tactical_vision as tv
from farmbot import vision52 as v


def score(rows, names, data, width, height):
    remaining = defaultdict(list)
    for row in rows:
        x, y, a, b = map(float, [row[k] for k in ("cx", "cy", "width", "height")])
        remaining[row["english"]].append(
            (
                (x - a / 2) * width,
                (y - b / 2) * height,
                (x + a / 2) * width,
                (y + b / 2) * height,
                row["level"],
            )
        )
    result = {
        name: dict(tp=0, fp=0, fn=len(boxes), correct_level=0, wrong_level=0, unknown_level=0)
        for name, boxes in remaining.items()
    }
    for d in sorted(data, key=lambda d: -d.confidence):
        name = "Town Hall" if d.source_id is None else names[d.source_id]
        if name not in remaining:
            continue  # Only explicitly annotated categories on this frame are scored.
        boxes = remaining[name]
        overlap, idx = max(
            ((tv._box_iou(d.box, box), i) for i, box in enumerate(boxes)), default=(0, -1)
        )
        r = result[name]
        if overlap < 0.5:
            r["fp"] += 1
            continue
        r["tp"] += 1
        r["fn"] -= 1
        level = boxes.pop(idx)[4]
        if level:
            key = (
                "unknown_level"
                if d.level is None
                else ("correct_level" if str(d.level) == level else "wrong_level")
            )
            r[key] += 1
    return result


def evaluate(dataset):
    model = v._get()
    names = model.settings["classes"]
    totals = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    groups = defaultdict(list)
    sheets = []
    with zipfile.ZipFile(dataset) as z:
        for row in csv.DictReader(io.StringIO(z.read("annotations.csv").decode())):
            if row["file"].startswith("test/"):
                groups[row["file"]].append(row)
        if len(groups) != 47:
            raise ValueError("Expected 47 labeled COD test frames")
        for key, rows in sorted(groups.items()):
            buf = z.read(key)
            if hashlib.sha256(buf).hexdigest() != rows[0]["sha256"]:
                raise ValueError("Image digest mismatch")
            frame = cv2.imdecode(np.frombuffer(buf, np.uint8), 1)
            h, w = frame.shape[:2]
            # This split mixes village screenshots and white-background sprite sheets.
            sheet = np.mean(frame.min(axis=2) > 235) > 0.5
            if sheet:
                sheets.append(key)
            for scout in (True, False):
                mode = "scout" if scout else "live"
                raw = model.levels(frame, model.detect(frame, [], scout))
                scan = v.scan(frame, [], scout, None, tv.default_model_path(), False)
                if not scan or scan.model_name != "v5_640":
                    raise RuntimeError("V5.2 unavailable")
                for suffix, data in (("_raw", raw), ("_filtered", scan.detections)):
                    for label, metrics in score(rows, names, data, w, h).items():
                        for field, value in metrics.items():
                            split = "sheets" if sheet else "villages"
                            for bucket in (label, "all", split, split + "/" + label):
                                totals[mode + suffix][bucket][field] += value
    return dict(
        frames=len(groups),
        sheets=sheets,
        provider=model.provider,
        v3_available=tv.default_model_path().is_file(),
        scope="IoU >= 0.5, annotated classes per image, no HUD masks, no previous level",
        results=totals,
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    print(json.dumps(evaluate(sys.argv[1]), indent=2))
