"""Reproduce the additional dataset checks and list unmatched boxes for review.

Use raw English COD boxes and Layout YOLO11 archives. This never changes labels.
"""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from farmbot import tactical_vision as tv
from farmbot import vision52 as v


def _cod(archive, names):
    grouped = defaultdict(list)
    for r in csv.DictReader(io.StringIO(archive.read("annotations.csv").decode())):
        if r["file"].startswith(("valid/", "test/")):
            grouped[r["file"]].append(r)
    for key, rows in sorted(grouped.items()):
        raw = archive.read(key)
        if hashlib.sha256(raw).hexdigest() != rows[0]["sha256"]:
            raise ValueError("Image digest mismatch")
        boxes = [
            (names.index(r["english"]), *[float(r[k]) for k in ("cx", "cy", "width", "height")])
            for r in rows
        ]
        yield key, raw, boxes


def _layout(archive, names):
    layout_names = archive.read("data.yaml").decode().split("names:", 1)[1].splitlines()
    if [s[2:] for s in layout_names if s.startswith("- ")] != names[:47]:
        raise ValueError("Expected the English Layout 47 class order")
    for key in sorted(archive.namelist()):
        if not key.startswith(("valid/images/", "test/images/")) or not key.endswith(".jpg"):
            continue
        lines = (
            archive.read(key.replace("/images/", "/labels/")[:-4] + ".txt").decode().splitlines()
        )
        boxes = [(int(t[0]), *map(float, t[1:])) for t in map(str.split, lines) if t]
        yield key, archive.read(key), boxes


def match(boxes, dets, names, size, eligible):
    """Class-specific matching with one prediction per annotation and no label edits."""
    gt = defaultdict(list)
    w, h = size
    for k, x, y, a, b in boxes:
        gt[k].append(((x - a / 2) * w, (y - b / 2) * h, (x + a / 2) * w, (y + b / 2) * h))
    counts = Counter(tp=0, fp=0, fn=len(boxes))
    errors = []
    for d in sorted(dets, key=lambda d: -d.confidence):
        k = d.source_id
        if k not in eligible:
            continue
        overlap, idx = max(
            ((tv._box_iou(d.box, box), i) for i, box in enumerate(gt[k])), default=(0, -1)
        )
        if overlap >= 0.5:
            counts.update(tp=1, fn=-1)
            gt[k].pop(idx)
        else:
            counts.update(fp=1)
            errors.append(
                dict(
                    label=names[k],
                    score=round(d.confidence, 5),
                    box=d.box,
                    best_remaining_iou=round(overlap, 4),
                )
            )
    return counts, errors


def audit(cod, layout):
    model = v._get()
    names = model.settings["classes"]
    totals = defaultdict(Counter)
    errors = []
    for source, path, read in (("COD", cod, _cod), ("Layout", layout, _layout)):
        with zipfile.ZipFile(path) as archive:
            for key, raw, boxes in read(archive, names):
                im = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
                if im is None:
                    raise ValueError(f"Cannot decode {key}")
                split = source + "/" + key.split("/")[0]
                if source == "COD" and np.mean(im.min(axis=2) > 235) > 0.5:
                    split += "/sheets"
                scan = v.scan(im, [], False, None, tv.default_model_path(), False)
                if scan is None:
                    raise RuntimeError("V5.2 unavailable")
                eligible = {b[0] for b in boxes}
                counts, extra = match(boxes, scan.detections, names, scan.image_size, eligible)
                totals[split].update(counts)
                totals[split].update(images=1)
                if extra:
                    errors.append(dict(source=source, file=key, unmatched=extra))
                if source == "Layout":
                    # Dense dataset. Report the stricter score across all 47 labels too.
                    counts, _ = match(
                        boxes, scan.detections, names, scan.image_size, set(range(47))
                    )
                    totals[split + "/all47"].update(counts)
                    totals[split + "/all47"].update(images=1)
    return dict(
        scope="Single view. IoU 0.5. Per-image annotated classes unless marked all47. No scout history or HUD masks.",
        provider=model.provider,
        totals=totals,
        unmatched_in_annotated_classes=errors,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cod", type=Path)
    parser.add_argument("layout", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(audit(args.cod, args.layout), indent=2))
