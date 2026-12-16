"""Readable labels for saved and manual inspections, outside the battle loop."""

from __future__ import annotations

import json
from functools import lru_cache

import cv2

from farmbot.vision52 import CONFIG, LABELS

_FONT = cv2.FONT_HERSHEY_DUPLEX
_SCALE = 0.59
_HEIGHT = 24
_GAP = 4
_HALL = {"townhall", "th13"}
_DEFENSE = {
    "ad",
    "airsweeper",
    "inferno",
    "eagle",
    "scattershot",
    "xbow",
    "cannon",
    "monolith",
    "wizztower",
    "archertower",
    "bombtower",
    "mortar",
    "firespitter",
    "hidden_tesla",
}


@lru_cache(maxsize=1)
def _names():
    return tuple(json.loads(CONFIG.read_text(encoding="utf-8"))["classes"])


def building_name(d):
    """Keep the fine class, even when several buildings share one tactical role."""
    k = d.source_id
    if d.label in _HALL:
        name = "Town Hall"
    elif k is not None and 0 <= k < len(LABELS) and LABELS[k] == d.label:
        name = _names()[k]
    else:
        name = {
            "ad": "Air Defense",
            "airsweeper": "Air Sweeper",
            "clancastle": "Clan Castle",
            "wizztower": "Wizard Tower",
            "archertower": "Archer Tower",
            "xbow": "X-Bow",
            "bombtower": "Bomb Tower",
            "canon": "Cannon",
        }.get(d.label, d.label.replace("_", " ").title())
    return f"{name} L{d.level}" if d.level and d.label in _HALL | {"ad"} else name


def _color(d):
    if d.label in _HALL:
        return (53, 209, 255)
    if d.label == "ad":
        return (58, 154, 255)
    if d.label in _DEFENSE:
        return (255, 212, 64)
    return (157, 230, 116)


def _arrange(boxes, width, height):
    """Allocate one free interval per caption, preferring the top of its box."""
    pitch = _HEIGHT + _GAP
    bands = [[(3, width - 3)] for _ in range((height - 3) // (_HEIGHT + _GAP))]
    placed = {}
    # Preserve the center of each detection when placing nearby captions.
    for x, y, u, b, _label in boxes:
        cx, cy = (x + u) // 2, (y + b) // 2
        for row in range(max(0, (cy - 8) // pitch), min(len(bands), (cy + 8) // pitch + 1)):
            bands[row] = [
                part
                for lo, hi in bands[row]
                for part in ((lo, min(hi, cx - 7)), (max(lo, cx + 7), hi))
                if part[1] > part[0]
            ]
    for idx, (x, y, u, b, label) in enumerate(boxes):
        need = cv2.getTextSize(label, _FONT, _SCALE, 1)[0][0] + 16
        mid = (x + u) // 2
        best = None
        for row, slots in enumerate(bands):
            top = 3 + row * (_HEIGHT + _GAP)
            dy = min(abs(top + _HEIGHT - y), abs(top - b) + 6)
            if best and dy * dy > best[0]:
                continue
            for j, (lo, hi) in enumerate(slots):
                if hi - lo < need:
                    continue
                left = max(lo, min(mid - need // 2, hi - need))
                cost = dy * dy + (left + need // 2 - mid) ** 2
                if best is None or cost < best[0]:
                    best = (cost, row, j, left, top)
        if best is None:
            return None
        _, row, j, left, top = best
        right = left + need
        lo, hi = bands[row][j]
        bands[row][j : j + 1] = [(lo, left - _GAP), (right + _GAP, hi)]
        placed[idx] = (left, top, right, top + _HEIGHT)
    return placed


def render_buildings(frame, scan):
    """Return a labeled inspection image plus positions for interactive viewers."""
    h, w = frame.shape[:2]
    if (w, h) != scan.image_size:
        raise ValueError("Draw the detections on the frame used for the scan")
    ds = sorted(scan.detections, key=lambda d: (d.label not in _HALL, -d.confidence))
    if not ds:
        return frame.copy(), []
    scale = min(2800 / max(w, h), 2000 / min(w, h))
    for _ in range(4):
        width, height = round(w * scale), round(h * scale)
        boxes = [
            (*[round(c * scale) for c in d.box], f"{building_name(d)}  {d.confidence:.0%}")
            for d in ds
        ]
        plates = _arrange(boxes, width, height)
        if plates is not None:
            break
        scale *= 1.2
    else:
        raise ValueError("Too many detections for a readable overlay")
    out = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
    records = []
    for i, d in enumerate(ds):
        x, y, u, b, label = boxes[i]
        left, t, r, v = plates[i]
        color = _color(d)
        cv2.rectangle(out, (x, y), (u, b), color, 3, cv2.LINE_AA)
        ax = max(left, min(r, (x + u) // 2))
        ay = max(t, min(v, (y + b) // 2))
        start = (max(x, min(ax, u)), max(y, min(ay, b)))
        cv2.line(out, start, (ax, ay), (24, 25, 26), 4, cv2.LINE_AA)
        cv2.line(out, start, (ax, ay), color, 2, cv2.LINE_AA)
        records.append(
            dict(
                name=building_name(d),
                score=round(d.confidence, 5),
                box=list(d.box),
                region=[x, y, u, b],
                caption=[left, t, r, v],
            )
        )
    for i, d in enumerate(ds):
        left, t, r, v = plates[i]
        color = _color(d)
        cv2.rectangle(out, (left, t), (r, v), (28, 23, 18), -1)
        cv2.rectangle(out, (left, t), (left + 3, v), color, -1)
        cv2.putText(
            out, boxes[i][-1], (left + 9, t + 18), _FONT, _SCALE, (255, 255, 255), 1, cv2.LINE_AA
        )
    return out, records
