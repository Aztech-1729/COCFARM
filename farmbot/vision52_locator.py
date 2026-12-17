"""Secondary location checks for missing halls on a fresh village scan."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np


@lru_cache(maxsize=1)
def load():
    try:
        data = Path(__file__).with_name("assets").joinpath("locator7.json").read_bytes()
    except OSError:
        return None
    if (
        hashlib.sha256(data).hexdigest()
        != "42b1d830cfade5b7ba8e271a74469c3723fb234e17025a8063ce6da4d4874c59"
    ):
        return None
    d = json.loads(data)
    return (
        np.asarray(d["weights"], np.float32),
        d["bias"],
        np.asarray(d["aligned"], np.uint8),
        np.asarray(d["roof"], np.uint8),
        np.asarray(d["tiers"], np.uint8),
    )


def padding(frame):
    """Accept only substantial symmetric black bars around a landscape recording."""
    h, w = frame.shape[:2]
    if h < 320 or w < h or w > 1.6 * h or frame[0].any() or frame[-1].any():
        return 0
    rows = np.flatnonzero(frame[:, ::8].max((1, 2)))
    if not len(rows):
        return 0
    pad = int(rows[0])
    if pad < h * 0.06 or h - 1 - rows[-1] != pad or not 1.4 <= w / (h - 2 * pad) <= 2.4:
        return 0
    if frame[:pad].any() or frame[-pad:].any():
        return 0
    return pad


def feats(im, h):
    w = round(im.shape[1] * h / im.shape[0] / 4) * 4
    a = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    x = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    y = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag, ang = cv2.cartToPolar(x, y)
    z = np.int32(np.rint(ang * (6 / np.pi))) % 6
    hist = np.stack(
        [
            cv2.resize(mag * (z == k), (w // 4, h // 4), interpolation=cv2.INTER_AREA)
            for k in range(6)
        ],
        axis=2,
    )
    colors = cv2.resize(a, (w // 4, h // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    return np.concatenate(
        [hist / np.sqrt((hist**2).sum(2, keepdims=True) + 1600), (colors - 110) / 140], 2
    )


def score(f, kernel, b):
    return (
        sum(cv2.filter2D(f[:, :, j], -1, k, anchor=(0, 0)) for j, k in enumerate(kernel))[:-7, :-7]
        + b
    )


def refine(im, x, y, w, h, bank):
    H, W = im.shape[:2]
    size = round(2 * np.sqrt(w * W * h * H))
    roi = cv2.getRectSubPix(im, (size, size), (float(x * W), float(y * H)))
    best = []
    for width in (40, 48, 56, 64):
        a = cv2.resize(roi, (width, width), interpolation=cv2.INTER_AREA)
        for j, t in enumerate(bank):
            _, s, _, (u, v) = cv2.minMaxLoc(cv2.matchTemplate(a, t, cv2.TM_CCOEFF_NORMED))
            best.append(
                (
                    s,
                    x + (u + 12 - width / 2) * size / width / W,
                    y + (v + 12 - width / 2) * size / width / H,
                    24 * size / width / W,
                    24 * size / width / H,
                    j,
                )
            )
    return max(best)


def locate(frame, early, scout):
    params = load()
    H, W = frame.shape[:2]
    if params is None or H < 240 or not 1 <= W / H <= 2.6:
        return None
    kernel, bias, bank, roof, _ = params
    if early:
        thumb = cv2.resize(frame, (round(W * 240 / H), 240), interpolation=cv2.INTER_AREA)
        best = (-1,)
        for k in (38, 48, 60, 75):
            tpl = cv2.resize(roof, (k, k), interpolation=cv2.INTER_AREA)
            _, s, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(thumb, tpl, cv2.TM_CCOEFF_NORMED))
            if s > best[0]:
                best = (
                    s,
                    (x + k / 2) / thumb.shape[1],
                    (y + k / 2) / 240,
                    k / thumb.shape[1],
                    k / 240,
                )
        if best[0] < 0.78:
            return None
        s, x, y, w, h = best
        level = 1
    else:
        best = (-100,)
        for side in (264, 304, 344, 392) if scout else (304,):
            f = feats(frame, side)
            _, margin, _, (a, b) = cv2.minMaxLoc(score(f, kernel, bias))
            if margin > best[0]:
                best = (
                    margin,
                    (a + 4) / f.shape[1],
                    (b + 4) / f.shape[0],
                    8 / f.shape[1],
                    8 / f.shape[0],
                )
        if best[0] < 0.25:
            return None
        s, x, y, w, h, _ = refine(frame, *best[1:], bank)
        if s < 0.56:
            return None
        # Blend the gradient center with the aligned appearance estimate.
        x = (x + best[1]) * 0.5
        y = (y + best[2]) * 0.5 + 0.05 * h
        w = (w + best[3]) * 0.5
        h = (h + best[4]) * 0.5
        level = 19
    if not 0.06 < x < 0.94 or not 0.06 < y < 0.88:
        return None
    box = tuple(
        round(q) for q in ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H)
    )
    if not (0 <= box[0] < box[2] < W and 0 <= box[1] < box[3] < H):
        return None
    return level, s, box


def read_tier(frame, box):
    params = load()
    if params is None:
        return None
    tiers = params[-1]
    x, y, u, v = box
    if min(u - x, v - y) < 25:
        return None
    side = round((u - x + v - y) * 0.65)
    crop = cv2.getRectSubPix(frame, (side, side), ((x + u) * 0.5, (y + v) * 0.5))
    scores = [-1.0, -1.0]
    for scale in (80, 92, 104, 116, 128, 140, min(150, max(76, side))):
        a = cv2.resize(crop, (scale, scale), interpolation=cv2.INTER_LINEAR)
        for j, t in enumerate(tiers):
            scores[j] = max(
                scores[j], cv2.minMaxLoc(cv2.matchTemplate(a, t, cv2.TM_CCOEFF_NORMED))[1]
            )
    if max(scores) < 0.87 or abs(scores[0] - scores[1]) < 0.018:
        return None
    return 5 + int(scores[1] > scores[0])
