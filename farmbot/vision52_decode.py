"""V5.2 stride-8 decoding and four-view scout fusion in detector coordinates."""

import cv2
import numpy as np


def predictions(
    raw,
    cutoff=0.04,
    adjust=0.0,
    merging=False,
    limit=300,
    width=640,
    height=480,
    support=0.0,
):
    p = raw[0].T
    ids = p[:, 4:].argmax(1)
    score = p[np.arange(len(p)), 4 + ids]
    valid = score >= cutoff
    p = p[valid]
    ids = ids[valid]
    score = score[valid]
    if not len(p):
        return []
    if adjust:
        # Offset from the cell center is measured before suppressing neighbors.
        ys, xs = np.divmod(np.flatnonzero(valid), width // 8)
        dist = ((xs * 8 + 4 - p[:, 0]) ** 2 + (ys * 8 + 4 - p[:, 1]) ** 2) / 64
        score = score * np.exp(-adjust * dist)
    boxes = np.column_stack([p[:, :2] - p[:, 2:4] / 2, p[:, 2:4]])
    keep = list(cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), cutoff, 0.40))[:limit]
    if not keep:
        return []
    xyxy = boxes.copy()
    xyxy[:, 2:] += boxes[:, :2]
    xyxy = np.clip(xyxy, 0, [width, height, width, height])
    if merging or support:
        # Average duplicate localizations using the same class and overlapping boxes.
        a = xyxy[keep, None, :]
        b = xyxy[None]
        over = np.maximum(
            0,
            np.minimum(a[:, :, 2:], b[:, :, 2:]) - np.maximum(a[:, :, :2], b[:, :, :2]),
        ).prod(2)
        area = (xyxy[:, 2:] - xyxy[:, :2]).prod(1)
        agree = (over > 0.5 * (area[keep, None] + area[None] - over)) & (
            ids[keep, None] == ids[None]
        )
        weights = agree * (score[None] ** 2)
        merged = weights @ xyxy / np.maximum(weights.sum(1, keepdims=True), 1e-12)
        if support:
            votes = agree @ score
            score[keep] = score[keep] * (1 - support + support * np.minimum(votes / 2.0, 1))
        if merging:
            xyxy[keep] = np.where(weights.sum(1, keepdims=True) > 0, merged, xyxy[keep])
    return sorted(
        [(int(ids[i]), float(score[i]), xyxy[i].tolist()) for i in keep if score[i] >= cutoff],
        key=lambda p: -p[1],
    )


VIEWS = ((1.0, 0, 0), (1.0, 4, 4), (1.12, -2, 2), (0.91, 2, -2))


def views(model, image):
    w, h = model.width, model.height
    for scale, x, y in VIEWS:
        if scale == 1 and x == 0:
            yield model.unpack(model.forward(image))
            continue
        dx = (1 - scale) * w / 2 + x
        dy = (1 - scale) * h / 2 + y
        # One resample from the game image. Match OpenCV half-pixel resize alignment.
        ax = w / image.shape[1] * scale
        ay = h / image.shape[0] * scale
        matrix = np.float32([[ax, 0, dx + (ax - 1) / 2], [0, ay, dy + (ay - 1) / 2]])
        sample = cv2.warpAffine(image, matrix, (w, h), borderValue=(114, 114, 114))
        out = []
        for k, s, (left, t, r, b) in model.unpack(model.forward(sample)):
            left, r = max(0, (left - dx) / scale), min(w, (r - dx) / scale)
            t, b = max(0, (t - dy) / scale), min(h, (b - dy) / scale)
            if r > left and b > t:
                out.append((k, s, [left, t, r, b]))
        yield out


def fuse(batches):
    rows = [(i, k, s, *box) for i, batch in enumerate(batches) for k, s, box in batch]
    if not rows:
        return []
    m = np.array(rows, dtype=np.float32)
    # Vote once per view. Spatial suppression also resolves incompatible class calls.
    order = np.argsort(-m[:, 2], kind="stable")
    v = m[order, 0].astype(int)
    k = m[order, 1].astype(int)
    scores = m[order, 2]
    xyxy = m[order, 3:]
    areas = (xyxy[:, 2:] - xyxy[:, :2]).prod(1)
    # Score all candidates against their best match per view before suppressing.
    strength = np.zeros(len(rows), np.float32)
    boxes = np.zeros_like(xyxy)
    sums = np.zeros(len(rows), np.float32)
    for i in range(len(batches)):
        idx = np.where(v == i)[0]
        if not len(idx):
            continue
        ref = xyxy[idx]
        inter = np.maximum(
            0,
            np.minimum(xyxy[:, None, 2:], ref[None, :, 2:])
            - np.maximum(xyxy[:, None, :2], ref[None, :, :2]),
        )
        both = inter[:, :, 0] * inter[:, :, 1]
        ok = (both > 0.30 * (areas[:, None] + areas[idx][None])) & (k[:, None] == k[idx][None])
        j = idx[ok.argmax(1)]
        z = scores[j] * ok.any(1)
        strength += z
        sums += z * z
        boxes += xyxy[j] * ((z * z)[:, None])
    boxes /= np.maximum(sums[:, None], 1.0e-9)
    strength = 0.36 * scores + 0.64 * strength / len(batches)
    xywh = boxes.copy()
    xywh[:, 2:] -= xywh[:, :2]
    keep = cv2.dnn.NMSBoxes(xywh.tolist(), strength.tolist(), 0.12, 0.4)
    return [(int(k[j]), float(strength[j]), boxes[j].tolist()) for j in keep][:300]
