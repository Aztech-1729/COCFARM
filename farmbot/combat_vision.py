"""Fine-grained combat vision on top of ONNX boxes:
- Air Sweeper nozzle direction cone estimation
- Single- vs Multi-target Inferno classification
- Live combat hazard detection (locked Inferno/Monolith beams, active TH poison/giga lightning)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

from farmbot import lootspots
from farmbot.geometry import Point, scaled

if TYPE_CHECKING:
    from farmbot.tactical_vision import DefenseScan


@dataclass(frozen=True)
class SweeperOrientation:
    center: Point
    direction: tuple[float, float]  # unit vector pointing where air blast blows
    angle_deg: float
    confidence: float


def analyze_sweeper_orientations(
    screen: np.ndarray | None,
    scan: DefenseScan | None,
    center: Point | None = None,
) -> tuple[SweeperOrientation, ...]:
    """Estimate each detected Air Sweeper's blowing direction `(ux, uy)` from its nozzle crop."""
    if screen is None or getattr(screen, "size", 0) == 0 or scan is None or not scan.detections:
        return ()
    h, w = screen.shape[:2]
    sweepers = scan.of("airsweeper")
    if not sweepers:
        return ()

    out: list[SweeperOrientation] = []
    hsv_full = cv2.cvtColor(screen, cv2.COLOR_BGR2HSV)
    base_mid = center or (w // 2, h // 2)
    for det in sweepers:
        x1, y1, x2, y2 = det.box
        pad_x = max(6, round((x2 - x1) * 0.25))
        pad_y = max(6, round((y2 - y1) * 0.25))
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        crop_hsv = hsv_full[cy1:cy2, cx1:cx2]
        if crop_hsv.size == 0 or min(crop_hsv.shape[:2]) < 8:
            continue

        # Nozzle rim is typically bright low-saturation white/steel or bright cyan/gold highlight offset from mount.
        v_chan = crop_hsv[:, :, 2].astype(np.float32)
        s_chan = crop_hsv[:, :, 1].astype(np.float32)
        nozzle_weight = np.maximum(0.0, (v_chan - 165.0)) * np.where(s_chan < 120.0, 1.4, 0.7)
        # Body mount / green-dark pedestal acts as center of mass opposite nozzle.
        body_weight = np.where((v_chan >= 45.0) & (v_chan <= 155.0), 1.0, 0.1)

        yy, xx = np.mgrid[0 : crop_hsv.shape[0], 0 : crop_hsv.shape[1]].astype(np.float32)
        nsum = float(np.sum(nozzle_weight))
        bsum = float(np.sum(body_weight))
        if nsum < 250.0 or bsum < 10.0:
            # Weak contrast fallback: point outward from base center (standard Sweeper posture).
            vx, vy = det.center[0] - base_mid[0], det.center[1] - base_mid[1]
            mag = math.hypot(vx, vy) or 1.0
            ux, uy = vx / mag, vy / mag
            out.append(SweeperOrientation(det.center, (ux, uy), round(math.degrees(math.atan2(uy, ux)), 1), 0.25))
            continue

        nx = float(np.sum(xx * nozzle_weight)) / nsum
        ny = float(np.sum(yy * nozzle_weight)) / nsum
        bx = float(np.sum(xx * body_weight)) / bsum
        by = float(np.sum(yy * body_weight)) / bsum
        vx, vy = nx - bx, ny - by
        mag = math.hypot(vx, vy)
        if mag < 1.5:
            vx, vy = det.center[0] - base_mid[0], det.center[1] - base_mid[1]
            mag = math.hypot(vx, vy) or 1.0
            conf = 0.25
        else:
            conf = min(0.95, 0.40 + mag / max(float(max(x2 - x1, y2 - y1)), 12.0))
        ux, uy = vx / mag, vy / mag
        out.append(
            SweeperOrientation(det.center, (ux, uy), round(math.degrees(math.atan2(uy, ux)), 1), round(conf, 2))
        )
    return tuple(out)


def classify_inferno_modes(
    screen: np.ndarray | None,
    scan: DefenseScan | None,
) -> dict[Point, str]:
    """Classify each Inferno Tower crop as ``'single'`` or ``'multi'`` using crown glow spread."""
    if screen is None or getattr(screen, "size", 0) == 0 or scan is None or not scan.detections:
        return {}
    infernos = scan.of("inferno")
    if not infernos:
        return {}
    h, w = screen.shape[:2]
    hsv_full = cv2.cvtColor(screen, cv2.COLOR_BGR2HSV)
    modes: dict[Point, str] = {}
    for det in infernos:
        x1, y1, x2, y2 = det.box
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        # Top half holds either one concentrated bright core (single) or wider split triple heads (multi).
        cy2 = min(h, y1 + max(6, round(bh * 0.62)))
        cx1, cy1, cx2 = max(0, x1), max(0, y1), min(w, x2)
        top_hsv = hsv_full[cy1:cy2, cx1:cx2]
        if top_hsv.size == 0:
            modes[det.center] = "unknown"
            continue
        lava = cv2.inRange(top_hsv, (6, 125, 165), (28, 255, 255))
        if int(np.count_nonzero(lava)) < 6:
            modes[det.center] = "unknown"
            continue
        cnt, _, stats, _ = cv2.connectedComponentsWithStats(lava)
        xs = np.where(lava > 0)[1]
        spread = float(xs.max() - xs.min()) / float(bw) if len(xs) else 0.0
        # Multi-target crowns produce multiple warm peaks or wide horizontal flame spread.
        bright_peaks = sum(1 for i in range(1, cnt) if stats[i, cv2.CC_STAT_AREA] >= 4)
        if bright_peaks >= 2 and spread >= 0.42:
            modes[det.center] = "multi"
        else:
            modes[det.center] = "single"
    return modes


def detect_live_hazards(
    screen: np.ndarray | None,
    exclude: list[list[int]] = (),
    edges: dict[str, list[Point]] | None = None,
) -> list[dict]:
    """Detect active mid-battle Inferno/Monolith lock-on beams & TH Giga Poison clouds."""
    if screen is None or getattr(screen, "size", 0) == 0:
        return []
    h, w = screen.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    if edges:
        outline = [p for pts in edges.values() for p in pts]
        if len(outline) >= 3:
            mask = lootspots.base_mask(screen.shape, outline)
        else:
            mask[60:max(h - 190, 61), :] = 255
    else:
        mask[60:max(h - 190, 61), :] = 255
    lootspots._blank(mask, list(exclude))

    hsv = cv2.cvtColor(screen, cv2.COLOR_BGR2HSV)
    hazards: list[dict] = []

    # 1. Locked-on Single Inferno (bright orange-gold beam) or Monolith beam (intense magenta-crimson)
    beam_mask = (
        cv2.inRange(hsv, (12, 185, 220), (26, 255, 255))
        | cv2.inRange(hsv, (148, 160, 210), (170, 255, 255))
    ) & mask
    min_len = max(18, round(scaled(28.0, w)))
    lines = cv2.HoughLinesP(beam_mask, 1, np.pi / 180.0, threshold=18, minLineLength=min_len, maxLineGap=6)
    if lines is not None:
        for seg in np.asarray(lines).reshape(-1, 4)[:6]:
            lx1, ly1, lx2, ly2 = int(seg[0]), int(seg[1]), int(seg[2]), int(seg[3])
            length = math.hypot(lx2 - lx1, ly2 - ly1)
            if length >= min_len:
                hazards.append({
                    "kind": "beam",
                    "p1": (lx1, ly1),
                    "p2": (lx2, ly2),
                    "spot": ((lx1 + lx2) // 2, (ly1 + ly2) // 2),
                    "score": round(length, 1),
                })

    # 2. Active Town Hall Poison Bomb (neon acid-lime circular puddle, distinct from narrow HP bars)
    poison = cv2.inRange(hsv, (38, 165, 180), (62, 255, 255)) & mask
    cnt, _, stats, centroids = cv2.connectedComponentsWithStats(poison)
    min_blob = max(220, round(scaled(22.0, w) ** 2 * 0.45))
    for i in range(1, cnt):
        _, _, bw, bh, area = stats[i]
        if area >= min_blob and bh >= 14 and 0.4 <= (bw / max(bh, 1)) <= 2.4:
            cx, cy = centroids[i]
            hazards.append({"kind": "th_poison", "spot": (round(cx), round(cy)), "score": float(area)})

    hazards.sort(key=lambda d: d.get("score", 0.0), reverse=True)
    return hazards
