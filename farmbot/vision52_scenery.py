"""Reject scenery mistaken for structures before it can occupy a building slot."""

import cv2

# The landscape and isolated decorations can resemble these small structures.
_CHECK = {
    "army_camp",
    "heropad",
    "ad",
    "airsweeper",
    "elixir_storage",
    "collector",
    "workshop",
    "builder_hut",
    "bob_hut",
}


def _fraction(hsv, low, high):
    return cv2.countNonZero(cv2.inRange(hsv, low, high)) / (hsv.shape[0] * hsv.shape[1])


def scenery_reason(frame, item):
    """Reject only with visual evidence, never by distance alone."""
    kind = item.label
    if kind == "townhall" and item.level == 12 and item.confidence < 0.50:
        # Blue ice cliffs can fool both the detector and the TH12 crop head.
        # Require pervasive blue and few dark pixels in a weak proposal.
        x, y, u, v = item.box
        if 0 <= x < u and 0 <= y < v and min(u - x, v - y) >= 12:
            tile = frame[y:v, x:u]
            if tile.size:
                hsv = cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)
                if (
                    _fraction(hsv, (90, 68, 0), (125, 255, 255)) > 0.75
                    and _fraction(hsv, (0, 0, 0), (179, 255, 74)) < 0.10
                ):
                    return "ice cliff"
        return None
    if kind in {"army_camp", "collector"} and item.confidence < 0.72:
        x, y, u, v = item.box
        h, w = frame.shape[:2]
        if w >= 1.85 * h and (y < 0.01 * h or v >= h - 2) and v - y < 0.06 * h and u - x > v - y:
            return "clipped edge fragment"
    if kind in {"builder_hut", "cannon", "collector"} and item.confidence < 0.47:
        x, y, u, v = item.box
        if 0 <= x < u and 0 <= y < v and min(u - x, v - y) >= 10:
            tile = frame[y:v, x:u]
            if tile.size:
                hsv = cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)
                green = _fraction(hsv, (25, 55, 50), (86, 255, 255))
                if green > 0.76:
                    return "vegetation"
                if kind == "builder_hut" and v - y > 1.7 * (u - x) and green > 0.55:
                    return "isolated pillar"
    if kind not in _CHECK or item.level or item.confidence >= 0.85:
        return None
    if item.confidence >= 0.65 and kind not in {"army_camp", "heropad"}:
        return None
    x, y, u, v = item.box
    height, width = frame.shape[:2]
    x, y, u, v = max(x, 0), max(y, 0), min(width, u + 1), min(height, v + 1)
    dx, dy = u - x, v - y
    if min(dx, dy) < 10:
        return None
    patch = cv2.cvtColor(frame[y:v, x:u], cv2.COLOR_BGR2HSV)
    dark = _fraction(patch, (0, 0, 0), (179, 255, 74))
    if dark < 0.07:
        green = _fraction(patch, (25, 55, 50), (86, 255, 255))
        if green > 0.85 and dark < 0.02:
            return "grass"
        bright = _fraction(patch, (0, 0, 195), (179, 255, 255))
        if kind == "army_camp" and bright < 0.07 and dark < 0.05:
            return "unlit debris"
        if (
            kind == "heropad"
            and dark < 0.015
            and bright < 0.15
            and cv2.meanStdDev(patch)[1][2, 0] < 33
        ):
            return "flat debris"
        if kind == "airsweeper" and dark < 0.015 and item.confidence < 0.5 and bright > 0.22:
            return "bright decoration"
        if (
            kind == "workshop"
            and item.confidence < 0.52
            and dark < 0.05
            and _fraction(patch, (136, 100, 100), (171, 255, 255)) > 0.06
        ):
            return "battle effect"
    if kind == "airsweeper" and item.confidence < 0.5:
        # A destroyed Clan Castle can leave bright name text over bare ground.
        white = cv2.inRange(patch, (0, 0, 205), (179, 65, 255))
        # Require a band across the interior, blue ground and no red nozzle.
        band = cv2.reduce(white, 1, cv2.REDUCE_AVG)[dy // 5 : 4 * dy // 5]
        if (
            cv2.countNonZero(cv2.inRange(band, 115, 255)) >= 2
            and _fraction(patch, (90, 68, 0), (125, 255, 255)) > 0.15
            and _fraction(patch, (0, 105, 116), (9, 255, 255)) < 0.025
        ):
            return "floating text"
    if item.confidence < 0.65 and kind in {"ad", "collector", "elixir_storage", "army_camp"}:
        # A snowy map alone says nothing. Require matching evidence inside
        # the object as well as the area directly around it.
        blue = _fraction(patch, (90, 68, 0), (125, 255, 255))
        if blue < 0.20:
            return None
        around = frame[max(0, y - dy // 2) : v + dy // 2, max(0, x - dx // 2) : u + dx // 2]
        ice = _fraction(cv2.cvtColor(around, cv2.COLOR_BGR2HSV), (90, 68, 0), (125, 255, 255))
        if ice > 0.55:
            if kind == "elixir_storage" and blue > 0.65:
                return "ice"
            if kind == "army_camp" and _fraction(patch, (0, 90, 195), (29, 255, 255)) < 0.025:
                return "snow debris"
            if kind == "collector" and _fraction(patch, (26, 60, 0), (86, 255, 255)) > 0.18:
                return "tree"
            if (
                kind == "ad"
                and blue > 0.30
                and _fraction(patch, (0, 90, 195), (29, 255, 255)) < 0.02
            ):
                return "ice decoration"
    return None
