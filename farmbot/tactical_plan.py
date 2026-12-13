"""Defense-aware tactical attack planning built on top of ``tactical_vision``.

Translates detected enemy defenses (Air Defenses, Eagle Artillery, Infernos,
Scattershots, Sweepers, X-Bows, Clan Castle, Town Hall) into concrete entry
vectors, 2-corner funnel anchors, multi-target Lightning coordinates, and
reactive Rage/Freeze/Poison targeting.
"""

from __future__ import annotations

import math

from farmbot import plan
from farmbot.geometry import STANDARD_WIDTH, Point, middle, scaled
from farmbot.tactical_vision import CORE_PRIORITY, DefenseScan

AIR_WEIGHTS: dict[str, float] = {
    "ad": 5.5,
    "eagle": 5.0,
    "inferno": 4.2,
    "scattershot": 4.0,
    "xbow": 2.4,
    "th13": 3.5,
    "wizztower": 1.8,
    "airsweeper": 1.6,
    "clancastle": 1.5,
}

GROUND_WEIGHTS: dict[str, float] = {
    "eagle": 5.5,
    "inferno": 4.8,
    "scattershot": 4.6,
    "th13": 4.5,
    "xbow": 3.0,
    "wizztower": 2.2,
    "clancastle": 2.0,
    "ad": 1.5,
    "bombtower": 1.4,
    "mortar": 1.0,
    "canon": 0.7,
}

FREEZE_THREATS: tuple[str, ...] = ("eagle", "inferno", "scattershot", "th13", "ad", "xbow", "clancastle")
RAGE_TARGETS: tuple[str, ...] = ("eagle", "inferno", "scattershot", "th13", "ad", "xbow", "wizztower")
ZAP_COMPANIONS: tuple[str, ...] = ("airsweeper", "inferno", "ad", "xbow", "wizztower", "eagle", "th13")

ZAP_OVERLAP_PX = 52.0  # center-to-center distance (at width=860) where 1 Zap hits both buildings
CORE_CLUSTER_PX = 95.0
STRIKE_RANGE_PX = 220.0
RAGE_LOOKAHEAD_PX = 260.0
AD_DEDUP_PX = 28.0


def _dedup_points(points: list[Point], apart: float) -> list[Point]:
    kept: list[Point] = []
    for p in points:
        if all(math.dist(p, k) > apart for k in kept):
            kept.append(p)
    return kept


def _sweeper_penalty(side_pt: Point, scan: DefenseScan, width: int) -> float:
    """Small preference away from clustering directly behind multiple Air Sweepers."""
    # Air Sweepers sit in the core pointing outward; prefer hitting Air Defenses + Eagle fast
    sweepers = scan.air_sweepers
    if not sweepers:
        return 0.0
    reach = scaled(170.0, width)
    near = sum(1 for sw in sweepers if math.dist(side_pt, sw) <= reach)
    return 0.4 * near


def tactical_focus_sides(
    scan: DefenseScan | None,
    edges: dict[str, list[Point]],
    origins: dict[str, str],
    sides: list[str],
    kind: str | None = None,
    how: str = "corner",
) -> list[str] | None:
    """Choose the best entry side or corner pair weighted by detected defenses.

    Only considers sides whose deploy edge came from a trusted base detector
    (``red line`` or ``building ring``). Returns ``None`` if no scan detections
    or no trusted sides are available.
    """
    if scan is None or not scan.detections:
        return None
    usable = [s for s in sides if origins.get(s) in plan.TRUSTED and edges.get(s)]
    if not usable:
        return None

    weights = AIR_WEIGHTS if kind == "air" else GROUND_WEIGHTS
    width = max(scan.image_size[0], 1)
    norm = max(scaled(220.0, width), 1.0)

    side_score: dict[str, float] = {}
    for side in usable:
        pts = edges[side]
        mid_pt = (
            round(sum(x for x, _ in pts) / len(pts)),
            round(sum(y for _, y in pts) / len(pts)),
        )
        score = 0.0
        for det in scan.detections:
            w = weights.get(det.label, 0.4)
            nearest = min(math.dist(det.center, p) for p in pts)
            score += w * det.confidence / (1.0 + nearest / norm)
        # Prefer wider deployable sides slightly and nudge ties cleanly
        score += min(len(pts), 24) * 0.04
        if kind == "air":
            score += _sweeper_penalty(mid_pt, scan, width) * 0.1
        side_score[side] = score

    if how == "corner":
        pairs = [(plan.RING[i], plan.RING[(i + 1) % len(plan.RING)]) for i in range(len(plan.RING))]
        valid_pairs = [list(p) for p in pairs if p[0] in side_score and p[1] in side_score]
        if valid_pairs:
            return max(valid_pairs, key=lambda p: side_score[p[0]] + side_score[p[1]])

    return [max(usable, key=lambda s: side_score[s])]


def tactical_core_point(
    scan: DefenseScan | None,
    edges: dict[str, list[Point]],
    center: Point | None,
    sides: list[str] | None = None,
) -> Point | None:
    """Densest high-value defense core center, biased slightly toward push ``sides``."""
    if scan is None or not scan.detections:
        return None
    priority_dets = [d for d in scan.detections if CORE_PRIORITY.get(d.label, 0.0) >= 1.6]
    pool = priority_dets or list(scan.detections)
    width = max(scan.image_size[0], 1)
    cluster_r = scaled(CORE_CLUSTER_PX, width)

    front = [p for s in (sides or []) for p in edges.get(s, [])]
    fx, fy = middle(front) if front else (center or (0.0, 0.0))

    best_score = -1.0
    best_cluster: list[tuple[Point, float]] = []
    for anchor in pool:
        local = [
            (d.center, CORE_PRIORITY.get(d.label, 0.5) * d.confidence)
            for d in pool
            if math.dist(d.center, anchor.center) <= cluster_r
        ]
        val = sum(w for _, w in local)
        if front:
            val /= 1.0 + math.dist(anchor.center, (fx, fy)) / max(scaled(600.0, width), 1.0)
        if val > best_score:
            best_score = val
            best_cluster = local

    if not best_cluster:
        return None
    total_w = sum(w for _, w in best_cluster)
    cx = sum(p[0] * w for p, w in best_cluster) / max(total_w, 1e-6)
    cy = sum(p[1] * w for p, w in best_cluster) / max(total_w, 1e-6)
    return round(cx), round(cy)


def tactical_zap_spots(
    scan: DefenseScan | None,
    edges: dict[str, list[Point]],
    sides: list[str],
    width: int = STANDARD_WIDTH,
    template_ads: list[Point] = (),
) -> list[Point]:
    """Return optimal Lightning Spell aim points for Air Defenses.

    Merges ONNX-detected Air Defenses with template-matched ``template_ads``,
    orders them closest-first to the attack front, and shifts aim to hit nearby
    adjacent high-value defenses (Air Sweeper, Inferno, X-Bow, 2nd AD) at once
    when within Lightning overlap splash radius.
    """
    dedup_r = scaled(AD_DEDUP_PX, width)
    ad_points = list(scan.air_defenses) if scan is not None else []
    merged_ads = _dedup_points(ad_points + list(template_ads), dedup_r)
    if not merged_ads:
        return []

    front = [p for s in sides for p in edges.get(s, [])]
    if front:
        fx, fy = middle(front)
        merged_ads.sort(key=lambda a: math.dist(a, (fx, fy)))

    if scan is None or not scan.detections:
        return merged_ads

    overlap = scaled(ZAP_OVERLAP_PX, width)
    companions = scan.of(*ZAP_COMPANIONS)
    aimed: list[Point] = []
    for ad in merged_ads:
        best_mid = ad
        best_bonus = 0.0
        for comp in companions:
            d = math.dist(ad, comp.center)
            if d < 8.0 or d > overlap:
                continue
            bonus = CORE_PRIORITY.get(comp.label, 1.0) * comp.confidence / (1.0 + d / max(overlap, 1.0))
            if bonus > best_bonus:
                best_bonus = bonus
                best_mid = ((ad[0] + comp.center[0]) // 2, (ad[1] + comp.center[1]) // 2)
        aimed.append(best_mid)
    return aimed


def tactical_funnel_ends(
    edges: dict[str, list[Point]],
    sides: list[str],
    center: Point | None,
) -> tuple[Point, Point] | None:
    """Pick wide outer left/right flank points across ``sides`` to carve a clean funnel."""
    front = [p for s in sides for p in edges.get(s, [])]
    if len(front) < 4:
        return None
    all_pts = [p for pts in edges.values() for p in pts]
    cx, cy = center or middle(all_pts)
    fx, fy = middle(front)
    ref_angle = math.atan2(fy - cy, fx - cx)

    def signed_angle(p: Point) -> float:
        delta = math.atan2(p[1] - cy, p[0] - cx) - ref_angle
        return math.atan2(math.sin(delta), math.cos(delta))

    ordered = sorted(front, key=signed_angle)
    n = len(ordered)
    # Inset slightly (~10%) from outermost edge tip so funnel troops target flank trash buildings
    left_idx = min(n - 1, max(0, n // 10))
    right_idx = max(0, min(n - 1, n - 1 - max(0, n // 10)))
    left_pt, right_pt = ordered[left_idx], ordered[right_idx]
    if math.dist(left_pt, right_pt) < 40.0:
        return None
    return left_pt, right_pt


def tactical_spell_spot(
    scan: DefenseScan | None,
    live_troops: Point | None,
    live_threats: Point | None,
    edges: dict[str, list[Point]],
    center: Point | None,
    sides: list[str],
    role: str,
    width: int = STANDARD_WIDTH,
) -> Point | None:
    """Compute a smart target point for Freeze, Rage/Haste, Heal, or Poison."""
    if role == "poison":
        if live_threats is not None:
            return live_threats
        if scan is not None and scan.clan_castles:
            return scan.clan_castles[0]
        return tactical_core_point(scan, edges, center, sides)

    if role == "heal":
        if live_troops is not None:
            return live_troops
        return tactical_core_point(scan, edges, center, sides)

    if role in ("freeze", "ice block"):
        strike_r = scaled(STRIKE_RANGE_PX, width)
        if live_threats is not None and (live_troops is None or math.dist(live_threats, live_troops) <= strike_r):
            return live_threats
        if scan is not None:
            threats = scan.of(*FREEZE_THREATS)
            if threats:
                if live_troops is not None:
                    nearby = [
                        t for t in threats if math.dist(t.center, live_troops) <= strike_r
                    ]
                    candidates = nearby or threats
                    best = max(
                        candidates,
                        key=lambda t: CORE_PRIORITY.get(t.label, 1.0)
                        * t.confidence
                        / (1.0 + math.dist(t.center, live_troops) / max(strike_r, 1.0)),
                    )
                    return best.center
                return threats[0].center
        return tactical_core_point(scan, edges, center, sides) or live_threats

    if role in ("push", "heroic"):
        if live_troops is not None:
            look_r = scaled(RAGE_LOOKAHEAD_PX, width)
            target = None
            if scan is not None:
                candidates = [
                    d for d in scan.of(*RAGE_TARGETS) if math.dist(d.center, live_troops) <= look_r
                ]
                if candidates:
                    best = max(
                        candidates,
                        key=lambda d: CORE_PRIORITY.get(d.label, 1.0)
                        * d.confidence
                        / (1.0 + math.dist(d.center, live_troops) / max(look_r, 1.0)),
                    )
                    target = best.center
            if target is None:
                target = tactical_core_point(scan, edges, center, sides) or center
            if target is not None and math.dist(live_troops, target) >= 12.0:
                # Lead friendly troop cluster 45% toward nearest core threat so troops stay inside Rage
                return (
                    round(live_troops[0] + (target[0] - live_troops[0]) * 0.45),
                    round(live_troops[1] + (target[1] - live_troops[1]) * 0.45),
                )
            return live_troops
        return tactical_core_point(scan, edges, center, sides)

    return tactical_core_point(scan, edges, center, sides)
