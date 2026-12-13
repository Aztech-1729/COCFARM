"""Defense-aware tactical attack planning built on top of ``tactical_vision``.

Translates detected enemy defenses (Air Defenses, Eagle Artillery, Infernos,
Scattershots, Monolith, Firespitters, Sweepers, X-Bows, Clan Castle, Town Hall)
and loot storages/collectors into entry vectors, 2-corner funnel anchors,
multi-target Lightning geometry, and deduplicated reactive Rage/Freeze/Heal/Poison
targeting across all Town Halls and armies.
"""

from __future__ import annotations

import math

from farmbot import lootspots, plan
from farmbot.geometry import STANDARD_WIDTH, Point, middle, scaled
from farmbot.tactical_vision import CORE_PRIORITY, DefenseScan

AIR_WEIGHTS: dict[str, float] = {
    "ad": 5.5,
    "eagle": 5.0,
    "monolith": 4.8,
    "firespitter": 4.6,
    "inferno": 4.2,
    "scattershot": 4.0,
    "townhall": 3.8,
    "th13": 3.5,
    "spell_tower": 3.2,
    "xbow": 2.4,
    "wizztower": 1.8,
    "airsweeper": 1.8,
    "clancastle": 1.5,
    "archertower": 1.1,
}

GROUND_WEIGHTS: dict[str, float] = {
    "eagle": 5.5,
    "monolith": 5.2,
    "townhall": 4.8,
    "th13": 4.5,
    "inferno": 4.8,
    "scattershot": 4.6,
    "firespitter": 4.2,
    "spell_tower": 3.6,
    "xbow": 3.0,
    "wizztower": 2.2,
    "clancastle": 2.0,
    "ad": 1.5,
    "bombtower": 1.4,
    "mortar": 1.0,
    "cannon": 0.8,
    "canon": 0.8,
    "archertower": 0.8,
}

FREEZE_THREATS: tuple[str, ...] = (
    "eagle",
    "monolith",
    "inferno",
    "scattershot",
    "firespitter",
    "townhall",
    "th13",
    "spell_tower",
    "ad",
    "xbow",
    "clancastle",
)
RAGE_TARGETS: tuple[str, ...] = (
    "eagle",
    "townhall",
    "th13",
    "monolith",
    "inferno",
    "scattershot",
    "firespitter",
    "ad",
    "xbow",
    "wizztower",
)
ZAP_COMPANIONS: tuple[str, ...] = (
    "airsweeper",
    "inferno",
    "ad",
    "monolith",
    "firespitter",
    "spell_tower",
    "xbow",
    "wizztower",
    "eagle",
    "townhall",
    "th13",
)

ZAP_OVERLAP_PX = 52.0  # center-to-center distance (at width=860) where 1 Zap hits both buildings
CORE_CLUSTER_PX = 95.0
STRIKE_RANGE_PX = 225.0
RAGE_LOOKAHEAD_PX = 265.0
AD_DEDUP_PX = 28.0
RAGE_AVOID_PX = 95.0
FREEZE_AVOID_PX = 70.0


def _dedup_points(points: list[Point], apart: float) -> list[Point]:
    kept: list[Point] = []
    for p in points:
        if all(math.dist(p, k) > apart for k in kept):
            kept.append(p)
    return kept


def _sweeper_penalty(side_pt: Point, scan: DefenseScan, width: int) -> float:
    sweepers = scan.air_sweepers
    if not sweepers:
        return 0.0
    reach = scaled(170.0, width)
    near = sum(1 for sw in sweepers if math.dist(side_pt, sw) <= reach)
    return 0.4 * near


def _interior_depth(point: Point, edges: dict[str, list[Point]], center: Point | None) -> float:
    """Normalized radial distance 0..1 from base middle toward deploy perimeter."""
    outline = [p for pts in edges.values() for p in pts]
    if not outline:
        return 0.0
    mid = center or middle(outline)
    return lootspots.depth(point, mid, outline)


def tactical_focus_sides(
    scan: DefenseScan | None,
    edges: dict[str, list[Point]],
    origins: dict[str, str],
    sides: list[str],
    kind: str | None = None,
    how: str = "corner",
) -> list[str] | None:
    """Choose the best entry side or corner pair weighted by detected defenses."""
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
            w = weights.get(det.label, 0.35)
            nearest = min(math.dist(det.center, p) for p in pts)
            score += w * det.confidence / (1.0 + nearest / norm)
        score += min(len(pts), 24) * 0.04
        if kind == "air":
            score -= _sweeper_penalty(mid_pt, scan, width) * 0.25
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
    """Densest interior defense core center (avoids perimeter rim false peaks)."""
    if scan is None or not scan.detections:
        return None
    outline = [p for pts in edges.values() for p in pts]
    mid_pt = center or (middle(outline) if outline else None)

    priority_dets = [d for d in scan.detections if CORE_PRIORITY.get(d.label, 0.0) >= 1.6]
    pool = priority_dets or list(scan.detections)
    interior = [d for d in pool if _interior_depth(d.center, edges, mid_pt) <= 0.68] if outline else pool
    candidates = interior or pool
    width = max(scan.image_size[0], 1)
    cluster_r = scaled(CORE_CLUSTER_PX, width)

    front = [p for s in (sides or []) for p in edges.get(s, [])]
    fx, fy = middle(front) if front else (mid_pt or (0.0, 0.0))

    best_score = -1.0
    best_cluster: list[tuple[Point, float]] = []
    for anchor in candidates:
        local = [
            (d.center, CORE_PRIORITY.get(d.label, 0.5) * d.confidence)
            for d in pool
            if math.dist(d.center, anchor.center) <= cluster_r
        ]
        val = sum(w for _, w in local)
        if outline:
            # Centrality bonus prevents outer corners from hijacking the core spot
            depth = _interior_depth(anchor.center, edges, mid_pt)
            val *= max(0.35, 1.15 - 0.75 * depth)
        if front:
            val /= 1.0 + math.dist(anchor.center, (fx, fy)) / max(scaled(900.0, width), 1.0)
        if val > best_score:
            best_score = val
            best_cluster = local

    if not best_cluster:
        return None
    total_w = sum(w for _, w in best_cluster)
    cx = sum(p[0] * w for p, w in best_cluster) / max(total_w, 1e-6)
    cy = sum(p[1] * w for p, w in best_cluster) / max(total_w, 1e-6)
    return round(cx), round(cy)


def tactical_rage_waypoints(
    count: int,
    start: float,
    gap: float,
    first_delay: float,
    edges: dict[str, list[Point]],
    center: Point | None,
    sides: list[str],
    core: Point | None,
) -> list[tuple[float, Point]]:
    """Build progressively deeper Rage drop waypoints along entry -> core -> back."""
    outline = [p for pts in edges.values() for p in pts]
    mid_pt = core or center or (middle(outline) if outline else (500, 350))
    front = [p for s in sides for p in edges.get(s, [])]
    if not front:
        depths = (0.32, 0.52, 0.72, 0.88)
        return [(start + first_delay + i * gap, plan.push_spot(edges, mid_pt, sides or list(edges), depths[min(i, 3)]))
                for i in range(max(count, 1))]
    fx, fy = middle(front)
    tx, ty = mid_pt
    dx, dy = tx - fx, ty - fy
    dist = math.hypot(dx, dy) or 1.0
    ux, uy = dx / dist, dy / dist
    span = max(dist, 180.0)
    steps = (0.35, 0.72, 1.08, 1.42)
    out: list[tuple[float, Point]] = []
    for i in range(max(count, 1)):
        reach = span * steps[min(i, len(steps) - 1)]
        pt = (round(fx + ux * reach), round(fy + uy * reach))
        out.append((start + first_delay + i * gap, pt))
    return out


def tactical_zap_spots(
    scan: DefenseScan | None,
    edges: dict[str, list[Point]],
    sides: list[str],
    width: int = STANDARD_WIDTH,
    template_ads: list[Point] = (),
) -> list[Point]:
    """Return optimal Lightning Spell aim points hitting AD + nearby defenses when possible."""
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
    left_idx = min(n - 1, max(0, n // 10))
    right_idx = max(0, min(n - 1, n - 1 - max(0, n // 10)))
    left_pt, right_pt = ordered[left_idx], ordered[right_idx]
    if math.dist(left_pt, right_pt) < 40.0:
        return None
    return left_pt, right_pt


def tactical_inner_corridor(
    edges: dict[str, list[Point]],
    sides: list[str],
    center: Point | None,
    trim_share: float = 0.08,
) -> dict[str, list[Point]]:
    """Keep the inner ``1 - 2 * trim_share`` center corridor on ``sides`` once funnel flanks are cleared."""
    front = [(s, p) for s in sides for p in edges.get(s, [])]
    if len(front) < 8:
        return edges
    all_pts = [p for pts in edges.values() for p in pts]
    cx, cy = center or middle(all_pts)
    fx, fy = middle([p for _, p in front])
    ref_angle = math.atan2(fy - cy, fx - cx)

    def signed_angle(item: tuple[str, Point]) -> float:
        delta = math.atan2(item[1][1] - cy, item[1][0] - cx) - ref_angle
        return math.atan2(math.sin(delta), math.cos(delta))

    ordered = sorted(front, key=signed_angle)
    cut = max(1, int(len(ordered) * trim_share))
    trimmed = ordered[cut:len(ordered) - cut]
    if len(trimmed) < 4:
        return edges
    allowed = {p for _, p in trimmed}
    updated = dict(edges)
    for s in sides:
        kept = [p for p in edges.get(s, []) if p in allowed]
        if kept:
            updated[s] = kept
    return updated


def _not_near(pt: Point, avoid_points: list[Point], min_dist: float) -> bool:
    return all(math.dist(pt, prev) >= min_dist for prev in avoid_points)


def tactical_spell_spot(
    scan: DefenseScan | None,
    live_troops: Point | None,
    live_threats: Point | None,
    edges: dict[str, list[Point]],
    center: Point | None,
    sides: list[str],
    role: str,
    width: int = STANDARD_WIDTH,
    avoid_points: list[Point] = (),
    fallback: Point | None = None,
) -> Point | None:
    """Compute a smart, non-redundant target point for Freeze, Rage, Heal, or Poison."""
    avoid = list(avoid_points or ())

    if role == "poison":
        if live_threats is not None and _not_near(live_threats, avoid, scaled(FREEZE_AVOID_PX, width)):
            return live_threats
        if scan is not None and scan.clan_castles:
            return scan.clan_castles[0]
        return fallback or tactical_core_point(scan, edges, center, sides)

    if role == "heal":
        if live_troops is not None and _not_near(live_troops, avoid, scaled(RAGE_AVOID_PX * 0.75, width)):
            return live_troops
        return fallback or tactical_core_point(scan, edges, center, sides) or live_troops

    if role in ("freeze", "ice block"):
        avoid_r = scaled(FREEZE_AVOID_PX, width)
        strike_r = scaled(STRIKE_RANGE_PX, width)
        interior_ok = live_threats is not None and (
            not edges or _interior_depth(live_threats, edges, center) <= 0.82
        )
        if (
            live_threats is not None
            and interior_ok
            and (live_troops is None or math.dist(live_threats, live_troops) <= strike_r)
            and _not_near(live_threats, avoid, avoid_r)
        ):
            return live_threats
        if scan is not None:
            threats = scan.of(*FREEZE_THREATS)
            fresh = [t for t in threats if _not_near(t.center, avoid, avoid_r)] or threats
            if fresh:
                if live_troops is not None:
                    nearby = [t for t in fresh if math.dist(t.center, live_troops) <= strike_r]
                    candidates = nearby or fresh
                    best = max(
                        candidates,
                        key=lambda t: CORE_PRIORITY.get(t.label, 1.0)
                        * t.confidence
                        / (1.0 + math.dist(t.center, live_troops) / max(strike_r, 1.0)),
                    )
                    return best.center
                return fresh[0].center
        return fallback or tactical_core_point(scan, edges, center, sides) or live_threats

    if role in ("push", "heroic"):
        avoid_r = scaled(RAGE_AVOID_PX, width)
        look_r = scaled(RAGE_LOOKAHEAD_PX, width)
        if live_troops is not None:
            target = None
            if scan is not None:
                all_targets = scan.of(*RAGE_TARGETS)
                uncovered = [d for d in all_targets if _not_near(d.center, avoid, avoid_r * 0.7)] or all_targets
                nearby = [d for d in uncovered if math.dist(d.center, live_troops) <= look_r]
                pool = nearby or uncovered
                if pool:
                    best = max(
                        pool,
                        key=lambda d: CORE_PRIORITY.get(d.label, 1.0)
                        * d.confidence
                        / (1.0 + math.dist(d.center, live_troops) / max(look_r, 1.0)),
                    )
                    target = best.center
            if target is None:
                target = fallback or tactical_core_point(scan, edges, center, sides) or center
            if target is not None and math.dist(live_troops, target) >= 12.0:
                lead_pt = (
                    round(live_troops[0] + (target[0] - live_troops[0]) * 0.45),
                    round(live_troops[1] + (target[1] - live_troops[1]) * 0.45),
                )
                if _not_near(lead_pt, avoid, avoid_r):
                    return lead_pt
                if _not_near(target, avoid, avoid_r):
                    return target
            if _not_near(live_troops, avoid, avoid_r):
                return live_troops

        # No visible troop bars (or lead collided with an already-Raged spot):
        # never stack onto an old Rage spot when fallback or other uncovered threats exist.
        if fallback is not None and _not_near(fallback, avoid, avoid_r):
            return fallback
        if scan is not None:
            for d in scan.of(*RAGE_TARGETS):
                if _not_near(d.center, avoid, avoid_r):
                    return d.center
            # Last resort: pick the high-value defense farthest from all previously Raged spots
            if avoid and scan.detections:
                pool = scan.of(*RAGE_TARGETS) or list(scan.detections)
                return max(pool, key=lambda d: min(math.dist(d.center, a) for a in avoid)).center
        return fallback or tactical_core_point(scan, edges, center, sides)

    return fallback or tactical_core_point(scan, edges, center, sides)
