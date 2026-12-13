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


def _point_to_segment_perp(p: Point, a: Point, b: Point) -> tuple[float, float]:
    """Return ``(t_proj, perp_dist)`` of point ``p`` onto segment ``a -> b``."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    len2 = dx * dx + dy * dy
    if len2 <= 1e-6:
        return 0.0, math.dist(p, a)
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2
    proj_x, proj_y = a[0] + t * dx, a[1] + t * dy
    return t, math.hypot(p[0] - proj_x, p[1] - proj_y)


def _sweeper_penalty(
    side_pt: Point,
    scan: DefenseScan,
    width: int,
    target_pt: Point | None = None,
) -> float:
    """Penalty for Air Sweepers near the entry side or blocking the push vector toward TH/core."""
    sweepers = scan.air_sweepers
    if not sweepers:
        return 0.0
    reach = scaled(170.0, width)
    corridor_w = scaled(95.0, width)
    penalty = 0.0
    for sw in sweepers:
        if math.dist(side_pt, sw) <= reach:
            penalty += 0.45
        if target_pt is not None:
            t, perp = _point_to_segment_perp(sw, side_pt, target_pt)
            if 0.05 <= t <= 0.95 and perp <= corridor_w:
                penalty += 1.25
    return penalty


def _interior_depth(point: Point, edges: dict[str, list[Point]], center: Point | None) -> float:
    """Normalized radial distance 0..1 from base middle toward deploy perimeter."""
    outline = [p for pts in edges.values() for p in pts]
    if not outline:
        return 0.0
    mid = center or middle(outline)
    return lootspots.depth(point, mid, outline)


CORE_COMPARTMENT_LABELS: tuple[str, ...] = (
    "monolith",
    "eagle",
    "scattershot",
    "firespitter",
    "inferno",
    "spell_tower",
)
BUFFER_LABELS: tuple[str, ...] = ("collector", "gold_storage", "elixir_storage", "dark_storage")
FLANK_LABELS: tuple[str, ...] = (
    "collector",
    "gold_storage",
    "elixir_storage",
    "dark_storage",
    "archertower",
    "cannon",
    "canon",
    "mortar",
    "wizztower",
    "bombtower",
    "heropad",
)
FREEZE_REACH_PX: dict[str, float] = {
    "monolith": 215.0,
    "inferno": 200.0,
    "firespitter": 235.0,
    "scattershot": 220.0,
    "townhall": 205.0,
    "th13": 205.0,
    "eagle": 265.0,
    "ad": 215.0,
    "spell_tower": 200.0,
    "xbow": 215.0,
    "clancastle": 210.0,
}
FREEZE_KILLER_WEIGHT: dict[str, float] = {
    "monolith": 6.0,
    "inferno": 5.6,
    "firespitter": 5.4,
    "scattershot": 5.2,
    "townhall": 5.0,
    "th13": 4.9,
    "eagle": 4.8,
    "ad": 4.5,
    "spell_tower": 4.2,
    "xbow": 3.2,
    "clancastle": 2.4,
}
ROCKET_SPEAR_RANGE_PX = 250.0
GIANT_ARROW_WIDTH_PX = 52.0
GIANT_ARROW_WEIGHTS: dict[str, float] = {
    "ad": 4.0,
    "airsweeper": 2.3,
    "inferno": 2.1,
    "monolith": 2.1,
    "eagle": 1.8,
    "scattershot": 1.6,
    "firespitter": 1.6,
    "spell_tower": 1.4,
}


def tactical_th_summary(scan: DefenseScan | None) -> dict[str, object]:
    """Return concise TH & key defense telemetry for battle logging."""
    if scan is None or not scan.detections:
        return {}
    counts: dict[str, int] = {}
    for det in scan.detections:
        counts[det.label] = counts.get(det.label, 0) + 1
    th = scan.town_halls[0] if scan.town_halls else None
    key_labels = ("eagle", "monolith", "scattershot", "firespitter", "inferno", "ad", "spell_tower", "xbow")
    threats = {k: counts[k] for k in key_labels if counts.get(k, 0) > 0}
    out: dict[str, object] = {"threats": threats, "detections": len(scan.detections)}
    if th is not None:
        out["th_at"] = [int(th[0]), int(th[1])]
    return out


def tactical_focus_sides(
    scan: DefenseScan | None,
    edges: dict[str, list[Point]],
    origins: dict[str, str],
    sides: list[str],
    kind: str | None = None,
    how: str = "corner",
) -> list[str] | None:
    """Choose entry by Town Hall compartment, key defenses, storage buffers, and Air Sweeper vectors."""
    if scan is None or not scan.detections:
        return None
    usable = [s for s in sides if origins.get(s) in plan.TRUSTED and edges.get(s)]
    if not usable:
        return None

    weights = AIR_WEIGHTS if kind == "air" else GROUND_WEIGHTS
    width = max(scan.image_size[0], 1)
    norm = max(scaled(220.0, width), 1.0)
    th_norm = max(scaled(185.0, width), 1.0)
    corridor_w = scaled(95.0, width)

    th_dets = scan.of("townhall", "th13")
    th_det = th_dets[0] if th_dets else None
    core_dets = scan.of(*CORE_COMPARTMENT_LABELS)
    buffer_dets = scan.of(*BUFFER_LABELS)

    # Primary compartment target: Town Hall if visible, else weighted heavy defense centroid.
    compartment_pt: Point | None = th_det.center if th_det is not None else None
    if compartment_pt is None and core_dets:
        w_sum = sum(d.confidence for d in core_dets[:4]) or 1.0
        compartment_pt = (
            round(sum(d.center[0] * d.confidence for d in core_dets[:4]) / w_sum),
            round(sum(d.center[1] * d.confidence for d in core_dets[:4]) / w_sum),
        )

    side_score: dict[str, float] = {}
    side_mid: dict[str, Point] = {}
    for side in usable:
        pts = edges[side]
        mid_pt = (
            round(sum(x for x, _ in pts) / len(pts)),
            round(sum(y for _, y in pts) / len(pts)),
        )
        side_mid[side] = mid_pt
        score = 0.0
        for det in scan.detections:
            w = weights.get(det.label, 0.35)
            nearest = min(math.dist(det.center, p) for p in pts)
            score += w * det.confidence / (1.0 + nearest / norm)

        if th_det is not None:
            th_nearest = min(math.dist(th_det.center, p) for p in pts)
            th_weight = 4.2 if kind == "air" else 5.6
            score += th_weight * th_det.confidence / (1.0 + th_nearest / th_norm)

        if compartment_pt is not None:
            blocking = 0
            for buf in buffer_dets:
                t, perp = _point_to_segment_perp(buf.center, mid_pt, compartment_pt)
                if 0.04 <= t <= 0.78 and perp <= corridor_w:
                    blocking += 1
            score -= blocking * 0.45

        score += min(len(pts), 24) * 0.04
        if kind == "air":
            score -= _sweeper_penalty(mid_pt, scan, width, compartment_pt) * 0.35
        side_score[side] = score

    if how == "corner":
        pairs = [(plan.RING[i], plan.RING[(i + 1) % len(plan.RING)]) for i in range(len(plan.RING))]
        valid_pairs = [list(p) for p in pairs if p[0] in side_score and p[1] in side_score]
        if valid_pairs:
            def _pair_score(pair: list[str]) -> float:
                total = side_score[pair[0]] + side_score[pair[1]]
                if compartment_pt is not None:
                    c_mid = middle([side_mid[pair[0]], side_mid[pair[1]]])
                    total += (1.2 if kind == "air" else 1.8) / (1.0 + math.dist(c_mid, compartment_pt) / th_norm)
                return total

            return max(valid_pairs, key=_pair_score)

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
    scan: DefenseScan | None = None,
) -> tuple[Point, Point] | None:
    """Pick wide outer flank drops anchored onto real ONNX flank buildings when available."""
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

    if scan is not None and scan.detections:
        width = max(scan.image_size[0], 1)
        flank_reach = scaled(220.0, width)
        flank_targets = [
            d for d in scan.of(*FLANK_LABELS)
            if abs(signed_angle(d.center)) >= 0.22
            and min(math.dist(d.center, p) for p in front) <= flank_reach
        ]
        left_arc = [p for p in ordered if signed_angle(p) <= -0.18] or ordered[: max(2, n // 3)]
        right_arc = [p for p in ordered if signed_angle(p) >= 0.18] or ordered[-max(2, n // 3):]

        left_targets = [d for d in flank_targets if signed_angle(d.center) < 0]
        if left_targets:
            best_left_b = min(
                left_targets,
                key=lambda d: min(math.dist(d.center, p) for p in left_arc),
            )
            left_pt = min(left_arc, key=lambda p: math.dist(p, best_left_b.center))

        right_targets = [d for d in flank_targets if signed_angle(d.center) > 0]
        if right_targets:
            best_right_b = min(
                right_targets,
                key=lambda d: min(math.dist(d.center, p) for p in right_arc),
            )
            right_pt = min(right_arc, key=lambda p: math.dist(p, best_right_b.center))

    if math.dist(left_pt, right_pt) < 40.0:
        return None
    return left_pt, right_pt


def tactical_freeze_threat_near_troops(
    scan: DefenseScan | None,
    live_troops: Point | None,
    hurt_spot: Point | None,
    edges: dict[str, list[Point]],
    center: Point | None,
    avoid_points: tuple[Point, ...] | list[Point] = (),
    width: int = STANDARD_WIDTH,
) -> tuple[Point, str] | None:
    """Return an uncovered heavy defense actively threatening live or hurt troops, or ``None``."""
    if scan is None or not scan.detections or (live_troops is None and hurt_spot is None):
        return None
    threats = scan.of(*FREEZE_THREATS)
    if not threats:
        return None

    frozen_radius = scaled(72.0, width)
    cluster_gap = scaled(78.0, width)
    best_score = -1.0
    best_det = None

    for det in threats:
        if any(math.dist(det.center, a) <= frozen_radius for a in avoid_points):
            continue
        reach = scaled(FREEZE_REACH_PX.get(det.label, 210.0), width)
        dists: list[float] = []
        if hurt_spot is not None:
            dists.append(math.dist(det.center, hurt_spot) * 0.85)
        if live_troops is not None:
            dists.append(math.dist(det.center, live_troops))
        eff_dist = min(dists)
        if eff_dist > reach:
            continue
        weight = FREEZE_KILLER_WEIGHT.get(det.label, 2.5)
        companions = sum(
            0.75 for other in threats
            if other is not det
            and math.dist(det.center, other.center) <= cluster_gap
            and not any(math.dist(other.center, a) <= frozen_radius for a in avoid_points)
        )
        score = (weight * det.confidence + companions) / (1.0 + eff_dist / max(reach, 1.0))
        if score > best_score:
            best_score = score
            best_det = det

    if best_det is None:
        return None

    # Snap midway toward a nearby un-frozen killer defense inside Freeze splash radius (~75px).
    near_partner = next(
        (
            other for other in threats
            if other is not best_det
            and math.dist(best_det.center, other.center) <= cluster_gap
            and not any(math.dist(other.center, a) <= frozen_radius for a in avoid_points)
        ),
        None,
    )
    aim_pt = (
        middle([best_det.center, near_partner.center])
        if near_partner is not None
        else best_det.center
    )
    return aim_pt, best_det.label


def rocket_spear_in_range(
    hero_pt: Point | None,
    scan: DefenseScan | None,
    width: int = STANDARD_WIDTH,
) -> bool:
    """Return True iff the walking Royal Champion is within Rocket Spear throw range of a defense."""
    if hero_pt is None or scan is None or not scan.detections:
        return False
    defenses = [d for d in scan.detections if d.label not in BUFFER_LABELS] or list(scan.detections)
    nearest = min(math.dist(hero_pt, d.center) for d in defenses)
    return nearest <= scaled(ROCKET_SPEAR_RANGE_PX, width)


def giant_arrow_deploy_point(
    scan: DefenseScan | None,
    edges: dict[str, list[Point]],
    center: Point | None,
    width: int = STANDARD_WIDTH,
    allowed_sides: list[str] | tuple[str, ...] | None = None,
) -> tuple[Point, int, int] | None:
    """Find a perimeter point whose first-target Queen ray pierces maximum Air Defenses/key targets.

    Returns ``(deploy_point, ad_hits, total_hits)`` or ``None`` if no high-value collinear line exists.
    """
    if scan is None or not scan.detections:
        return None
    ads = scan.of("ad")
    if not ads:
        return None
    targets = scan.of(*tuple(GIANT_ARROW_WEIGHTS.keys()))
    all_buildings = [d.center for d in scan.detections]
    candidates = [
        p
        for s in (allowed_sides if allowed_sides is not None else edges.keys())
        for p in edges.get(s, [])
    ]
    if not candidates or not all_buildings:
        return None

    half_width = scaled(GIANT_ARROW_WIDTH_PX, width)
    min_ahead = -scaled(20.0, width)
    best: tuple[float, Point, int, int] | None = None

    for p in candidates:
        anchor = min(all_buildings, key=lambda b: math.dist(p, b))
        dx, dy = anchor[0] - p[0], anchor[1] - p[1]
        length = math.hypot(dx, dy)
        if length <= 1e-3:
            continue
        ux, uy = dx / length, dy / length
        ad_hits = 0
        total_hits = 0
        score = 0.0
        for det in targets:
            vx, vy = det.center[0] - p[0], det.center[1] - p[1]
            proj = vx * ux + vy * uy
            if proj < min_ahead:
                continue
            perp = abs(vx * uy - vy * ux)
            if perp <= half_width:
                total_hits += 1
                if det.label == "ad":
                    ad_hits += 1
                score += GIANT_ARROW_WEIGHTS.get(det.label, 1.0) * det.confidence
        if ad_hits == 0:
            continue
        if ad_hits >= 2:
            score += 2.5 * (ad_hits - 1)
        if best is None or score > best[0]:
            best = (score, p, ad_hits, total_hits)

    if best is None:
        return None
    best_score, best_pt, ad_hits, total_hits = best
    if ad_hits >= 2 or (ad_hits >= 1 and best_score >= 5.0):
        return best_pt, ad_hits, total_hits
    return None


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
