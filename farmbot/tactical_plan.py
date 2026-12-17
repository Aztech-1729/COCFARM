"""Defense-aware tactical attack planning built on top of ``tactical_vision``.

Translates detected enemy defenses (Air Defenses, Eagle Artillery, Infernos,
Scattershots, Monolith, Firespitters, Sweepers, X-Bows, Clan Castle, Town Hall)
and loot storages/collectors into entry vectors, 2-corner funnel anchors,
multi-target Lightning geometry, and deduplicated reactive Rage/Freeze/Heal/Poison
targeting across all Town Halls and armies.
"""

from __future__ import annotations

import math

from farmbot import lootspots, plan, tactical_vision
from farmbot.geometry import STANDARD_WIDTH, Point, middle, scaled
from farmbot.tactical_vision import CORE_PRIORITY, DefenseScan, Detection

AIR_WEIGHTS: dict[str, float] = {
    "hidden_tesla": 1.5,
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
    "hidden_tesla": 1.5,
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


def reinforcement_route(
    scan: DefenseScan, edges: dict[str, list[Point]], iso_ratio: float, retry: int = 0,
) -> tuple[str, list[Point], Detection] | None:
    """A short section of the nearest usable deployment line for a live building.

    Measure in map space, accounting for the compressed vertical axis. Confidence
    breaks close calls, so a weak match cannot pull a batch away from a clear one.
    A refused burst tries a different stretch, even on a one-sided base.
    """
    targets = [d for d in scan.detections
               if d.confidence >= .4 and (d.label in GROUND_WEIGHTS or d.label in AIR_WEIGHTS
                                         or d.label in BUFFER_LABELS)]
    if not targets:
        return None
    width = scan.image_size[0]

    def distance(point: Point, building: Detection) -> float:
        dx, dy = point[0] - building.center[0], point[1] - building.center[1]
        return math.hypot(dx, dy / max(.1, iso_ratio)) + scaled(44, width) * (1 - building.confidence)

    ranked = []
    for side, points in edges.items():
        for point in points:
            nearest = min(targets, key=lambda d: distance(point, d))
            ranked.append((distance(point, nearest), side, point, nearest))
    ranked.sort(key=lambda item: item[0])
    skipped = []
    for score, side, point, target in ranked:
        if any(math.dist(point, old) < scaled(32, width) for old in skipped):
            continue
        if len(skipped) < retry:
            skipped.append(point)
            continue
        # Keep the batch together. Do not alternate taps on opposite sides.
        nearby = [p for _, s, p, _ in ranked if s == side and math.dist(p, point) <= scaled(22, width)
                  and distance(p, target) <= score + scaled(14, width)
                  and all(math.dist(p, old) >= scaled(32, width) for old in skipped)]
        return side, nearby[:3], target
    return None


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
    sweeper_orientations: tuple = (),
) -> float:
    """Penalty for Air Sweepers near the entry side or blocking the push vector toward TH/core.

    Uses detected ``SweeperOrientation`` vectors when available so headwinds penalize >2x
    while approaching from behind a Sweeper applies only a mild proximity penalty.
    """
    sweepers = scan.air_sweepers
    if not sweepers:
        return 0.0
    reach = scaled(170.0, width)
    corridor_w = scaled(95.0, width)
    by_center = {getattr(o, "center", None): o for o in (sweeper_orientations or ())}
    push_dx = (target_pt[0] - side_pt[0]) if target_pt is not None else 0.0
    push_dy = (target_pt[1] - side_pt[1]) if target_pt is not None else 0.0
    push_mag = math.hypot(push_dx, push_dy)
    ux = (push_dx / push_mag) if push_mag > 1.0 else 0.0
    uy = (push_dy / push_mag) if push_mag > 1.0 else 0.0

    penalty = 0.0
    for sw in sweepers:
        orient = by_center.get(sw)
        dir_mult = 1.0
        if orient is not None and push_mag > 1.0 and getattr(orient, "confidence", 0.0) >= 0.35:
            sx, sy = orient.direction
            dot = sx * ux + sy * uy
            if dot <= -0.25:
                dir_mult = 2.15  # blowing straight against our push
            elif dot >= 0.35:
                dir_mult = 0.40  # blowing away from our entry
        if math.dist(side_pt, sw) <= reach:
            penalty += 0.45 * dir_mult
        if target_pt is not None:
            t, perp = _point_to_segment_perp(sw, side_pt, target_pt)
            if 0.05 <= t <= 0.95 and perp <= corridor_w:
                penalty += 1.25 * dir_mult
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
BUFFER_LABELS: tuple[str, ...] = ("collector", "gold_storage", "elixir_storage", "dark_storage", "army_camp", "builder_hut")
FLANK_LABELS: tuple[str, ...] = (
    *BUFFER_LABELS,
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
    *,
    sweeper_orientations: tuple = (),
    arm_params: dict[str, float | int] | None = None,
) -> list[str] | None:
    """Choose entry by Town Hall compartment, key defenses, storage buffers, and Air Sweeper cones."""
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
            w = weights.get(det.label, 0.35 if det.label in CORE_PRIORITY else 0.0)
            if not w:
                continue
            nearest = min(math.dist(det.center, p) for p in pts)
            score += w * det.confidence / (1.0 + nearest / norm)

        if th_det is not None:
            th_nearest = min(math.dist(th_det.center, p) for p in pts)
            th_weight = (4.2 if kind == "air" else 5.6) * float((arm_params or {}).get("th_weight_mult", 1.0))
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
            sweeper_mult = float((arm_params or {}).get("sweeper_mult", 1.0))
            score -= _sweeper_penalty(mid_pt, scan, width, compartment_pt, sweeper_orientations) * 0.35 * sweeper_mult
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


_DEFAULT_SPELL_TILES: dict[str, float] = {
    "rage": 5.0,
    "freeze": 3.5,
    "heal": 5.0,
    "poison": 4.0,
    "zap": 2.0,
}


def _scan_model_path(scan: DefenseScan | None):
    if scan is None or not getattr(scan, "model_name", ""):
        return None
    default = tactical_vision.default_model_path()
    candidate = default.with_name(f"{scan.model_name}.onnx")
    return candidate if candidate.is_file() else default


def _role_weight(
    scan: DefenseScan | None,
    group: str,
    label: str,
    fallback: dict[str, float] | None = None,
) -> float:
    weights = tactical_vision.role_weights(group, _scan_model_path(scan))
    if label in weights:
        return weights[label]
    if fallback and label in fallback:
        return fallback[label]
    return CORE_PRIORITY.get(label, 1.0)


def _base_radius(edges: dict[str, list[Point]], center: Point | None, width: int) -> float:
    outline = [p for pts in edges.values() for p in pts]
    if len(outline) >= 3:
        mid_pt = center or middle(outline)
        dists = sorted(math.dist(p, mid_pt) for p in outline)
        med = dists[len(dists) // 2]
        return max(scaled(180.0, width), min(scaled(420.0, width), med))
    return scaled(300.0, width)


def _spell_radius_px(
    scan: DefenseScan | None,
    spell_key: str,
    edges: dict[str, list[Point]],
    center: Point | None,
    width: int,
) -> float:
    tiles = tactical_vision.spell_tiles(spell_key, _scan_model_path(scan))
    if tiles is None:
        tiles = _DEFAULT_SPELL_TILES.get(spell_key, 4.0)
    tile_px = _base_radius(edges, center, width) / 22.0
    return max(scaled(20.0, width), tiles * tile_px)


def _corridor_axis(
    scan: DefenseScan | None,
    edges: dict[str, list[Point]],
    center: Point | None,
    sides: list[str],
    fallback: Point | None = None,
) -> tuple[Point, Point] | None:
    outline = [p for pts in edges.values() for p in pts]
    front = [p for s in sides for p in edges.get(s, [])]
    entry = middle(front) if front else fallback
    core_pt = tactical_core_point(scan, edges, center, sides) or center or (middle(outline) if outline else None)
    if entry is None or core_pt is None or math.dist(entry, core_pt) < 12.0:
        return None
    return entry, core_pt


def _corridor_metrics(pt: Point, axis: tuple[Point, Point] | None) -> tuple[float, float]:
    if axis is None:
        return 0.5, 0.0
    return _point_to_segment_perp(pt, axis[0], axis[1])


def _cluster_splash_candidates(
    dets: tuple[Detection, ...] | list[Detection],
    role_group: str,
    radius_px: float,
    scan: DefenseScan | None,
    avoid_points: list[Point],
    min_avoid_dist: float,
    *,
    fallback_weights: dict[str, float] | None = None,
    corridor: tuple[Point, Point] | None = None,
    max_perp: float | None = None,
    t_range: tuple[float, float] = (-0.25, 1.35),
    anchor: Point | None = None,
    anchor_reach: float | None = None,
) -> list[tuple[float, Point]]:
    """Score single-target and midpoint splash anchors by total weighted coverage."""
    if not dets:
        return []
    anchors: list[Point] = []
    for i, d in enumerate(dets):
        anchors.append(d.center)
        for other in dets[i + 1 :]:
            if math.dist(d.center, other.center) <= radius_px * 1.25:
                anchors.append(middle([d.center, other.center]))

    scored: list[tuple[float, Point]] = []
    seen_pts: set[Point] = set()
    t_lo, t_hi = t_range
    for cand in anchors:
        if cand in seen_pts or not _not_near(cand, avoid_points, min_avoid_dist):
            continue
        seen_pts.add(cand)
        if anchor is not None and anchor_reach is not None and math.dist(cand, anchor) > anchor_reach:
            continue
        t_proj, perp = _corridor_metrics(cand, corridor)
        if corridor is not None:
            if t_proj < t_lo or t_proj > t_hi:
                continue
            if max_perp is not None and perp > max_perp:
                continue
        cover_w = sum(
            _role_weight(scan, role_group, d.label, fallback_weights) * d.confidence
            for d in dets
            if math.dist(d.center, cand) <= radius_px
        )
        if cover_w <= 0.0:
            continue
        # Soft corridor bonus keeps spells aligned with the push vector without rigid tunnel vision.
        align_mult = 1.0 / (1.0 + (perp / max(radius_px * 1.15, 1.0)) ** 2) if corridor is not None else 1.0
        dist_mult = 1.0 / (1.0 + math.dist(cand, anchor) / max(anchor_reach or radius_px * 3.0, 1.0)) if anchor is not None else 1.0
        scored.append((cover_w * align_mult * dist_mult, cand))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored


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
    pool = priority_dets or [d for d in scan.detections if d.label in CORE_PRIORITY]
    if not pool:
        return None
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
    *,
    scan: DefenseScan | None = None,
    width: int = STANDARD_WIDTH,
    arm_params: dict[str, float | int] | None = None,
) -> list[tuple[float, Point]]:
    """Build progressively deeper Rage drop waypoints locked onto the active push corridor."""
    gap = gap * float((arm_params or {}).get("rage_gap_mult", 1.0))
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
    # Stay inside the interior push zone instead of overshooting far past core.
    max_span = min(max(dist, 160.0) * 1.08, _base_radius(edges, center, width) * 1.45)
    steps = (0.30, 0.58, 0.84, 1.05)
    axis = ((fx, fy), (round(fx + ux * max_span), round(fy + uy * max_span)))
    rage_r = _spell_radius_px(scan, "rage", edges, center, width)
    min_gap = max(rage_r * 0.90, scaled(RAGE_AVOID_PX * 0.75, width))
    rage_pool = scan.of(*RAGE_TARGETS) if scan is not None else ()

    scheduled: list[Point] = []
    out: list[tuple[float, Point]] = []
    for i in range(max(count, 1)):
        s_t = steps[min(i, len(steps) - 1)]
        pt = (round(fx + ux * max_span * s_t), round(fy + uy * max_span * s_t))
        if rage_pool:
            candidates = _cluster_splash_candidates(
                rage_pool,
                "rage",
                rage_r,
                scan,
                scheduled,
                min_gap,
                corridor=axis,
                max_perp=rage_r * 1.45,
                t_range=(max(-0.05, s_t - 0.24), min(1.15, s_t + 0.24)),
                anchor=pt,
                anchor_reach=max(rage_r * 2.0, scaled(160.0, width)),
            )
            if candidates:
                pt = candidates[0][1]
        scheduled.append(pt)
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


def tactical_zap_quake_plan(
    scan: DefenseScan | None,
    edges: dict[str, list[Point]],
    sides: list[str],
    width: int = STANDARD_WIDTH,
    template_ads: list[Point] = (),
    eq_count: int = 0,
) -> tuple[list[Point], list[Point]]:
    """Return ``(quake_spots, zap_spots)`` combining Earthquake 4.7-tile clusters with Lightning aims."""
    zap_spots = tactical_zap_spots(scan, edges, sides, width, template_ads)
    if eq_count <= 0 or scan is None or not scan.detections:
        return [], zap_spots
    eq_r = _spell_radius_px(scan, "heal", edges, None, width) * 0.94  # ~4.7 tiles
    eq_targets = scan.of("ad", "inferno", "scattershot", "monolith", "eagle", "airsweeper")
    if len(eq_targets) < 2:
        return [], zap_spots
    scored = _cluster_splash_candidates(eq_targets, "zap", eq_r, scan, [], eq_r * 1.4)
    quake_spots = [pt for _, pt in scored[:eq_count]]
    return quake_spots, zap_spots


def tactical_siege_spot(
    scan: DefenseScan | None,
    edges: dict[str, list[Point]],
    center: Point | None,
    sides: list[str],
    width: int = STANDARD_WIDTH,
) -> Point | None:
    """Pick perimeter Siege deploy point aligned on the highest-value ray toward Town Hall / core."""
    if scan is None or not scan.detections:
        return None
    front = [p for s in sides for p in edges.get(s, [])]
    if not front:
        return None
    th_dets = scan.of("townhall", "th13")
    target = th_dets[0].center if th_dets else (tactical_core_point(scan, edges, center, sides) or center)
    if target is None:
        return None
    corridor_r = _base_radius(edges, center, width) / 22.0 * 3.2
    high_val = scan.of("townhall", "th13", "eagle", "monolith", "scattershot", "inferno", "ad", "xbow")
    best_pt: Point | None = None
    best_score = -1.0
    for pt in front:
        ax_len = math.dist(pt, target)
        if ax_len < 12.0:
            continue
        val = 0.0
        for det in high_val:
            t_proj, perp = _point_to_segment_perp(det.center, pt, target)
            if 0.0 <= t_proj <= 1.15 and perp <= corridor_r:
                val += _role_weight(scan, "core", det.label) * det.confidence
        score = val / (1.0 + ax_len / max(scaled(400.0, width), 1.0))
        if score > best_score:
            best_score = score
            best_pt = pt
    return best_pt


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


def threatens_army(det: Detection, scan: DefenseScan, army_kind: str | None = None) -> bool:
    """Filter scouting landmarks out of live damage and Freeze decisions."""
    if det.label == "clancastle" or (det.label == "ad" and army_kind == "ground"):
        return False
    if det.label in ("townhall", "th13"):
        level = getattr(scan, "townhall_level", None) or getattr(det, "level", None)
        return level is None or level >= 12
    return True


def tactical_freeze_threat_near_troops(
    scan: DefenseScan | None,
    live_troops: Point | None,
    hurt_spot: Point | None,
    edges: dict[str, list[Point]],
    center: Point | None,
    avoid_points: tuple[Point, ...] | list[Point] = (),
    width: int = STANDARD_WIDTH,
    *,
    inferno_modes: dict[Point, str] | None = None,
    hazards: list[dict] | None = None,
    arm_params: dict[str, float | int] | None = None,
) -> tuple[Point, str] | None:
    """Return an uncovered heavy defense actively threatening live or hurt troops, or ``None``."""
    freeze_r = _spell_radius_px(scan, "freeze", edges, center, width)
    frozen_radius = max(freeze_r * 1.15, scaled(72.0, width))
    if scan is None or not scan.detections or (live_troops is None and hurt_spot is None):
        return None
    # The castle is a scouting landmark. It cannot fire at a tracked group.
    threats = [d for d in scan.of(*FREEZE_THREATS) if threatens_army(d, scan)]
    if not threats:
        return None

    # A midpoint must actually cover both centers, including on small bases.
    cluster_gap = freeze_r * 1.45
    freeze_bias = float((arm_params or {}).get("freeze_bias", 1.0))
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
        weight = _role_weight(scan, "freeze", det.label, FREEZE_KILLER_WEIGHT) / 20.0 * freeze_bias
        if det.label == "inferno" and inferno_modes and inferno_modes.get(det.center) == "single":
            weight *= 1.35
        # Beams only rerank a live tower already in range of a friendly group.
        # A bright wall or a line on an empty field must never become a target.
        if live_troops and det.label in ("inferno", "monolith") and any(
            h.get("kind") == "beam" and h.get("p1") and h.get("p2")
            and any(math.dist(a, det.center) < scaled(40, width)
                    and math.dist(b, live_troops) < scaled(60, width)
                    for a, b in ((h["p1"], h["p2"]), (h["p2"], h["p1"])))
            for h in hazards or ()
        ):
            weight *= 1.5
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

    # Split the effect only when the second defense also fits.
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
    defenses = AIR_WEIGHTS.keys() | GROUND_WEIGHTS.keys()
    return any(d.label in defenses and d.label != "clancastle"
               and math.dist(hero_pt, d.center) <= scaled(ROCKET_SPEAR_RANGE_PX, width)
               for d in scan.detections)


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
    *,
    inferno_modes: dict[Point, str] | None = None,
    hazards: list[dict] | None = None,
    arm_params: dict[str, float | int] | None = None,
) -> Point | None:
    """Compute a smart, non-redundant target point for Freeze, Rage, Heal, or Poison."""
    avoid = list(avoid_points or ())
    poison_spots = [h["spot"] for h in (hazards or ()) if h.get("kind") == "th_poison" and h.get("spot") is not None]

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
        freeze_r = _spell_radius_px(scan, "freeze", edges, center, width)
        avoid_r = max(freeze_r * 1.25, scaled(FREEZE_AVOID_PX, width))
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
                    def _frz_val(d: Detection) -> float:
                        w = _role_weight(scan, "freeze", d.label) * d.confidence
                        if d.label == "inferno" and inferno_modes and inferno_modes.get(d.center) == "single":
                            w *= 1.35
                        return w

                    best = max(
                        candidates,
                        key=lambda t: (
                            _frz_val(t)
                            + 0.35
                            * sum(
                                _frz_val(other)
                                for other in candidates
                                if other is not t and math.dist(other.center, t.center) <= freeze_r
                            )
                        )
                        / (1.0 + math.dist(t.center, live_troops) / max(strike_r, 1.0)),
                    )
                    # Snap midpoint only when twin heavy threats tightly share a single Freeze footprint.
                    partner = next(
                        (
                            other for other in candidates
                            if other is not best
                            and math.dist(other.center, best.center) <= freeze_r * 0.72
                            and _role_weight(scan, "freeze", other.label) >= 65.0
                        ),
                        None,
                    )
                    return middle([best.center, partner.center]) if partner is not None else best.center
                return fresh[0].center
        return fallback or tactical_core_point(scan, edges, center, sides) or live_threats

    if role in ("push", "heroic"):
        rage_r = _spell_radius_px(scan, "rage", edges, center, width)
        avoid_r = max(rage_r * 1.15, scaled(RAGE_AVOID_PX, width))
        look_r = scaled(RAGE_LOOKAHEAD_PX, width)
        rage_lead = float((arm_params or {}).get("rage_lead", 0.45))
        corridor = _corridor_axis(scan, edges, center, sides, fallback or center)
        max_perp = rage_r * 1.9
        # Keep TH Poison clearance separate from prior Rage spacing so nearby Infernos still qualify.
        poison_clear_r = max(rage_r * 0.82, scaled(62.0, width))

        def _rage_ok(pt: tuple[int, int] | None, a_dist: float = avoid_r) -> bool:
            if pt is None:
                return False
            if avoid and not _not_near(pt, avoid, a_dist):
                return False
            return not poison_spots or _not_near(pt, poison_spots, poison_clear_r)

        def _first_clear(scored: list[tuple[float, tuple[int, int]]]) -> tuple[int, int] | None:
            for _, cand in scored:
                if _rage_ok(cand):
                    return cand
            return None

        if live_troops is not None:
            target = None
            if scan is not None:
                all_targets = scan.of(*RAGE_TARGETS)
                uncovered = [d for d in all_targets if _rage_ok(d.center, avoid_r * 0.7)] or all_targets
                nearby = [d for d in uncovered if math.dist(d.center, live_troops) <= look_r]
                pool = nearby or uncovered
                if corridor is not None:
                    aligned = [d for d in pool if _corridor_metrics(d.center, corridor)[1] <= max_perp]
                    if aligned:
                        pool = aligned
                if pool:
                    best = max(
                        pool,
                        key=lambda d: (
                            _role_weight(scan, "rage", d.label) * d.confidence
                            + 0.30
                            * sum(
                                _role_weight(scan, "rage", other.label) * other.confidence
                                for other in pool
                                if other is not d and math.dist(other.center, d.center) <= rage_r * 0.85
                            )
                        )
                        / (1.0 + math.dist(d.center, live_troops) / max(look_r, 1.0)),
                    )
                    target = best.center
            if target is None:
                target = fallback or tactical_core_point(scan, edges, center, sides) or center
            if target is not None and math.dist(live_troops, target) >= 12.0:
                lead_pt = (
                    round(live_troops[0] + (target[0] - live_troops[0]) * rage_lead),
                    round(live_troops[1] + (target[1] - live_troops[1]) * rage_lead),
                )
                if _rage_ok(lead_pt):
                    return lead_pt
                if _rage_ok(target):
                    return target
                # Advance cleanly toward target just outside prior Rage radius.
                dx, dy = target[0] - live_troops[0], target[1] - live_troops[1]
                d_len = math.hypot(dx, dy) or 1.0
                step_pt = (
                    round(live_troops[0] + dx / d_len * min(d_len, rage_r * 0.95)),
                    round(live_troops[1] + dy / d_len * min(d_len, rage_r * 0.95)),
                )
                if _rage_ok(step_pt):
                    return step_pt
            if _rage_ok(live_troops):
                return live_troops

        # Corridor-constrained splash cluster fallback (zero far-corner random jumps).
        if fallback is not None and _rage_ok(fallback):
            if not edges or _interior_depth(fallback, edges, center) <= 0.85:
                return fallback
        if scan is not None and scan.detections:
            raw_pool = scan.of(*RAGE_TARGETS) or scan.of(*CORE_PRIORITY)
            rage_pool = [d for d in raw_pool if _not_near(d.center, poison_spots, poison_clear_r * 0.65)] or raw_pool
            core_anchor = (corridor[1] if corridor is not None else None) or center or fallback
            scored_corridor = _cluster_splash_candidates(
                rage_pool,
                "rage",
                rage_r,
                scan,
                avoid,
                avoid_r,
                corridor=corridor,
                max_perp=max_perp,
                t_range=(-0.10, 1.25),
                anchor=core_anchor,
                anchor_reach=rage_r * 3.5,
            )
            best_corridor = _first_clear(scored_corridor)
            if best_corridor is not None:
                return best_corridor
            # Step cleanly forward along the active push ray rather than jumping to an unrelated far corner.
            if corridor is not None:
                ex, ey = corridor[0]
                cx, cy = corridor[1]
                cdx, cdy = cx - ex, cy - ey
                cdist = math.hypot(cdx, cdy) or 1.0
                ux, uy = cdx / cdist, cdy / cdist
                for mult in (1.05, 1.45, 1.85, 0.75):
                    cand = (round(cx + ux * rage_r * mult), round(cy + uy * rage_r * mult))
                    if (not edges or _interior_depth(cand, edges, center) <= 0.82) and _rage_ok(cand, avoid_r * 0.85):
                        return cand
            scored_core = _cluster_splash_candidates(
                rage_pool,
                "rage",
                rage_r,
                scan,
                avoid,
                avoid_r,
                anchor=core_anchor,
                anchor_reach=rage_r * 2.4,
            )
            best_core = _first_clear(scored_core)
            if best_core is not None:
                return best_core
        core_pt = fallback or tactical_core_point(scan, edges, center, sides)
        if core_pt is not None and not _rage_ok(core_pt, avoid_r * 0.5) and corridor is not None:
            ex, ey = corridor[0]
            cx, cy = corridor[1]
            cdx, cdy = cx - ex, cy - ey
            cdist = math.hypot(cdx, cdy) or 1.0
            ux, uy = cdx / cdist, cdy / cdist
            for mult in (1.1, 1.5, -0.9):
                cand = (round(core_pt[0] + ux * rage_r * mult), round(core_pt[1] + uy * rage_r * mult))
                if _not_near(cand, poison_spots, poison_clear_r):
                    return cand
        return core_pt

    return fallback or tactical_core_point(scan, edges, center, sides)
