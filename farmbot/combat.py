"""Decisions for the optional balanced and max-stars home attack objectives."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from farmbot import plan, tactical_plan as tactical
from farmbot.geometry import Point, middle, scaled
from farmbot.tactical_vision import DefenseScan


def settings(cfg, for_stars, push):
    """Apply per-battle overrides without changing saved farming or war settings."""
    attack = cfg.attack
    if attack.objective == "farming":
        return cfg, for_stars, push
    full = attack.objective == "max_stars"
    attack = replace(
        attack,
        league_bonus=False,
        placement="tactical",
        unit_roles=True,
        concurrent_speed_up=False,
        ability_health=attack.ability_health or 0.4,
        star_focus="side" if attack.star_focus == "spread" else attack.star_focus,
    )
    return replace(cfg, attack=attack), full or for_stars, full or push


def matchup(names, own, enemy):
    """Use visible unit families, with a shared bucket for unrecognized armies."""
    signature = "+".join(sorted(set(names))) or "unknown"
    gap = "unknown"
    if own and enemy:
        gap = "equal" if own == enemy else ("up" if own < enemy else "down")
    return f"{signature}|{gap}"


@dataclass(frozen=True)
class Route:
    sides: tuple[str, ...]
    start: Point
    score: float

    def air_opening(self, unit, points, scan):
        """Bias the first taps only. Preserve the normal refusal and retry stream."""
        if unit not in ("balloon", "dragon", "electro_dragon") or not points:
            return []
        if unit == "balloon":
            targets = [
                d.center
                for d in scan.detections
                if d.label in tactical.AIR_WEIGHTS
                and d.confidence >= 0.55
                and d.label not in ("clancastle", "townhall", "th13", "airsweeper")
            ]
            if not targets:
                return []
            target = min(targets, key=lambda pt: math.dist(pt, self.start))
        else:
            target = self.start
        return sorted(
            points, key=lambda pt: math.dist(pt, target) + 0.3 * math.dist(pt, self.start)
        )[:3]

    def corridor(self, edges, width):
        # Keep enough legal alternatives for rejected taps and the two flanks.
        result = dict(edges)
        for side in self.sides:
            points = edges[side]
            radius = sorted(math.dist(self.start, p) for p in points)[min(len(points) - 1, 5)]
            result[side] = [
                p for p in points if math.dist(self.start, p) <= max(radius, scaled(125, width))
            ]
        return result


def routes(
    scan,
    edges,
    origins,
    sides,
    kind,
    units,
    sweepers,
    modes,
    params,
    ratio=0.75,
    *,
    heroes=0,
    siege=False,
):
    """Estimate exposure along each possible entry, core approach and exit.

    Distances are screen-width relative and compensate for vertical map compression.
    Only deployment points supplied by the zone detector may become entry points.
    """
    usable = [
        s for s in plan.RING if s in sides and origins.get(s) in plan.TRUSTED and edges.get(s)
    ]
    buildings = [d for d in scan.detections if d.confidence >= 0.45]
    if not usable or len(buildings) < 5:
        return []
    width = scan.image_size[0]
    air = kind == "air"
    weights = tactical.AIR_WEIGHTS if air else tactical.GROUND_WEIGHTS
    halls = scan.of("townhall", "th13")
    core = middle([d.center for d in buildings])
    goal = halls[0].center if halls else core
    scale = max(1, scaled(100, width))
    aspect = max(0.1, ratio)

    def distance(a, b):
        return math.hypot(a[0] - b[0], (a[1] - b[1]) / aspect) / scale

    # Sample five distinct positions per side and the four shared corners.
    candidates = []
    for side in usable:
        points = sorted(set(edges[side]))
        for start in dict.fromkeys(points[round(i * (len(points) - 1) / 6)] for i in range(1, 6)):
            candidates.append(((side,), start))
        other = plan.RING[(plan.RING.index(side) + 1) % len(plan.RING)]
        if other in usable:
            a, b = min(
                ((a, b) for a in points for b in edges[other]), key=lambda pair: distance(*pair)
            )
            if distance(a, b) <= 2:
                candidates.append(((side, other), middle([a, b])))

    # Limited support makes a long, exposed approach more expensive.
    vulnerability = 1.0 + (0.15 if heroes < 2 else 0.0) + (0.10 if not siege else 0.0)
    ranked = []
    for pair, start in candidates:
        # A direct line to an offset hall can strand the opposite flank.
        aim = middle([goal, goal, core])
        exposure = peak = density = 0.0
        lane = []
        for i in range(1, 8):
            pos = tuple(a + (b - a) * i / 5 for a, b in zip(start, aim))
            lane.append(pos)
            danger = nearby = 0.0
            for d in buildings:
                r = distance(pos, d.center)
                if r < 0.85:
                    nearby += d.confidence
                if r < 1.8:
                    if not tactical.threatens_army(d, scan, kind):
                        continue
                    risk = weights.get(d.label, 0.0) * d.confidence
                    if d.label == "inferno" and modes.get(d.center) == "multi":
                        risk *= 1.25
                    danger += risk * (1 - r / 1.8)
            exposure += danger
            peak = max(peak, danger)
            density += min(nearby, 3.0)
        cleanup = max(min(distance(d.center, p) for p in lane) for d in buildings)
        headwind = tactical._sweeper_penalty(start, scan, width, aim, sweepers) if air else 0.0
        score = (
            density * (0.23 if "electro_dragon" in units else 0.08)
            - distance(start, goal) * params.get("th_weight_mult", 1.0)
            - vulnerability * exposure * 0.065
            - peak * 0.22
            - cleanup * 0.6
            - headwind * params.get("sweeper_mult", 1.0)
        )
        ranked.append(Route(pair, start, score))
    return sorted(ranked, key=lambda route: -route.score)


@dataclass
class Battlefield:
    """Remember scout positions. A missed box is never itself a targeting location."""

    scout: DefenseScan
    misses: dict[Point, int] = field(default_factory=dict)
    stamp: float = -math.inf
    latest: DefenseScan | None = None

    def update(self, scan, stamp):
        if (
            stamp <= self.stamp
            or not scan
            or scan.image_size != self.scout.image_size
            or not scan.detections
        ):
            return
        # A long gap, obstructed view or camera pan cannot establish two
        # consecutive misses. Align on the buildings that remain visible.
        radius = scaled(22, scan.image_size[0])
        if stamp - self.stamp > 2.0:
            self.misses.clear()
        self.stamp, self.latest = stamp, scan
        # Even another class at the same location could indicate a standing building.
        visible = {d.center for d in self.scout.detections
                   if any(math.dist(d.center, other.center) <= radius for other in scan.detections)}
        if len(visible) * 2 < len(self.scout.detections):
            self.misses.clear()
            return
        for d in self.scout.detections:
            self.misses[d.center] = 0 if d.center in visible else self.misses.get(d.center, 0) + 1

    def flanks(self, ends):
        width = self.scout.image_size[0]
        points = [d.center for d in self.scout.detections if d.confidence >= 0.6]
        if not points:
            return ()
        targets = tuple(min(points, key=lambda p: math.dist(p, end)) for end in ends)
        if len(set(targets)) < 2 or any(
            math.dist(p, end) > scaled(155, width) for p, end in zip(targets, ends)
        ):
            return ()
        return targets

    def pressure(self, battle, now):
        """A currently tracked group under overlapping fire, with visible injuries."""
        if (
            not self.latest
            or not 0 <= now - self.stamp <= 0.8
            or not 0 <= now - battle.stamp <= 0.3
        ):
            return False
        reach = scaled(135, self.latest.image_size[0])
        for pack in battle.packs:
            if not (pack.friendly and pack.seen >= 3 and len(pack.bars) >= 3 and pack.injured >= 2):
                continue
            threats = [
                d
                for d in self.latest.detections
                if d.label in tactical.FREEZE_THREATS
                and tactical.threatens_army(d, self.latest, battle.army_kind)
                and d.confidence >= 0.5
                and math.dist(d.center, pack.point) <= reach
                and not any(
                    key in ("freeze", "ice") and math.dist(pt, d.center) <= radius
                    for key, pt, radius, _ in battle.effects
                )
            ]
            if len(threats) >= 2:
                return True
        return False
