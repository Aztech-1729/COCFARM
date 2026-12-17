"""Battle-local spell decisions. A missing observation always means hold."""
from __future__ import annotations

import math
import os
from pathlib import Path
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from farmbot import tactical_plan as plan, tactical_vision
from farmbot.geometry import Point, middle, scaled

# Minimum spacing between charges. Area reservations are separate from card cooldowns.
GAPS = {"rage": 9., "haste": 5., "heal": 7., "freeze": 5., "ice": 5., "poison": 8.,
        "clone": 8., "invisible": 5.}
DURATION = {**GAPS, "rage": 12., "haste": 10.}
KEYS = {"rage_spell": "rage", "haste_spell": "haste", "healing_spell": "heal",
        "freeze_spell": "freeze", "ice_block_spell": "ice", "poison_spell": "poison"}
EXTENDED_KEYS = {**KEYS, "clone_spell": "clone", "invisibility_spell": "invisible"}
MAX_AGE = .30  # hard limit at the battlefield tap, including inference
CANDIDATE_AGE = .55  # a candidate only selects a card, then must be re-observed


@dataclass
class Pack:
    point: Point
    bars: list[Point]
    hurt: int
    seen: int = 1
    injured: int = 0
    velocity: Point = (0., 0.)
    origin: str = ""
    friendly: bool = False
    motion: bool = False
    anchor: Point | None = None
    moved_at: float = -math.inf


def _project(pack, dt, width):
    """Short bounded prediction for association only. Never a cast location."""
    speed = math.hypot(*pack.velocity)
    lead = min(max(0., dt), .45, scaled(32, width) / max(speed, 1.))
    return tuple(round(x + v * lead) for x, v in zip(pack.point, pack.velocity))


def _bars(binary, width):
    """Reject specks, vertical effects and irregular blobs before grouping."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary)
    x, y, w, h, area = stats[1:].astype(float).T
    keep = ((w >= scaled(7, width)) & (w <= scaled(43, width)) & (h >= 2)
            & (h <= scaled(7, width)) & (w >= 3 * h) & (area >= .76 * w * h))
    return [(round(left + bw / 2), round(top + bh / 2)) for left, top, bw, bh in stats[1:][keep, :4]]


def _groups(green, hurt, radius):
    # Never turn screen clutter into a huge quadratic search.
    if len(green) + len(hurt) > 100:
        return []
    remaining = set(green + hurt)
    damaged = set(hurt)
    groups = []
    while len(remaining) >= 2:
        nearby = max(([p for p in remaining if math.dist(p, q) <= radius]
                      for q in sorted(remaining)), key=len)
        if len(nearby) < 2:
            break
        remaining.difference_update(nearby)
        center = middle(nearby)
        groups.append(Pack(center, nearby, len(damaged.intersection(nearby))))
    return groups


@dataclass
class Battle:
    edges: dict
    center: Point | None
    scout: np.ndarray | None
    packs: list[Pack] = field(default_factory=list)
    entries: list = field(default_factory=list)
    effects: list = field(default_factory=list)
    last: dict = field(default_factory=dict)
    enemy: Point | None = None
    enemy_seen: int = 0
    stamp: float = -math.inf
    pending_until: float = 0.
    spell_selected: bool = False
    previous: np.ndarray | None = None
    reference: np.ndarray | None = None
    earlier: np.ndarray | None = None
    debug_at: float = -math.inf
    message_at: float = -math.inf

    # Unmatched observations can reconnect on the next look, never serve as targets.
    missed: list[Pack] = field(default_factory=list)
    missed_at: float = -math.inf
    next_scan: float = 0.
    debug: str = field(default_factory=lambda: os.getenv("COCFARM_SPELL_OVERLAY", ""))

    landings: list[tuple[Point, float]] = field(default_factory=list)
    height: int = 0
    params: dict = field(default_factory=dict)
    hazards: list = field(default_factory=list)
    army_kind: str | None = None
    infernos: dict = field(default_factory=dict)

    def gap(self, key):
        return GAPS[key] * (self.params.get("rage_gap_mult", 1.) if key == "rage" else 1.)

    def confirm_drop(self, batch, stamp, width):
        """A verified cluster can establish a lane, never a spell target by itself."""
        nearby = max(([p for p in batch if math.dist(p, q) <= scaled(58, width)] for q in batch),
                     key=len, default=[])
        if len(nearby) >= 2:
            self.landings = [(pt, at) for pt, at in self.landings if stamp - at < 3.]
            self.landings.append((middle(nearby), stamp))

    def write_overlay(self, frame, scan, target, message):
        path = Path(self.debug)
        if path.suffix.lower() not in (".jpeg", ".jpg"):
            self.debug = ""
            return
        # Multiple farms can emit overlays simultaneously. Never share a staging file.
        from tempfile import NamedTemporaryFile

        tmp = None
        try:
            data = cv2.imencode(".jpg", self.overlay(frame, scan, target, message))[1]
            with NamedTemporaryFile(dir=path.parent, delete=False) as out:
                tmp = Path(out.name)
                out.write(data.tobytes())
            tmp.replace(path)
        except (OSError, cv2.error):
            self.debug = ""
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass

    def _motion_groups(self, frame, mask, dt):
        """Find sustained fighting along the deployed lanes even without HP bars.

        Compare two fresh frames and the pre-deploy scout. Work at quarter size;
        keep motion separate from bar counts so it cannot invent damaged troops.
        """
        if not self.entries or self.scout is None or self.scout.shape != frame.shape:
            return []
        h, w = frame.shape[:2]
        size = (w // 4, h // 4)
        if min(size) < 16:
            return []
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        old = self.earlier if dt < .22 and self.earlier is not None else self.previous
        self.earlier, self.previous = self.previous, small
        if old is None or old.shape != small.shape or dt > 1.6:
            self.earlier = None
            return []
        delta = cv2.absdiff(small, old)
        changed = cv2.inRange(delta, (0, 0, 0), (34, 34, 34)) == 0
        if changed.mean() > .35:  # popup, zoom, camera jump or scene transition
            return []
        if self.reference is None:
            self.reference = cv2.resize(self.scout, size, interpolation=cv2.INTER_AREA)
        diff = cv2.absdiff(small, self.reference)
        changed &= cv2.inRange(diff, (0, 0, 0), (45, 45, 45)) == 0
        inside = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        # The loot mask is inset. Include troops just crossing the deployment line.
        pad = max(3, round(scaled(15, w)))
        inside = cv2.dilate(inside, np.ones((pad, pad), np.uint8))
        inside[:round(h*.14/4)] = 0
        inside[round(h*.73/4):] = 0
        inside[:round(h*.33/4), :round(w*.23/4)] = 0
        inside[:round(h*.33/4), round(w*.77/4):] = 0
        # Troops turn toward the next building. Continue a confirmed moving
        # group around a bend, without opening up the entire map to animations.
        lanes = np.zeros_like(inside)
        core = self.center or (w/2, h*.46)
        end = tuple(round(a/4) for a in core)
        for entry, _ in self.entries:
            start = tuple(round(a/4) for a in entry)
            cv2.line(lanes, start, end, 255, max(4, round(scaled(42, w))))
        support = np.zeros_like(inside)
        anchors = [_project(p, dt, w) for p in self.packs if p.friendly and p.seen >= 2 and dt <= .85]
        # A lost HP bar can leave the next motion cluster outside the original
        # deployment lane. Restrict reacquisition to one missed observation.
        gap = self.stamp - self.missed_at
        if 0 < gap <= .55:
            anchors += [_project(p, gap, w) for p in self.missed if p.friendly and p.seen >= 3]
        anchors += [pt for pt, _ in self.landings]
        for point in anchors:
            xy = tuple(round(a/4) for a in point)
            cv2.circle(support, xy, round(scaled(74, w)/4), 255, -1)
        # Small late-game groups occupy only a few cells at quarter resolution.
        # Lower the density requirement locally around verified drops and tracks.
        motion = (changed & (inside != 0) & ((lanes | support) != 0)).astype(np.uint8)
        reach = max(4, round(scaled(38, w)/4))
        kernel = (2*reach+1, 2*reach+1)
        density = cv2.boxFilter(motion, cv2.CV_32F, kernel, normalize=False,
                                borderType=cv2.BORDER_CONSTANT)
        density[support != 0] *= 2.0
        groups = []
        for _ in range(3):
            _, peak, _, (x, y) = cv2.minMaxLoc(density)
            if peak < max(12, .045 * kernel[0]**2):
                break
            left, top = max(0, x-reach), max(0, y-reach)
            ys, xs = np.nonzero(motion[top:y+reach+1, left:x+reach+1])
            cv2.circle(density, (x, y), reach*3, 0, -1)
            if len(xs) < 10:
                continue
            # Two units can travel abreast. Keep a minimum span on both
            # axes to reject thin flashes and a longer span for small pairs.
            short, long = sorted((np.ptp(xs), np.ptp(ys)))
            if short < reach*.5 and not (support[y, x] and short >= reach*.3 and long >= reach*.8):
                continue
            point = (round((left+xs.mean())*4), round((top+ys.mean())*4))
            if any(math.dist(point, p.point) < scaled(80, w) for p in groups):
                continue
            # Never start a new track from an active spell animation. A group
            # already approaching it can continue through its own Rage.
            if any(math.dist(point, p) < r for _, p, r, _ in self.effects) and not any(
                p.motion and math.dist(point, p.point) < scaled(48, w) for p in self.packs
            ):
                continue
            groups.append(Pack(point, [], 0, motion=True))
        return groups

    def observe(self, frame, mask, stamp):
        if stamp <= self.stamp:
            return
        last_stamp = self.stamp
        dt, self.stamp = stamp - last_stamp, stamp
        h, w = frame.shape[:2]
        self.height = h
        self.landings = [(pt, at) for pt, at in self.landings if 0 <= stamp - at <= 3.]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask[:int(h * .12)] = 0
        mask[int(h * .76):] = 0
        mask[:int(h * .3), :int(w * .2)] = 0
        mask[:int(h * .3), int(w * .8):] = 0
        moving = self._motion_groups(frame, mask, dt)
        if self.scout is not None and self.scout.shape == frame.shape:
            diff = cv2.absdiff(frame, self.scout)
            mask[cv2.inRange(diff, (0, 0, 0), (36, 36, 36)) != 0] = 0
        green = _bars(cv2.inRange(hsv, (34, 80, 155), (98, 255, 255)) & mask, w)
        hurt = _bars(cv2.inRange(hsv, (11, 140, 165), (33, 255, 255)) & mask, w)
        red = _bars((cv2.inRange(hsv, (0, 165, 155), (7, 255, 255))
                     | cv2.inRange(hsv, (173, 165, 155), (179, 255, 255))) & mask, w)
        previous = self.packs.copy() if dt <= 1.6 else []
        self.packs = []
        groups = _groups(green, hurt, scaled(57, w))
        for group in moving:
            if not any(p.hurt < len(p.bars) and math.dist(p.point, group.point) < scaled(60, w)
                       for p in groups):
                groups.append(group)
        for pack in groups:
            pack.friendly = pack.motion or pack.hurt < len(pack.bars)
            # A health bar can flash on and off while the same fight continues.
            # Prefer like evidence, then a close green-bar / lane-motion match.
            prev = None
            for pool, elapsed in ((previous, dt), (self.missed, stamp - self.missed_at)):
                if elapsed > (.65 if pool is self.missed else 1.6):
                    continue
                matches = []
                for candidate in pool:
                    cross = candidate.motion != pack.motion
                    if cross and (not pack.friendly or elapsed > .55
                                  or (not candidate.friendly and not candidate.motion)):
                        continue
                    if not pack.motion and elapsed > .85:
                        continue
                    limit = min(85, 33 + 75 * elapsed) if pack.motion else 12 + 75 * elapsed
                    distance = math.dist(candidate.point, pack.point)
                    if distance <= scaled(36 if cross else limit, w):
                        expected = _project(candidate, elapsed, w)
                        matches.append((cross, math.dist(expected, pack.point), candidate))
                if matches:
                    _, _, prev = min(matches, key=lambda item: item[:2])
                    pool.remove(prev)
                    break
            if prev:
                pack.seen = prev.seen + 1
                pack.velocity = tuple(.55 * v + .45 * (a - b) / max(.07, elapsed)
                                      for a, b, v in zip(pack.point, prev.point, prev.velocity))
                pack.origin = prev.origin
                # Already-injured groups may first appear amber. Require motion or a
                # prior friendly bar before trusting them. Static gold stays ineligible.
                pack.friendly = (pack.friendly or prev.friendly or
                                 (prev.seen >= 2 and math.hypot(*pack.velocity) >= scaled(8, w)
                                  and sum(a*b for a, b in zip(prev.velocity, pack.velocity)) > 0))
                if pack.hurt >= 2 and pool is previous:
                    pack.injured = prev.injured + 1
            elif self.entries:
                pt, name = min(self.entries, key=lambda item: math.dist(pack.point, item[0]))
                if pack.motion or math.dist(pt, pack.point) <= scaled(160, w):
                    pack.origin = name
            if pack.motion:
                # A flashing tower can pass both image differences indefinitely.
                # Require actual travel, or a recent handoff from friendly HP bars.
                pack.anchor = (prev.anchor or prev.point) if prev else pack.point
                if prev:
                    pack.moved_at = prev.moved_at if prev.motion else stamp
                if math.dist(pack.anchor, pack.point) >= scaled(7, w):
                    pack.anchor, pack.moved_at = pack.point, stamp
                pack.friendly = stamp - pack.moved_at <= 1.6
            self.packs.append(pack)
        self.missed = [p for p in previous if p.friendly]
        self.missed_at = last_stamp
        # A red bar must persist near the fight. A distant castle is never a target.
        nearby = [p for p in red if any(math.dist(p, f.point) < scaled(100, w) for f in self.packs if f.friendly)]
        enemy = min(nearby, key=lambda p: math.dist(p, self.enemy or p), default=None)
        same = dt <= .85 and enemy and self.enemy and math.dist(enemy, self.enemy) <= scaled(35, w)
        self.enemy_seen = self.enemy_seen + 1 if same else int(enemy is not None)
        self.enemy = enemy

    def reserve(self, key, point, radius, now):
        self.last[key] = now
        self.effects.append((key, point, radius, now + DURATION[key]))

    def frozen(self, point, now):
        return any(key in ("freeze", "ice") and until > now and math.dist(pt, point) <= radius
                   for key, pt, radius, until in self.effects)

    def choose(self, key, now, width, scan=None, *, exclude=(), near=None):
        self.effects = [e for e in self.effects if e[3] > now]
        related = {"freeze", "ice"} if key in ("freeze", "ice") else {key}
        if any(now - self.last.get(k, -math.inf) < self.gap(key) for k in related):
            return None
        if key in ("freeze", "ice") and scan is None:
            return None
        if key == "invisible" and (not scan or not scan.detections):
            return None
        if key in ("freeze", "ice", "heal") and scan and self.army_kind == "ground":
            scan = replace(scan, detections=tuple(d for d in scan.detections if d.label != "ad"))
        if key in ("haste", "rage"):
            related = {"haste", "rage"}
        radius = plan._spell_radius_px(scan, "freeze" if key == "ice" else key,
                                       self.edges, self.center, width)
        active = [(p, r) for k, p, r, _ in self.effects if k in related]
        avoid = [p for p, _ in active]
        candidates = []
        for pack in self.packs:
            if pack.seen < 3 or not pack.friendly:
                continue
            speed = math.hypot(*pack.velocity)
            score = 1 if pack.motion else len(pack.bars)
            if key in ("freeze", "ice"):
                hit = plan.tactical_freeze_threat_near_troops(
                    scan, pack.point, None, self.edges, self.center, avoid, width,
                    inferno_modes=self.infernos, arm_params=self.params, hazards=self.hazards)
                if not hit:
                    continue
                pt, reason = hit
                if key == "ice" and any(math.dist(pt, b) < radius for f in self.packs
                                        for b in f.bars or [f.point]):
                    continue
                score += pack.hurt
                score += (self.params.get("freeze_bias", 1.) - 1.) * plan.FREEZE_KILLER_WEIGHT.get(reason, 0.)
            elif key == "invisible":
                # Offset away from buildings. A missing defense map or unseen
                # injury is never sufficient to spend a charge.
                if pack.motion or pack.injured < 2:
                    continue
                choices = []
                x, y = pack.point
                for i in range(12):
                    angle = i * math.tau / 12
                    aim = (round(x + .55 * radius * math.cos(angle)),
                           round(y + .55 * radius * math.sin(angle)))
                    if not (0 < aim[0] < width and 0 < aim[1] < self.height * .8):
                        continue
                    if any(math.dist(aim, d.center) <= radius * 1.15 for d in scan.detections):
                        continue
                    covered = sum(math.dist(aim, bar) < .9 * radius for bar in pack.bars)
                    if covered >= 2:
                        choices.append((covered, aim))
                if not choices:
                    continue
                score, pt = max(choices)
                reason = f"protect {score} injured group members"
            elif key == "poison":
                if self.enemy_seen < 3 or math.dist(self.enemy, pack.point) > scaled(100, width):
                    continue
                pt, reason = self.enemy, "persistent red bar"
            else:
                pressure = False
                if key == "clone" and (pack.motion or pack.origin not in
                        ("balloon", "dragon", "electro_dragon", "minion", "dragon_rider")):
                    continue
                if key == "heal" and pack.injured < 2:
                    # With bars obscured, heal only sustained fighting in overlapping
                    # defense ranges. Never infer an HP loss from a yellow decoration.
                    threats = scan.of(*plan.FREEZE_THREATS) if scan else ()
                    pressure = pack.motion and pack.seen >= 4 and sum(
                        plan.threatens_army(d, scan, self.army_kind) and not self.frozen(d.center, now)
                        and math.dist(d.center, pack.point) <
                        scaled(plan.FREEZE_REACH_PX.get(d.label, 180) * .72, width)
                        for d in threats) >= 2
                    if not pressure:
                        continue
                if key == "haste":
                    if speed < scaled(6, width):
                        continue
                    score += speed / scaled(10, width) + 5 * (pack.origin == "balloon")
                elif key == "clone":
                    score += 4 * (pack.origin == "balloon")
                elif key == "rage":
                    score += 3 * (pack.origin in ("electro_dragon", "dragon"))
                else:
                    score = pack.hurt
                reach = self.params.get("rage_lead", .45) if key == "rage" else .45
                lead = min(.65 if key == "haste" else .35, reach * radius / max(speed, 1))
                pt = tuple(round(a + lead * v) for a, v in zip(pack.point, pack.velocity))
                if key == "heal" and sum(math.dist(pt, b) <= radius for b in pack.bars) < len(pack.bars):
                    pt = pack.point
                covered = sum(math.dist(pt, b) <= radius for b in pack.bars)
                if not pack.motion and covered < max(2, math.ceil(.6 * len(pack.bars))):
                    continue
                reason = f"{covered}/{len(pack.bars)} bars, {pack.hurt} hurt"
                if pack.motion:
                    reason = "motion near multiple defenses" if pressure else "motion in deployment lane"
            # Filter before ranking. A different group overtaking this one
            # during the selection animation must not cancel a valid target.
            if near and math.dist(pt, near[0]) > near[1]:
                continue
            if self.height and not (1 <= pt[0] < width - 1 and 1 <= pt[1] < self.height - 1):
                continue
            if exclude and tactical_vision._in_excluded(pt, width, self.height, exclude):
                continue
            if all(math.dist(pt, p) >= max(radius, r) * 1.25 for p, r in active):
                candidates.append((score, pt, reason))
        if not candidates:
            return None
        _, pt, reason = max(candidates)
        return pt, radius, reason

    def overlay(self, frame, scan, target, message):
        out = frame.copy()
        for pack in self.packs:
            pt = tuple(map(round, pack.point))
            cv2.circle(out, pt, 12, (0, 245, 40) if pack.friendly else (0, 150, 210), 2)
            cv2.arrowedLine(out, pt, tuple(round(a + v) for a, v in zip(pt, pack.velocity)), (0, 225, 255), 2)
            cv2.putText(out, f"{pack.seen} frames", pt, 0, .45, (255, 255, 255))
        if scan:
            for d in scan.of(*plan.FREEZE_THREATS):
                cv2.circle(out, tuple(map(round, d.center)), 8, (0, 0, 255), 2)
        for _, pt, r, _ in self.effects:
            cv2.circle(out, tuple(map(round, pt)), round(r), (230, 230, 230), 1)
        if target:
            color = (255, 180, 30) if message.startswith(("freeze", "ice")) else (255, 80, 210)
            cv2.circle(out, tuple(map(round, target[0])), round(target[1]), color, 3)
        cv2.putText(out, message, (15, 35), 0, .65, (255, 255, 255), 2)
        return out
