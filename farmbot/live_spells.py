"""Battle-local spell decisions. A missing observation always means hold."""
from __future__ import annotations

import math
import os
from pathlib import Path
from dataclasses import dataclass, field

import cv2
import numpy as np

from farmbot import tactical_plan as plan
from farmbot.geometry import Point, middle, scaled

# Minimum spacing between charges. Area reservations are separate from card cooldowns.
GAPS = {"rage": 9., "haste": 5., "heal": 7., "freeze": 5., "ice": 5., "poison": 8.}
DURATION = {**GAPS, "rage": 12., "haste": 10.}
KEYS = {"rage_spell": "rage", "haste_spell": "haste", "healing_spell": "heal",
        "freeze_spell": "freeze", "ice_block_spell": "ice", "poison_spell": "poison"}
MAX_AGE = 0.20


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
    debug_at: float = -math.inf
    message_at: float = -math.inf

    next_scan: float = 0.
    debug: str = field(default_factory=lambda: os.getenv("COCFARM_SPELL_OVERLAY", ""))

    def write_overlay(self, frame, scan, target, message):
        path = Path(self.debug)
        if path.suffix.lower() not in (".jpeg", ".jpg"):
            self.debug = ""
            return
        tmp = path.with_suffix(".tmp.jpg")
        try:
            data = cv2.imencode(".jpg", self.overlay(frame, scan, target, message))[1]
            tmp.write_bytes(data.tobytes())
            tmp.replace(path)
        except (OSError, cv2.error):
            self.debug = ""

    def observe(self, frame, mask, stamp):
        if stamp <= self.stamp:
            return
        dt, self.stamp = stamp - self.stamp, stamp
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask[:int(h * .12)] = 0
        mask[int(h * .76):] = 0
        mask[:int(h * .3), :int(w * .2)] = 0
        mask[:int(h * .3), int(w * .8):] = 0
        if self.scout is not None and self.scout.shape == frame.shape:
            diff = cv2.absdiff(frame, self.scout)
            mask[cv2.inRange(diff, (0, 0, 0), (36, 36, 36)) != 0] = 0
        green = _bars(cv2.inRange(hsv, (34, 80, 155), (98, 255, 255)) & mask, w)
        hurt = _bars(cv2.inRange(hsv, (11, 140, 165), (33, 255, 255)) & mask, w)
        red = _bars((cv2.inRange(hsv, (0, 165, 155), (7, 255, 255))
                     | cv2.inRange(hsv, (173, 165, 155), (179, 255, 255))) & mask, w)
        previous = self.packs.copy() if dt <= .85 else []
        self.packs = []
        for pack in _groups(green, hurt, scaled(57, w)):
            pack.friendly = pack.hurt < len(pack.bars)
            prev = min(previous, key=lambda p: math.dist(p.point, pack.point), default=None)
            if prev and math.dist(prev.point, pack.point) <= scaled(12 + 75 * dt, w):
                previous.remove(prev)
                pack.seen = prev.seen + 1
                pack.velocity = tuple(.55 * v + .45 * (a - b) / max(.07, dt)
                                      for a, b, v in zip(pack.point, prev.point, prev.velocity))
                pack.origin = prev.origin
                # Already-injured groups may first appear amber. Require motion or a
                # prior friendly bar before trusting them. Static gold stays ineligible.
                pack.friendly = (pack.friendly or prev.friendly or
                                 (prev.seen >= 2 and math.hypot(*pack.velocity) >= scaled(8, w)
                                  and sum(a*b for a, b in zip(prev.velocity, pack.velocity)) > 0))
                if pack.hurt >= 2:
                    pack.injured = prev.injured + 1
            elif self.entries:
                pt, name = min(self.entries, key=lambda item: math.dist(pack.point, item[0]))
                if math.dist(pt, pack.point) <= scaled(160, w):
                    pack.origin = name
            self.packs.append(pack)
        # A red bar must persist near the fight. A distant castle is never a target.
        nearby = [p for p in red if any(math.dist(p, f.point) < scaled(100, w) for f in self.packs if f.friendly)]
        enemy = min(nearby, key=lambda p: math.dist(p, self.enemy or p), default=None)
        same = dt <= .85 and enemy and self.enemy and math.dist(enemy, self.enemy) <= scaled(35, w)
        self.enemy_seen = self.enemy_seen + 1 if same else int(enemy is not None)
        self.enemy = enemy

    def reserve(self, key, point, radius, now):
        self.last[key] = now
        self.effects.append((key, point, radius, now + DURATION[key]))

    def choose(self, key, now, width, scan=None):
        self.effects = [e for e in self.effects if e[3] > now]
        related = {"freeze", "ice"} if key in ("freeze", "ice") else {key}
        if any(now - self.last.get(k, -math.inf) < GAPS[key] for k in related):
            return None
        if key in ("freeze", "ice") and scan is None:
            return None
        if key in ("haste", "rage"):
            related = {"haste", "rage"}
        radius = plan._spell_radius_px(scan, "freeze" if key == "ice" else key,
                                       self.edges, self.center, width)
        avoid = [p for k, p, _, _ in self.effects if k in related]
        candidates = []
        for pack in self.packs:
            if pack.seen < 3 or not pack.friendly:
                continue
            speed = math.hypot(*pack.velocity)
            score = len(pack.bars)
            if key in ("freeze", "ice"):
                hit = plan.tactical_freeze_threat_near_troops(
                    scan, pack.point, None, self.edges, self.center, avoid, width)
                if not hit:
                    continue
                pt, reason = hit
                if reason == "clancastle":
                    continue
                if key == "ice" and any(math.dist(pt, b) < radius for f in self.packs for b in f.bars):
                    continue
                score += pack.hurt
            elif key == "poison":
                if self.enemy_seen < 3 or math.dist(self.enemy, pack.point) > scaled(100, width):
                    continue
                pt, reason = self.enemy, "persistent red bar"
            else:
                if key == "heal" and pack.injured < 2:
                    continue
                if key == "haste":
                    if speed < scaled(6, width):
                        continue
                    score += speed / scaled(10, width) + 5 * (pack.origin == "balloon")
                elif key == "rage":
                    score += 3 * (pack.origin in ("electro_dragon", "dragon"))
                else:
                    score = pack.hurt
                lead = min(.65 if key == "haste" else .35, .45 * radius / max(speed, 1))
                pt = tuple(round(a + lead * v) for a, v in zip(pack.point, pack.velocity))
                if key == "heal" and sum(math.dist(pt, b) <= radius for b in pack.bars) < len(pack.bars):
                    pt = pack.point
                covered = sum(math.dist(pt, b) <= radius for b in pack.bars)
                if covered < max(2, math.ceil(.6 * len(pack.bars))):
                    continue
                reason = f"{covered}/{len(pack.bars)} bars, {pack.hurt} hurt"
            if all(math.dist(pt, p) >= radius * 1.25 for p in avoid):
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
