"""How far out a base's loot sits, judged while it's scouted (before the
battle), for "Skip bases whose loot sits deep".

Loot near the base's edge (collectors out on the grass, storages in the
outer rings) is taken before the troops reach the core; loot behind the
core walls often isn't. So a base is scored by how far out its loot sits on
average: 0% in its middle, 100% on its edge, each heap weighed by its size.
Measured, not guessed by a model: the same picture always scores the same,
in a fraction of a second.

The base's edge is the building ring of ``farmbot/deployzone.py`` (no red
line shows while scouting) and the loot is what ``farmbot/lootspots.py``
sees: the elixir by its colour, and loot buildings taught by picture. Gold
and dark elixir are only seen through pictures taught, so on a base with
none the elixir stands for the loot. A base whose edge isn't found, or whose
loot isn't seen plainly (empty storages, a few pink specks), isn't judged:
the loot minimums alone decide.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from collections.abc import Callable

import numpy as np

from farmbot import deployzone, lootspots
from farmbot.config import ZoneConfig
from farmbot.geometry import Point, middle

if TYPE_CHECKING:
    from farmbot.tasks.search import Loot


@dataclass(frozen=True)
class Reach:
    share: float  # how far out the loot sits on average: 0 in the middle, 1 on the edge
    seen: float  # the loot's weight seen (patch sizes)
    spots: int


def edge(screen: np.ndarray, zone: ZoneConfig) -> list[Point]:
    """The base's edge while it's scouted: its building ring's points."""
    ring = deployzone.detect(screen, zone) or deployzone.detect_busy(screen, zone)
    return [p for points in ring.sides.values() for p in points] if ring is not None else []


def reach(screen: np.ndarray, zone: ZoneConfig, taught: Callable[[], list[Point]] | None = None,
          loot: Loot | None = None, outline: list[Point] | None = None) -> Reach | None:
    """How far out the loot on ``screen`` sits (see the module's notes), or
    None when it can't be judged. ``taught``: finds the loot buildings by
    picture (only looked for once the base's edge is found); ``loot``: the
    base's Available Loot, weighing elixir against gold
    (:func:`lootspots.shares`)."""
    outline = outline if outline is not None else edge(screen, zone)
    if len(outline) < 3:
        return None
    spots = lootspots.find(screen, outline, zone.exclude, taught() if taught else ())
    share = lootspots.shares(loot)
    weights = [s.weight * share[s.kind] for s in spots]
    seen = sum(weights)
    if seen < lootspots.MIN_HEAP:
        return None  # not seen plainly enough to go by
    center = middle(outline)
    out = sum(w * lootspots.depth(s.point, center, outline) for s, w in zip(spots, weights)) / seen
    return Reach(out, seen, len(spots))


def dead_base(screen: np.ndarray, zone: ZoneConfig, loot: Loot | None = None,
              outline: list[Point] | None = None) -> lootspots.DeadBaseInfo | None:
    """Dead-base collector-fill inspection on a scouted base."""
    outline = outline if outline is not None else edge(screen, zone)
    return lootspots.dead_base_info(screen, outline, zone.exclude, loot)
