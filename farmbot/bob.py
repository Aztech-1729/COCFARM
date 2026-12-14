"""B.O.B, the home village's 6th builder, unlocked from the builder base.

From Builder Hall 9, B.O.B Control goes up a level as each of four tasks
is done (Supercell, Builder Base 2.0): 3 Gear Ups in the home village, any
builder base troop to level 18, any builder base defense to level 9, and
its heroes' levels adding up to 45. At level 5 B.O.B builds in the home
village. The bot can't do Gear Ups: those are left to the player.
"""

from __future__ import annotations

from dataclasses import dataclass

from farmbot import gamedata
from farmbot.townhall import BB_DEFENSES, BOB_CONTROL, BOB_UNLOCKED, Village

GEAR_UPS = 3
TROOP_LEVEL = 18
DEFENSE_LEVEL = 9
HERO_TOTAL = 45


@dataclass(frozen=True)
class Progress:
    level: int  # B.O.B Control's
    gear_ups: int
    troop: int  # the highest troop level
    defense: int  # the highest defense level
    heroes: int  # the heroes' levels added up

    @property
    def done(self) -> int:
        """Tasks done: by the counts, or by B.O.B Control's level (it goes up one a task) if that says more."""
        met = ((self.gear_ups >= GEAR_UPS) + (self.troop >= TROOP_LEVEL) + (self.defense >= DEFENSE_LEVEL)
               + (self.heroes >= HERO_TOTAL))
        return min(max(self.level - 1, met), 4)

    def summary(self) -> str:
        return (f"B.O.B: {self.done} of 4 done · Gear Up {min(self.gear_ups, GEAR_UPS)}/{GEAR_UPS} · "
                f"troop {self.troop}/{TROOP_LEVEL} · defense {self.defense}/{DEFENSE_LEVEL} · "
                f"heroes {self.heroes}/{HERO_TOTAL}")


@dataclass(frozen=True)
class Picks:
    """What to upgrade for B.O.B, by the names the Build list shows, first to last."""
    buildings: tuple[str, ...]
    research: tuple[str, ...]
    heroes: bool  # heroes first


def progress(village: Village | None) -> Progress | None:
    """How far B.O.B is; None if B.O.B Control isn't built, or B.O.B is already unlocked."""
    if village is None or not 0 < village.bob_level < BOB_UNLOCKED:
        return None
    return Progress(village.bob_level, village.gear_ups, village.bb_troop_max, village.bb_defense_max,
                    village.bb_hero_total)


def _highest(levels: dict[int, int], below: int) -> list[int]:
    """The ids at the highest level under ``below``."""
    under = {i: lvl for i, lvl in levels.items() if lvl < below}
    top = max(under.values(), default=0)
    return sorted(i for i, lvl in under.items() if lvl == top) if top else []


def picks(village: Village | None) -> Picks | None:
    """What B.O.B's tasks still want upgraded: B.O.B Control (whenever it's
    offered), the defenses nearest level 9, and, with a troop under 18, the
    Star Laboratory last (it lets troops go higher); research: the troops
    nearest 18; heroes first while they add up to less than 45."""
    p = progress(village)
    if p is None:
        return None
    buildings = [gamedata.BUILDINGS[BOB_CONTROL]]
    if p.defense < DEFENSE_LEVEL:
        defenses = {i: lvl for i, lvl in village.bb_levels.items() if i in BB_DEFENSES}
        buildings += [gamedata.BUILDINGS[i] for i in _highest(defenses, DEFENSE_LEVEL)]
    research: list[str] = []
    if p.troop < TROOP_LEVEL:
        troops = {i: lvl for i, lvl in village.bb_levels.items() if i in gamedata.TROOPS and i // 1_000_000 == 4}
        research = [gamedata.TROOPS[i] for i in _highest(troops, TROOP_LEVEL)]
        buildings.append(gamedata.BUILDINGS[1000046])  # Star Laboratory
    return Picks(tuple(dict.fromkeys(buildings)), tuple(dict.fromkeys(research)), p.heroes < HERO_TOTAL)
