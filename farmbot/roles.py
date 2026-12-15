"""Which troop or spell each card of the troop bar is, and what it's for.

The bar tells the bot a card's kind (troop, spell, hero...), not which
troop or spell it is. With ``attack.unit_roles`` on, every troop and spell
card on show is told apart by its picture (``templates/cards/units/<name>.png``,
the name as :func:`farmbot.units.slug` makes it; more looks of one unit in
``templates/cards/units/<name>/``), all from one screen before anything
is tapped, and the battle goes by what each one is for:

- troops go in tanks first, then the troops that hit hardest up close,
  then the Wall Breakers in small groups, then the ranged troops behind
  them all (each wave in that order);
- a Jump Spell goes on the walls in the army's way before the troops go
  (when the army goes in from one side);
- Rage, Haste and Angry go with the troops as they reach the buildings;
- a Clone goes on the troops themselves, just inside where they went in
  (most of the army under it), when the army goes in from one side;
- Skeletons go ahead of the troops, deeper in than the push's spells, to
  draw the defences' fire off them (from one side);
- a Heroic goes with the Heal, once a hero on the field is hurt (or a
  little later still), so the hero takes no damage for a while;
- a Freeze and an Ice Block freeze whatever they land on, the army's own
  troops too: they go on the base ahead of the troops, never on them (from
  one side: further in than the Skeletons; else in the middle, where the
  troops coming in from all round haven't got to yet), a Freeze a few
  seconds after the push, an Ice Block once the Freeze has run out, a
  stretch further in (the two freezing two stretches, not one twice);
- an Overgrowth goes where a Jump does, on the way in before the army;
- a Heal once a hero on the field is hurt (the troops' own health can't be read, so
  the heroes' is taken for the army's) or a little later still, a Poison
  or a Lightning at the Clan Castle (or the middle) once its troops are
  out (a Lightning with an air army: on the Air Defense nearest the push,
  straight away, when one was found), and a Revive as soon as a hero falls (or late in the battle);
- a Recall stays in the bar (lifting units off to place again is a step
  of its own), as an Invisibility does.

A card with no picture, or one no picture clearly matches, is played as
it was before: in its place in the bar, its spells with the others.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING

import cv2
import numpy as np

from farmbot import armybar, card_vision
from farmbot.armybar import Card
from farmbot.geometry import Point

if TYPE_CHECKING:
    from farmbot.vision import TemplateLibrary

log = logging.getLogger(__name__)

HERO_DIR = "cards/heroes"  # cards/heroes/<king|queen|warden|champion|prince|duke>: who a Revive is for
UNIT_DIR = "cards/units"  # T.UNIT_CARDS: templates/cards/units/<slug>.png (and <slug>/*.png: more looks)
# Pictures taught before this one folder: they count too.
OLDER = {"bat_spell": "cards/bat_spell", "earthquake_spell": "cards/earthquake_spell",
         "invisibility_spell": "cards/invisibility_spell", "totem_spell": "cards/totem_spell"}

FLOOR = 0.8  # a card is a unit when its best picture matches this well...
MARGIN = 0.05  # ...and better by this than any other unit's (Heal and Jump look alike: 0.78)

# Troops: the order they go in, lowest first.
TANK, MELEE, BREAKER, RANGED = 0, 1, 2, 3
TROOP_ROLES = {
    "giant": TANK, "golem": TANK, "ice_golem": TANK, "lava_hound": TANK, "yeti": TANK, "super_giant": TANK,
    "electro_titan": TANK, "dragon_rider": TANK, "giant_wizard_squad": TANK, "golem_witch_squad": TANK,
    "pekka_titan_squad": TANK,
    "barbarian": MELEE, "super_barbarian": MELEE, "barch_squad": MELEE, "valkyrie": MELEE, "pekka": MELEE,
    "hog_rider": MELEE, "miner": MELEE, "root_rider": MELEE, "goblin": MELEE, "bowler": MELEE, "balloon": MELEE,
    "wall_breaker": BREAKER, "super_wall_breaker": BREAKER, "wall_breaker_squad": BREAKER,
    "archer": RANGED, "super_archer": RANGED, "wizard": RANGED, "super_wizard": RANGED, "witch": RANGED,
    "baby_dragon": RANGED, "dragon": RANGED, "electro_dragon": RANGED, "minion": RANGED, "healer": RANGED,
    "thrower": RANGED, "druid": RANGED, "headhunter": RANGED, "apprentice_warden": RANGED,
}
UNKNOWN_RANK = MELEE  # a troop not told apart keeps its place among the ones up close
BREAKER_GROUP = 3  # Wall Breakers on one spot at a time: a group breaks a wall, one alone dies on it
SUPER_BREAKER_GROUP = 1  # Super Wall Breakers open a compartment on their own

# Spells.
JUMP, PUSH, FREEZE, HEAL, POISON = "jump", "push", "freeze", "heal", "poison"
ICE, ZAP, REVIVE, KEEP = "ice block", "lightning", "revive", "keep"
REVIVE_NAME = "revive_spell"  # its card's picture: kept for the heroes, whatever spells are cast
CLONE, SKELETON, HEROIC = "clone", "skeleton", "heroic"
SPELL_ROLES = {"jump_spell": JUMP, "overgrowth_spell": JUMP,
               "rage_spell": PUSH, "haste_spell": PUSH, "angry_spell": PUSH,
               "clone_spell": CLONE, "skeleton_spell": SKELETON, "heroic_spell": HEROIC,
               "freeze_spell": FREEZE, "healing_spell": HEAL, "ice_block_spell": ICE,
               "poison_spell": POISON, "lightning_spell": ZAP, "revive_spell": REVIVE, "recall_spell": KEEP}
# s after the push's spells (Rage, Haste) that the later ones go (a Revive: never by the clock, only once a
# hero it's for has fallen: :func:`farmbot.tasks.attack.revive`).
LATER = {FREEZE: 3.0, HEAL: 8.0, ICE: 8.0, HEROIC: 12.0, POISON: 10.0, ZAP: 10.0, REVIVE: math.inf}
HURT = (HEAL, HEROIC)  # the later spells a hurt hero brings sooner
FROZEN = (FREEZE, ICE)  # they freeze whatever they land on, the army's own troops too: on the base ahead of them
FROZEN_GAP = 5.0  # s a Freeze holds: the next frozen spell waits that long, and goes on the next stretch in
WATCH_HEROES = HURT  # the later spells timed from when the heroes are out (a Revive goes by them alone)
AT_CASTLE = (POISON, ZAP)  # the later spells that go on the Clan Castle
HEAL_HURT = 0.6  # a Heal goes as soon as a hero on the field is down to this share of her health
CLONE_DEPTH = 0.25  # of the way in: a Clone on the troops, a few seconds after they went down
AHEAD = 0.25  # Skeletons: this much further in than the push's spells, where the troops are getting to
DEEPER = 0.15  # a later spell, in a battle fought from one side: this much further in than the push's
LATER_ROLES = tuple(LATER)


def names(library: TemplateLibrary) -> list[str]:
    """Every unit there's a picture of."""
    folder = library.root / UNIT_DIR
    found = {p.stem if p.suffix == ".png" else p.name for p in folder.iterdir()
             if p.suffix == ".png" or p.is_dir()} if folder.is_dir() else set()
    found |= {name for name, path in OLDER.items() if library.has(path)}
    return sorted(found)


def pictures(library: TemplateLibrary) -> dict[str, list[np.ndarray]]:
    """Each unit's pictures, by name (including cards/ground and cards/air fallbacks)."""
    out = {}
    for name in names(library):
        path = OLDER.get(name, f"{UNIT_DIR}/{name}")
        if not library.has(path):
            path = f"{UNIT_DIR}/{name}"
        out[name] = [picture for _, picture in library.get(path)]
    known_roles = set(TROOP_ROLES) | set(SPELL_ROLES)
    for folder in ("cards/ground", "cards/air"):
        for name in known_roles:
            if name in out:
                continue
            path = f"{folder}/{name}"
            if library.has(path):
                out[name] = [picture for _, picture in library.get(path)]
    return out


def likeness(screen: np.ndarray, card: Card, picture: np.ndarray) -> float:
    """How much ``card``'s picture looks like ``picture`` (0 to 1)."""
    area = armybar.card_art(screen, card, armybar.ART_SLACK)
    if area.shape[0] < picture.shape[0] or area.shape[1] < picture.shape[1]:
        return 0.0
    return float(cv2.matchTemplate(area, picture, cv2.TM_CCOEFF_NORMED).max())


def identify(screen: np.ndarray, cards: list[Card], known: dict[str, list[np.ndarray]]) -> dict[Card, str]:
    """The troop and spell cards that a picture clearly matches, and which
    unit each is: the best-matching unit, if it matches well (``FLOOR``)
    and better than any other unit by ``MARGIN``. A weaker match needs
    a wider margin and a matching vote from the local classifier."""
    found: dict[Card, str] = {}
    for card in cards:
        if card.kind not in ("troop", "spell") or not known:
            continue
        scores = sorted(((max(likeness(screen, card, p) for p in pics), name) for name, pics in known.items()
                         if pics), reverse=True)
        if not scores:
            continue
        best, name = scores[0]
        second = scores[1][0] if len(scores) > 1 else 0.0
        confident = best >= FLOOR and best - second >= MARGIN
        if confident or (best >= .67 and best - second >= .08
              and ((card.kind == "spell" and name in SPELL_ROLES)
                   or (card.kind == "troop" and name in TROOP_ROLES))
              and armybar.card_is_active(screen, card)
              and card_vision.corroborates(screen, card, name, known[name])):
            found[card] = name
        elif card.kind == "spell":  # (played the old way: the closest pictures tell why, next time)
            log.info("A spell card at x=%d isn't told apart: closest %s %.2f, then %s %.2f", card.left,
                     name, best, scores[1][1] if len(scores) > 1 else "-", second)
    return found


def troop_rank(name: str | None) -> int:
    """Where the troop goes in the drop order (tanks first, then the ones
    up close...); one not told apart goes with the ones up close."""
    return TROOP_ROLES.get(name, UNKNOWN_RANK) if name else UNKNOWN_RANK


def troop_order(troops: list[Card], found: dict[Card, str]) -> list[Card]:
    """``troops`` tanks first, then up close, Wall Breakers, ranged; cards
    of one role (and the ones not told apart) keep the bar's order."""
    return sorted(troops, key=lambda c: troop_rank(found.get(c)))


def is_breaker(card: Card, found: dict[Card, str]) -> bool:
    """Whether ``card`` is a wall breaker (``found``: the cards' units)."""
    return troop_rank(found.get(card)) == BREAKER and card in found


def breaker_group(card: Card, found: dict[Card, str]) -> int:
    """How many taps per spot a wall breaker card uses (1 for Super Wall Breaker)."""
    return SUPER_BREAKER_GROUP if found.get(card) == "super_wall_breaker" else BREAKER_GROUP


def spell_role(card: Card, found: dict[Card, str]) -> str | None:
    """The spell's role (jump, push, freeze, heal, poison), or None."""
    return SPELL_ROLES.get(found.get(card, ""))


def grouped(points: Iterable[Point], size: int = BREAKER_GROUP) -> Iterator[Point]:
    """Each of ``points`` ``size`` times over: a group to a spot."""
    for point in points:
        for _ in range(size):
            yield point


def label(card: Card, found: dict[Card, str]) -> str:
    """The card's kind, and its unit when told apart (for the log)."""
    name = found.get(card)
    return f"{card.kind} {name.replace('_', ' ')}" if name else card.kind
