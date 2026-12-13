"""Built-in attack strategies: an army to train and how the bot plays it,
one for farming and one for war in each group of Town Hall levels.

A strategy is its army, named in words, and the attack settings that suit
it. Saved recipes are each account's own, so none comes with it: the army
is saved in the game as a recipe once and named under Army recipe
(``attack.recipe``), which the bot then makes the army. Only the
strategy's settings change: the rest of the Attack tab stays as you have
it. They are listed among the attack setups; a war strategy
can instead be used in war battles alone (``war.strategy``), the farming
battles keeping the Attack tab's settings.

Picked for what the bot plays well, after the Clash of Titans update
(16 Nov 2026, squads and Town Hall 19): armies that go in round the base or
from one side with spells cast after them, never ones that need a spell on
one building (a Lightning on the Air Defenses), which the bot can't aim.
Every strategy plays its troops and spells by role (``attack.unit_roles``,
see :mod:`farmbot.roles`): tanks first, Wall Breakers in groups, ranged
troops last; Rage with the troops, then a Freeze, a Heal and a Poison. The
Electro Dragon is the one air card it knows by picture: its battles push
toward the Air Defenses.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from farmbot.config import AttackConfig, _merge

FARM, WAR = "farm", "war"


@dataclass(frozen=True)
class Strategy:
    name: str
    levels: range  # the Town Hall levels it's for
    kind: str  # FARM or WAR
    army: str  # its army, in words
    how: str  # how the bot plays it
    settings: dict = field(default_factory=dict)  # [attack] settings it sets; the rest are left as they are

    @property
    def tip(self) -> str:
        """Its army and how to attack with it, for a tooltip."""
        return (f"Army: {self.army}\nSave it in the game as a recipe (Battle, Edit Army) and name it under Army "
                f"recipe: the bot makes it your army.\n{self.how}")


# Farming: Barch round the base (the collectors and storages on its edge), in two
# waves; the loot rules end the battle.
_FARM_BARCH = {"placement": "spread", "waves": 2, "hero_walk": "off", "funnel": "off", "spells": "auto",
               "spell_placement": "spread", "quake_aim": "spots", "unit_roles": True}
BARCH_HOW = ("Round the whole base in two waves, the Barbarians a step ahead of the Archers: they take the "
             "collectors and outer storages. Rage goes round the outer part with them, a Heal once a hero is "
             "hurt, and the loot rules end the battle once the loot stops coming in.")
BARCH_SPELLS = " Rage and Heal Spells."
# War: the whole army from one side, spells following the push in.
_WAR_SIDE = {"star_focus": "side", "hero_walk": "off", "funnel": "off", "spells": "auto", "quake_aim": "spots",
             "star_spell_delay": 6.0, "star_spell_depth": 0.4, "unit_roles": True}

STRATEGIES: tuple[Strategy, ...] = (
    Strategy("TH3-6 Farming: Barch", range(3, 7), FARM,
             "Barbarians and Archers, about half and half. No spells needed.",
             BARCH_HOW, _FARM_BARCH),
    Strategy("TH3-6 War: Giants and Wall Breakers", range(3, 7), WAR,
             "Giants, a few Wall Breakers, Archers and Wizards; Heal or Rage spells.",
             "In from two neighbouring sides; the spells go in after them.",
             {**_WAR_SIDE, "star_focus": "corner"}),
    Strategy("TH7-9 Farming: Barch", range(7, 10), FARM,
             "Barbarians and Archers, about half and half; at TH8 and up the Barch Squad too." + BARCH_SPELLS,
             BARCH_HOW, _FARM_BARCH),
    Strategy("TH7-9 War: Mass Dragons", range(7, 10), WAR,
             "Dragons in every camp; Rage spells (not Lightning: the bot can't aim at the Air Defenses).",
             "The Dragons and heroes from one side; the Rages follow them in.",
             {**_WAR_SIDE, "star_spell_delay": 8.0, "star_spell_depth": 0.35}),
    Strategy("TH10-12 Farming: Barch", range(10, 13), FARM,
             "Barbarians and Archers, about half and half, and the Barch Squad." + BARCH_SPELLS,
             BARCH_HOW, _FARM_BARCH),
    Strategy("TH10-12 War: Electro Dragon spam", range(10, 13), WAR,
             "Electro Dragons in every camp, the rest Balloons; Rage spells.",
             "From one side toward the Air Defenses (the bot knows the Electro Dragon's card); the Rages "
             "follow the push.",
             _WAR_SIDE),
    Strategy("TH13-15 Farming: Barch", range(13, 16), FARM,
             "Barbarians and Archers, about half and half, and the Barch Squad." + BARCH_SPELLS,
             BARCH_HOW, _FARM_BARCH),
    Strategy("TH13-15 War: Queen walk and Yetis", range(13, 16), WAR,
             "the Archer Queen with 4-5 Healers; Yetis or Super Yetis, Witches or the Golem Witch Squad; "
             "4 Earthquakes, 2 Invisibility, Rage.",
             "The Queen and her Healers walk round first (Invisibility when she's hurt), Earthquakes open "
             "the walls on the way in, then the army follows from her side.",
             {**_WAR_SIDE, "hero_walk": "queen", "quake_aim": "path", "quakes_per_spot": 4, "walk_time": 60.0}),
    Strategy("TH16-19 Farming: Barch", range(16, 20), FARM,
             "Barbarians and Archers, about half and half, and the Barch Squad." + BARCH_SPELLS,
             BARCH_HOW, _FARM_BARCH),
    Strategy("TH16-19 War: Root Rider Smash", range(16, 20), WAR,
             "Archer Queen + 4 Healers, Root Riders, Valkyries/Throwers, Apprentice Warden, "
             "the P.E.K.K.A Titan Squad from TH17; Rage, Poison, Recall, Overgrowth/Freeze.",
             "ONNX base reading picks entry toward the Town Hall compartment; outer buildings are "
             "funneled first, Queen walks and recalls cleanly into the main Root Rider core push.",
             {**_WAR_SIDE, "star_focus": "corner", "placement": "tactical", "tactical_ai": True,
              "tactical_funnel": True, "tactical_spells": True, "funnel": "troops",
              "hero_walk": "queen", "recall_walk": True, "walk_time": 35.0}),
)

BY_NAME = {s.name: s for s in STRATEGIES}


def named(name: str) -> Strategy | None:
    """The strategy called ``name``, or None."""
    return BY_NAME.get(name.strip())


def for_level(town_hall: int | None, kind: str) -> Strategy | None:
    """The ``kind`` strategy for a Town Hall level; ``None`` without one."""
    if town_hall is None:
        return None
    return next((s for s in STRATEGIES if s.kind == kind and town_hall in s.levels), None)


def applied(attack: AttackConfig, strategy: Strategy) -> AttackConfig:
    """``attack`` with ``strategy``'s settings over it (a copy)."""
    attack = replace(attack, sides=list(attack.sides), deploy_lines={k: list(v) for k, v in
                                                                         attack.deploy_lines.items()})
    _merge(attack, dict(strategy.settings), "attack.")
    return attack


def ordered(town_hall: int | None) -> list[Strategy]:
    """Every strategy, the ones for ``town_hall`` first."""
    return sorted(STRATEGIES, key=lambda s: town_hall not in s.levels if town_hall else False)
