"""Curated 1-click optimization presets for both the Desktop GUI and Agent REST API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Preset:
    id: str
    name: str
    summary: str
    changes: dict[str, Any]


PRESETS: tuple[Preset, ...] = (
    Preset(
        "max_farm",
        "Max Farm + Auto Upgrades",
        "Fast search, combined loot + dead-base boost, smart spells, auto-upgrades, walls, obstacles, snacks & Auto mode.",
        {
            "bot.mode": "auto",
            "bot.auto_first": "home",
            "bot.stop_when_full": ["gold", "elixir"],
            "bot.keep_on_when_full": True,
            "bot.collect_resources": True,
            "bot.collect_loot_cart": True,
            "bot.clear_gravestones": True,
            "bot.remove_obstacles": True,
            "bot.use_snacks": True,
            "bot.collect_treasury": True,
            "search.maintain_only": False,
            "search.fast_search": True,
            "search.dead_min_total": 250000,
            "search.lower_after": 20,
            "search.lower_by": "15",
            "attack.placement": "tactical",
            "attack.unit_roles": True,
            "attack.smart_spells": True,
            "attack.tactical_ai": True,
            "attack.tactical_funnel": True,
            "attack.tactical_spells": True,
            "attack.speed_up": True,
            "attack.concurrent_speed_up": True,
            "attack.hero_abilities": True,
            "attack.ability_health": "45",
            "attack.star_bonus": True,
            "attack.end_when_full": True,
            "upgrade.enabled": True,
            "upgrade.only": [],
            "upgrade.apprentice": True,
            "upgrade.lab_assistant": True,
            "walls.enabled": True,
            "walls.only_when_full": False,
            "walls.keep_gold": "50",
            "walls.keep_elixir": "60",
            "builder.upgrade": True,
            "builder.walls": True,
        },
    ),
    Preset(
        "dead_base_barch",
        "Dead-Base Speed Hunt",
        "Hunts dead bases with full outer collectors using fast Next polling, spread deployment, and loot-stop.",
        {
            "bot.mode": "home",
            "search.maintain_only": False,
            "search.fast_search": True,
            "search.dead_base_only": True,
            "search.dead_min_total": 200000,
            "search.match_any": True,
            "search.min_loot_reach": "45",
            "attack.placement": "spread",
            "attack.waves": "2",
            "attack.unit_roles": True,
            "attack.smart_spells": True,
            "attack.speed_up": True,
            "attack.end_when_no_loot": True,
            "attack.no_loot_seconds": "10",
        },
    ),
    Preset(
        "bob_rush",
        "6th Builder (B.O.B) Rush",
        "Switches to Builder Base / Auto and prioritizes BH9, B.O.B Control, Multi Mortar, Double Cannon, Archer Tower, Mega Tesla, and Heroes.",
        {
            "bot.mode": "auto",
            "bot.auto_first": "builder",
            "bot.stop_when_full": ["gold", "elixir"],
            "builder.bob_rush": True,
            "builder.upgrade": True,
            "builder.upgrade_new_buildings": True,
            "builder.upgrade_hall": True,
            "builder.upgrade_heroes": True,
            "builder.upgrade_lab": True,
            "builder.upgrade_buildings": True,
            "builder.clock_tower": True,
            "builder.speed_up": True,
            "builder.second_base": True,
            "builder.walls": False,
        },
    ),
    Preset(
        "war_push",
        "War / Trophy Push",
        "Concentrated push with smart spells, health-reactive abilities, concurrent 4x speed, and full battle completion.",
        {
            "search.maintain_only": False,
            "search.fast_search": True,
            "attack.placement": "tactical",
            "attack.unit_roles": True,
            "attack.smart_spells": True,
            "attack.tactical_ai": True,
            "attack.tactical_funnel": True,
            "attack.tactical_spells": True,
            "attack.quake_aim": "path",
            "attack.rage_ahead": True,
            "attack.warden_mode": "auto",
            "attack.ability_health": "40",
            "attack.concurrent_speed_up": True,
            "attack.star_bonus": True,
            "war.enabled": True,
            "war.strategy": "auto",
            "ranked.enabled": True,
        },
    ),
    Preset(
        "maintain_only",
        "Maintain Only",
        "No attacking — only collects resources, removes obstacles, donates, assigns helpers, and runs upgrades/walls.",
        {
            "search.maintain_only": True,
            "bot.collect_resources": True,
            "bot.collect_loot_cart": True,
            "bot.clear_gravestones": True,
            "bot.remove_obstacles": True,
            "upgrade.enabled": True,
            "walls.enabled": True,
            "clan.donate": True,
        },
    ),
)

BY_ID: dict[str, Preset] = {p.id: p for p in PRESETS}


def as_dicts() -> list[dict[str, Any]]:
    """Serializable summary of all presets for REST API & UI."""
    return [{"id": p.id, "name": p.name, "summary": p.summary, "changes": dict(p.changes)} for p in PRESETS]
