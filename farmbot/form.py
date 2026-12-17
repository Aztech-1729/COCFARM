"""The GUI's settings model, kept free of tkinter so it can be tested.

Each :class:`Field` maps one control to a dotted config path. Values from
the window are validated field by field so the GUI can show the error
next to the control that caused it.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, fields
from typing import Any

from farmbot.human import HABITS
from farmbot.config import HEROES, OBSTACLE_KINDS, RANGES, RESOURCES, SIDES, Config, unreachable_minimums, unreachable_note
from farmbot import i18n
from farmbot.i18n import tr

SIDE_LABELS = {"nw": "Top-left (NW)", "ne": "Top-right (NE)", "sw": "Bottom-left (SW)", "se": "Bottom-right (SE)"}


@dataclass(frozen=True)
class Field:
    path: str  # e.g. "search.min_gold"
    kind: str  # amount | int | instance | float | percent | bool | text | sides | resources | hours | units | order | buildings | presets
    low: float | None = None
    high: float | None = None


FIELDS = [
    # Search
    Field("search.min_gold", "amount"),
    Field("search.min_elixir", "amount"),
    Field("search.min_dark", "amount"),
    Field("search.match_any", "bool"),
    Field("search.max_searches", "int", 1, 1000),
    Field("search.lower_after", "int", 0, 1000),
    Field("search.lower_by", "percent", 1, 50),
    Field("search.min_loot_reach", "percent", 0, 95),
    Field("search.fast_search", "bool"),
    Field("search.min_total_loot", "amount"),
    Field("search.dead_base_only", "bool"),
    Field("search.dead_min_total", "amount"),
    Field("search.range_enabled", "bool"),
    Field("search.range_mode", "text"),
    Field("search.range_gold", "amount"),
    Field("search.range_elixir", "amount"),
    Field("search.range_dark", "amount"),
    Field("search.sound_on_match", "bool"),
    Field("search.min_own_gold_share", "percent", 0, 100),
    Field("search.maintain_only", "bool"),
    # Attack
    Field("attack.recipe", "text"),
    Field("attack.sides", "sides"),
    Field("attack.objective", "text"),
    Field("attack.placement", "text"),
    Field("attack.waves", "int", 1, 3),
    Field("attack.troop_speed", "int", 1, 9),
    Field("attack.wave_speed", "int", 1, 9),
    Field("attack.spell_placement", "text"),
    Field("attack.spells", "text"),
    Field("attack.unit_roles", "bool"),
    Field("attack.spell_spot", "text"),
    Field("attack.quakes_per_spot", "int", 1, 20),
    Field("attack.quake_aim", "text"),
    Field("attack.funnel", "text"),
    Field("attack.push_lead", "text"),
    Field("attack.rage_ahead", "bool"),
    Field("attack.warden_mode", "text"),
    Field("attack.revive_heroes", "heroes"),
    Field("attack.reward_first", "text"),
    Field("attack.reward_second", "text"),
    Field("attack.reward_final", "text"),
    Field("attack.use_siege", "bool"),
    Field("attack.super_troops", "bool"),
    Field("attack.hero_abilities", "bool"),
    Field("attack.hero_ability_delay", "float", 0, 120),
    Field("attack.ability_health", "percent", 0, 95),
    Field("attack.ability_max_wait", "float", 5, 180),
    Field("attack.hero_walk", "text"),
    Field("attack.walk_time", "float", 5, 120),
    Field("attack.walk_invisibility_health", "percent", 10, 95),
    Field("attack.walk_fox", "text"),
    Field("attack.walk_spear_early", "bool"),
    Field("attack.speed_up", "bool"),
    Field("attack.concurrent_speed_up", "bool"),
    Field("attack.smart_spells", "bool"),
    Field("attack.training_capture", "bool"),
    Field("attack.tactical_ai", "bool"),
    Field("attack.tactical_funnel", "bool"),
    Field("attack.tactical_spells", "bool"),
    Field("attack.zaps_per_target", "int", 1, 12),
    Field("attack.star_bonus_recipe", "text"),
    Field("attack.league_bonus", "bool"),
    Field("attack.league_bonus_damage", "percent", 40, 100),
    Field("attack.star_bonus", "bool"),
    Field("attack.end_when_no_loot", "bool"),
    Field("attack.no_loot_seconds", "float", 3, 180),
    Field("attack.end_at_loot_share", "percent", 0, 100),
    Field("attack.end_at_damage", "percent", 0, 100),
    Field("attack.end_at_stars", "int", 0, 2),
    Field("attack.end_when_full", "bool"),
    Field("ranked.enabled", "bool"),
    Field("ranked.recipe", "text"),
    Field("war.enabled", "bool"),
    Field("war.target", "text"),
    Field("war.max_stars", "int", 0, 3),
    Field("war.strategy", "text"),
    Field("war.recipe", "text"),
    Field("redline.enabled", "bool"),
    Field("zone.enabled", "bool"),
    # Army & village
    Field("bot.collect_resources", "bool"),
    Field("bot.collect_gold", "bool"),
    Field("bot.collect_elixir", "bool"),
    Field("bot.collect_dark", "bool"),
    Field("bot.collect_ice", "bool"),
    Field("bot.collect_every", "int", 1, 100),
    Field("bot.collect_minutes_min", "int", 0, 1440),
    Field("bot.collect_minutes_max", "int", 0, 1440),
    Field("bot.collect_on_start", "bool"),
    Field("bot.collect_after_break", "bool"),
    Field("bot.collect_loot_cart", "bool"),
    Field("bot.craft_event", "bool"),
    Field("bot.clear_gravestones", "bool"),
    Field("bot.remove_obstacles", "bool"),
    *(Field(f"bot.{name}", "bool") for name in OBSTACLE_KINDS),
    Field("bot.use_snacks", "bool"),
    Field("bot.collect_treasury", "bool"),
    Field("bot.read_village", "bool"),
    Field("bot.stop_when_full", "resources"),
    Field("bot.keep_on_when_full", "bool"),
    Field("bot.stop_at_gold", "amount"),
    Field("bot.stop_at_elixir", "amount"),
    Field("bot.stop_at_dark", "amount"),
    Field("bot.mode", "text"),
    Field("bot.theme", "text"),
    Field("bot.language", "text"),
    Field("bot.check_updates", "bool"),
    Field("bot.auto_first", "text"),
    Field("builder.corner", "text"),
    Field("builder.use_hero", "bool"),
    Field("builder.troop_delay", "float", 0, 30),
    Field("builder.troop_speed", "int", 1, 9),
    Field("builder.hero_ability", "bool"),
    Field("builder.hero_ability_after", "float", 0, 120),
    Field("builder.troop_abilities", "bool"),
    Field("builder.ability_batch", "int", 1, 10),
    Field("builder.ability_delay", "float", 0, 60),
    Field("builder.second_base", "bool"),
    Field("builder.stage_delay", "float", 0, 30),
    Field("builder.end_at_damage", "percent", 0, 200),
    Field("builder.end_at_stars", "int", 0, 6),
    Field("builder.first_hero", "text"),
    Field("builder.switch_hero", "bool"),
    Field("builder.switch_below", "percent", 1, 100),
    Field("builder.return_home_after", "bool"),
    Field("builder.speed_up", "bool"),
    Field("builder.collect_resources", "bool"),
    Field("builder.collect_minutes", "int", 0, 1440),
    Field("builder.collect_cart", "bool"),
    Field("builder.clock_tower", "bool"),
    Field("builder.remove_obstacles", "bool"),
    Field("builder.cart_every_min", "int", 1, 100),
    Field("builder.cart_every_max", "int", 1, 100),
    Field("builder.walls", "bool"),
    Field("builder.walls_use", "text"),
    Field("builder.walls_keep_gold", "percent", 0, 100),
    Field("builder.walls_keep_elixir", "percent", 0, 100),
    Field("builder.upgrade", "bool"),
    Field("builder.upgrade_order", "order"),
    Field("builder.upgrade_heroes", "bool"),
    Field("builder.upgrade_lab", "bool"),
    Field("builder.upgrade_buildings", "bool"),
    Field("builder.upgrade_first", "text"),
    Field("builder.toward_bob", "bool"),
    Field("builder.upgrade_builders", "int", -1, 10),
    Field("builder.bob_rush", "bool"),
    Field("builder.upgrade_only", "builder_buildings"),
    Field("builder.upgrade_research_only", "builder_research"),
    Field("builder.upgrade_new_buildings", "bool"),
    Field("builder.upgrade_hall", "bool"),
    Field("walls.enabled", "bool"),
    Field("walls.use", "text"),
    Field("walls.keep_gold", "percent", 0, 100),
    Field("walls.keep_elixir", "percent", 0, 100),
    Field("walls.only_when_full", "bool"),
    Field("walls.save_minutes", "int", 0, 1440),
    Field("upgrade.enabled", "bool"),
    Field("upgrade.order", "order"),
    Field("upgrade.pets", "bool"),
    Field("upgrade.heroes", "bool"),
    Field("upgrade.lab", "bool"),
    Field("upgrade.buildings", "bool"),
    Field("upgrade.first", "text"),
    Field("upgrade.only", "buildings"),
    Field("upgrade.research_only", "research"),
    Field("upgrade.pets_only", "pets"),
    Field("upgrade.plans", "plans"),
    Field("upgrade.equipment", "bool"),
    Field("upgrade.equipment_only", "equipment"),
    Field("upgrade.start_gold", "amount"),
    Field("upgrade.start_elixir", "amount"),
    Field("upgrade.start_dark", "amount"),
    Field("upgrade.new_buildings", "bool"),
    Field("upgrade.town_hall", "bool"),
    Field("upgrade.wait_for_town_hall", "bool"),
    Field("upgrade.wake_up", "bool"),
    Field("upgrade.pause_when_idle", "bool"),
    Field("upgrade.apprentice", "bool"),
    Field("upgrade.lab_assistant", "bool"),
    Field("upgrade.builders", "int", -1, 10),
    # What the storages hold
    Field("storage.gold", "amount"),
    Field("storage.elixir", "amount"),
    Field("storage.dark", "amount"),
    Field("storage.read", "bool"),
    Field("storage.builder_gold", "amount"),
    Field("storage.builder_elixir", "amount"),
    Field("storage.builder_read", "bool"),
    # Clan
    Field("clan.donate", "bool"),
    Field("clan.donate_every_min", "int", 0, 240),
    Field("clan.donate_every_max", "int", 0, 240),
    Field("clan.idle_actions", "bool"),
    # (clan.donate_main, _siege and _spells: from before "What to give", read once to carry
    # over into donate_by and donate_army; see donation_setup.)
    Field("clan.donate_fill", "bool"),
    Field("clan.donate_presets", "presets"),
    Field("clan.donate_by", "text"),
    Field("clan.donate_army", "army"),
    Field("clan.request_troops", "bool"),
    Field("clan.empty_castle", "bool"),
    Field("capital.raid", "bool"),
    Field("capital.miner_heal_at", "percent", 10, 95),
    Field("capital.fortress_heal_at", "percent", 10, 95),
    Field("capital.district_order", "text"),
    Field("capital.late_heal", "bool"),
    Field("capital.heal_lead", "float", 0, 3),
    Field("capital.spells_near_drop", "bool"),
    Field("capital.lightning_near_drop", "bool"),
    Field("clan_games.enabled", "bool"),
    Field("clan_games.goal", "text"),
    Field("clan_games.trade_in", "bool"),
    Field("clan_games.clear_out", "bool"),
    Field("clan_games.stuck_after", "text"),
    Field("clan_games.fight_on", "bool"),
    Field("clan_games.rewards", "bool"),
    Field("clan.request_every_minutes", "int", 1, 600),
    # Schedule
    Field("schedule.enabled", "bool"),
    Field("schedule.active_hours", "hours"),
    Field("schedule.daily_attacks_min", "int", 0, 1000),
    Field("schedule.daily_attacks_max", "int", 0, 1000),
    Field("schedule.breaks", "bool"),
    Field("schedule.break_by", "text"),
    Field("schedule.break_every_min", "int", 1, 500),
    Field("schedule.break_every_max", "int", 1, 500),
    Field("schedule.break_play_min", "int", 1, 1440),
    Field("schedule.break_play_max", "int", 1, 1440),
    Field("schedule.break_minutes_min", "int", 1, 600),
    Field("schedule.break_minutes_max", "int", 1, 600),
    Field("schedule.day_off_every", "int", 0, 60),
    # Like a person
    Field("human.enabled", "bool"),
    *(Field(f"human.{h.key}", "bool") for h in HABITS),
    Field("web.enabled", "bool"),
    Field("web.port", "int", 1024, 65535),
    Field("web.lan", "bool"),
    Field("web.api_control", "bool"),
    Field("ai.enabled", "bool"),
    Field("ai.ollama_url", "text"),
    Field("ai.model", "text"),
    Field("ai.suggest_every", "int", 0, 1000),
    Field("notify.discord_webhook", "text"),
    Field("notify.telegram_token", "text"),
    Field("notify.telegram_chat_id", "text"),
    Field("notify.desktop", "bool"),
    Field("notify.on_storage_full", "bool"),
    Field("notify.on_stopped", "bool"),
    Field("notify.on_emulator_restart", "bool"),
    Field("notify.daily_summary", "bool"),
    Field("notify.on_raids", "bool"),
    Field("notify.progress_every", "int", 0, 1000),
    Field("notify.on_critical_error", "bool"),
    Field("notify.on_deploy_failed", "bool"),
    Field("notify.on_upgrade_done", "bool"),
    Field("notify.on_upgrade_started", "bool"),
    Field("notify.alert_cooldown_minutes", "int", 0, 1440),
    # Device
    Field("device.mode", "text"),
    Field("device.bluestacks_instance", "text"),
    Field("device.launch_emulator", "bool"),
    Field("device.enable_adb", "bool"),
    Field("device.mute", "bool"),
    Field("device.ldplayer", "text"),
    Field("device.ldplayer_index", "instance", 1, 100),  # shown from 1, stored from 0 as the emulators count
    Field("device.mumu_index", "instance", 1, 100),
    Field("device.serial", "text"),
    Field("device.adb_path", "text"),
]
BY_PATH = {f.path: f for f in FIELDS}


def parse_amount(text: str) -> int:
    """'1 500 000', '1,500,000', '1.5m' or '300k' → int."""
    cleaned = str(text).strip().lower().replace(",", "").replace(" ", "").replace("_", "")
    if not cleaned:
        return 0
    multiplier = 1
    if cleaned[-1] in "km":
        multiplier = 1_000 if cleaned[-1] == "k" else 1_000_000
        cleaned = cleaned[:-1]
    try:
        value = float(cleaned) * multiplier
    except ValueError:
        raise ValueError("enter a number, e.g. 500k or 1,500,000") from None
    if value < 0:
        raise ValueError("cannot be negative")
    return round(value)


def _get(config: Config, path: str) -> Any:
    section, name = path.split(".")
    return getattr(getattr(config, section), name)


def _set(config: Config, path: str, value: Any) -> None:
    section, name = path.split(".")
    setattr(getattr(config, section), name, value)


def _display(field: Field, value: Any) -> Any:
    if field.kind == "amount":
        if field.path.startswith(("storage.", "upgrade.start_", "bot.stop_at_")) and not value:
            return ""  # not known yet; for upgrades, once full; no target
        return f"{value:,}"
    if field.kind in ("sides", "resources", "heroes", "hours", "units", "order", "buildings", "research",
                      "equipment", "pets", "builder_buildings", "builder_research", "army"):
        return list(value)
    if field.kind == "presets":  # {"13": ["1 Ice Golem", ...]} → {"13": "1 Ice Golem, ..."}
        return {level: ", ".join(entries) for level, entries in value.items()}
    if field.kind == "plans":  # (upgrade plans by Town Hall level: as kept)
        from farmbot.thplans import clean

        return clean(value)
    if field.kind == "float":
        return f"{value:g}"
    if field.kind == "percent":  # stored as a share, shown as 0-100
        return f"{value * 100:g}"
    if field.kind == "instance":  # the emulators count from 0, people from 1
        return value + 1
    return value


def form_values(config: Config) -> dict[str, Any]:
    """Current config as the values the window shows."""
    values = {f.path: _display(f, _get(config, f.path)) for f in FIELDS}
    by, army, presets = donation_setup(config.clan)
    values.update({"clan.donate_by": by, "clan.donate_army": army,
                   "clan.donate_presets": _display(BY_PATH["clan.donate_presets"], presets)})
    return values


def donation_setup(clan: Any) -> tuple[str, list[str], dict[str, list[str]]]:
    """What to donate as the window shows it: ``(donate_by, donate_army,
    donate_presets)``. A file from before donate_by carries over: picked main
    troops become the army given to everyone (with the picked siege machines
    and spells after them); without them, each level's preset, with the
    picked spells and siege machines in place of the preset's own."""
    if clan.donate_by in ("same", "level"):
        return clan.donate_by, list(clan.donate_army), clan.donate_presets
    from farmbot.castle import CASTLES, parse_entry
    from farmbot.units import BY_NAME

    if clan.donate_main:
        return "same", list(dict.fromkeys([*clan.donate_main, *clan.donate_siege, *clan.donate_spells])), \
            clan.donate_presets

    def kind(entry: str) -> str | None:
        parsed = parse_entry(entry)
        return BY_NAME[parsed[0]].kind if parsed and parsed[0] in BY_NAME else None

    rooms = {str(c.level): c for c in CASTLES}
    presets = {}
    for level, entries in clan.donate_presets.items():
        entries = list(entries)
        castle = rooms.get(str(level))
        for picked, unit_kind, room in ((clan.donate_siege, "siege", castle and castle.siege),
                                        (clan.donate_spells, "spell", castle and castle.spells)):
            if picked:
                entries = [e for e in entries if kind(e) != unit_kind] + (list(picked) if room else [])
        presets[str(level)] = entries
    return "level", list(clan.donate_army), presets


def _parse(field: Field, raw: Any) -> Any:
    if field.kind == "bool":
        return bool(raw)
    if field.kind == "text":
        if field.path == "clan.donate_by" and str(raw).strip() not in ("", "same", "level"):
            raise ValueError("pick Same to everyone or By Clan Castle level")
        return str(raw).strip()
    if field.kind == "amount":
        return parse_amount(raw)
    if field.kind == "sides":
        sides = [s for s in SIDES if s in raw]
        if not sides:
            raise ValueError("pick at least one side")
        return sides
    if field.kind == "resources":
        return [k for k in RESOURCES if k in raw]
    if field.kind == "heroes":
        return [k for k in HEROES if k in raw]
    if field.kind == "units":
        from farmbot.units import BY_NAME

        return [name for name in dict.fromkeys(raw) if name in BY_NAME]  # in the order given
    if field.kind == "order":
        return list(dict.fromkeys(str(k) for k in raw))  # first to last
    if field.kind in ("buildings", "research", "equipment", "pets", "builder_buildings", "builder_research"):
        from farmbot.tasks.row_names import PICKS

        return [name for name in dict.fromkeys(raw) if name in PICKS[field.kind]]  # first to last
    if field.kind == "army":  # ["1 Super Wizard", "Dragon"]: first to last
        from farmbot.castle import parse_entry

        entries = [str(e).strip() for e in raw if str(e).strip()]
        unknown = [e for e in entries if parse_entry(e) is None]
        if unknown:
            raise ValueError(f"no unit called '{unknown[0]}'")
        return entries
    if field.kind == "plans":
        from farmbot.tasks.row_names import PICKS
        from farmbot.thplans import clean

        return {level: {"only": [n for n in plan["only"] if n in PICKS["buildings"]],
                        "research_only": [n for n in plan["research_only"] if n in PICKS["research"]]}
                for level, plan in clean(raw).items()}
    if field.kind == "presets":
        from farmbot.castle import parse_entry

        out = {}
        for level, text in raw.items():
            entries = [e.strip() for e in str(text).split(",") if e.strip()]
            unknown = [e for e in entries if parse_entry(e) is None]
            if unknown:
                raise ValueError(f"level {level}: no unit called '{unknown[0]}' (write it like '2 Valkyrie')")
            out[str(level)] = entries
        return out
    if field.kind == "hours":
        hours = sorted({int(h) for h in raw})
        if any(not 0 <= h <= 23 for h in hours):
            raise ValueError("hours must be 0-23")
        return hours
    if field.kind == "percent":
        raw = str(raw).strip().rstrip("%")
    try:
        # Whole numbers may be grouped (1,000); in a decimal a comma could be the point, so it stays an error.
        value = int(str(raw).strip().replace(",", "").replace(" ", "")) if field.kind in ("int", "instance") \
            else float(str(raw).strip())
    except ValueError:
        raise ValueError("enter a whole number" if field.kind in ("int", "instance") else "enter a number") from None
    if (field.low is not None and value < field.low) or (field.high is not None and value > field.high):
        raise ValueError(f"use {field.low:g} to {field.high:g}")
    if field.kind == "instance":
        return value - 1
    return round(value / 100, 4) if field.kind == "percent" else value


def validate(form: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Parsed values and a message for each invalid field."""
    values: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for path, raw in form.items():
        field = BY_PATH.get(path)
        if field is None:
            continue
        try:
            values[path] = _parse(field, raw)
        except ValueError as exc:
            errors[path] = str(exc)
    if values.get("schedule.daily_attacks_max") and \
            values.get("schedule.daily_attacks_min", 0) > values["schedule.daily_attacks_max"]:
        errors["schedule.daily_attacks_max"] = "must be at least the 'from' number (0 to 0 = no limit)"
    for pair in RANGES:
        if values.get(f"{pair}_min", 0) > values.get(f"{pair}_max", 10**9):
            errors[f"{pair}_max"] = "must be at least the 'from' number"
    if values.get("bot.mode") == "auto" and not values.get("bot.stop_when_full", ["gold"]):
        errors["bot.stop_when_full"] = "pick the storages that make Auto switch to the other village"
    if values.get("schedule.enabled") and not values.get("schedule.active_hours", [1]):
        errors["schedule.active_hours"] = "pick at least one hour, or turn the schedule off"
    if values.get("search.range_mode", "balanced") not in ("balanced", "any"):
        errors["search.range_mode"] = "must be 'balanced' or 'any'"
    return values, errors


def apply_form(config: Config, form: dict[str, Any]) -> None:
    """Copy validated values into ``config`` in place, so a running bot sees
    them. Raises ``ValueError`` naming the first bad field. Applied to a copy
    first: a validation failure part-way must not leave the live config
    half-applied (a running bot would read the mix)."""
    values, errors = validate(form)
    if errors:
        path, message = next(iter(errors.items()))
        raise ValueError(f"{path}: {message}")
    trial = copy.deepcopy(config)
    for path, value in values.items():
        if path == "device.serial" and not value:
            continue
        _set(trial, path, value)
    trial.validate()  # (the copy proves the values; then the same values go into
    # the live config in place, keeping its section objects a running bot holds)
    backup = copy.deepcopy(config)
    try:
        for path, value in values.items():
            if path == "device.serial" and not value:
                continue
            _set(config, path, value)
        config.validate()
    except Exception:
        for f in fields(config):
            setattr(config, f.name, getattr(backup, f.name))
        raise


def plan_summary(values: dict[str, Any], lines: bool = False) -> str:
    """One line on what the bot will do with these (validated) settings,
    for the Dashboard before Start. With ``lines``: the same, a short line
    each (the village, the bases it attacks, its chores, when it stops)."""
    def short(amount: int) -> str:
        return f"{amount / 1_000_000:g}M" if amount >= 1_000_000 else f"{amount // 1_000}k" if amount >= 1_000 \
            else str(amount)

    # (each piece through tr(): the window's language, farmbot/i18n.py; English as it is)
    village = {"home": tr("the home village"), "builder": tr("the builder base")}.get(values.get("bot.mode"))
    if village is None:  # auto
        first = tr("builder base") if values.get("bot.auto_first") == "builder" else tr("home village")
        village = tr(f"the {first}, then the other once its storages are full")
    parts = []
    attacking = 0  # how many of parts are about attacking (a line of their own)
    if values.get("bot.mode") != "builder":
        attacking = 1
        if values.get("search.maintain_only"):
            parts.append(tr("no attacks"))
        else:
            names = {"gold": tr("gold"), "elixir": tr("elixir"), "dark": tr("dark")}
            wants = [f"{short(values[f'search.min_{k}'])} {names[k]}" for k in ("gold", "elixir", "dark")
                     if values.get(f"search.min_{k}")]
            joiner = tr(" or ") if values.get("search.match_any") else tr(" and ")
            parts.append(tr(f"attacks bases with {joiner.join(wants)}") if wants else tr("attacks any base"))
        for path, what in (("bot.collect_resources", tr("collects")), ("walls.enabled", tr("walls")),
                           ("upgrade.enabled", tr("upgrades")), ("clan.donate", tr("donates")),
                           ("clan.request_troops", tr("requests troops")), ("capital.raid", tr("raids")),
                           ("clan_games.enabled", tr("plays the Clan Games"))):
            if values.get(path):
                parts.append(what)
    if values.get("schedule.enabled"):
        parts.append(tr("only in its hours"))
    full = values.get("bot.stop_when_full") or []
    stops = ""
    if full:
        kinds = tr(" and ").join(tr(kind) for kind in full)
        stops = tr(f"stops when its {kinds} storages are full")
        parts.append(stops)
    warning = ""
    if values.get("bot.mode") != "builder" and not values.get("search.maintain_only"):
        wanted = {k: values.get(f"search.min_{k}", 0) for k in ("gold", "elixir", "dark")}
        too_high = unreachable_minimums(wanted)
        # With any one enough, only when none can be met are they all skipped
        # (a minimum of 0 is always met).
        if too_high and (not values.get("search.match_any") or len(too_high) == len(wanted)):
            k, v = next(iter(too_high.items()))
            warning = "⚠ " + unreachable_note(k, v, False)
    if lines:
        first = tr(f"Plays {village}.")
        # Each line ends as the language ends a sentence ("." "。" "।", Thai: nothing), as its first line does.
        end = first[-1] if first[-1:] in (".", "。", "।") else ""

        def sentence(text: str) -> str:  # (only its first letter raised: "Clan Games" stays)
            text = text.strip()
            head = text[:1]
            head = "İ" if head == "i" and i18n.current() == "tr" else head.upper()  # (Turkish: dotted capital)
            return head + text[1:] + ("" if not end or text.endswith((".", "。", "।")) else end)

        chores = parts[attacking:len(parts) - bool(stops)]
        shown = [first] + [sentence(p) for p in parts[:attacking]]
        if chores:
            shown.append(sentence(tr(", ").join(chores)))
        if stops:
            shown.append(sentence(stops))
        if warning:
            shown.append(warning)
        return "\n".join([*shown, tr(" Press Start (F5).").strip()])
    listed = tr(", ").join(parts)
    summary = tr(f"Plays {village}: {listed}.")
    if warning:
        summary += " " + warning
    return summary + tr(" Press Start (F5).")
