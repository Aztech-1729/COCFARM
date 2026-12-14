"""Clan Castle levels from their room, and the preset armies given to them."""

from farmbot.castle import CASTLES, PRESETS, castle_for, parse_entry, preset
from farmbot.config import Config
from farmbot.form import apply_form, form_values, validate


def test_the_level_comes_from_the_room():
    assert castle_for(55, 3, 2).level == 13
    assert castle_for(55, 4, 2).level == 14
    assert castle_for(50, 3, 1).level == 11
    assert castle_for(50, 3, 2).level == 12
    assert castle_for(50, 3).level == 11  # the lower of two that share the room
    assert castle_for(45, 3, 1).level == 10
    assert castle_for(45, 2, 1).level == 9
    assert castle_for(10).level == 1 and castle_for(10).lab_cap == 5
    assert castle_for(12) is None and castle_for(45, 4) is None


def test_each_level_gets_an_army_it_can_take():
    assert set(PRESETS) == {str(c.level) for c in CASTLES}
    high = preset(PRESETS["13"])
    assert list(high) == ["Super Yeti", "Super Wizard", "Super Archer", "Electro Dragon", "Dragon",
                          "Rage Spell", "Totem Spell"]
    assert high["Super Yeti"] == 1 and high["Electro Dragon"] is None  # one of each super, then dragons
    assert not any(n.startswith("Super") or n == "Electro Dragon" for n in preset(PRESETS["6"]))  # before TH11
    assert "Dragon" in preset(PRESETS["3"]) and "Dragon" not in preset(PRESETS["2"])
    assert not any(n.endswith("Spell") for n in preset(PRESETS["3"]))  # no room for spells yet


def test_entries_are_read_loosely():
    assert parse_entry("3 valkyrie") == ("Valkyrie", 3)
    assert parse_entry("Wizard") == ("Wizard", None)
    assert parse_entry("2 Nobody") is None and parse_entry("0 Wizard") is None
    assert preset(["1 Wizard", "2 Archer", "1 Wizard", "x", "Dragon"]) == {"Wizard": 2, "Archer": 2, "Dragon": None}


def test_presets_are_edited_as_a_line_per_level():
    config = Config()
    form = form_values(config)
    assert form["clan.donate_presets"]["1"] == "Wizard, Archer"
    form["clan.donate_presets"]["1"] = "3 Archer, 1 Wizard , "
    apply_form(config, form)
    assert config.clan.donate_presets["1"] == ["3 Archer", "1 Wizard"]
    form["clan.donate_presets"]["2"] = "2 Wizzard"
    _, errors = validate(form)
    assert "Wizzard" in errors["clan.donate_presets"]


def test_the_dashboard_says_what_start_will_do():
    from farmbot.form import plan_summary

    values, _ = validate(form_values(Config()))
    assert plan_summary(values) == ("Plays the home village: attacks bases with 300k gold and 300k elixir, collects. "
                                    "Press Start (F5).")
    values.update({"bot.mode": "builder", "schedule.enabled": True, "bot.stop_when_full": ["gold"]})
    assert plan_summary(values) == "Plays the builder base: only in its hours, stops when its gold storages are full. Press Start (F5)."


def test_the_dashboard_lists_the_plan_a_line_each():
    from farmbot.form import plan_summary

    values, _ = validate(form_values(Config()))
    values.update({"bot.mode": "auto", "bot.auto_first": "builder", "walls.enabled": True,
                   "clan_games.enabled": True, "bot.stop_when_full": ["gold", "elixir"]})
    assert plan_summary(values, lines=True).splitlines() == [
        "Plays the builder base, then the other once its storages are full.",
        "Attacks bases with 300k gold and 300k elixir.",
        "Collects, walls, plays the Clan Games.",  # (only the first letter raised: "Clan Games" kept)
        "Stops when its gold and elixir storages are full.",
        "Press Start (F5)."]
    values.update({"bot.mode": "builder", "bot.stop_when_full": [], "search.min_gold": 10_000_000})
    assert plan_summary(values, lines=True).splitlines() == ["Plays the builder base.", "Press Start (F5)."]
    values["bot.mode"] = "home"
    assert any(line.startswith("⚠ No base offers") for line in plan_summary(values, lines=True).splitlines())


def test_the_dashboard_warns_of_a_minimum_no_base_meets():
    from farmbot.form import plan_summary

    values, _ = validate(form_values(Config()))
    values["search.min_gold"] = 10_000_000
    assert "No base offers 10,000,000 gold (under 5M): every base will be skipped." in plan_summary(values)
    values["search.match_any"] = True  # elixir alone can still be met
    assert "No base offers" not in plan_summary(values)
    values.update({"search.min_elixir": 9_000_000, "search.min_dark": 90_000})
    assert "No base offers" in plan_summary(values)
    values["search.maintain_only"] = True
    assert "No base offers" not in plan_summary(values)


def test_minimums_no_base_meets_are_found_and_explained():
    from farmbot.config import unreachable_minimums, unreachable_note

    assert unreachable_minimums({"gold": 10_000_000, "elixir": 1_000_000, "dark": 60_000}) == \
        {"gold": 10_000_000, "dark": 60_000}
    assert unreachable_minimums({"gold": 5_000_000, "elixir": 0, "dark": 50_000}) == {}
    assert unreachable_note("dark", 60_000, True) == \
        "No base offers 60,000 dark elixir (under 50k): this one is never met. An extra zero?"


def test_a_castle_level_added_since_the_presets_were_saved_gets_the_one_below(tmp_path):
    from farmbot.config import load_config

    path = tmp_path / "farm.toml"
    # Saved before level 15: it's missing. Saved since by a window that showed it blank: empty.
    for fifteen in ("", "15 = []\n"):
        path.write_text('[clan.donate_presets]\n14 = ["2 Wizard", "Rage Spell"]\n' + fifteen)
        presets = load_config(path).clan.donate_presets
        assert presets["15"] == ["2 Wizard", "Rage Spell"]
        assert presets["1"] == PRESETS["1"]  # no level below: the default
    # A level emptied on purpose stays empty, and so does 15 when 14 is too.
    path.write_text('[clan.donate_presets]\n9 = []\n14 = []\n15 = []\n')
    presets = load_config(path).clan.donate_presets
    assert presets["9"] == [] and presets["15"] == []
