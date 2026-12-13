"""Hero equipment upgrades (farmbot/tasks/equipment.py)."""

import numpy as np

from farmbot import townhall
from farmbot.tasks import equipment, row_names


def test_the_names_the_ocr_reads_are_known_pieces():
    # As Windows' OCR read the Hero Equipment tab on Ava (17 Nov 2026).
    read = {"GiaNt GauNtIet": "Giant Gauntlet", "INvisibiIitY Vial": "Invisibility Vial", "Dank ORb": "Dark Orb",
            "EteRNaI T0Me": "Eternal Tome", "P0RtaI PeNdaNt": "Portal Pendant", "FiReba11": "Fireball",
            "Lava100N Puppet": "Lavaloon Puppet", "Rocket Spean": "Rocket Spear", "Metal PaNts,": "Metal Pants"}
    for text, name in read.items():
        assert row_names.building(text, "equipment") == name
    for text in ("Equpped", "Level 8", "2 200", "UNequipped"):
        assert row_names.building(text, "equipment") is None


def test_every_piece_is_in_one_picker_group():
    grouped = [n for names in row_names.HOME_EQUIPMENT.values() for n in names]
    assert sorted(grouped) == sorted(row_names.EQUIPMENT) and len(grouped) == len(set(grouped))
    assert "Portal Pendant" in row_names.HOME_EQUIPMENT["Minion Prince"]


def test_picks_go_first_to_last_and_none_picked_takes_the_lists_order():
    shown = ["Rage Vial", "Giant Gauntlet", "Dark Orb"]
    assert equipment.order(shown, None) == shown
    assert equipment.order(shown, ("Dark Orb", "Fireball", "Rage Vial")) == ["Dark Orb", "Rage Vial"]


def test_the_level_is_read_from_the_windows_title():
    assert equipment.level_in("Upgrade Giant Gauntlet to Level 18?") == 18
    assert equipment.level_in("UpgRade Rage Vial tO LeveI 10?") is None  # (an I for the l: not a level)
    assert equipment.level_in("upgrade rage vial to level 10") == 10
    assert equipment.level_in(None) is None


def _confirm(red: bool) -> np.ndarray:
    screen = np.zeros((300, 400, 3), np.uint8)
    screen[100:200, 50:350] = (60, 200, 90)  # the green button (BGR)
    screen[150:170, 120:160] = (255, 255, 255)  # a price in white...
    if red:
        screen[150:170, 220:260] = (30, 30, 230)  # ...and one in red: short of that ore
    return screen


def test_a_red_price_on_the_confirm_means_short_of_ore():
    assert equipment.short_of_ore(_confirm(red=True), 200, 120)
    assert not equipment.short_of_ore(_confirm(red=False), 200, 120)


def test_no_blacksmith_no_equipment():
    hall = {townhall.LABORATORY: (5, 1), townhall.CLAN_CASTLE: (3, 1)}
    young = townhall.Village(7, dict(hall))
    assert "Town Hall 8" in townhall.locked(young)["equipment"]
    unbuilt = townhall.Village(9, dict(hall))
    assert "no Blacksmith" in townhall.locked(unbuilt)["equipment"]
    built = townhall.Village(9, {**hall, townhall.BLACKSMITH: (1, 1)})
    assert "equipment" not in townhall.locked(built)


def test_a_round_that_found_nothing_isnt_repeated_at_once():
    class Clock:
        t = 100.0

    game = type("G", (), {"clock": lambda self: Clock.t})()
    assert equipment.due(game)
    game.equipment_next = 100.0 + equipment.NOTHING_FOR
    assert not equipment.due(game)
    Clock.t += equipment.NOTHING_FOR
    assert equipment.due(game)


def test_the_window_is_the_rows_even_as_the_ocr_reads_it():
    assert equipment.titled("Giant Gauntlet", "UpgRade Gia�t GauNtIet to Level 18?")  # (as read on Ava)
    assert equipment.titled("Rage Vial", "Upgrade Rage Vial to Level 10?")
    assert equipment.titled("Rage Vial", None)
    assert not equipment.titled("Rage Vial", "Upgrade Giant Gauntlet to Level 18?")
    assert not equipment.titled("Giant Gauntlet", "UpgRade Rage ViaI to LeveI 10?")


def test_picks_go_in_their_order_across_the_whole_list():
    pages = [["Rage Vial", "Giant Gauntlet"], ["Archer Puppet", "Rage Vial"], ["Fireball"]]
    # Archer Puppet (page 2) is picked before Rage Vial (page 1): it's gone to first.
    assert equipment.pages_of(pages, ("Archer Puppet", "Rage Vial", "Dark Orb")) == [("Archer Puppet", 1),
                                                                                    ("Rage Vial", 0)]


def test_a_later_page_pick_is_upgraded_before_an_earlier_page_one(monkeypatch):
    pages = [[(200, "Rage Vial"), (300, "Giant Gauntlet")], [(200, "Archer Puppet")]]
    state = {"page": 0}
    upgraded = []

    class Game:
        def clock(self):
            return 0.0

    monkeypatch.setattr(equipment, "open_tab", lambda *a: None)
    monkeypatch.setattr(equipment, "tab_open", lambda *a: True)
    monkeypatch.setattr(equipment, "to_top", lambda g: state.update(page=0))
    monkeypatch.setattr(equipment, "list_ends_here", lambda g: state["page"] == len(pages) - 1)

    def scroll(g):
        if state["page"] == len(pages) - 1:
            return False
        state["page"] += 1
        return True

    monkeypatch.setattr(equipment, "_scroll", scroll)
    monkeypatch.setattr(equipment, "_names", lambda g, lst: pages[state["page"]])
    monkeypatch.setattr(equipment, "_upgrade",
                        lambda g, name, y, lst: upgraded.append((name, state["page"])) or "upgraded")
    assert equipment.upgrade_equipment(Game(), ("Archer Puppet", "Rage Vial"), most=1) == 1
    assert upgraded == [("Archer Puppet", 1)]  # not Rage Vial, though it's on the first page


def test_the_pieces_own_window_after_confirm_means_it_was_upgraded():
    # Ava, 18 Nov 2026: after Confirm the window was Invisibility Vial's own,
    # read as "INvisibiIitY Vial Level B" (13 read as B): it went through.
    assert not equipment.asks_to_upgrade("INvisibiIitY Vial Level B")
    assert equipment.asks_to_upgrade("UpgRade Gia�t GauNtIet to Level 18?")
    assert equipment.asks_to_upgrade("Upgrade Rage Vial to Level 10?")


def test_every_hero_has_its_pieces_with_their_last_level():
    from farmbot import gamedata

    heroes = row_names.HOME_EQUIPMENT
    assert list(heroes) == ["Barbarian King", "Archer Queen", "Grand Warden", "Royal Champion", "Minion Prince",
                            "Dragon Duke"]  # (no "Other": every piece is under its hero)
    assert heroes["Dragon Duke"] == ("Fire Heart", "Flame Blower", "Stun Blaster", "Electro Fangs",
                                     "Rocket Backpack", "Revenge Deck")
    assert "Monolith Arrow" in heroes["Archer Queen"] and "Meteor Staff" in heroes["Minion Prince"]
    assert len(row_names.EQUIPMENT) == 43 and "Dragon Duke" in gamedata.HEROES.values()
    assert gamedata.equipment_max("Rage Vial") == 18 and gamedata.equipment_max("Revenge Deck") == 27
    assert set(row_names.EQUIPMENT) >= gamedata.EQUIPMENT_EPIC
    assert sum(gamedata.equipment_max(n) == 27 for n in row_names.EQUIPMENT) == 19  # 24 Common, 19 Epic


def test_the_export_gives_each_pieces_level_and_which_are_maxed():
    from farmbot import upgradable

    village = townhall.parse('{"buildings": [{"data": 1000001, "lvl": 16}], '
                             '"equipment": [{"data": 90000001, "lvl": 18}, {"data": 90000060, "lvl": 13}, '
                             '{"data": 90000053, "lvl": 27}, {"data": 90000063, "lvl": 1}], '
                             '"units": [{"data": 4000000, "lvl": 12}], "spells": [{"data": 26000000, "lvl": 11}], '
                             '"units2": [{"data": 4000000, "lvl": 20}]}')
    levels = upgradable.item_levels(village, "equipment", row_names.EQUIPMENT)
    assert levels == {"Rage Vial": 18, "Revenge Deck": 13, "Rocket Backpack": 27}  # (63: not known yet)
    assert upgradable.maxed_equipment(levels) == {"Rage Vial", "Rocket Backpack"}
    research = upgradable.item_levels(village, "research", ("Barbarian", "Lightning Spell", "Archer"))
    assert research == {"Barbarian": 12, "Lightning Spell": 11}  # (the builder base's Barbarian isn't it)
    assert upgradable.item_levels(None, "equipment", row_names.EQUIPMENT) == {}


def test_only_the_pieces_had_count_as_owned():
    from farmbot import upgradable

    # The export lists the Commons the Blacksmith unlocked, hero had or not, and every Epic at level 1.
    village = townhall.parse('{"buildings": [{"data": 1000001, "lvl": 15}], "heroes": [{"data": 28000000, "lvl": 60}], '
                             '"equipment": [{"data": 90000000, "lvl": 1}, {"data": 90000010, "lvl": 5}, '
                             '{"data": 90000032, "lvl": 1}, {"data": 90000052, "lvl": 1}, {"data": 90000002, "lvl": 3}]}')
    assert upgradable.owned_equipment(village, row_names.HOME_EQUIPMENT) == {"Barbarian Puppet", "Giant Gauntlet"}
    assert upgradable.owned_equipment(None, row_names.HOME_EQUIPMENT) is None


def test_the_first_hero_comes_at_town_hall_4():
    # Supercell: the Barbarian King is usable from Town Hall 4 with Hero Hall level 1
    hall = {townhall.LABORATORY: (5, 1), townhall.CLAN_CASTLE: (3, 1)}
    assert "Town Hall 4" in townhall.locked(townhall.Village(3, dict(hall)))["heroes"]
    assert townhall.locked(townhall.Village(5, dict(hall)))["heroes"] == "no hero in the village yet"
