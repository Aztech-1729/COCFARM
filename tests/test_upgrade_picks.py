"""Upgrading only the buildings picked, and starting at a set amount."""

import logging

import pytest

from farmbot.bot import Bot
from farmbot.config import Config
from farmbot.form import apply_form, form_values
from farmbot.tasks import row_names, upgrade
from farmbot.tasks.build_list import UPGRADED, Row, first_affordable
from farmbot.tasks.search import Loot


def test_a_misread_name_is_taken_as_the_building_its_closest_to():
    for read, name in (("CaNNON X 6", "Cannon"), ("ARcheR TOweR", "Archer Tower"),
                       ("Multi-ARcheR TOweR", "Multi-Archer Tower"), ("Giant CaNNON", "Giant Cannon"),
                       ("RicOcHet CaNNON x 2", "Ricochet Cannon"), ("Wizand TOwen x 4", "Wizard Tower"),
                       ("Supen Wizand Towen", "Super Wizard Tower"), ("Dark Elixin StoRage", "Dark Elixir Storage"),
                       ("BanbaRiaN KiNg", "Barbarian King"), ("TOWN Hall", "Town Hall"), ("Bomb", "Bomb"),
                       ("Giant Bomb", "Giant Bomb")):
        assert row_names.building(read) == name, read
    for other in ("Suggested upgnades", "OtHeR upgRades", "6 300 ooo", "New", "FREE", "",
                  "Craft a new strategy with temporary Crafted"):
        assert row_names.building(other) is None, other


def _screen_game(real_vision, name):
    from farmbot.game import Game

    from conftest import FakeClock, FakeDevice, fixture

    screen = fixture(name)
    device = FakeDevice(lambda d: screen)
    game = Game(device, real_vision, sleep=FakeClock().sleep, clock=FakeClock())
    game.refresh()
    return game, device


def _ocr_works():
    import numpy as np

    from farmbot.redact import read_text

    return read_text(np.full((40, 120, 3), 255, np.uint8), 1.0) is not None


def test_each_row_gets_the_name_above_its_price(real_vision):
    if not _ocr_works():
        pytest.skip("Windows OCR not available")
    from farmbot.tasks.build_list import rows

    game, _ = _screen_game(real_vision, "list_town_hall_locked.png")
    found = rows(game)
    named = row_names.names(game, found)
    # (A new Archer Tower: "New" between its name and its price.)
    assert [named[r] for r in found] == ["Town Hall", "Archer Tower", "Cannon", "Elixir Storage",
                                         "Elixir Collector", "Cannon"]


def test_only_the_picked_buildings_are_taken_from_the_list(real_vision):
    if not _ocr_works():
        pytest.skip("Windows OCR not available")
    game, device = _screen_game(real_vision, "list_town_hall_red.png")
    row = first_affordable(game, {"gold": 10_000_000}, only=frozenset({"Hidden Tesla", "Wizard Tower"}))
    assert row is not None and row.price == 2_550_000  # the Bomb Tower above it is passed over
    assert first_affordable(game, {"gold": 10_000_000}, only=frozenset({"Cannon"})) is None


def test_names_that_cant_be_read_upgrade_nothing(real_vision, monkeypatch, caplog):
    from farmbot import redact

    monkeypatch.setattr(redact, "read_text", lambda image, zoom: None)
    monkeypatch.setattr(row_names, "_warned", False)
    game, device = _screen_game(real_vision, "list_town_hall_red.png")
    with caplog.at_level(logging.WARNING):
        assert first_affordable(game, {"gold": 10_000_000}, only=frozenset({"Hidden Tesla"})) is None
    assert "couldn't read the names in the list" in caplog.text
    # Without picks, the dearest affordable, as before (no names read).
    assert first_affordable(game, {"gold": 10_000_000}).price == 3_000_000


def test_picked_buildings_are_looked_for_unfiltered_by_type_and_heroes_arent_picked(monkeypatch):
    calls = []
    monkeypatch.setattr(upgrade, "_buildings", lambda g, types, money, budget, builders, r, lst, only=None:
                        calls.append((list(types), only)) or 0)
    picked = ("Cannon",)
    upgrade._in_order(None, ["hero", "building"], upgrade.HOME_SPEND, "defense", True, {"gold": 1, "elixir": 1},
                      2, None, upgrade.HOME, new=False, only=picked)
    assert calls == [(["hero"], None), (["town hall", None], picked)]


def _picking(monkeypatch, found, now=lambda: 0.0):
    """A list stand-in: ``found`` is each resource's (rank, row, name)s."""
    from types import SimpleNamespace

    game = SimpleNamespace(has=lambda name: False, clock=now)
    monkeypatch.setattr(upgrade, "open_tab", lambda g, tab, lst=None: None)
    monkeypatch.setattr(upgrade, "_list_open", lambda g, lst: True)
    filters = []
    monkeypatch.setattr(upgrade, "set_filter", lambda g, r, k, sort, lst: filters.append(r) or True)
    looks = []
    monkeypatch.setattr(upgrade, "picked_rows", lambda g, budget, lst, picks, skip:
                        looks.append((dict(budget), picks)) or list(found.get(next(iter(budget)), [])))
    spent = []
    # (One of a building: gone from the list while it upgrades.)
    monkeypatch.setattr(upgrade, "find_row", lambda g, kind, price, name, lst:
                        None if (name, price) in spent_rows else Row(kind, price, 0, 0, 10))
    spent_rows = set()
    monkeypatch.setattr(upgrade, "_spend", lambda g, row, budget, r, what, lst:
                        spent.append(what) or spent_rows.add((what, row.price)) or budget.__setitem__(row.kind, budget[row.kind] - row.price)
                        or UPGRADED)
    return game, looks, spent


def test_a_picked_row_is_the_one_upgraded(monkeypatch):
    found = {"gold": [(0, Row("gold", 100, 0, 0, 10), "Archer Tower")]}
    game, looks, spent = _picking(monkeypatch, found)
    picked = ("Archer Tower",)
    assert upgrade._buildings(game, [None], ["gold"], {"gold": 500}, 1, None, upgrade.HOME, only=picked) == 1
    assert spent == ["Archer Tower"] and looks == [({"gold": 500}, picked)]


def test_the_picked_buildings_get_builders_in_the_order_picked(monkeypatch):
    found = {"gold": [(2, Row("gold", 900, 0, 0, 10), "Cannon"), (1, Row("gold", 300, 0, 0, 20), "Mortar")],
             "elixir": [(0, Row("elixir", 500, 0, 0, 30), "Barracks"), (1, Row("elixir", 700, 0, 0, 40), "Mortar")]}
    game, looks, spent = _picking(monkeypatch, found)
    budget = {"gold": 5_000, "elixir": 5_000}
    picks = ("Barracks", "Mortar", "Cannon")
    assert upgrade._buildings(game, [None], ["gold", "elixir"], budget, 3, None, upgrade.HOME, only=picks) == 3
    # The first picked first; of one building, the dearer first.
    assert spent == ["Barracks", "Mortar", "Mortar"]
    game, looks, spent = _picking(monkeypatch, found)  # (one builder, a new list)
    budget = {"gold": 5_000, "elixir": 5_000}
    assert upgrade._buildings(game, [None], ["gold", "elixir"], budget, 1, None, upgrade.HOME, only=picks) == 1
    assert spent == ["Barracks"] and len(looks) == 2  # the top pick: no need to look further


def test_a_picked_building_the_loot_left_doesnt_cover_is_passed_over(monkeypatch):
    found = {"gold": [(0, Row("gold", 900, 0, 0, 10), "Cannon"), (1, Row("gold", 300, 0, 0, 20), "Mortar")]}
    game, looks, spent = _picking(monkeypatch, found)
    budget = {"gold": 1_000}
    assert upgrade._buildings(game, [None], ["gold"], budget, 2, None, upgrade.HOME,
                              only=("Cannon", "Mortar")) == 1
    assert spent == ["Cannon"]  # 100 left: not the Mortar's 300


def test_picked_rows_and_find_row_read_a_real_list(real_vision):
    if not _ocr_works():
        pytest.skip("Windows OCR not available")
    from farmbot.tasks.build_list import find_row, picked_rows, rows

    game, _ = _screen_game(real_vision, "list_town_hall_locked.png")
    every = {r.kind: 10**9 for r in rows(game)}
    got = picked_rows(game, every, upgrade.HOME, ("Elixir Collector", "Cannon"))
    assert [(rank, name) for rank, _, name in got] == [(1, "Cannon"), (0, "Elixir Collector")]  # stopped there
    _, cannon, _ = got[0]
    assert find_row(game, cannon.kind, cannon.price, "Cannon") == cannon
    assert find_row(game, cannon.kind, cannon.price, "Mortar") is None


def test_the_picks_and_start_amounts_round_trip_through_the_form():
    cfg = Config()
    form = form_values(cfg)
    assert form["upgrade.only"] == [] and form["upgrade.start_gold"] == ""  # empty: once full
    form.update({"upgrade.only": ["Cannon", "Nonsense", "Archer Tower"], "upgrade.start_gold": "4m",
                 "upgrade.start_dark": "150,000"})
    apply_form(cfg, form)
    assert cfg.upgrade.only == ["Cannon", "Archer Tower"]
    assert (cfg.upgrade.start_gold, cfg.upgrade.start_elixir, cfg.upgrade.start_dark) == (4_000_000, 0, 150_000)
    assert form_values(cfg)["upgrade.start_gold"] == "4,000,000"


def test_upgrades_start_at_the_amount_set_without_a_full_storage(make_game, caplog):
    from conftest import blank_screen

    game, _ = make_game(lambda d: blank_screen())
    cfg = Config()
    cfg.upgrade.enabled = True
    cfg.upgrade.start_gold, cfg.upgrade.start_elixir = 4_000_000, 8_000_000
    bot = Bot(game, cfg)
    bot.read_resources = lambda: Loot(4_200_000, 7_000_000, 0)
    assert bot._upgrade_amounts_reached() == {"gold"}  # (the storages' sizes aren't even known)
    cfg.upgrade.start_gold = 0
    with caplog.at_level(logging.INFO):
        assert bot._upgrade_amounts_reached() == set()
        bot._why_no_upgrades()
    assert "elixir 7,000,000 of 8,000,000" in caplog.text


def test_the_round_upgrades_with_a_storage_at_its_amount(make_game, monkeypatch):
    from conftest import blank_screen

    game, _ = make_game(lambda d: blank_screen())
    cfg = Config()
    cfg.upgrade.enabled = True
    cfg.upgrade.start_gold = 4_000_000
    cfg.storage.set("home", {"gold": 10_000_000, "elixir": 10_000_000})
    bot = Bot(game, cfg)
    bot.read_resources = lambda: Loot(4_200_000, 2_000_000, 0)
    spent = []
    monkeypatch.setattr(upgrade, "upgrade", lambda g, c, r, full, **kw: spent.append(set(full)) or 0)
    bot._upgrades()
    assert spent == [{"gold"}]


def test_upgrades_and_walls_off_spend_nothing_even_with_full_storages(make_game, monkeypatch):
    # The master switches win over everything under them: equipment, wake-up
    # and start amounts set, storages full, and still nothing is paid for.
    from conftest import blank_screen
    from farmbot.tasks import village

    game, _ = make_game(lambda d: blank_screen())
    cfg = Config()
    cfg.upgrade.enabled = cfg.walls.enabled = False
    cfg.upgrade.equipment = cfg.upgrade.wake_up = True
    cfg.upgrade.start_gold = 1
    cfg.storage.set("home", {"gold": 1_000_000, "elixir": 1_000_000, "dark": 10_000})
    bot = Bot(game, cfg)
    bot.read_resources = lambda *a, **k: Loot(1_000_000, 1_000_000, 10_000)
    spent = []
    monkeypatch.setattr(upgrade, "upgrade", lambda *a, **k: spent.append("upgrade") or 0)
    monkeypatch.setattr(village, "upgrade_walls", lambda *a, **k: spent.append("walls") or 0)
    bot._upgrades()
    assert spent == []
    cfg.walls.enabled = True  # (the walls' own switch alone: walls only)
    bot._upgrades()
    assert spent == ["walls"]


def test_a_list_without_a_picked_building_isnt_read_through_again_soon(monkeypatch):
    now = [0.0]
    game, looks, spent = _picking(monkeypatch, {}, now=lambda: now[0])
    picked = ("Cannon",)

    def round_(gold):
        upgrade._buildings(game, [None], ["gold"], {"gold": gold}, 1, None, upgrade.HOME, only=picked)

    round_(1_000_000)
    round_(1_100_000)  # a little more, soon after: not read through again
    assert len(looks) == 1
    round_(1_300_000)  # a quarter more: maybe one's affordable now
    assert len(looks) == 2
    now[0] = upgrade.PICKED_NONE_FOR + 1
    round_(1_300_000)  # and after a while anyway
    assert len(looks) == 3


def test_the_order_list_follows_the_chips_and_drags():
    from PySide6.QtCore import QModelIndex
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])

    from farmbot.gui import bind_picks, toggle_button
    from qfluentwidgets import ListWidget

    buttons = {n: toggle_button(n) for n in ("Cannon", "Mortar", "Barracks")}
    order = ListWidget()
    b = bind_picks(buttons, order)
    changes = []
    b.connect(lambda: changes.append(b.get()))
    buttons["Mortar"].setChecked(True)
    buttons["Cannon"].setChecked(True)
    assert b.get() == ["Mortar", "Cannon"] and changes[-1] == ["Mortar", "Cannon"]
    assert order.item(0).text() == "1.  Mortar"
    assert order.model().moveRow(QModelIndex(), 1, QModelIndex(), 0)
    assert b.get() == ["Cannon", "Mortar"] and order.item(0).text() == "1.  Cannon"
    buttons["Cannon"].setChecked(False)
    assert b.get() == ["Mortar"]
    b.set(["Barracks", "Mortar", "Nonsense"])
    assert b.get() == ["Barracks", "Mortar"] and buttons["Barracks"].isChecked() and not buttons["Cannon"].isChecked()
    b.set([])
    assert order.isHidden()


def test_the_picks_keep_their_order_through_the_form():
    cfg = Config()
    form = form_values(cfg)
    form["upgrade.only"] = ["Mortar", "Cannon", "Mortar"]
    apply_form(cfg, form)
    assert cfg.upgrade.only == ["Mortar", "Cannon"] and form_values(cfg)["upgrade.only"] == ["Mortar", "Cannon"]


def test_hero_picks_survive_form_and_filter_hero_box(monkeypatch):
    from types import SimpleNamespace

    picks = ["Barbarian King", "Royal Champion", "Minion Prince"]
    cfg = Config()
    cfg.upgrade.enabled = True
    cfg.upgrade.buildings = True
    cfg.upgrade.heroes = False
    cfg.upgrade.only = list(picks)
    form = form_values(cfg)
    apply_form(cfg, form)
    assert cfg.upgrade.only == picks

    seen_filters: list[tuple[str | None, str | None]] = []

    def fake_set_filter(game, resource=None, kind=None, sort=None, lst=upgrade.HOME):
        seen_filters.append((resource, kind))
        return True

    def fake_picked_rows(game, budget, lst, picks, skip=None, which="buildings"):
        return []

    game = SimpleNamespace(clock=lambda: 0.0, size=(1177, 920))
    monkeypatch.setattr(upgrade, "set_filter", fake_set_filter)
    monkeypatch.setattr(upgrade, "picked_rows", fake_picked_rows)
    upgrade._picked(
        game,
        ["gold", "elixir", "dark"],
        {"gold": 10_000_000, "elixir": 10_000_000, "dark": 200_000},
        3,
        lambda: None,
        upgrade.HOME,
        tuple(picks),
        {},
    )
    assert seen_filters == [
        (upgrade.HOME.resource_filter["dark"], upgrade.KIND_FILTER["hero"]),
        (upgrade.HOME.resource_filter["elixir"], upgrade.KIND_FILTER["hero"]),
    ]


def test_look_alikes_from_the_games_own_names_are_never_a_picked_building():
    assert row_names.building("Giant CaNNON") == "Giant Cannon"
    assert row_names.building("Giga Bomb") == "Giga Bomb"
    assert set(row_names.PICKABLE) <= set(row_names.KNOWN)


# --- Research picks, and what's left to upgrade -----------------------------


def test_research_names_are_told_apart():
    for read, name in (("MiNeR", "Miner"), ("MiNiON", "Minion"), ("GOleM", "Golem"), ("Ice GOleM", "Ice Golem"),
                       ("P.E.K.K.A", "P.E.K.K.A"), ("ArcHeR", "Archer"), ("Valkynie", "Valkyrie"),
                       ("OveRgROwtH Spell", "Overgrowth Spell")):
        assert row_names.building(read, "research") == name, read
    assert set(row_names.RESEARCHABLE) <= set(row_names.RESEARCH_KNOWN)


def test_research_rows_get_their_names(real_vision):
    if not _ocr_works():
        pytest.skip("Windows OCR not available")
    from farmbot.tasks.build_list import rows

    game, _ = _screen_game(real_vision, "list_tab_army_open.png")
    found = rows(game)
    named = row_names.names(game, found, which="research")
    # (Wall Breaker too: in the army tab, "Wall" is never a wall's row, left out.)
    assert [named[r] for r in found] == ["Valkyrie", "Wall Breaker", "Minion", "Overgrowth Spell", "Bowler",
                                         "Ice Golem", "Golem"]


def test_the_whole_list_read_through_says_what_can_still_be_upgraded(real_vision, monkeypatch):
    if not _ocr_works():
        pytest.skip("Windows OCR not available")
    from farmbot.tasks import build_list

    monkeypatch.setattr(build_list, "set_filter", lambda g, r, k, sort, lst: True)
    game, _ = _screen_game(real_vision, "list_tab_army_open.png")
    names = build_list.upgradable_names(game, upgrade.HOME, "research")
    assert {"Valkyrie", "Wall Breaker", "Minion", "Golem"} <= names and "Barbarian" not in names
    # One name not read: nothing's known (never a pick greyed out by a misread).
    real = row_names.match
    monkeypatch.setattr(row_names, "match", lambda found, lines: {**real(found, lines), found[0]: None})
    assert build_list.upgradable_names(game, upgrade.HOME, "research") is None


def _village(th=14, lab=12, upgrading=()):
    from farmbot import townhall

    return townhall.Village(th, {townhall.LABORATORY: (lab, 1)}, finishing={i: (10**10,) for i in upgrading})


def test_whats_left_to_upgrade_is_kept_for_the_levels_it_was_read_at(tmp_path):
    from farmbot import upgradable

    path = upgradable.path_for(tmp_path / "Me.village.json")
    assert path.name == "Me.upgradable.json"
    assert upgradable.path_for(tmp_path / "village.json").name == "upgradable.json"
    village = _village()
    assert upgradable.due(path, village, "buildings", "2026-11-12") and not upgradable.done(
        path, village, "buildings", ("Cannon",))  # never read: nothing greyed
    upgradable.save(path, "buildings", village, {"Cannon", "X-Bow"}, "2026-11-12")
    upgradable.save(path, "research", village, {"Golem"}, "2026-11-12")
    assert upgradable.done(path, village, "buildings", ("Cannon", "Mortar", "X-Bow")) == {"Mortar"}
    assert upgradable.done(path, village, "research", ("Golem", "Miner")) == {"Miner"}
    assert not upgradable.due(path, village, "buildings", "2026-11-12")
    assert upgradable.due(path, village, "buildings", "2026-11-13")  # once a day
    # Upgrading in the export: not done, just busy.
    assert upgradable.done(path, _village(upgrading={1000013}), "buildings", ("Mortar",)) == set()
    # The Town Hall went up: all back, and read again.
    assert upgradable.done(path, _village(th=15), "buildings", ("Mortar",)) == set()
    assert upgradable.due(path, _village(th=15), "buildings", "2026-11-12")
    # The Laboratory went up: the research comes back.
    assert upgradable.done(path, _village(lab=13), "research", ("Miner",)) == set()


def test_the_export_says_whats_upgrading():
    import json

    from farmbot import townhall

    text = json.dumps({"buildings": [{"data": townhall.TOWN_HALL, "lvl": 14},
                                     {"data": 1000008, "lvl": 9, "timer": 50}],
                       "units": [{"data": 4000006, "lvl": 10, "timer": 90}, {"data": 4000000, "lvl": 9}],
                       "spells": [{"data": 26000002, "lvl": 6, "timer": 0}]})
    assert townhall.parse(text).upgrading == {1000008, 4000006}


def test_the_lists_due_are_read_through_first(monkeypatch):
    from farmbot import upgradable

    tabs, recorded = [], {}
    monkeypatch.setattr(upgrade, "open_tab", lambda g, tab, lst=None: tabs.append(tab))
    monkeypatch.setattr(upgrade, "upgradable_names", lambda g, lst, which: None if which == "research" else {"A"})

    class Survey(upgradable.Survey):
        def due(self, which):
            return True

        def record(self, which, names):
            recorded[which] = names

    from types import SimpleNamespace

    now = [0.0]
    game = SimpleNamespace(clock=lambda: now[0])
    upgrade._survey(game, Survey(None, None, ""), {"buildings": True, "research": True}, upgrade.HOME)
    assert tabs == ["buildings", "army"] and recorded == {"buildings": {"A"}}  # (research: not read through)
    tabs.clear()
    upgrade._survey(game, Survey(None, None, ""), {"buildings": False, "research": True}, upgrade.HOME)
    assert tabs == []  # research: not tried again for a while
    now[0] = upgrade.SURVEY_AGAIN + 1
    upgrade._survey(game, Survey(None, None, ""), {"buildings": False, "research": True}, upgrade.HOME)
    assert tabs == ["army"]


def test_the_research_picked_first_is_researched(monkeypatch):
    monkeypatch.setattr(upgrade, "set_filter", lambda g, r, k, sort, lst: True)
    found = {"elixir": [(1, Row("elixir", 900, 0, 0, 10), "Balloon")],
             "dark": [(0, Row("dark", 50, 0, 0, 20), "Hog Rider")]}
    monkeypatch.setattr(upgrade, "picked_rows", lambda g, budget, lst, picks, skip=None, which="buildings":
                        list(found[next(iter(budget))]))
    monkeypatch.setattr(upgrade, "find_row", lambda g, kind, price, name, lst, which: Row(kind, price, 0, 0, 10))
    spent = []
    monkeypatch.setattr(upgrade, "_spend", lambda g, row, budget, r, what, lst: spent.append(what) or UPGRADED)
    from types import SimpleNamespace

    game = SimpleNamespace(clock=lambda: 0.0)
    picks = ("Hog Rider", "Balloon")
    assert upgrade._picked_research(game, ["elixir", "dark"], {"elixir": 10**6, "dark": 10**4}, None,
                                    upgrade.HOME, picks) == 1
    assert spent == ["Hog Rider"]
    spent.clear()
    assert upgrade._picked_research(game, ["elixir"], {"elixir": 10**6}, None, upgrade.HOME, picks) == 1
    assert spent == ["Balloon"]  # the Hog Rider's dark elixir isn't spent this time


def test_the_research_picks_round_trip_through_the_form():
    cfg = Config()
    form = form_values(cfg)
    form["upgrade.research_only"] = ["Golem", "Cannon", "Rage Spell"]
    apply_form(cfg, form)
    assert cfg.upgrade.research_only == ["Golem", "Rage Spell"]


def test_picks_with_nothing_left_are_greyed_out_and_stay_picked():
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from qfluentwidgets import ListWidget

    from farmbot.gui import Picks, toggle_button

    buttons = {n: toggle_button(n) for n in ("Cannon", "Mortar", "Barracks")}
    picks = Picks(buttons, ListWidget())
    picks.binding.set(["Mortar", "Cannon"])
    picks.set_done({"Mortar", "Barracks"}, "nothing left")
    assert not buttons["Barracks"].isEnabled() and buttons["Cannon"].isEnabled()
    assert buttons["Mortar"].isEnabled()  # picked: can still be taken off
    assert picks.names() == ["Mortar", "Cannon"] and "nothing left" in picks.order.item(0).text()
    picks.binding.enable(False)
    picks.binding.enable(True)  # (the switches above turning them back on)
    assert not buttons["Barracks"].isEnabled()
    buttons["Mortar"].setChecked(False)  # taken off: greyed out now
    assert not buttons["Mortar"].isEnabled() and picks.names() == ["Cannon"]
    picks.pick(["Cannon", "Mortar", "Barracks"], True)  # All: only what can be picked
    assert not buttons["Barracks"].isChecked() and buttons["Cannon"].isChecked()
    picks.set_done(set())  # the Town Hall went up: all back
    assert buttons["Mortar"].isEnabled() and buttons["Barracks"].isEnabled()


def test_none_takes_off_greyed_out_picks_too():
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from qfluentwidgets import ListWidget

    from farmbot.gui import Picks, toggle_button

    buttons = {n: toggle_button(n) for n in ("Cannon", "Mortar")}
    picks = Picks(buttons, ListWidget())
    picks.binding.set(["Mortar", "Cannon"])
    picks.set_done({"Mortar"})
    picks.pick(["Cannon", "Mortar"], False)
    assert picks.names() == [] and not buttons["Mortar"].isEnabled()


def test_the_order_shows_six_rows_at_most():
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from qfluentwidgets import ListWidget

    from farmbot.gui import ORDER_ROWS, Picks, toggle_button

    names = [f"B{i}" for i in range(10)]
    picks = Picks({n: toggle_button(n) for n in names}, ListWidget())
    picks.binding.set(names[:3])
    short = picks.order.height()
    picks.binding.set(names)
    assert picks.order.height() == (short - 2 * picks.order.frameWidth() - 4) // 3 * ORDER_ROWS \
        + 2 * picks.order.frameWidth() + 4


@pytest.mark.parametrize("shot, some", [
    ("list_town_hall_red.png", {"Town Hall", "X-Bow", "Bomb Tower", "Hidden Tesla", "Wizard Tower"}),
    ("list_town_hall_locked.png", {"Town Hall", "Archer Tower", "Cannon", "Elixir Storage", "Elixir Collector"}),
    ("list_new_filtered.png", {"Cannon"}),
])
def test_the_buildings_lists_are_read_through(real_vision, monkeypatch, shot, some):
    if not _ocr_works():
        pytest.skip("Windows OCR not available")
    from farmbot.tasks import build_list

    monkeypatch.setattr(build_list, "set_filter", lambda g, r, k, sort, lst: True)
    game, _ = _screen_game(real_vision, shot)
    names = build_list.upgradable_names(game, upgrade.HOME, "buildings")
    assert names is not None and some <= names


def test_a_green_new_name_missed_is_read_again_with_its_green_made_white(real_vision, monkeypatch):
    # November 2026: "Spell Tower x 2" (green, "New" under it) read as just "spell".
    from farmbot import redact
    from farmbot.geometry import Rect
    from farmbot.tasks.build_list import rows

    game, _ = _screen_game(real_vision, "list_green_new.webp")
    found = rows(game)
    last = max(found, key=lambda r: r.y)
    seen = []

    def read_text(image, zoom):
        import cv2

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        green = bool(((hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] >= 110)
                      & (hsv[..., 2] >= 150)).sum() > 50)  # green text still there
        seen.append(green)
        top = last.y - 25 - row_names.LIST_TOP
        return [(Rect(10, top, 120, 20), "spell" if green else "Spe11 ToweR x 2")]

    monkeypatch.setattr(redact, "read_text", read_text)
    named = row_names.names(game, found)
    assert named[last] == "Spell Tower"
    assert seen == [True, False]  # the second look had no green left


def test_the_green_new_row_is_named_by_the_ocr(real_vision):
    if not _ocr_works():
        pytest.skip("Windows OCR not available")
    from farmbot.tasks.build_list import rows

    game, _ = _screen_game(real_vision, "list_green_new.webp")
    found = rows(game)
    named = row_names.names(game, found)
    assert named[max(found, key=lambda r: r.y)] == "Spell Tower"
    assert None not in named.values()
