"""The upgrade order: what goes first, and what each kind may spend."""

from farmbot.config import Config, load_config
from farmbot.form import apply_form, form_values
from farmbot.tasks import upgrade
from farmbot.tasks.build_list import UPGRADED


def _record(monkeypatch, started_per_call=1):
    """Swap the Build list work for a log of (kind, resources, builders)."""
    calls = []
    monkeypatch.setattr(upgrade, "_pets", lambda g, budget, r: calls.append(("pets", ["dark"], None)) or 1)
    monkeypatch.setattr(upgrade, "_research",
                        lambda g, money, budget, r, lst, picks=None: calls.append(("research", money, None)) or 1)

    def buildings(g, kinds, money, budget, builders, r, lst):
        calls.append((tuple(kinds), money, builders))
        return min(started_per_call, builders)

    monkeypatch.setattr(upgrade, "_buildings", buildings)
    return calls


def test_defaults_are_pets_heroes_research_equipment_buildings_and_research_heroes_buildings_then_walls():
    cfg = Config()
    assert cfg.upgrade.order == ["pets", "hero", "research", "equipment", "building", "walls"]
    assert cfg.upgrade.equipment is False and cfg.upgrade.equipment_only == []
    assert cfg.builder.upgrade_order == ["research", "hero", "building", "walls"]


def test_each_kind_spends_only_its_resources_in_the_order_given(monkeypatch):
    calls = _record(monkeypatch)
    budget = {"gold": 9, "elixir": 9, "dark": 9}
    kinds = upgrade.plan(["pets", "hero", "research", "building"],
                         {"pets": True, "hero": True, "research": True, "building": True})
    upgrade._in_order(None, kinds, upgrade.HOME_SPEND, "none", True, budget, 3, None, None)
    assert calls == [("pets", ["dark"], None),
                     (("hero",), ["dark", "elixir"], 3),
                     ("research", ["elixir", "dark"], None),
                     ((None,), ["gold", "elixir", "dark"], 2)]  # the hero took a builder


def test_only_full_storages_are_spent_and_kinds_without_one_are_skipped(monkeypatch):
    calls = _record(monkeypatch)
    upgrade._in_order(None, ["pets", "hero", "research", "building"], upgrade.HOME_SPEND, "none", True,
                      {"gold": 9}, 3, None, None)
    assert calls == [((None,), ["gold"], 3)]  # gold only buys buildings


def test_a_kind_switched_off_or_moved_changes_the_turns(monkeypatch):
    calls = _record(monkeypatch)
    kinds = upgrade.plan(["building", "research", "hero", "pets"],
                         {"pets": False, "hero": True, "research": True, "building": True})
    assert kinds == ["building", "research", "hero"]
    upgrade._in_order(None, kinds, upgrade.HOME_SPEND, "defense", True, {"elixir": 9}, 1, None, None)
    # Buildings used the one builder, so the hero gets none.
    assert calls == [(("defense", "resource", "army", None), ["elixir"], 1), ("research", ["elixir"], None)]


def test_builder_base_heroes_and_research_take_elixir_buildings_both(monkeypatch):
    calls = _record(monkeypatch)
    upgrade._in_order(None, ["research", "hero", "building"], upgrade.BUILDER_SPEND, "none", True,
                      {"gold": 9, "elixir": 9}, 2, None, None)
    assert calls == [("research", ["elixir"], None), (("hero",), ["elixir"], 2), ((None,), ["gold", "elixir"], 1)]


def test_buildings_leave_heroes_alone_while_heroes_are_off():
    assert upgrade.building_kinds("none", heroes=False) == ["defense", "resource", "army"]
    assert upgrade.building_kinds("none", heroes=True) == [None]
    assert upgrade.building_kinds("army", heroes=False) == ["army", "defense", "resource"]
    assert upgrade.building_kinds("army", heroes=True) == ["army", "defense", "resource", None]


def test_older_settings_carry_over(tmp_path):
    path = tmp_path / "farmbot.toml"
    path.write_text('[upgrade]\nfirst = "hero"\nlab = false\norder = ["research", "nonsense"]\n'
                    '[builder]\nupgrade_first = "hero"\n', encoding="utf-8")
    cfg = load_config(path)
    assert cfg.upgrade.first == "none" and cfg.builder.upgrade_first == "none"  # heroes have their own place now
    assert cfg.upgrade.order == ["research", "pets", "hero", "equipment", "building", "walls"]  # the rest after
    assert cfg.builder.upgrade_order == ["research", "hero", "building", "walls"]  # (walls last: as before they had a place)
    assert cfg.upgrade.lab is False


def test_the_order_round_trips_through_the_form():
    cfg = Config()
    form = form_values(cfg)
    assert form["upgrade.order"] == ["pets", "hero", "research", "equipment", "building", "walls"]
    form["upgrade.order"] = ["building", "walls", "equipment", "pets", "hero", "research"]
    form["builder.upgrade_order"] = ["walls", "hero", "building", "research"]
    form["upgrade.heroes"] = False
    apply_form(cfg, form)
    assert cfg.upgrade.order == ["building", "walls", "equipment", "pets", "hero", "research"]
    assert cfg.builder.upgrade_order == ["walls", "hero", "building", "research"]
    assert cfg.upgrade.heroes is False


def test_walls_split_the_upgrades_into_those_before_them_and_those_after():
    on = {"pets": True, "hero": True, "research": False, "building": True}
    order = ["pets", "walls", "hero", "research", "building"]
    assert upgrade.around_walls(order, on, walls=True) == (["pets"], ["hero", "building"])
    # Last (the default), walls off, or no place for them: everything before, as it always was.
    default = ["pets", "hero", "research", "building", "walls"]
    assert upgrade.around_walls(default, on, walls=True) == (["pets", "hero", "building"], [])
    assert upgrade.around_walls(order, on, walls=False) == (["pets", "hero", "building"], [])
    assert upgrade.around_walls(["pets", "hero", "research", "building"], on, walls=True) == (
        ["pets", "hero", "building"], [])
    # First: every upgrade after them.
    assert upgrade.around_walls(["walls", *default[:-1]], on, walls=True) == ([], ["pets", "hero", "building"])
    assert "walls" not in upgrade.plan(order, {**on, "walls": True})  # (walls aren't an upgrade kind)


def test_an_older_file_without_equipment_gets_it_last(tmp_path):
    """1.9.2's order had no "equipment": it's put after everything listed,
    so what was upgraded before keeps its turn and nothing fails to load."""
    path = tmp_path / "farmbot.toml"
    path.write_text('[upgrade]\norder = ["building", "walls", "pets", "hero", "research"]\n', encoding="utf-8")
    cfg = load_config(path)
    assert cfg.upgrade.order == ["building", "walls", "pets", "hero", "research", "equipment"]
    assert cfg.builder.upgrade_order == ["research", "hero", "building", "walls"]  # (no equipment there)


def test_equipment_settings_round_trip_through_the_form_and_the_file(tmp_path):
    cfg = Config()
    form = form_values(cfg)
    form["upgrade.equipment"] = True
    form["upgrade.equipment_only"] = ["Rage Vial", "Not A Piece", "Giant Gauntlet", "Rage Vial"]
    apply_form(cfg, form)
    assert cfg.upgrade.equipment is True
    assert cfg.upgrade.equipment_only == ["Rage Vial", "Giant Gauntlet"]  # known names, first to last, once
    path = tmp_path / "farmbot.toml"
    path.write_text('[upgrade]\nequipment = true\nequipment_only = ["Portal Pendant"]\n', encoding="utf-8")
    loaded = load_config(path)
    assert loaded.upgrade.equipment and loaded.upgrade.equipment_only == ["Portal Pendant"]


def test_equipment_takes_its_turn_without_a_budget_or_a_builder(monkeypatch):
    calls = _record(monkeypatch)
    picks = []
    monkeypatch.setattr(upgrade.equipment, "upgrade_equipment",
                        lambda g, p, lst: picks.append(p) or 2)
    kinds = upgrade.plan(["equipment", "pets", "building"], {"equipment": True, "pets": True, "building": True})
    done = upgrade._in_order(None, kinds, upgrade.HOME_SPEND, "none", True, {"gold": 9}, 0, None, None,
                             equipment_picks=("Rage Vial",))
    assert done == 2 and picks == [("Rage Vial",)]
    assert calls == []  # pets: no dark elixir; buildings: no builder
    off = upgrade.plan(["equipment", "building"], {"equipment": False, "building": True})
    assert off == ["building"]


def test_equipment_is_left_out_of_the_walls_split_like_any_kind():
    on = {"pets": True, "hero": True, "research": True, "equipment": True, "building": True}
    order = ["equipment", "walls", "pets", "hero", "research", "building"]
    assert upgrade.around_walls(order, on, walls=True) == (["equipment"], ["pets", "hero", "research", "building"])


def test_walls_listed_twice_are_refused():
    import pytest

    cfg = Config()
    cfg.upgrade.order = ["pets", "hero", "research", "equipment", "building", "walls", "walls"]
    with pytest.raises(ValueError, match="upgrade.order"):
        cfg.validate()


def test_research_under_way_with_a_green_bar_counts_as_busy(real_vision):
    # The research under way (1d 1h left) has a green bar, not the usual
    # grey one; the tab's "0/1" says the laboratory is busy.
    from farmbot.game import Game
    from farmbot.tasks.build_list import HOME

    from conftest import FakeClock, FakeDevice, fixture

    screen = fixture("lab_busy_green.png")
    device, clock = FakeDevice(lambda d: screen), FakeClock()
    game = Game(device, real_vision, sleep=clock.sleep, clock=clock)
    assert upgrade._research(game, ["elixir", "dark"], {"elixir": 12_000_000, "dark": 78_000}, None, HOME) == 0
    assert len(device.taps) <= 2  # the tab (tapped again when its title doesn't change), nothing else


def _window_game(real_vision, screen):
    from farmbot.game import Game

    from conftest import FakeClock, FakeDevice

    game = Game(FakeDevice(lambda d: screen), real_vision, sleep=FakeClock().sleep, clock=FakeClock())
    game.refresh()
    return game


def _with_gem(screen, x, y, scale=0.7):
    import cv2

    from conftest import REPO_TEMPLATES, paste

    gem = cv2.imread(str(REPO_TEMPLATES / "icons" / "gem.png"))
    gem = cv2.resize(gem, None, fx=scale, fy=scale)
    out = screen.copy()
    paste(out, gem, x, y)
    return out


def test_upgrade_windows_paid_in_resources_go_ahead_but_never_one_asking_for_gems(real_vision):
    # Some events make upgrades cost gems too: such a window is left alone.
    from farmbot.tasks.build_list import asks_for_gems

    from conftest import fixture

    home = fixture("upgrade_window.png")  # X-Bow, Confirm 9,000,000 gold at (860, 714)
    assert not asks_for_gems(_window_game(real_vision, home), 714)
    assert asks_for_gems(_window_game(real_vision, _with_gem(home, 925, 740)), 714)  # its price
    assert asks_for_gems(_window_game(real_vision, _with_gem(home, 900, 640, 1.0)), 714)  # above it
    builder = fixture("bb_upgrade_window.png")  # Gold Mine, 5,000 elixir at (578, 759)
    assert not asks_for_gems(_window_game(real_vision, builder), 759)
    assert asks_for_gems(_window_game(real_vision, _with_gem(builder, 655, 720)), 759)


def test_an_upgrade_asking_for_gems_is_closed_unpaid(real_vision):
    from farmbot.game import Game
    from farmbot.tasks.build_list import HOME, Row, upgrade_row

    from conftest import FakeClock, FakeDevice, fixture

    screen = _with_gem(fixture("upgrade_window.png"), 925, 740)
    device, clock = FakeDevice(lambda d: screen), FakeClock()
    game = Game(device, real_vision, sleep=clock.sleep, clock=clock)
    assert not upgrade_row(game, Row("gold", 9_000_000, 1100, 300, 30), HOME)
    assert not any(abs(x - 860) < 80 and abs(y - 714) < 40 for x, y in device.taps)  # Confirm never pressed


def _list_game(monkeypatch, affordable):
    """The Build list work swapped for a log: sorts asked for, rows found."""
    from types import SimpleNamespace
    from farmbot.tasks import build_list
    log = []
    game = SimpleNamespace(has=lambda name: True)
    monkeypatch.setattr(upgrade, "open_tab", lambda g, tab, lst=None: None, raising=False)
    monkeypatch.setattr(upgrade, "_list_open", lambda g, lst: True)
    monkeypatch.setattr(upgrade, "set_filter", lambda g, r, k, sort, lst: log.append(sort) or True)
    monkeypatch.setattr(upgrade, "top_row_affordable", lambda g, kinds, lst: affordable)
    rows = iter([build_list.Row("gold", 9_000_000, 0, 0, 10), build_list.Row("gold", 60_000, 0, 0, 10)])
    monkeypatch.setattr(upgrade, "first_affordable", lambda g, budget, lst, skip=None, **k: log.append("scroll") or next(rows, None))

    def spend(g, row, budget, r, what, lst):
        budget[row.kind] -= row.price
        log.append(row.price)
        return UPGRADED

    monkeypatch.setattr(upgrade, "_spend", spend)
    return game, log


def test_with_too_little_left_for_the_cheapest_upgrade_the_list_isnt_scrolled_through(monkeypatch):
    game, log = _list_game(monkeypatch, affordable=False)
    done = upgrade._buildings(game, [None], ["gold"], {"gold": 9_100_000}, 3, None, upgrade.HOME)
    assert done == 1
    assert log == [upgrade.T.SORT_COST_MAX, "scroll", 9_000_000, upgrade.T.SORT_COST_MIN]


def test_with_enough_left_for_the_cheapest_the_dearest_affordable_is_still_looked_for(monkeypatch):
    game, log = _list_game(monkeypatch, affordable=True)
    done = upgrade._buildings(game, [None], ["gold"], {"gold": 9_100_000}, 3, None, upgrade.HOME)
    assert done == 2
    assert log[:6] == [upgrade.T.SORT_COST_MAX, "scroll", 9_000_000, upgrade.T.SORT_COST_MIN,
                       upgrade.T.SORT_COST_MAX, "scroll"]


def test_a_price_colour_that_cant_be_told_keeps_looking(monkeypatch):
    game, log = _list_game(monkeypatch, affordable=None)
    assert upgrade._buildings(game, [None], ["gold"], {"gold": 9_100_000}, 3, None, upgrade.HOME) == 2


def _list_screen(real_vision, name):
    from conftest import fixture
    return _window_game(real_vision, fixture(name))


def test_the_town_hall_is_upgraded_unless_left_to_the_player(real_vision):
    from farmbot.tasks import build_list

    game, _ = _real(real_vision, "list_town_hall_locked.png")  # Town Hall 4,000 on top
    assert [r.price for r in build_list.rows(game, ("gold",))] == [4_000, 1_000, 1_000, 750, 300, 250]
    left = build_list.leaving_town_hall(build_list.HOME)
    assert [r.price for r in build_list.rows(game, ("gold",), left)] == [1_000, 1_000, 750, 300, 250]
    # Town Hall 14: 6,500,000 to Town Hall 15 (its icon, under a green tag,
    # looks a little less like the others); the Cannons stay either way.
    game, _ = _real(real_vision, "list_town_hall_th14.png")
    assert [r.price for r in build_list.rows(game, ("gold",))] == [1_000_000, 6_500_000]
    assert [r.price for r in build_list.rows(game, ("gold",), left)] == [1_000_000]


def test_a_row_that_wont_upgrade_is_passed_over_for_the_next(monkeypatch):
    from types import SimpleNamespace
    from farmbot.tasks import build_list

    game = SimpleNamespace(has=lambda name: False)  # no Cost Min sort: no quick checks
    monkeypatch.setattr(upgrade, "open_tab", lambda g, tab, lst=None: None, raising=False)
    monkeypatch.setattr(upgrade, "_list_open", lambda g, lst: True)
    monkeypatch.setattr(upgrade, "set_filter", lambda g, r, k, sort, lst: True)
    listed = [build_list.Row("gold", 4_000, 0, 0, 10), build_list.Row("gold", 1_000, 0, 50, 10)]
    tried = []
    monkeypatch.setattr(upgrade, "first_affordable", lambda g, budget, lst, skip=None, **k: next(
        (r for r in listed if not __import__("farmbot.tasks.build_list", fromlist=["x"]).passed_over(r, skip)), None))

    def spend(g, row, budget, r, what, lst):
        tried.append(row.price)
        if row.price == 4_000:
            return upgrade.FAILED  # no window
        listed.remove(row)
        return UPGRADED

    monkeypatch.setattr(upgrade, "_spend", spend)
    assert upgrade._buildings(game, [None], ["gold"], {"gold": 5_500}, 1, None, upgrade.HOME) == 1
    assert tried == [4_000, 1_000]


def _rows_game(monkeypatch, listed, outcomes):
    """``_buildings`` over ``listed`` rows, ``_spend`` answering from
    ``outcomes`` (price -> outcome; started ones leave the list)."""
    from types import SimpleNamespace

    game = SimpleNamespace(has=lambda name: False)
    monkeypatch.setattr(upgrade, "open_tab", lambda g, tab, lst=None: None, raising=False)
    monkeypatch.setattr(upgrade, "_list_open", lambda g, lst: True)
    monkeypatch.setattr(upgrade, "set_filter", lambda g, r, k, sort, lst: True)
    monkeypatch.setattr(upgrade, "first_affordable", lambda g, budget, lst, skip=None, **k: next(
        (r for r in listed if not __import__("farmbot.tasks.build_list", fromlist=["x"]).passed_over(r, skip)), None))
    tried = []

    def spend(g, row, budget, r, what, lst):
        tried.append(row.price)
        outcome = outcomes.get(row.price, UPGRADED)
        if upgrade.started(outcome):
            listed.remove(row)
        return outcome

    monkeypatch.setattr(upgrade, "_spend", spend)
    return game, tried


def test_a_locked_town_hall_doesnt_use_up_the_rows_that_may_fail(monkeypatch):
    # Town Hall locked, then a row with no window: the next is still tried
    # (one failure; the Town Hall doesn't count).
    from farmbot.tasks.build_list import Row

    listed = [Row("gold", 4_000, 0, 0, 10), Row("gold", 3_000, 0, 50, 10), Row("gold", 1_000, 0, 100, 10)]
    game, tried = _rows_game(monkeypatch, listed, {4_000: upgrade.LOCKED, 3_000: upgrade.FAILED})
    assert upgrade._buildings(game, [None], ["gold"], {"gold": 9_000}, 2, None, upgrade.HOME) == 1
    assert tried == [4_000, 3_000, 1_000]
    # Two that fail: on to the next resource.
    listed = [Row("gold", 4_000, 0, 0, 10), Row("gold", 3_000, 0, 50, 10), Row("gold", 1_000, 0, 100, 10)]
    game, tried = _rows_game(monkeypatch, listed, {4_000: upgrade.FAILED, 3_000: upgrade.FAILED})
    assert upgrade._buildings(game, [None], ["gold"], {"gold": 9_000}, 2, None, upgrade.HOME) == 0
    assert tried == [4_000, 3_000]


def test_new_buildings_take_one_trip_to_the_filter_for_every_resource(monkeypatch):
    # A low Town Hall's few new buildings: one list of them in gold and
    # elixir (not the filter menu opened and the list scrolled per resource),
    # and no Cost Min check after a building (that's another trip).
    from types import SimpleNamespace

    from farmbot.tasks.build_list import Row

    game = SimpleNamespace(has=lambda name: True)
    filters, budgets = [], []
    monkeypatch.setattr(upgrade, "open_tab", lambda g, tab, lst=None: None, raising=False)
    monkeypatch.setattr(upgrade, "_list_open", lambda g, lst: True)
    monkeypatch.setattr(upgrade, "set_filter", lambda g, r, k, sort, lst: filters.append((r, k, sort)) or True)
    monkeypatch.setattr(upgrade, "top_row_affordable", lambda g, kinds, lst: True)
    listed = [Row("elixir", 1_000, 0, 0, 10), Row("gold", 200, 0, 50, 10)]
    monkeypatch.setattr(upgrade, "first_affordable", lambda g, budget, lst, skip=None, **k: budgets.append(dict(budget))
                        or (listed.pop(0) if listed else None))
    monkeypatch.setattr(upgrade, "_spend", lambda g, row, budget, r, what, lst: upgrade.PLACED)
    assert upgrade._buildings(game, ["new"], ["gold", "elixir"], {"gold": 500, "elixir": 2_000}, 2, None,
                              upgrade.HOME) == 2
    assert filters == [(None, upgrade.T.FILTER_NEW, upgrade.T.SORT_COST_MAX)]
    assert budgets == [{"gold": 500, "elixir": 2_000}] * 2


def test_new_buildings_come_first_and_new_walls_before_them(monkeypatch):
    kinds, calls = [], []
    monkeypatch.setattr(upgrade, "_free_buildings", lambda g, lst: calls.append("walls") or 3)
    monkeypatch.setattr(upgrade, "_buildings", lambda g, types, money, budget, builders, r, lst:
                        kinds.append(types) or 1)
    assert upgrade._in_order(None, ["building"], upgrade.HOME_SPEND, "none", False, {"gold": 1}, 2, None,
                             upgrade.HOME, new=True) == 4
    assert calls == ["walls"] and kinds == [["new", "town hall", "defense", "resource", "army"]]
    kinds.clear(), calls.clear()
    upgrade._in_order(None, ["building"], upgrade.HOME_SPEND, "none", False, {"gold": 1}, 2, None, upgrade.HOME)
    assert calls == [] and kinds == [["town hall", "defense", "resource", "army"]]


def _real(real_vision, name):
    """A real screen, seen with the bot's own pictures."""
    from pathlib import Path

    from farmbot.game import Game
    from farmbot.vision import TemplateLibrary, Vision

    from conftest import FakeClock, FakeDevice, fixture

    screen = fixture(name)
    device, clock = FakeDevice(lambda d: screen), FakeClock()
    vision = Vision(TemplateLibrary(Path(upgrade.__file__).resolve().parents[2] / "templates"), default_threshold=0.85)
    game = Game(device, vision, sleep=clock.sleep, clock=clock)
    game.refresh()
    return game, device


def test_the_town_halls_upgrade_locked_window_is_closed_and_says_so(real_vision):
    from farmbot.tasks.build_list import HOME, LOCKED, Row, upgrade_row

    game, device = _real(real_vision, "upgrade_locked.png")  # Town Hall 2, needs a mine, cannon, tower, walls
    assert upgrade_row(game, Row("gold", 4_000, 1151, 560, 23), HOME) == LOCKED
    s = game.scale
    taps = [(x / s, y / s) for x, y in device.taps]
    assert any(abs(x - 1013) < 20 and abs(y - 134) < 20 for x, y in taps)  # its X
    assert not any(abs(x - 589) < 100 and abs(y - 728) < 40 for x, y in taps)  # never its Okay


def test_a_new_building_being_put_down_is_built_with_its_tick(real_vision):
    from farmbot.tasks.build_list import place, placing

    for name, tick in (("placing_archer_tower.png", (551, 449)), ("placing_wall.png", (619, 431))):
        game, device = _real(real_vision, name)
        found = placing(game)
        assert found, name
        assert abs(found[0].x - tick[0]) < 12 and abs(found[0].y - tick[1]) < 12, (name, found[0])
        assert found[1].x < found[0].x
        assert not place(game)  # the screen doesn't change: not built, so it's taken away again
        s = game.scale
        assert abs(device.taps[0][0] / s - tick[0]) < 12  # the tick first
        assert device.taps[-1][0] / s < tick[0] - 15  # then the cross


def test_nothing_is_being_put_down_on_the_list_or_a_window(real_vision):
    from farmbot.tasks.build_list import placing

    for name in ("list_new_filtered.png", "list_new_free_wall.png", "upgrade_locked.png"):
        game, _ = _real(real_vision, name)
        assert placing(game) is None, name


def test_a_new_wall_is_found_by_its_free_price(real_vision):
    from farmbot.tasks.build_list import free_rows, rows

    game, _ = _real(real_vision, "list_new_free_wall.png")  # Builder's Hut (gems), Cannon, Gold Mine, Wall x17
    free = free_rows(game)
    assert len(free) == 1 and abs(free[0].y - 403) < 10
    assert [(r.kind, r.price) for r in rows(game)] == [("gold", 250), ("elixir", 150)]  # never the gem one
    game, _ = _real(real_vision, "list_new_filtered.png")
    assert free_rows(game) == []


def test_the_list_is_open_by_its_own_x_not_a_windows(real_vision):
    from farmbot.tasks.build_list import list_shown

    for name, shown in (("list_new_filtered.png", True), ("upgrade_locked.png", True),
                        ("placing_archer_tower.png", False), ("placing_wall.png", False)):
        game, _ = _real(real_vision, name)
        assert list_shown(game) is shown, name


def test_the_walls_are_told_the_builders_the_upgrades_left_free(monkeypatch):
    from types import SimpleNamespace

    from farmbot.config import Config
    from farmbot.tasks.search import Loot

    game = SimpleNamespace(has=lambda name: True, zoom_out=lambda: None)
    monkeypatch.setattr(upgrade, "free_builders", lambda g: 3)
    monkeypatch.setattr(upgrade, "_open_list", lambda g: True)
    monkeypatch.setattr(upgrade, "_buildings", lambda g, types, money, budget, builders, r, lst: builders)
    cfg = Config()
    cfg.upgrade.enabled, cfg.walls.enabled = True, True
    cfg.upgrade.pets = cfg.upgrade.heroes = cfg.upgrade.lab = cfg.upgrade.new_buildings = False
    cfg.upgrade.apprentice = cfg.upgrade.lab_assistant = False  # (no screen to look for them on)
    for chosen, used, still_free in ((6, 3, 0), (0, 2, 1)):  # all 6 builders; the default, all but one
        cfg.upgrade.builders = chosen
        handed: dict = {}
        assert upgrade.upgrade(game, cfg, lambda *a: Loot(9_000_000, 9_000_000, 0), {"gold"}, hand_over=handed,
                               total=6) == used
        assert handed["builders"] == still_free  # 0: the walls don't try (no free builder)


def test_a_busy_laboratory_is_seen_without_opening_its_tab(real_vision, monkeypatch):
    # The researcher's count shows under the Army tab while Buildings is open.
    from farmbot.tasks.build_list import HOME, tab_free

    game, _ = _real(real_vision, "list_town_hall_th14.png")
    assert tab_free(game, "army") == 1
    game, _ = _real(real_vision, "lab_busy_green.png")
    opened = []
    monkeypatch.setattr(upgrade, "open_tab", lambda g, tab, lst=None: opened.append(tab))
    assert upgrade._research(game, ["elixir"], {"elixir": 9_000_000}, None, HOME) == 0
    assert opened == []


def test_a_row_that_wouldnt_upgrade_is_passed_over_for_an_hour(monkeypatch):
    from types import SimpleNamespace

    from farmbot.tasks.build_list import Row

    now = [0.0]
    game = SimpleNamespace(has=lambda name: False, unupgradable={}, clock=lambda: now[0])
    monkeypatch.setattr(upgrade, "open_tab", lambda g, tab, lst=None: None, raising=False)
    monkeypatch.setattr(upgrade, "_list_open", lambda g, lst: True)
    monkeypatch.setattr(upgrade, "set_filter", lambda g, r, k, sort, lst: True)
    listed = [Row("gold", 4_000, 0, 0, 10), Row("gold", 1_000, 0, 50, 10)]
    monkeypatch.setattr(upgrade, "first_affordable", lambda g, budget, lst, skip=None, **k: next(
        (r for r in listed if not __import__("farmbot.tasks.build_list", fromlist=["x"]).passed_over(r, skip)), None))
    tried = []

    def spend(g, row, budget, r, what, lst):
        tried.append(row.price)
        return upgrade.FAILED if row.price == 4_000 else UPGRADED

    monkeypatch.setattr(upgrade, "_spend", spend)
    for _ in range(2):  # the next round doesn't tap it again
        upgrade._buildings(game, [None], ["gold"], {"gold": 9_000}, 1, None, upgrade.HOME)
    assert tried == [4_000, 1_000, 1_000]
    now[0] += upgrade.PASS_OVER_FOR  # an hour on: tried again
    upgrade._buildings(game, [None], ["gold"], {"gold": 9_000}, 1, None, upgrade.HOME)
    assert tried[-2:] == [4_000, 1_000]


# --- the Town Hall: under no type in the filter, so looked for on its own ----

def test_the_town_hall_row_is_found_in_the_list(real_vision):
    from farmbot.tasks import build_list

    game, _ = _real(real_vision, "list_town_hall_th14.png")
    row, seen = build_list.town_hall_row(game)
    assert seen and row is not None and row.price == 6_500_000  # not the Cannons' 1,000,000 above it
    game, _ = _real(real_vision, "list_town_hall_locked.png")
    assert build_list.town_hall_row(game)[0].price == 4_000


def _town_hall_game(monkeypatch, outcome, price=6_500_000):
    from types import SimpleNamespace
    from farmbot.tasks import build_list

    game = SimpleNamespace(has=lambda name: True, unupgradable={}, clock=lambda: 0.0)
    monkeypatch.setattr(upgrade, "open_tab", lambda g, tab, lst=None: None, raising=False)
    monkeypatch.setattr(upgrade, "_list_open", lambda g, lst: True)
    filters = []
    monkeypatch.setattr(upgrade, "set_filter", lambda g, r, k, sort, lst: filters.append(k) or True)
    monkeypatch.setattr(upgrade, "town_hall_row", lambda g, kinds, lst: (build_list.Row("gold", price, 0, 0, 10), True))
    monkeypatch.setattr(upgrade, "first_affordable", lambda g, budget, lst, skip=None, **k: None)
    tried = []
    monkeypatch.setattr(upgrade, "_spend", lambda g, row, budget, r, what, lst: tried.append(what) or outcome)
    return game, tried, filters


def test_the_town_hall_goes_first_whatever_kind_is_chosen(monkeypatch):
    # Heroes off and Defense first: before, the Town Hall (in no type) was never looked at.
    game, tried, filters = _town_hall_game(monkeypatch, UPGRADED)
    done = upgrade._in_order(game, ["building"], upgrade.HOME_SPEND, "defense", False, {"gold": 7_000_000}, 2,
                             None, upgrade.HOME)
    assert done == 1 and tried == ["Town Hall"]
    assert filters[0] is None  # the whole list, not a type
    assert filters[1:] == [upgrade.KIND_FILTER[k] for k in ("defense", "resource", "army")]


def test_a_locked_or_dear_town_hall_leaves_the_builders_to_the_rest(monkeypatch):
    from farmbot.tasks import build_list

    game, tried, _ = _town_hall_game(monkeypatch, build_list.LOCKED)
    assert upgrade._buildings(game, ["town hall", "defense"], ["gold"], {"gold": 7_000_000}, 1, None,
                              upgrade.HOME) == 0
    assert tried == ["Town Hall"] and game.unupgradable  # passed over for a while
    game, tried, _ = _town_hall_game(monkeypatch, UPGRADED, price=9_000_000)
    assert upgrade._buildings(game, ["town hall"], ["gold"], {"gold": 7_000_000}, 1, None, upgrade.HOME) == 0
    assert tried == []  # too dear: not tapped


def test_the_town_hall_is_left_alone_when_its_option_is_off(monkeypatch):
    game, tried, _ = _town_hall_game(monkeypatch, UPGRADED)
    upgrade._in_order(game, ["building"], upgrade.HOME_SPEND, "none", True, {"gold": 7_000_000}, 1, None,
                      upgrade.leaving_town_hall(upgrade.HOME))
    assert tried == []
    upgrade._in_order(game, ["building"], upgrade.BUILDER_SPEND, "none", True, {"gold": 7_000_000}, 1, None,
                      upgrade.BUILDER)  # the builder base has no such option
    assert tried == []


def test_a_town_hall_it_cant_pay_for_yet_is_seen_but_not_priced(real_vision):
    # A real list, sorted Cost Max in gold: Town Hall 6,500,000 in red (4.27M gold).
    from farmbot.tasks import build_list

    game, _ = _real(real_vision, "list_town_hall_red.png")
    assert build_list.town_hall_row(game) == (None, True)


class _Taps:
    def __init__(self, shown):
        self.shown, self.taps = shown, []

    def refresh(self):
        pass

    def has(self, name):
        return True

    def tap(self, *xy):
        self.taps.append(xy)


def test_the_open_tab_is_told_by_its_lighter_colour(real_vision):
    from farmbot.tasks.build_list import BUILDER, HOME, tab_open

    cases = (("list_new_filtered.png", HOME, "buildings"),  # a low Town Hall: two tabs locked
             ("list_tab_army_open.png", HOME, "army"),
             ("list_tab_locked_open.png", HOME, "equipment"),  # a locked tab, tapped: light grey
             ("walls_okay_list_open.png", HOME, "buildings"),  # a window over the list dims it all
             ("bb_list_tab_army_open.png", BUILDER, "army"))
    for name, lst, opened in cases:
        game, _ = _real(real_vision, name)
        for tab in lst.tabs:
            assert tab_open(game, tab, lst) is (tab == opened), (name, tab)
    game, _ = _real(real_vision, "bb_village.webp")  # no list: can't tell
    assert tab_open(game, "buildings") is None


def test_a_tab_already_open_isnt_tapped_and_another_is(real_vision):
    from farmbot.tasks.build_list import open_tab

    game, device = _real(real_vision, "list_new_filtered.png")  # Buildings open
    open_tab(game, "buildings")
    assert device.taps == []
    open_tab(game, "army")  # (the screen doesn't change: tapped again, then given up)
    assert len(device.taps) == 2


def test_free_walls_are_put_down_a_few_a_round(monkeypatch):
    game = _Taps(shown=True)
    monkeypatch.setattr(upgrade, "open_tab", lambda *a, **k: None)
    monkeypatch.setattr(upgrade, "set_filter", lambda *a, **k: True)
    monkeypatch.setattr(upgrade, "free_rows", lambda g, lst: ["wall"])  # 17 walls waiting
    monkeypatch.setattr(upgrade, "place_free", lambda g, row: g.taps.append("wall") or True)
    monkeypatch.setattr(upgrade, "_list_open", lambda g, lst: True)
    assert upgrade._free_buildings(game, None) == upgrade.MAX_FREE_BUILDINGS <= 5
    assert game.taps.count("wall") == upgrade.MAX_FREE_BUILDINGS  # the rest wait for later rounds


def test_a_list_that_fits_on_the_screen_isnt_scrolled(real_vision):
    from farmbot.tasks.build_list import list_ends_here

    for name in ("list_new_filtered.png", "list_new_free_wall.png", "list_tab_locked_open.png"):
        game, _ = _real(real_vision, name)
        assert list_ends_here(game), name  # the last row on show, the empty background under it
    for name in ("list_tab_army_open.png", "list_town_hall_red.png", "list_town_hall_th14.png",
                 "list_town_hall_locked.png", "bb_list_tab_army_open.png",
                 "walls_okay_list_open.png"):  # (dimmed by a window: swiped as before)
        game, _ = _real(real_vision, name)
        assert not list_ends_here(game), name


def test_a_short_list_without_an_affordable_row_ends_without_a_swipe(real_vision):
    from farmbot.tasks.build_list import first_affordable

    game, device = _real(real_vision, "list_new_filtered.png")
    swipes = []
    device.swipe = lambda *a: swipes.append(a)
    assert first_affordable(game, {"gold": 1}) is None  # nothing that cheap
    assert swipes == []


def test_a_filter_already_set_this_round_isnt_set_again_and_an_empty_one_is_left_for_an_hour(monkeypatch):
    from types import SimpleNamespace

    from farmbot.game import T
    from farmbot.tasks import build_list

    class Clock:
        t = 0.0

        def __call__(self):
            return self.t

    game = SimpleNamespace(clock=Clock(), list_tab=(False, "buildings"))
    calls = []
    grey = {T.FILTER_HERO}

    def fake(g, resource, kind, sort, lst):
        calls.append((resource, kind, sort))
        return (False, True) if kind in grey else (True, False)

    monkeypatch.setattr(build_list, "_set_filter", fake)
    build_list.forget_filters(game)
    game.list_tab = (False, "buildings")
    assert build_list.set_filter(game, T.FILTER_GOLD, None, T.SORT_COST_MAX)
    assert build_list.set_filter(game, T.FILTER_GOLD, None, T.SORT_COST_MAX)  # the same: not set again
    assert len(calls) == 1
    assert not build_list.set_filter(game, T.FILTER_ELIXIR, T.FILTER_HERO, T.SORT_COST_MAX)  # grey: empty
    assert not build_list.set_filter(game, T.FILTER_ELIXIR, T.FILTER_HERO, T.SORT_COST_MAX)  # not opened again
    assert len(calls) == 2
    build_list.forget_filters(game)  # the next round
    game.list_tab = (False, "buildings")
    assert not build_list.set_filter(game, T.FILTER_ELIXIR, T.FILTER_HERO, T.SORT_COST_MAX)  # still within the hour
    assert build_list.set_filter(game, T.FILTER_GOLD, None, T.SORT_COST_MAX)  # set again: the round's new
    assert len(calls) == 3
    game.clock.t = build_list.EMPTY_FOR + 1
    assert not build_list.set_filter(game, T.FILTER_ELIXIR, T.FILTER_HERO, T.SORT_COST_MAX)  # looked at again
    assert len(calls) == 4
    game.list_tab = (False, "army")  # another tab: its own filter
    build_list.set_filter(game, T.FILTER_GOLD, None, T.SORT_COST_MAX)
    assert len(calls) == 5


def test_resource_buttons_disambiguate_dark_matching_grey_elixir():
    from farmbot.game import T
    from farmbot.geometry import Rect
    from farmbot.tasks import build_list
    from farmbot.vision import Match

    hits = {
        T.FILTER_GOLD: [
            Match(T.FILTER_GOLD, 302, 197, 0.917, 36, 36),
            Match(T.FILTER_GOLD, 238, 210, 0.567, 36, 36),  # background noise on same row
        ],
        T.FILTER_ELIXIR: [
            Match(T.FILTER_ELIXIR, 484, 197, 0.760, 36, 36),
        ],
        T.FILTER_DARK: [
            # Exact collision observed on real screenshot: dark scored higher on greyed Elixir.
            Match(T.FILTER_DARK, 483, 198, 0.803, 36, 36),
            Match(T.FILTER_DARK, 667, 196, 0.801, 36, 36),
            Match(T.FILTER_DARK, 174, 201, 0.660, 36, 36),  # extra row noise
        ],
    }

    class FakeGame:
        def has(self, name):
            return name in hits

        def find_all(self, name, threshold=None, region=None):
            return [m for m in hits.get(name, []) if threshold is None or m.score >= threshold]

    found = build_list._resource_buttons(FakeGame(), Rect(0, 60, 771, 860), build_list.HOME)
    assert set(found) == {T.FILTER_GOLD, T.FILTER_ELIXIR, T.FILTER_DARK}
    assert found[T.FILTER_GOLD].x == 302
    assert found[T.FILTER_ELIXIR].x in (483, 484)
    assert found[T.FILTER_DARK].x == 667


def test_set_filter_accepts_lit_hero_button_dropping_below_default_threshold(monkeypatch):
    import numpy as np

    from farmbot.game import T
    from farmbot.tasks import build_list
    from farmbot.vision import Match

    # Build a synthetic screen: unlit brown, then yellow after Hero is tapped.
    frame = np.zeros((920, 1177, 3), dtype=np.uint8)
    hero_btn = Match(T.FILTER_HERO, 667, 300, 1.0, 56, 22)
    dark_btn = Match(T.FILTER_DARK, 667, 186, 1.0, 36, 36)
    sort_btn = Match(T.SORT_COST_MAX, 328, 487, 0.91, 43, 24)
    filter_btn = Match(T.LIST_FILTER, 739, 34, 0.92, 34, 24)
    state = {"menu": False, "dark_lit": False, "hero_lit": False, "sort_lit": True}

    def paint():
        frame[:] = (60, 80, 110)  # brown (mid saturation, neither lit nor grey)
        if state["dark_lit"]:
            frame[180:192, 630:648] = (0, 220, 245)  # yellow left strip
        if state["hero_lit"]:
            frame[275:289, 639:695] = (0, 220, 245)  # yellow top strip
        if state["sort_lit"]:
            frame[460:476, 306:350] = (0, 220, 245)  # yellow top strip

    paint()

    class Clock:
        t = 0.0

        def __call__(self):
            return self.t

    class FakeGame:
        size = (1177, 920)
        screen = frame
        clock = Clock()

        def has(self, name):
            return name in (T.LIST_FILTER, T.FILTER_GOLD, T.FILTER_ELIXIR, T.FILTER_DARK,
                            T.FILTER_HERO, T.SORT_COST_MAX, T.SORT_COST_MIN)

        def refresh(self):
            return frame

        def _current(self):
            return frame

        def wait(self, s, exact=False):
            self.clock.t += s

        def tap_match(self, m):
            if m.name == T.LIST_FILTER:
                state["menu"] = not state["menu"]
            elif m.name == T.FILTER_DARK:
                state["dark_lit"] = not state["dark_lit"]
            elif m.name == T.FILTER_HERO:
                state["hero_lit"] = not state["hero_lit"]
            paint()

        def find(self, name, threshold=None, region=None):
            if name == T.LIST_FILTER:
                return filter_btn
            if not state["menu"]:
                return None
            if name == T.FILTER_DARK:
                return dark_btn
            if name == T.SORT_COST_MAX:
                return sort_btn
            if name == T.FILTER_HERO:
                # Reproduces real observation: lit Hero drops to 0.798 (< default 0.85).
                return None if state["hero_lit"] else hero_btn
            return None

        def find_all(self, name, threshold=None, region=None):
            if not state["menu"]:
                return []
            if name == T.FILTER_HERO and state["hero_lit"] and (threshold is None or threshold <= 0.798):
                return [Match(T.FILTER_HERO, 667, 301, 0.798, 56, 22)]
            return []

    monkeypatch.setattr(build_list, "_still", lambda *a, **k: None)
    monkeypatch.setattr(build_list, "_settled", lambda *a, **k: None)
    monkeypatch.setattr(build_list, "_resource_buttons", lambda *a, **k: {T.FILTER_DARK: dark_btn})

    ok, grey = build_list._set_filter(FakeGame(), T.FILTER_DARK, T.FILTER_HERO, T.SORT_COST_MAX, build_list.HOME)
    assert ok is True
    assert grey is False
    assert state["dark_lit"] is True and state["hero_lit"] is True
    # Also verify turning OFF an already-lit Hero button works via the fallback hit.
    ok2, grey2 = build_list._set_filter(FakeGame(), T.FILTER_DARK, None, T.SORT_COST_MAX, build_list.HOME)
    assert ok2 is True
    assert grey2 is False
    assert state["hero_lit"] is False


def test_upgrades_reserve_search_gold_and_spend_handles_reserve(monkeypatch):
    from types import SimpleNamespace

    from farmbot.tasks.build_list import Row
    from farmbot.tasks.search import Loot

    cfg = Config()
    cfg.upgrade.enabled = True
    cfg.upgrade.pets = cfg.upgrade.heroes = cfg.upgrade.lab = cfg.upgrade.new_buildings = False
    cfg.upgrade.town_hall = False
    cfg.upgrade.apprentice = cfg.upgrade.lab_assistant = False
    cfg.walls.enabled = False
    cfg.search.min_own_gold_share = 0.01
    cfg.storage.set("home", {"gold": 10_000_000})  # reserve = 100,000

    # At or below reserve: Build list is not even opened and nothing is spent.
    opened = []
    game = SimpleNamespace(has=lambda name: True, zoom_out=lambda: None, clock=lambda: 0.0, built_new=0)
    monkeypatch.setattr(upgrade, "free_builders", lambda g: 2)
    monkeypatch.setattr(upgrade, "_open_list", lambda g: opened.append(True) or True)
    monkeypatch.setattr(upgrade, "close_all_windows", lambda g: None)
    monkeypatch.setattr(upgrade, "deselect", lambda g: None)
    monkeypatch.setattr(upgrade, "top_row_affordable", lambda g, kinds, lst: True)
    assert upgrade.upgrade(game, cfg, lambda *a: Loot(90_000, 0, 0), {"gold"}) == 0
    assert opened == []

    # Above reserve: budget exposed to upgrades is loot.gold - 100,000, and _spend
    # accepts a row costing <= reserve without falsely reporting FAILED.
    seen_budgets = []
    monkeypatch.setattr(upgrade, "open_tab", lambda g, tab, lst=None: None)
    monkeypatch.setattr(upgrade, "_list_open", lambda g, lst: True)
    monkeypatch.setattr(upgrade, "set_filter", lambda g, r, k, sort, lst: True)
    monkeypatch.setattr(upgrade, "upgrade_row", lambda g, row, lst: UPGRADED)

    def fake_first(g, budget, lst, skip=None, **kw):
        seen_budgets.append(dict(budget))
        if len(seen_budgets) == 1:
            return Row("gold", 50_000, 0, 0, 10)  # <= keep_gold (100,000)
        return None

    monkeypatch.setattr(upgrade, "first_affordable", fake_first)
    reads = iter([Loot(200_000, 0, 0), Loot(150_000, 0, 0)])
    assert upgrade.upgrade(game, cfg, lambda *a: next(reads), {"gold"}) == 1
    assert seen_budgets[0] == {"gold": 100_000}
    assert seen_budgets[1] == {"gold": 50_000}  # 150,000 actual - 100,000 reserve

    # maintain_only disables the search reserve.
    cfg.search.maintain_only = True
    seen_budgets.clear()
    monkeypatch.setattr(upgrade, "first_affordable", lambda g, budget, lst, skip=None, **kw:
                        seen_budgets.append(dict(budget)) or None)
    assert upgrade.upgrade(game, cfg, lambda *a: Loot(90_000, 0, 0), {"gold"}) == 0
    assert seen_budgets and all(b == {"gold": 90_000} for b in seen_budgets)


def test_hand_over_restores_actual_gold_with_search_reserve(monkeypatch):
    from types import SimpleNamespace

    from farmbot.tasks.build_list import Row
    from farmbot.tasks.search import Loot

    cfg = Config()
    cfg.upgrade.enabled = True
    cfg.upgrade.pets = cfg.upgrade.heroes = cfg.upgrade.lab = cfg.upgrade.new_buildings = False
    cfg.upgrade.town_hall = False
    cfg.upgrade.apprentice = cfg.upgrade.lab_assistant = False
    cfg.walls.enabled = True
    cfg.search.min_own_gold_share = 0.01
    cfg.storage.set("home", {"gold": 10_000_000})  # reserve = 100,000

    game = SimpleNamespace(has=lambda name: True, zoom_out=lambda: None, clock=lambda: 0.0, built_new=0)
    monkeypatch.setattr(upgrade, "free_builders", lambda g: 3)
    monkeypatch.setattr(upgrade, "_open_list", lambda g: True)
    monkeypatch.setattr(upgrade, "open_tab", lambda g, tab, lst=None: None)
    monkeypatch.setattr(upgrade, "_list_open", lambda g, lst: True)
    monkeypatch.setattr(upgrade, "set_filter", lambda g, r, k, sort, lst: True)
    monkeypatch.setattr(upgrade, "top_row_affordable", lambda g, kinds, lst: True)
    monkeypatch.setattr(upgrade, "upgrade_row", lambda g, row, lst: UPGRADED)

    rows = iter([Row("gold", 250_000, 0, 0, 10), None])
    monkeypatch.setattr(upgrade, "first_affordable", lambda g, budget, lst, skip=None, **kw: next(rows, None))
    reads = iter([Loot(500_000, 1_000, 0), Loot(250_000, 1_000, 0)])
    handed: dict = {}
    assert upgrade.upgrade(game, cfg, lambda *a: next(reads), {"gold"}, hand_over=handed) == 1
    assert handed["loot"].gold == 250_000  # actual remaining gold, not 150,000

    # When already below reserve, hand_over still receives actual loot.gold.
    handed_low: dict = {}
    assert upgrade.upgrade(game, cfg, lambda *a: Loot(80_000, 1_000, 0), {"gold"}, hand_over=handed_low) == 0
    assert handed_low["loot"].gold == 80_000


def test_unaffordable_hero_pass_logs_info(monkeypatch, caplog):
    import logging
    from types import SimpleNamespace

    game = SimpleNamespace(has=lambda name: False, clock=lambda: 0.0)
    monkeypatch.setattr(upgrade, "open_tab", lambda g, tab, lst=None: None)
    monkeypatch.setattr(upgrade, "_list_open", lambda g, lst: True)
    monkeypatch.setattr(upgrade, "set_filter", lambda g, r, k, sort, lst: True)
    monkeypatch.setattr(upgrade, "first_affordable", lambda g, budget, lst, skip=None, **kw: None)

    with caplog.at_level(logging.INFO):
        assert upgrade._buildings(game, ["hero"], ["dark"], {"dark": 12_345}, 2, None, upgrade.HOME) == 0
    assert "Upgrades: no hero upgrade affordable for dark (12,345 dark left)" in caplog.text


def test_hero_only_slots_left_checks_only_heroes(monkeypatch):
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from farmbot import bot as bot_mod, gamedata, upgradable
    from farmbot.config import Config

    cfg = Config()
    cfg.upgrade.enabled = True
    cfg.upgrade.heroes = True
    cfg.upgrade.buildings = False
    cfg.upgrade.only = []
    seen_picks = []

    def fake_left_to_start(path, village, which, picks, now):
        seen_picks.append((which, picks))
        return set()

    class FakeBot:
        config = cfg
        village = SimpleNamespace(town_hall=13, buildings={}, timestamp=1000.0)
        _account = "AbnaR"
        _plan_said = None

        def _now(self):
            return datetime(2026, 12, 26, 12, 0, tzinfo=UTC)

        def _village_path(self, account):
            return None

        def locked(self):
            return set()

        def _planned_upgrade(self):
            return self.config.upgrade

    monkeypatch.setattr(upgradable, "path_for", lambda p: None)
    monkeypatch.setattr(upgradable, "left_to_start", fake_left_to_start)

    out = bot_mod.Bot._slots_left(FakeBot(), {"builders": True, "lab": False})
    assert out["builders"] is True
    assert seen_picks[0][0] == "buildings"
    assert set(seen_picks[0][1]) == set(gamedata.HEROES.values())
