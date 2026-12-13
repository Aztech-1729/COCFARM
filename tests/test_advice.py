"""What to upgrade next: recommendations from the village data."""

import json
from datetime import date

from farmbot import advice, townhall, upgradable

NOW = 1_800_000_000


def village(buildings=(), units=(), stamp=NOW - 60, read_on="2027-01-15"):
    export = {"timestamp": stamp,
              "buildings": [{"data": 1000001, "lvl": 12}, {"data": 1000007, "lvl": 10},
                            {"data": 1000015, "lvl": 1, "cnt": 5}, *buildings],
              "units": [{"data": 4000000, "lvl": 9}, *units]}
    v = townhall.parse(json.dumps(export))
    v.read_on = read_on
    return v


BUSY_LAB = [{"data": 4000001, "lvl": 9, "timer": 7200}]
TODAY = date(2027, 1, 15)


def test_idle_builders_and_laboratory():
    v = village(buildings=[{"data": 1000008, "lvl": 15, "cnt": 2, "timer": 3600}])
    tips = advice.recommend(v, None, NOW, TODAY).tips
    assert tips[0].title == "4 builders have nothing to do"  # 5 huts, one at work
    assert tips[1].title == "The Laboratory has nothing to research"
    busy = advice.recommend(village(units=BUSY_LAB), None, NOW, TODAY).tips
    assert not any("Laboratory" in t.title for t in busy)


def test_copies_behind_the_best_one():
    v = village(buildings=[{"data": 1000008, "lvl": 17}, {"data": 1000008, "lvl": 15, "cnt": 3},
                           {"data": 1000009, "lvl": 14, "cnt": 2}, {"data": 1000014, "lvl": 9},
                           {"data": 1000010, "lvl": 12, "cnt": 50}, {"data": 1000010, "lvl": 11, "cnt": 90}],
                units=BUSY_LAB)
    [late] = [t for t in advice.recommend(v, None, NOW, TODAY).tips if t.title.startswith("Catch up")]
    assert late.title == "Catch up to your highest level: 3 Cannons" and late.picks == ("Cannon",)  # (not the walls)
    assert "Cannon 15 → 17" in late.why
    one_busy = village(buildings=[{"data": 1000008, "lvl": 17}, {"data": 1000008, "lvl": 15, "timer": 600}],
                       units=BUSY_LAB)
    assert not any(t.title.startswith("Catch up") for t in advice.recommend(one_busy, None, NOW, TODAY).tips)
    # A top copy going up further isn't one of those behind: the one at 15 still is.
    top_busy = village(buildings=[{"data": 1000008, "lvl": 17}, {"data": 1000008, "lvl": 17, "timer": 600},
                                  {"data": 1000008, "lvl": 15}], units=BUSY_LAB)
    [late] = [t for t in advice.recommend(top_busy, None, NOW, TODAY).tips if t.title.startswith("Catch up")]
    assert late.title == "Catch up to your highest level: Cannon"


def test_the_build_list_most_useful_first(tmp_path):
    v = village(units=BUSY_LAB)
    path = tmp_path / "x.upgradable.json"
    upgradable.save(path, "buildings", v, {"Cannon", "Army Camp", "Gold Mine", "Eagle Artillery", "Wall"},
                    "2027-01-15")
    found = advice.recommend(v, path, NOW, TODAY)
    idle = found.tips[0]
    assert idle.title.startswith("5 builders") and idle.picks == ("Army Camp", "Eagle Artillery", "Cannon")
    assert found.picks[:3] == ["Army Camp", "Eagle Artillery", "Cannon"] and "Wall" not in found.picks
    assert found.note == ""


def test_only_the_town_hall_left(tmp_path):
    v = village(units=BUSY_LAB)
    path = tmp_path / "x.upgradable.json"
    upgradable.save(path, "buildings", v, {"Town Hall", "Wall"}, "2027-01-15")
    assert advice.recommend(v, path, NOW, TODAY).tips[0].title == "Upgrade the Town Hall to 13"


def test_research_picked_by_the_player_comes_first(tmp_path):
    v = village()
    path = tmp_path / "x.upgradable.json"
    upgradable.save(path, "research", v, {"Archer", "Barbarian", "Giant"}, "2027-01-15")
    [lab] = [t for t in advice.recommend(v, path, NOW, TODAY, research_wanted=("Giant",)).tips
             if "Laboratory" in t.title]
    assert lab.research == ("Giant", "Archer", "Barbarian")


def test_what_its_based_on_is_said():
    assert "No village data" in advice.recommend(None, None, NOW).note
    old = advice.recommend(village(read_on="2027-01-01", units=BUSY_LAB), None, NOW, TODAY)
    assert "14 days ago" in old.note
    fresh = advice.recommend(village(units=BUSY_LAB), None, NOW, TODAY)
    assert "Build list" in fresh.note  # (not read through yet: more tips once it is)


def test_older_saved_villages_still_load():
    v = townhall.Village(town_hall=10)  # (made before copies were kept)
    assert v.copies == {} and advice.behind(v, NOW) == []


def test_pick_these_hands_them_to_the_bot(tmp_path):
    import os

    import pytest

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("qfluentwidgets")
    from farmbot import instances
    from farmbot.gui import FarmbotWindow, create_app

    export = {"timestamp": NOW, "buildings": [{"data": 1000001, "lvl": 12}, {"data": 1000015, "lvl": 1, "cnt": 5},
                                              {"data": 1000008, "lvl": 17}, {"data": 1000008, "lvl": 15, "cnt": 3}]}
    townhall.save(tmp_path / townhall.VILLAGE_FILE, json.dumps(export), "2027-01-15")
    app = create_app()
    saved = instances.emulators, instances.choices
    instances.emulators, instances.choices = (list), (lambda cfg=None: [])
    FarmbotWindow.LAZY_PAGES, lazy = False, FarmbotWindow.LAZY_PAGES
    try:
        window = FarmbotWindow(str(tmp_path / "farmbot.toml"))
        window.bindings["upgrade.only"].set(["Army Camp"])
        window._show_advice(window.current_village())
        assert "Cannon" in window.advice.picks and window.advice_pick.isEnabled()
        window._pick_advice()
        assert window._autosave()
        assert window.config.upgrade.only[:2] == ["Army Camp", "Cannon"] and window.config.upgrade.buildings
        window.close()
        window.deleteLater()
        app.processEvents()
    finally:
        instances.emulators, instances.choices = saved
        FarmbotWindow.LAZY_PAGES = lazy
