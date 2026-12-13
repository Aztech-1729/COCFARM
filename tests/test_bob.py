"""B.O.B (the home village's 6th builder): what its four tasks still need, and what to upgrade for them."""

from farmbot import bob
from farmbot.townhall import BOB_CONTROL, Village


def _village(level=2, troop=16, defense=8, heroes=38, gear=3):
    return Village(town_hall=14, bob_level=level, gear_ups=gear, bb_troop_max=troop, bb_defense_max=defense,
                   bb_hero_total=heroes,
                   bb_levels={BOB_CONTROL: level, 4000036: troop, 4000031: 12, 1000056: defense, 1000045: defense,
                              1000044: 6, 1000033: 9})


def test_what_is_left_is_summed_up():
    p = bob.progress(_village())
    assert p.done == 1
    assert p.summary() == "B.O.B: 1 of 4 done · Gear Up 3/3 · troop 16/18 · defense 8/9 · heroes 38/45"


def test_the_level_counts_when_the_export_misses_a_task():
    assert bob.progress(_village(level=3, gear=1)).done == 2  # (Gear Ups aren't all flagged in the export)


def test_nothing_once_unlocked_or_not_built():
    assert bob.progress(_village(level=5)) is None and bob.picks(_village(level=5)) is None
    assert bob.progress(_village(level=0)) is None and bob.picks(None) is None


def test_picks_go_to_what_is_left():
    p = bob.picks(_village())
    assert p.buildings[0] == "B.O.B Control"
    assert set(p.buildings[1:3]) == {"Roaster", "Multi Mortar"} and p.buildings[-1] == "Star Laboratory"
    assert "Cannon" not in p.buildings and "Wall" not in p.buildings
    assert p.research == ("Power P.E.K.K.A",)
    assert p.heroes is True


def test_tasks_done_drop_out():
    p = bob.picks(_village(troop=18, defense=9, heroes=45, gear=2))
    assert p.buildings == ("B.O.B Control",) and p.research == () and p.heroes is False
