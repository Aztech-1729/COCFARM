import json
import logging
from datetime import date

import pytest

from farmbot import armydata, setups, sharing
from farmbot.army import Have, describe, fit, housing, kind_of
from farmbot.config import Config


def test_missing_units_are_dropped_and_named():
    army = [{"id": 4000008, "count": 10}, {"id": 4000059, "count": 2}]   # Dragon, Electro Dragon
    kept, problems = fit(army, Have(units={4000008}, space={"troop": 300, "spell": 11, "siege": 1}))
    assert kept == [{"id": 4000008, "count": 10}]
    assert problems == ["No Electro Dragon (troop)"]


def test_an_army_too_big_is_shrunk_evenly():
    army = [{"id": 4000008, "count": 15}, {"id": 4000005, "count": 8}]   # 300 + 40 = 340
    kept, problems = fit(army, Have(units={4000008, 4000005}, space={"troop": 300, "spell": 11, "siege": 1}))
    assert kept == [{"id": 4000008, "count": 13}, {"id": 4000005, "count": 7}]   # 260 + 35 <= 300
    assert problems == ["The army needs 340 troop space; this account's camps hold 300"]


def test_squads_and_super_troops_cant_be_checked_but_are_kept():
    kept, problems = fit([{"id": 4000195, "count": 1}], Have(units=set(), space={"troop": 300, "spell": 0, "siege": 0}))
    assert kept == [{"id": 4000195, "count": 1}]
    assert problems == ["Barch Squad: can't be checked here: built if the game offers it"]


def test_without_an_export_nothing_is_dropped_and_it_says_so():
    kept, problems = fit([{"id": 4000008, "count": 1}], Have(units=None, space=None))
    assert kept == [{"id": 4000008, "count": 1}]
    assert problems == ["The bot hasn't read this account's village yet, so it can't check the army",
                        "The bot hasn't seen this account's army space yet, so it can't check it"]


def test_an_army_with_nothing_buildable_is_empty():
    kept, _ = fit([{"id": 4000059, "count": 2}], Have(units=set(), space={"troop": 300, "spell": 11, "siege": 1}))
    assert kept == []


def test_heroes_take_no_space_and_describe_reads_well():
    army = [{"id": 4000001, "count": 1}, {"id": 26000035, "count": 11}, {"id": 28000002, "count": 1}]
    assert describe(army) == "1 Archer; 11 Invisibility Spell; Grand Warden"
    assert housing(28000002) == 0 and kind_of(4000052) == "siege"


def test_a_single_copy_that_cant_fit_is_dropped_and_squads_count_toward_space():
    army = [{"id": 4000195, "count": 2}, {"id": 4000008, "count": 1}]   # 30 + 20 in 40 space
    kept, problems = fit(army, Have(units={4000008}, space={"troop": 40, "spell": 0, "siege": 0}))
    assert kept == [{"id": 4000195, "count": 1}, {"id": 4000008, "count": 1}]
    assert "Barch Squad: can't be checked here: built if the game offers it" in problems
    kept, problems = fit([{"id": 4000008, "count": 1}], Have(units={4000008}, space={"troop": 10, "spell": 0, "siege": 0}))
    assert kept == [] and "Dragon doesn't fit in the space" in problems


ICE_WIZARD = 4000030  # (a troop the bot has no picture for)


def test_a_unit_the_bot_has_no_picture_for_is_dropped_and_named():
    from farmbot.tasks.army import has_picture

    assert not has_picture(ICE_WIZARD) and has_picture(4000008)
    army = [{"id": 4000008, "count": 10}, {"id": ICE_WIZARD, "count": 2}]
    kept, problems = fit(army, Have(units={4000008, ICE_WIZARD}, space=None), has_picture)
    assert kept == [{"id": 4000008, "count": 10}]
    assert "Ice Wizard: the bot can't pick it yet (add its picture under Advanced → Pictures)" in problems
    kept, problems = fit(army, Have(units={4000008}, space=None), has_picture)
    assert "No Ice Wizard (troop)" in problems and not any("can't pick" in p for p in problems)  # (said once)


def test_a_code_carries_the_army_and_a_setup_keeps_it(tmp_path):
    cfg = Config()
    cfg.attack.army = [{"id": 4000008, "count": 10}]
    loaded = sharing.applied(Config(), sharing.read_code(sharing.make_code(cfg, "attack", "Ava's dragons")))
    assert loaded.attack.army == [{"id": 4000008, "count": 10}]
    path = tmp_path / setups.FILE
    setups.save(path, "Kit", cfg.attack)
    assert setups.attack_of(setups.load_all(path)["Kit"]).army == [{"id": 4000008, "count": 10}]


def test_the_settings_file_keeps_the_army(tmp_path):
    from farmbot.config import load_config, save_config

    cfg = Config()
    cfg.attack.army = [{"id": 4000008, "count": 10}, {"id": 28000000, "count": 1}]
    save_config(cfg, tmp_path / "farmbot.toml")
    assert load_config(tmp_path / "farmbot.toml").attack.army == cfg.attack.army


def test_a_code_army_with_bad_entries_is_skipped():
    cfg = Config()
    cfg.attack.army = [{"id": 1, "count": 3}, {"id": 4000008, "count": 0}, {"id": 4000008, "count": 10**6},
                       {"id": 4000001, "count": 2}, {"id": 4000001, "count": 3}] + [{"id": 4000000, "count": 1}] * 500
    cfg.validate()
    assert cfg.attack.army == [{"id": 4000001, "count": 5}, {"id": 4000000, "count": 400}]


def test_have_reads_the_export_and_the_last_seen_space(tmp_path):
    village, kept = tmp_path / "Ava.village.json", tmp_path / "Ava.army.json"
    assert armydata.have(village, kept) == Have(None, None)
    village.write_text(json.dumps({"read_on": "2026-12-01", "export": {
        "units": [{"data": 4000008, "lvl": 9}], "spells": [],
        "siege_machines": [{"data": 4000052, "lvl": 3}], "heroes": [{"data": 28000001, "lvl": 90}]}}), encoding="utf-8")
    assert armydata.have(village, kept) == Have(units={4000008, 4000052, 28000001}, space=None)
    armydata.save(kept, space={"troop": 300, "spell": 11, "siege": 3}, today=date(2026, 12, 7))
    armydata.save(kept, army=[{"id": 4000008, "count": 5}], today=date(2026, 12, 8))   # merges, keeps the space
    assert armydata.load(kept) == {"read_on": "2026-12-08", "army": [{"id": 4000008, "count": 5}],
                                   "space": {"troop": 300, "spell": 11, "siege": 3}}
    assert armydata.have(village, kept) == Have(units={4000008, 4000052, 28000001},
                                                space={"troop": 300, "spell": 11, "siege": 3})
    kept.write_text("{broken", encoding="utf-8")
    assert armydata.load(kept) == {}


def _army_bot(tmp_path, monkeypatch, results, export_ids=(4000008, 4000058)):
    from datetime import datetime

    from farmbot import bot as B
    from farmbot.tasks import army_build, recipes

    built, used = [], []

    def build_army(game, wanted, fit=None):
        built.append(wanted)
        result = next(results)
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(army_build, "build_army", build_army)
    monkeypatch.setattr(recipes, "use_recipe", lambda game, name: used.append(name) or True)
    village = tmp_path / "Ava.village.json"
    village.write_text(json.dumps({"read_on": "2026-12-07", "export": {
        "units": [{"data": i, "lvl": 1} for i in export_ids], "spells": [], "siege_machines": [], "heroes": []}}),
        encoding="utf-8")
    b = B.Bot.__new__(B.Bot)
    b.config, b.game, b._account = Config(), None, "Ava"
    b._army_done, b._army_tries, b._recipe_done, b._recipe_tries = None, 0, None, 0
    b.read_army, b._army_read_tries = set(), {}
    b._village_path = lambda name: tmp_path / f"{name}.village.json"
    b._now = lambda: datetime(2026, 12, 7, 9, 0)
    return b, built, used


def test_the_army_is_built_once_each_time_it_changes(tmp_path, monkeypatch):
    from farmbot import bot as B

    b, built, _ = _army_bot(tmp_path, monkeypatch, iter([(True, {"troop": 300}), (None, None), (None, None),
                                                          (None, None), (False, None)]))
    b._army()
    assert built == []  # none set: My Army is not touched
    b.config.attack.army = [{"id": 4000008, "count": 5}]
    b._army()
    b._army()
    assert built == [[{"id": 4000008, "count": 5}]]  # once
    assert armydata.load(tmp_path / "Ava.army.json")["space"] == {"troop": 300}
    b.config.attack.army = [{"id": 4000008, "count": 6}]
    for _ in range(5):
        b._army()
    assert len(built) == 1 + B.ARMY_TRIES  # couldn't: a few visits, then not again
    b.config.attack.army = [{"id": 4000058, "count": 6}]
    b._army()
    b._army()
    assert len(built) == 2 + B.ARMY_TRIES  # rolled back: not tried again either


def test_a_set_army_wins_over_the_recipe(tmp_path, monkeypatch):
    b, built, used = _army_bot(tmp_path, monkeypatch, iter([(True, None)]))
    b.config.attack.army = [{"id": 4000008, "count": 5}]
    b.config.attack.recipe = "Army 2"
    b._army()
    assert built and used == []
    b2, built2, used2 = _army_bot(tmp_path, monkeypatch, iter([]))
    b2.config.attack.recipe = "Army 2"
    b2._army()
    assert built2 == [] and used2 == ["Army 2"]  # no army set: the recipe, as before


def test_the_build_fits_the_army_to_the_account_it_runs_on(tmp_path, monkeypatch):
    b, built, _ = _army_bot(tmp_path, monkeypatch, iter([(True, None)]), export_ids=(4000058, 4000012))
    b.config.attack.army = [{"id": 4000008, "count": 5}, {"id": 4000058, "count": 2}, {"id": 4000012, "count": 3}]
    b._army()
    assert built == [[{"id": 4000058, "count": 2}, {"id": 4000012, "count": 3}]]  # no Dragon in its export


def test_a_build_that_fails_twice_is_not_tried_again(tmp_path, monkeypatch):
    b, built, _ = _army_bot(tmp_path, monkeypatch, iter([(False, {"troop": 280}), (False, {"troop": 280})]))
    b.config.attack.army = [{"id": 4000008, "count": 5}]
    b._army()
    b._army()
    assert len(built) == 1
    assert armydata.load(tmp_path / "Ava.army.json")["space"] == {"troop": 280}  # saved whatever the result


def test_the_army_is_fitted_to_the_space_my_army_shows_on_its_first_build(tmp_path, monkeypatch):
    from farmbot.tasks import army_build

    b, _, _ = _army_bot(tmp_path, monkeypatch, iter([]))
    fitted = []

    def build_army(game, wanted, fit=None):  # (My Army read: 300 troop space)
        fitted.append(fit({"troop": 300, "spell": 11, "siege": 1}))
        return True, {"troop": 300, "spell": 11, "siege": 1}

    monkeypatch.setattr(army_build, "build_army", build_army)
    b.config.attack.army = [{"id": 4000008, "count": 17}, {"id": ICE_WIZARD, "count": 1}]  # 340 space, no army file
    b._army()
    assert fitted == [[{"id": 4000008, "count": 15}]]  # (and no Ice Wizard: not in its export)
    assert armydata.load(tmp_path / "Ava.army.json")["space"] == {"troop": 300, "spell": 11, "siege": 1}


def test_a_unit_with_no_picture_is_left_out_of_the_build(tmp_path, monkeypatch, caplog):
    b, built, _ = _army_bot(tmp_path, monkeypatch, iter([(True, None)]), export_ids=(4000008, ICE_WIZARD))
    b.config.attack.army = [{"id": 4000008, "count": 5}, {"id": ICE_WIZARD, "count": 2}]
    with caplog.at_level(logging.WARNING):
        b._army()
    assert built == [[{"id": 4000008, "count": 5}]]
    assert "Ice Wizard: the bot can't pick it yet" in caplog.text


def test_a_build_that_breaks_counts_as_a_try(tmp_path, monkeypatch):
    from farmbot import bot as B

    b, built, _ = _army_bot(tmp_path, monkeypatch, iter([RuntimeError("a cv2 error")] * B.ARMY_TRIES))
    b.config.attack.army = [{"id": 4000008, "count": 5}]
    for _ in range(B.ARMY_TRIES):
        with pytest.raises(RuntimeError):  # (to _extra, which puts the village back)
            b._army()
    b._army()
    assert len(built) == B.ARMY_TRIES  # given up on, not tried at every visit
    assert "given_up" not in armydata.load(tmp_path / "Ava.army.json")  # (a break may pass: kept in memory only)


def test_an_army_given_up_on_for_a_window_that_wont_open_is_tried_after_a_restart(tmp_path, monkeypatch):
    from farmbot import bot as B

    b, built, _ = _army_bot(tmp_path, monkeypatch, iter([(None, None)] * B.ARMY_TRIES))
    b.config.attack.army = [{"id": 4000008, "count": 5}]
    for _ in range(B.ARMY_TRIES + 1):
        b._army()
    assert len(built) == B.ARMY_TRIES  # given up on for this run...
    b2, built2, _ = _army_bot(tmp_path, monkeypatch, iter([(True, None)]))  # (a restart)
    b2.config.attack.army = [{"id": 4000008, "count": 5}]
    b2._army()
    assert built2 == [[{"id": 4000008, "count": 5}]]  # ...but not for good


def test_an_army_given_up_on_stays_given_up_after_a_restart(tmp_path, monkeypatch):
    b, built, _ = _army_bot(tmp_path, monkeypatch, iter([(False, None)]))
    b.config.attack.army = [{"id": 4000008, "count": 5}]
    b._army()
    assert len(built) == 1
    b2, built2, _ = _army_bot(tmp_path, monkeypatch, iter([(True, None)]))  # (a restart, or a switch back)
    b2.config.attack.army = [{"id": 4000008, "count": 5}]
    b2._army()
    assert built2 == []
    b2._army_done = None
    b2.config.attack.army = [{"id": 4000008, "count": 6}]  # changed: tried, and built
    b2._army()
    assert built2 == [[{"id": 4000008, "count": 6}]]
    assert "given_up" not in armydata.load(tmp_path / "Ava.army.json")


def test_read_my_army_counts_its_tries_for_each_account(tmp_path, monkeypatch):
    from farmbot import bot as B
    from farmbot.tasks import clan

    b, _, _ = _army_bot(tmp_path, monkeypatch, iter([]))
    b.read_army.update({"Ava", "Max"})
    monkeypatch.setattr(clan, "_open_army", lambda game: None)
    for _ in range(B.ARMY_TRIES - 1):
        b._army()
    b._account = "Max"
    b._army()
    assert b.read_army == {"Ava", "Max"}  # (Max's first try: Ava's don't count for it)


def _reading(monkeypatch, read):
    from farmbot.tasks import army as army_read, clan

    seen = []
    monkeypatch.setattr(clan, "_open_army", lambda game: seen.append("open") or object())
    monkeypatch.setattr(clan, "_close_army", lambda game: seen.append("close"))
    monkeypatch.setattr(army_read, "read_army", read)
    return seen


def test_read_my_army_reads_at_the_next_visit_home_and_builds_nothing(tmp_path, monkeypatch):
    b, built, used = _army_bot(tmp_path, monkeypatch, iter([(True, None)]))
    b.config.attack.army = [{"id": 4000008, "count": 5}]
    b.read_army.add("Ava")
    seen = _reading(monkeypatch, lambda game: ([{"id": 4000001, "count": 7}], {"troop": 300, "spell": 11}))
    b._army()
    assert seen == ["open", "close"] and built == [] and b.read_army == set()
    kept = armydata.load(tmp_path / "Ava.army.json")
    assert kept["army"] == [{"id": 4000001, "count": 7}] and kept["space"] == {"troop": 300, "spell": 11}
    b._army()  # the next visit: built as usual
    assert built == [[{"id": 4000008, "count": 5}]]


def test_a_card_read_my_army_cant_name_is_said_and_not_asked_again(tmp_path, monkeypatch, caplog):
    from farmbot.tasks.army import ArmyReadError

    b, built, _ = _army_bot(tmp_path, monkeypatch, iter([]))
    b.read_army.add("Ava")

    def unreadable(game):
        raise ArmyReadError("the 3rd troop card matches no picture")

    seen = _reading(monkeypatch, unreadable)
    with caplog.at_level(logging.WARNING):
        b._army()
    assert seen == ["open", "close"] and b.read_army == set()
    assert "the 3rd troop card matches no picture" in caplog.text
    assert armydata.load(tmp_path / "Ava.army.json") == {}


def test_read_my_army_tries_a_few_visits_when_the_window_wont_open(tmp_path, monkeypatch):
    from farmbot import bot as B
    from farmbot.tasks import army as army_read, clan

    b, _, _ = _army_bot(tmp_path, monkeypatch, iter([]))
    b.read_army.add("Ava")
    monkeypatch.setattr(clan, "_open_army", lambda game: None)
    monkeypatch.setattr(army_read, "read_army", lambda game: pytest.fail("read without the window"))
    for _ in range(B.ARMY_TRIES - 1):
        b._army()
        assert b.read_army == {"Ava"}
    b._army()
    assert b.read_army == set()


def test_the_army_file_is_written_before_the_request_goes(tmp_path, monkeypatch):
    b, _, _ = _army_bot(tmp_path, monkeypatch, iter([]))
    b.read_army.add("Ava")
    _reading(monkeypatch, lambda game: ([{"id": 4000001, "count": 7}], {"troop": 300}))
    asked_when_saved = []
    real_save = armydata.save
    monkeypatch.setattr(armydata, "save", lambda *a, **k: asked_when_saved.append(set(b.read_army)) or real_save(*a, **k))
    b._army()
    assert asked_when_saved == [{"Ava"}] and b.read_army == set()  # (the window sees the file first)


def test_read_my_army_waits_for_the_profile_that_asked(tmp_path, monkeypatch):
    b, built, _ = _army_bot(tmp_path, monkeypatch, iter([(True, None)]))
    b.config.attack.army = [{"id": 4000008, "count": 5}]
    b.read_army.add("Max")  # asked from Max's profile: Ava's visit isn't it
    seen = _reading(monkeypatch, lambda game: ([{"id": 4000001, "count": 7}], {"troop": 300}))
    b._army()
    assert seen == [] and b.read_army == {"Max"} and built  # (Ava's army built as usual)
    assert armydata.load(tmp_path / "Ava.army.json").get("army") is None
    b._account = "Max"
    b._army()
    assert seen == ["open", "close"] and b.read_army == set()
    assert armydata.load(tmp_path / "Max.army.json")["army"] == [{"id": 4000001, "count": 7}]


def test_short_of_names_the_units_the_account_cant_take_all_of():
    from farmbot.army import short_of

    wanted = [{"id": 1, "count": 5}, {"id": 2, "count": 3}]
    assert short_of(wanted, [{"id": 1, "count": 5}, {"id": 2, "count": 1}]) == {2}
    assert short_of(wanted, [{"id": 2, "count": 1}]) == {1, 2}
    assert short_of(wanted, wanted) == set()
