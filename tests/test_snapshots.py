"""Snapshots of settings before a copy, paste or setup load, kept a week, and restored."""

import copy
from dataclasses import fields

from farmbot import snapshots
from farmbot.config import Config
from farmbot.snapshots import Snapshot, changes, load, record, restored

DAY = 86400


def _changed(**search):
    old = Config()
    new = copy.deepcopy(old)
    for key, value in search.items():
        setattr(new.search, key, value)
    return old, new, changes(old, new)


def test_changes_lists_only_what_differs():
    a = Config()
    b = copy.deepcopy(a)
    b.search.min_gold = 444_000
    b.attack.waves = 3
    found = sorted((c.path, c.old, c.new) for c in changes(a, b))
    assert found == [("attack.waves", a.attack.waves, 3), ("search.min_gold", a.search.min_gold, 444_000)]
    assert changes(a, copy.deepcopy(a)) == []


def test_a_nested_setting_is_compared_whole_and_kept_as_plain_data():
    a = Config()
    b = copy.deepcopy(a)
    b.attack.deploy_lines = dict(b.attack.deploy_lines, nw=[1, 2, 3, 4])
    (change,) = changes(a, b)
    assert change.path == "attack.deploy_lines" and change.new["nw"] == [1, 2, 3, 4]


def test_a_snapshot_restores_only_its_settings(tmp_path):
    f = tmp_path / snapshots.FILE
    old, new, changed = _changed(min_gold=444_000)
    record(f, "Ava", "Pasted code", changed, now=100)
    new.attack.waves = 2  # changed by hand since
    back, skipped = restored(new, load(f, "Ava", now=200)[0])
    assert back.search.min_gold == old.search.min_gold and back.attack.waves == 2 and skipped == []
    assert new.search.min_gold == 444_000  # (a copy: the one given is left alone)


def test_snapshots_older_than_a_week_are_dropped(tmp_path):
    f = tmp_path / snapshots.FILE
    record(f, "Ava", "old", _changed(min_gold=1)[2], now=0)
    assert len(load(f, "Ava", now=7 * DAY - 1)) == 1
    assert load(f, "Ava", now=7 * DAY + 1) == []
    record(f, "Ava", "new", _changed(min_gold=2)[2], now=7 * DAY + 1)  # (writing prunes too)
    assert [s.label for s in load(f, "Ava", now=0)] == ["new"]


def test_newest_first_and_per_profile(tmp_path):
    f = tmp_path / snapshots.FILE
    record(f, "Ava", "first", _changed(min_gold=1)[2], now=10)
    record(f, "Ava", "second", _changed(min_gold=2)[2], now=20)
    record(f, "Max", "his", _changed(min_gold=3)[2], now=15)
    assert [s.label for s in load(f, "Ava", now=30)] == ["second", "first"]
    assert [s.label for s in load(f, "Max", now=30)] == ["his"]
    assert load(f, "Kit", now=30) == []


def test_a_garbled_history_file_is_empty_history(tmp_path):
    f = tmp_path / snapshots.FILE
    f.write_text("{not json", encoding="utf-8")
    assert load(f, "Ava") == []
    record(f, "Ava", "after", _changed(min_gold=1)[2])
    assert [s.label for s in load(f, "Ava")] == ["after"]


def test_a_setting_that_no_longer_exists_is_skipped():
    back, skipped = restored(Config(), Snapshot(0, "x", {"attack.gone": 1, "search.min_gold": 5,
                                                         "search.max_searches": "many"}))
    assert back.search.min_gold == 5
    assert skipped == ["attack.gone", "search.max_searches"]


def test_rename_and_forget(tmp_path):
    f = tmp_path / snapshots.FILE
    record(f, "Ava", "pasted", _changed(min_gold=1)[2])
    snapshots.rename(f, "Ava", "Kit")
    assert load(f, "Ava") == [] and [s.label for s in load(f, "Kit")] == ["pasted"]
    snapshots.forget(f, "Kit")
    assert load(f, "Kit") == []
    snapshots.rename(tmp_path / "none.json", "A", "B")  # (no file: nothing to do)
    snapshots.forget(tmp_path / "none.json", "A")


def test_path_for_is_beside_the_settings_file(tmp_path):
    assert snapshots.path_for(tmp_path / "farmbot.toml") == tmp_path.resolve() / "settings_history.json"
    farm = tmp_path / "instances" / "2" / "farmbot.toml"  # another farm's window: the same file
    assert snapshots.path_for(farm) == tmp_path.resolve() / "settings_history.json"


def test_restoring_one_obstacle_kind_leaves_the_others():
    cfg = Config()
    cfg.bot.remove_obstacles, cfg.bot.remove_trees, cfg.bot.remove_gem_boxes = True, True, True
    back, skipped = restored(cfg, Snapshot(0, "x", {"bot.remove_stones": True}))
    assert back.bot.remove_stones and back.bot.remove_trees and back.bot.remove_gem_boxes and back.bot.remove_obstacles
    assert skipped == []


def test_a_setting_removed_since_is_skipped_and_the_rest_restored():
    back, skipped = restored(Config(), Snapshot(0, "x", {"redline.reveal_tap": True, "clan.donate_troop": "Giant",
                                                         "schedule.daily_attack_limit": 5, "search.min_gold": 7}))
    assert back.search.min_gold == 7
    assert sorted(skipped) == ["clan.donate_troop", "redline.reveal_tap", "schedule.daily_attack_limit"]


def test_values_are_checked_against_the_declared_type():
    cfg = Config()
    cfg.attack.end_at_damage = 0  # (an int, as a hand-edited file gives it, in a float setting)
    back, skipped = restored(cfg, Snapshot(0, "x", {"attack.end_at_damage": 0.5, "search.max_searches": True}))
    assert back.attack.end_at_damage == 0.5 and skipped == ["search.max_searches"]


def test_an_old_option_value_is_skipped_not_fatal():
    back, skipped = restored(Config(), Snapshot(0, "x", {"attack.spells": "bats_quakes", "search.min_gold": 7}))
    assert back.search.min_gold == 7 and skipped == ["attack.spells"]


def test_this_pcs_own_settings_are_never_compared_or_restored():
    a = Config()
    b = copy.deepcopy(a)
    b.device.serial, b.storage.gold, b.bot.theme = "127.0.0.1:5555", 9, "dark"
    assert changes(a, b) == []
    back, skipped = restored(a, Snapshot(0, "x", {"device.serial": "x", "storage.gold": 9, "bot.theme": "dark"}))
    assert back.device.serial == a.device.serial and sorted(skipped) == ["bot.theme", "device.serial", "storage.gold"]


def test_every_setting_restores_its_own_value():
    cfg = Config()
    values = {}
    for section in fields(Config):
        for key in fields(getattr(cfg, section.name)):
            path = f"{section.name}.{key.name}"
            if not snapshots.pc_only(path):
                values[path] = snapshots._plain(getattr(getattr(cfg, section.name), key.name))
    back, skipped = restored(cfg, Snapshot(0, "x", values))
    assert skipped == [] and changes(cfg, back) == []
