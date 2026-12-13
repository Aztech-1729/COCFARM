"""The game's village export: reading it, keeping it with the profile,
and what the bot and the window leave out before it's unlocked."""
from __future__ import annotations

import json
from datetime import datetime

from farmbot import townhall
from farmbot.accounts import Profiles
from farmbot.bot import Bot
from farmbot.config import Config
from farmbot.game import T
from farmbot.geometry import Rect
from farmbot.tasks import export
from farmbot.vision import Match


def _export(th=2, lab=False, castle=False, heroes=0, pets=0, stamp=1_793_915_982, huts=0, bob=False,
            otto=False, smith=None):
    buildings = [{"data": 1000000, "lvl": 1, "cnt": 1}, {"data": townhall.TOWN_HALL, "lvl": th, "cnt": 1},
                 {"data": townhall.WALL, "lvl": 1, "cnt": 7}, {"data": townhall.WALL, "lvl": 2, "cnt": 3}]
    if huts:
        buildings.append({"data": townhall.BUILDERS_HUT, "lvl": 1, "cnt": huts})
    if lab:
        buildings.append({"data": townhall.LABORATORY, "lvl": 1, "cnt": 1})
    if castle:
        buildings.append({"data": townhall.CLAN_CASTLE, "lvl": 1, "cnt": 1})
    if th >= townhall.BLACKSMITH_AT if smith is None else smith:  # (built at Town Hall 8, as a real village has it)
        buildings.append({"data": townhall.BLACKSMITH, "lvl": 1, "cnt": 1})
    return json.dumps({"tag": "#TEST", "timestamp": stamp, "buildings": buildings,
                       "heroes": [{"data": 28000000, "lvl": 1}] * heroes, "pets": [{"data": 73000000}] * pets,
                       "units": [], **({"buildings2": [{"data": 1000034, "lvl": 9, "cnt": 1}]
                                                       + [{"data": townhall.BOB_CONTROL, "lvl": 5 if bob is True else int(bob),
                                                           "cnt": 1}] * bool(bob)
                                                       + [{"data": townhall.OTTO_OUTPOST, "lvl": 1, "cnt": 1}] * otto}
                                        if bob or otto else {})})


def test_the_export_gives_the_town_hall_and_buildings():
    v = townhall.parse(_export(th=2))
    assert v.town_hall == 2 and v.buildings[townhall.WALL] == (2, 10)
    assert not v.has(townhall.LABORATORY)
    for junk in (None, "", "hello", "{}", '{"buildings": []}', "{not json"):
        assert townhall.parse(junk) is None


def test_the_builders_are_the_huts_and_bob():
    assert townhall.parse(_export(th=12, huts=5, bob=True)).builders == 6
    assert townhall.parse(_export(th=12, huts=5)).builders == 5
    assert townhall.parse(_export(th=2)).builders == 0  # not in the export: not known


def test_the_builder_base_builders_are_the_master_builder_and_otto():
    assert townhall.parse(_export(th=12, huts=5, bob=True, otto=True)).builder_base_builders == 2
    assert townhall.parse(_export(th=12, huts=5, bob=True)).builder_base_builders == 1
    assert townhall.parse(_export(th=2)).builder_base_builders == 0  # no builder base yet


def test_bob_is_a_builder_only_once_unlocked():
    v = townhall.parse(_export(th=12, huts=5, bob=2))
    assert (v.builders, v.bob_level) == (5, 2)  # B.O.B Control built, its tasks not all done
    v = townhall.parse(_export(th=12, huts=5, bob=5))
    assert (v.builders, v.bob_level) == (6, 5)


def _bob_export(timer=0):
    data = json.loads(_export(th=12, huts=5, bob=2))
    for i in (1000008, 1000009, 1000013):
        data["buildings"].append({"data": i, "lvl": 18, "gear_up": 1})
    data["units2"] = [{"data": 4000031, "lvl": 12}, {"data": 4000032, "lvl": 16}]
    data["heroes2"] = [{"data": 28000003, "lvl": 19}, {"data": 28000005, "lvl": 19}]
    data["buildings2"] += [{"data": 1000056, "lvl": 8, "cnt": 1}, {"data": 1000033, "lvl": 9, "cnt": 4},
                           {"data": 1000055, "lvl": 8, **({"timer": timer} if timer else {"cnt": 1})}]
    return json.dumps(data)


def test_bob_tasks_are_counted():
    v = townhall.parse(_bob_export())
    assert (v.gear_ups, v.bb_troop_max, v.bb_defense_max, v.bb_hero_total) == (3, 16, 8, 38)  # (walls aren't defenses)
    assert v.bb_levels[4000032] == 16 and v.bb_levels[1000056] == 8


def test_builder_base_upgrades_keep_their_ids():
    v = townhall.parse(_bob_export(timer=3600))
    assert v.bb_rising == {1000055: ((8, 1_793_915_982 + 3600),)}
    assert v.builder_finishing == {"builders": (1_793_915_982 + 3600,)}


def test_no_builder_base_has_no_bob():
    v = townhall.parse(_export(th=12, huts=5))
    assert (v.bob_level, v.gear_ups, v.bb_troop_max, v.bb_defense_max, v.bb_hero_total) == (0, 0, 0, 0, 0)
    assert v.bb_levels == {} and v.bb_rising == {}


def test_upgrades_keep_at_most_the_chosen_builders_busy():
    from farmbot.tasks.upgrade import _within, builder_limit

    assert builder_limit(6, 0) == 5 and builder_limit(6, 3) == 3 and builder_limit(6, 9) == 6
    assert builder_limit(1, 0) == 1  # one builder: it's used
    assert builder_limit(6, -1) == 0 and _within(6, 6, -1) == 0  # the slider at 0: none
    assert _within(3, 6, 0) == 2  # 5 of 6 may be busy: one stays free
    assert _within(6, 6, 0) == 5
    assert _within(6, 6, 6) == 6
    assert _within(2, 6, 3) == 0  # 4 busy already, 3 at most
    assert _within(None, 6, 0) == 0


def test_without_the_builder_count_one_free_builder_is_kept_for_the_walls():
    from farmbot.tasks.upgrade import _spare

    assert _spare(2, walls=True) == 1 and _spare(2, walls=False) == 2
    assert _spare(1, walls=True) == 0  # the last free one: the walls'
    assert _spare(0, walls=True) == 0  # never fewer than none
    assert _spare(None, walls=False) == 0  # unread: none


def test_what_a_town_hall_2_cannot_do():
    locked = townhall.locked(townhall.parse(_export(th=2)))
    assert set(locked) == {"research", "clan", "heroes", "pets", "dark", "spells", "super_troops", "siege",
                           "builder_base", "wall_elixir", "equipment"}
    assert "Town Hall 3" in locked["research"]
    assert townhall.locked(None) == {}  # not known: nothing left out


def test_a_bigger_village_has_them():
    v = townhall.parse(_export(th=12, lab=True, castle=True, heroes=3))
    assert set(townhall.locked(v)) == {"pets"}
    assert set(townhall.locked(townhall.parse(_export(th=8, lab=True, castle=True, heroes=1)))) ==         {"pets", "super_troops", "siege"}
    assert set(townhall.locked(townhall.parse(_export(th=16, lab=True, castle=True, heroes=4, pets=2)))) == set()
    unbuilt = townhall.parse(_export(th=12, lab=True, castle=True, heroes=3, smith=False))
    assert set(townhall.locked(unbuilt)) == {"pets", "equipment"}


def test_kept_and_read_back(tmp_path):
    path = tmp_path / "profiles" / "Main.village.json"
    townhall.save(path, _export(th=3, lab=True), "2026-11-05")
    v = townhall.load(path)
    assert v.town_hall == 3 and v.read_on == "2026-11-05" and v.has(townhall.LABORATORY)
    assert townhall.load(tmp_path / "missing.json") is None
    (tmp_path / "bad.json").write_text("nope")
    assert townhall.load(tmp_path / "bad.json") is None


def test_profiles_carry_their_village_file(tmp_path):
    profiles = Profiles(tmp_path / "profiles")
    profiles.create("Main", Config())
    townhall.save(profiles.village_path("Main"), _export(), "2026-11-05")
    new = profiles.rename("Main", "Alt")
    assert townhall.load(profiles.village_path(new)).town_hall == 2
    assert not profiles.village_path("Main").exists()
    profiles.delete(new)
    assert not profiles.village_path(new).exists()


# -- the export, in the game ---------------------------------------------------

class FakeClipboard:
    def __init__(self, text="what you had copied"):
        self.value = text
        self.sets = []

    def available(self):
        return True

    def text(self):
        return self.value

    def set_text(self, text):
        self.sets.append(text)
        self.value = text
        return True


class FakeGame:
    """Profile → Settings → More Settings; Data Export after ``swipes_needed`` swipes."""

    def __init__(self, clipboard, copies="", swipes_needed=3, copy_in_row=True):
        self.clipboard, self.copies = clipboard, copies
        self.swipes_needed, self.copy_in_row = swipes_needed, copy_in_row
        self.state, self.swipes, self.taps, self.t, self.size = "village", 0, [], 0.0, (1177, 920)

    def has(self, name):
        return True

    def clock(self):
        return self.t

    def wait(self, seconds, exact=False):
        self.t += seconds

    def refresh(self):
        return None

    def tap(self, x, y, jitter=0):
        self.taps.append((x, y))
        if self.state == "village":
            self.state = "profile"

    def _m(self, x, y):
        return Match("t", x, y, 0.95, 100, 30)

    def find(self, name, threshold=None, region=None):
        if name == T.SETTINGS_TAB and self.state == "profile":
            return self._m(640, 165)
        if name == T.MORE_SETTINGS and self.state == "settings":
            return self._m(590, 733)
        if name == T.DATA_EXPORT and self.state == "more" and self.swipes >= self.swipes_needed:
            return self._m(415, 553)
        if name == T.EXPORT_COPY and self.state == "more":
            assert region is not None and region.y <= 553 <= region.y + region.h  # only in that row
            return self._m(875, 553) if self.copy_in_row else None
        return None

    def wait_for(self, name, timeout, interval=0.5, threshold=None):
        return self.find(name)

    def tap_match(self, m):
        self.taps.append((m.x, m.y))
        if self.state == "profile" and (m.x, m.y) == (640, 165):
            self.state = "settings"
        elif self.state == "settings":
            self.state = "more"
        elif self.state == "more" and (m.x, m.y) == (875, 553):
            self.clipboard.value = self.copies

    def swipe(self, x1, y1, x2, y2, ms=500):
        assert x1 == x2 and x1 < 500  # over the settings' names, never their buttons
        self.swipes += 1

    def click(self, name):
        if name == T.CLOSE and self.state != "village":
            self.state = "village"
            return True
        return False


def test_copies_the_export_and_puts_the_clipboard_back(tmp_path):
    clip = FakeClipboard()
    game = FakeGame(clip, copies=_export(th=2))
    text = export.copy_village(game, clip, now=lambda: 1_793_915_990, lock=str(tmp_path / "lock"))
    assert townhall.parse(text).town_hall == 2
    assert game.swipes == 3 and game.state == "village"  # scrolled down, then closed
    assert clip.value == "what you had copied"  # the PC's clipboard, as it was
    assert not (tmp_path / "lock").exists()


def test_an_old_export_on_the_clipboard_is_not_taken(tmp_path):
    clip = FakeClipboard(_export(th=5, stamp=1_000))  # one copied long ago
    game = FakeGame(clip, copies=_export(th=5, stamp=1_000))
    assert export.copy_village(game, clip, now=lambda: 1_793_915_990, lock=str(tmp_path / "lock")) is None
    assert game.state == "village"


def test_no_copy_button_in_the_row_taps_nothing_else(tmp_path):
    clip = FakeClipboard()
    game = FakeGame(clip, copies=_export(), copy_in_row=False)
    assert export.copy_village(game, clip, lock=str(tmp_path / "lock")) is None
    assert game.state == "village" and clip.value == "what you had copied"


def test_another_farm_reading_waits(tmp_path):
    lock = tmp_path / "lock"
    lock.write_text("")
    clip = FakeClipboard()
    game = FakeGame(clip, copies=_export())
    with export._one_at_a_time(str(lock), wait=0.6) as mine:
        assert not mine


# -- the bot leaves out what isn't unlocked ------------------------------------

def _bot(tmp_path, village):
    cfg = Config()
    path = tmp_path / "village.json"
    if village:
        townhall.save(path, village, "2026-11-05")
    bot = Bot(object.__new__(_NoGame), cfg, now=lambda: datetime(2026, 11, 5, 12),
              village_path=lambda name: path)
    return bot, cfg


class _NoGame:
    habits: set = set()


def test_the_bot_knows_the_kept_export_without_reading_again(tmp_path, monkeypatch):
    bot, cfg = _bot(tmp_path, _export(th=2))
    monkeypatch.setattr(export, "copy_village", lambda *a, **k: (_ for _ in ()).throw(AssertionError("read")))
    heard = []
    bot._on_village = lambda name, v: heard.append(v.town_hall)
    bot.know_village()
    assert bot.village.town_hall == 2 and heard == [2]
    assert "research" in bot.locked()


def test_builder_base_mode_farms_home_before_town_hall_4(tmp_path):
    bot, cfg = _bot(tmp_path, _export(th=2))
    bot.know_village()
    cfg.bot.mode = "builder"
    assert bot.playing() == "home"
    bot, cfg = _bot(tmp_path / "b", _export(th=9, lab=True, castle=True))
    bot.know_village()
    cfg.bot.mode = "builder"
    assert bot.playing() == "builder"


def test_unknown_village_leaves_everything_on(tmp_path):
    bot, cfg = _bot(tmp_path, None)
    cfg.bot.read_village = False
    bot.know_village()
    cfg.bot.mode = "builder"
    assert bot.locked() == {} and bot.playing() == "builder"


# -- walls: they remember which resources their buttons take ------------------

def test_walls_that_take_gold_only_are_not_opened_for_elixir(monkeypatch):
    from farmbot.config import WallsConfig
    from farmbot.tasks import village as village_tasks
    from farmbot.tasks.search import Loot
    cfg = WallsConfig()
    cfg.enabled, cfg.use = True, "elixir"
    tried = []
    monkeypatch.setattr(village_tasks, "_upgrade_walls",
                        lambda g, c, l, b, k, kn, o: tried.append(b) or (0, None, l, False))
    monkeypatch.setattr(village_tasks, "free_builders", lambda g: 1)
    game = FakeGame(FakeClipboard())
    game.deselect = lambda *a: None
    game.zoom_out = lambda *a: None
    known = {"pays": {"gold"}}
    keep = {"gold": 0, "elixir": 0}
    for _ in range(village_tasks.PRICE_RECHECK):
        village_tasks.upgrade_walls(game, cfg, lambda *a: Loot(0, 2900, 0), keep, None, known)
    assert tried == []
    village_tasks.upgrade_walls(game, cfg, lambda *a: Loot(0, 2900, 0), keep, None, known)
    assert tried == [["elixir"]]  # looked at again now and then: walls go up a level



# -- search minimums by Town Hall ----------------------------------------------

def test_search_minimums_follow_the_town_hall():
    from farmbot.config import SEARCH_DEFAULTS, search_minimums_for, town_hall_minimums
    assert search_minimums_for({}, dict(SEARCH_DEFAULTS), 2) == {"gold": 5_000, "elixir": 5_000}
    assert town_hall_minimums(16) == {"gold": 1_200_000, "elixir": 1_200_000, "dark": 0}
    # grows with the Town Hall, while never set by hand
    assert search_minimums_for({}, town_hall_minimums(2), 3) == {"gold": 10_000, "elixir": 10_000}
    assert search_minimums_for({}, town_hall_minimums(3), 3) == {}
    # what the storages set before is replaced too
    storage = {"gold": 20_000_000, "elixir": 20_000_000, "dark": 400_000}
    fitted = search_minimums_for(storage, dict(SEARCH_DEFAULTS))
    assert search_minimums_for(storage, {**SEARCH_DEFAULTS, **fitted}, 9) ==         {"gold": 300_000, "elixir": 300_000, "dark": 0}
    # set by hand: kept
    assert search_minimums_for({}, {"gold": 123_000, "elixir": 0, "dark": 0}, 5) == {}


def test_the_bot_sets_the_town_halls_minimums(tmp_path):
    bot, cfg = _bot(tmp_path, _export(th=2))
    bot.know_village()
    assert (cfg.search.min_gold, cfg.search.min_elixir, cfg.search.min_dark) == (5_000, 5_000, 0)
    cfg.search.min_gold = 7_000  # by hand
    bot.know_village()
    assert cfg.search.min_gold == 7_000


def test_minimums_typed_by_hand_are_kept_even_at_a_town_halls_amount(tmp_path):
    bot, cfg = _bot(tmp_path, _export(th=2))
    cfg.search.min_gold = cfg.search.min_elixir = 300_000  # typed: the old starting amount
    cfg.search.minimums_by_hand = True
    bot.know_village()
    assert cfg.search.min_gold == 300_000


# -- builder base heroes, and the overview the window shows -------------------

def test_no_builder_hero_greys_its_settings_once_the_builder_base_is_open():
    data = json.loads(_export(th=6, lab=True, castle=True))
    data["heroes2"] = []
    assert "builder_heroes" in townhall.locked(townhall.parse(json.dumps(data)))
    data["heroes2"] = [{"data": 28000003, "lvl": 1}]
    assert "builder_heroes" not in townhall.locked(townhall.parse(json.dumps(data)))
    assert "builder_heroes" not in townhall.locked(townhall.parse(_export(th=6)))  # (not in the export: not known)


def test_the_overview_names_what_the_export_holds_and_never_the_tag(tmp_path):
    townhall.save(tmp_path / "v.json", _export(th=2), "2026-11-05")
    export, read_on = townhall.load_export(tmp_path / "v.json")
    rows = townhall.overview(export)
    names = dict(rows["Buildings"])
    assert names["Town Hall"] == "level 2" and names["Wall ×10"] == "3 at level 2, 7 at level 1"
    assert rows["Buildings"][0][0] == "Town Hall" and read_on == "2026-11-05"
    assert "#TEST" not in json.dumps(rows)
    assert townhall.load_export(tmp_path / "missing.json") is None


def test_auto_reads_the_village_before_sailing_and_a_young_account_stays_home(tmp_path, monkeypatch):
    from farmbot import bot as bot_module
    from farmbot import screens
    from farmbot.tasks import builder

    bot, cfg = _bot(tmp_path, None)
    cfg.bot.mode, cfg.bot.auto_first = "auto", "builder"
    monkeypatch.setattr(screens, "settle", lambda game: screens.Screen.HOME)
    monkeypatch.setattr(screens, "identify", lambda game: screens.Screen.HOME)
    monkeypatch.setattr(bot_module.export, "copy_village", lambda game: _export(th=3))
    monkeypatch.setattr(builder, "go_to_builder_base", lambda game: (_ for _ in ()).throw(AssertionError("sailed")))
    homes = []
    monkeypatch.setattr(Bot, "cycle", lambda self: homes.append(self.playing()) or False)
    assert bot.builder_cycle() is False
    assert bot.village.town_hall == 3 and homes == ["home"]


def test_auto_farms_home_when_there_is_no_boat(tmp_path, monkeypatch):
    from farmbot import screens
    from farmbot.tasks import builder

    bot, cfg = _bot(tmp_path, None)
    cfg.bot.read_village = False
    cfg.bot.mode, cfg.bot.auto_first = "auto", "builder"
    monkeypatch.setattr(screens, "settle", lambda game: screens.Screen.HOME)

    def no_boat(game):
        raise builder.BuilderError("boat to the builder base not visible; is the home village showing?")

    monkeypatch.setattr(builder, "go_to_builder_base", no_boat)
    monkeypatch.setattr(Bot, "cycle", lambda self: self.playing() == "home")
    monkeypatch.setattr(Bot, "_centred", lambda self, zoom=False: None)  # (no screen to centre)
    assert bot.builder_cycle() is True and bot.playing() == "home"
    cfg.bot.mode = "builder"  # asked for the builder base only: a missing boat is still a failure
    import pytest
    with pytest.raises(builder.BuilderError):
        bot.builder_cycle()


def test_a_new_building_has_the_village_read_again_the_same_day(tmp_path, monkeypatch):
    # Read this morning without a Laboratory; the upgrades then built one:
    # research is unlocked next round, not tomorrow.
    from farmbot import screens

    bot, cfg = _bot(tmp_path, None)
    monkeypatch.setattr(screens, "identify", lambda game: screens.Screen.HOME)
    exports = iter([_export(th=3), _export(th=3, lab=True)])
    monkeypatch.setattr(export, "copy_village", lambda game: next(exports))
    bot.game.built_new = 0
    bot.know_village()
    assert "research" in bot.locked()
    bot.know_village()  # the same day: not read again
    assert "research" in bot.locked()
    bot.game.built_new = 1
    bot._village_changed()
    bot.know_village()
    assert "research" not in bot.locked() and bot.game.built_new == 0


def test_a_grown_village_is_not_read_again_for_each_new_building(tmp_path, monkeypatch):
    from farmbot import screens

    bot, cfg = _bot(tmp_path, None)
    monkeypatch.setattr(screens, "identify", lambda game: screens.Screen.HOME)
    reads = []
    monkeypatch.setattr(export, "copy_village",
                        lambda game: reads.append(1) or _export(th=12, lab=True, castle=True, heroes=4, pets=1))
    bot.game.built_new = 1
    bot.know_village()
    bot._village_changed()
    bot.know_village()
    assert len(reads) == 1


def test_a_young_village_is_read_again_after_two_hours(tmp_path, monkeypatch):
    # The Town Hall went up a level (or a Laboratory finished) since this
    # morning's reading: a village with research still locked is read again
    # every two hours, so it's known the same day.
    from datetime import timedelta

    from farmbot import screens

    clock = [datetime(2026, 11, 5, 12)]
    bot, cfg = _bot(tmp_path, _export(th=3))
    bot._now = lambda: clock[0]
    monkeypatch.setattr(screens, "identify", lambda game: screens.Screen.HOME)
    reads = []
    monkeypatch.setattr(export, "copy_village", lambda game: reads.append(1) or _export(th=4, lab=True))
    bot.know_village()  # the kept reading, from this morning
    assert not reads and "research" in bot.locked()
    clock[0] += timedelta(hours=1)
    bot.know_village()
    assert not reads
    clock[0] += timedelta(hours=1)
    bot.know_village()
    assert reads == [1] and bot.village.town_hall == 4 and "research" not in bot.locked()


def test_a_grown_village_is_read_once_a_day(tmp_path, monkeypatch):
    from datetime import timedelta

    from farmbot import screens

    clock = [datetime(2026, 11, 5, 8)]
    bot, cfg = _bot(tmp_path, _export(th=12, lab=True, castle=True, heroes=4, pets=1))
    bot._now = lambda: clock[0]
    monkeypatch.setattr(screens, "identify", lambda game: screens.Screen.HOME)
    monkeypatch.setattr(export, "copy_village", lambda game: (_ for _ in ()).throw(AssertionError("read")))
    for _ in range(3):
        bot.know_village()
        clock[0] += timedelta(hours=3)


def test_the_builder_base_waits_for_town_hall_6():
    """The boat can't be repaired before Town Hall 6, so a Town Hall 5 doesn't look for it."""
    assert "builder_base" in townhall.locked(townhall.parse(_export(th=4)))
    assert "the Builder Base opens at Town Hall 6" == townhall.locked(townhall.parse(_export(th=5)))["builder_base"]
    assert "builder_base" not in townhall.locked(townhall.parse(_export(th=6)))


def test_a_builder_base_already_in_use_isnt_locked_below_town_hall_6():
    # Repaired when the game still let a lower Town Hall: it has troops there.
    data = json.loads(_export(th=5))
    data["buildings2"] = [{"data": 1000034, "lvl": 3, "cnt": 1}]
    data["units2"] = []
    assert "builder_base" in townhall.locked(townhall.parse(json.dumps(data)))  # the ruins alone: not repaired
    data["units2"] = [{"data": 4000031, "lvl": 2}]
    assert "builder_base" not in townhall.locked(townhall.parse(json.dumps(data)))


# -- resting while the Town Hall upgrades ---------------------------------------

def _upgrading(th=9, left=10 * 3600, stamp=None, **more):
    """An export made at ``stamp`` with the Town Hall's upgrade ``left`` seconds from done."""
    stamp = int(datetime(2026, 11, 5, 12).timestamp()) if stamp is None else stamp
    data = json.loads(_export(th=th, stamp=stamp, **more))
    for b in data["buildings"]:
        if b["data"] == townhall.TOWN_HALL and left:
            b["timer"] = left
    return json.dumps(data)


def test_the_export_says_when_the_town_halls_upgrade_ends():
    stamp = 1_793_915_982
    assert townhall.parse(_upgrading(left=7200, stamp=stamp)).town_hall_until == stamp + 7200
    assert townhall.parse(_export(th=9)).town_hall_until == 0
    other = json.loads(_export(th=9, lab=True))
    other["buildings"][-1]["timer"] = 500  # the Laboratory's upgrade isn't the Town Hall's
    assert townhall.parse(json.dumps(other)).town_hall_until == 0


class _Closable:
    habits: set = set()

    def __init__(self):
        self.closed = 0
        self.device = self

    def stop_app(self, package):
        self.closed += 1


def _resting_bot(tmp_path, village, full=("gold", "elixir")):
    from datetime import timedelta

    bot, cfg = _bot(tmp_path, village)
    bot.game = _Closable()
    cfg.upgrade.enabled = True
    clock = [datetime(2026, 11, 5, 12)]
    bot._now = lambda: clock[0]
    bot.know_village()
    rests, sent = [], []
    bot._rest = lambda seconds: (rests.append(seconds), clock.__setitem__(0, clock[0] + timedelta(seconds=seconds)))
    bot.checkpoint = lambda: None
    bot.notifier.send = lambda title, *a, **k: sent.append(title)
    bot.full_storages = lambda village="home", loot=None: set(full)

    def round_(idle=True, walls=0):
        bot._upgrade_idle, bot._round_walls = idle, walls
        return bot._rest_for_town_hall(None)

    return bot, cfg, round_, rests, sent, clock


def test_full_with_nothing_to_upgrade_rests_until_the_town_hall_is_done(tmp_path):
    from farmbot import bot as bot_module

    bot, cfg, round_, rests, sent, clock = _resting_bot(tmp_path, _upgrading(left=5 * 3600))
    assert [round_(), round_()] == [False, False] and not rests  # not on the first round it looks so
    assert round_() is True
    assert rests == [bot_module.TOWN_HALL_LOOK.total_seconds()] and bot.game.closed == 1  # looked in on, not slept through
    assert bot.village.read_on == ""  # read again on waking: a potion may have ended it
    assert sent == ["Resting while the Town Hall upgrades"]
    bot.village.read_on = "2026-11-05"
    assert round_() is True and round_() is True  # still upgrading: back to rest after one round
    assert rests[-1] == 3600 + 60 and sent == ["Resting while the Town Hall upgrades"]  # the last stretch: to its end
    assert round_() is False and len(rests) == 3  # done by the village data: farming
    assert bot.village.read_on == ""  # (read again on waking, for the new level)


def test_no_rest_while_loot_still_has_somewhere_to_go(tmp_path):
    bot, cfg, round_, rests, sent, clock = _resting_bot(tmp_path, _upgrading())
    for kw in ({"idle": False}, {"walls": 2}):  # an upgrade was started (or couldn't be looked for); walls went up
        assert [round_(), round_(), round_(**kw), round_(), round_(), round_(idle=False)] == [False] * 6
    cfg.upgrade.wait_for_town_hall = False
    assert [round_() for _ in range(4)] == [False] * 4
    cfg.upgrade.wait_for_town_hall = True
    cfg.bot.mode = "auto"  # the builder base is farmed meanwhile
    assert [round_() for _ in range(4)] == [False] * 4
    assert not rests and not bot.game.closed
    bot, cfg, round_, rests, sent, clock = _resting_bot(tmp_path / "b", _upgrading(), full=("gold",))
    assert [round_() for _ in range(4)] == [False] * 4 and not rests  # elixir still has room


def test_no_rest_when_the_town_hall_isnt_upgrading_but_the_data_is_read_again(tmp_path):
    from datetime import timedelta

    bot, cfg, round_, rests, sent, clock = _resting_bot(tmp_path, _export(th=9, lab=True, castle=True))
    bot._village_read_at[bot._account] = clock[0]
    bot.village.read_on = "2026-11-05"
    assert [round_() for _ in range(4)] == [False] * 4 and not rests
    assert bot.village.read_on == "2026-11-05"  # read a moment ago: not again yet
    clock[0] += timedelta(hours=2)
    assert round_() is False and bot.village.read_on == ""  # it may have begun since: read again
    bot.village.read_on = "2026-11-05"  # the reading failed (the kept one stays)
    assert round_() is False and bot.village.read_on == "2026-11-05"  # not asked for again every round


def test_the_upgrades_say_when_loot_has_nowhere_to_go(monkeypatch):
    from types import SimpleNamespace

    from farmbot.tasks import upgrade
    from farmbot.tasks.search import Loot

    game = SimpleNamespace(has=lambda name: True, zoom_out=lambda: None, clock=lambda: 0.0, unupgradable={})
    monkeypatch.setattr(upgrade, "close_all_windows", lambda g: None)
    monkeypatch.setattr(upgrade, "deselect", lambda g: None)
    monkeypatch.setattr(upgrade, "goblins", lambda g: set())
    monkeypatch.setattr(upgrade, "open_tab", lambda g, tab, lst=None: None)
    monkeypatch.setattr(upgrade, "_list_open", lambda g, lst: True)
    monkeypatch.setattr(upgrade, "set_filter", lambda g, r, k, sort, lst: False)  # nothing of any kind
    cfg = Config()
    cfg.upgrade.enabled = True
    cfg.upgrade.pets = cfg.upgrade.heroes = cfg.upgrade.lab = cfg.upgrade.new_buildings = False
    cfg.upgrade.apprentice = cfg.upgrade.lab_assistant = False  # (no screen to look for them on)

    def idle(free, total, opens=True):
        monkeypatch.setattr(upgrade, "free_builders", lambda g: free)
        monkeypatch.setattr(upgrade, "_open_list", lambda g: opens)
        report: dict = {}
        assert upgrade.upgrade(game, cfg, lambda *a: Loot(9_000_000, 9_000_000, 0), {"gold", "elixir"},
                               total=total, report=report) == 0
        return report.get("idle", False)

    assert idle(free=4, total=5)  # looked through with builders free: nothing to start
    assert idle(free=1, total=2)  # two builders, the Town Hall has one and the other is kept free
    assert idle(free=0, total=5)  # all working
    assert not idle(free=None, total=5)  # the builders couldn't be read: not known
    assert not idle(free=4, total=5, opens=False)  # nor when the list didn't open
    game.unupgradable[("gold", 5_000, ())] = 99.0  # a row that wouldn't upgrade a moment ago: not "nothing left"
    assert not idle(free=4, total=5)


def test_farming_again_is_said_once_after_a_rest(tmp_path):
    bot, cfg, round_, rests, sent, clock = _resting_bot(tmp_path, _upgrading(left=3600))
    assert [round_(), round_(), round_()] == [False, False, True]
    assert round_(idle=False) is False and sent[-1] == "Farming again"
    assert round_(idle=False) is False and sent.count("Farming again") == 1


def test_the_upgrades_report_nothing_to_start_only_when_they_looked(monkeypatch):
    from types import SimpleNamespace

    from farmbot.tasks import upgrade
    from farmbot.tasks.build_list import Row

    monkeypatch.setattr(upgrade, "open_tab", lambda g, tab, lst=None: None, raising=False)
    monkeypatch.setattr(upgrade, "_list_open", lambda g, lst: True)
    monkeypatch.setattr(upgrade, "set_filter", lambda g, r, k, sort, lst: False)  # nothing of any kind
    game = SimpleNamespace(has=lambda name: False)
    seen = {}
    assert upgrade._buildings(game, ["defense", "resource"], ["gold", "elixir"], {"gold": 9, "elixir": 9}, 2, None,
                              upgrade.HOME, seen) == 0
    assert seen == {"looked": True}
    # A row that won't upgrade isn't "nothing left".
    monkeypatch.setattr(upgrade, "set_filter", lambda g, r, k, sort, lst: True)
    rows = [Row("gold", 5, 0, 0, 10)]
    monkeypatch.setattr(upgrade, "first_affordable", lambda g, budget, lst, skip=None, **k: next(
        (r for r in rows if not __import__("farmbot.tasks.build_list", fromlist=["x"]).passed_over(r, skip)), None))
    monkeypatch.setattr(upgrade, "_spend", lambda *a: upgrade.FAILED)
    seen = {}
    upgrade._buildings(game, [None], ["gold"], {"gold": 9}, 2, None, upgrade.HOME, seen)
    assert seen.get("failed")
    # The list lost midway: nothing is known.
    monkeypatch.setattr(upgrade, "_list_open", lambda g, lst: False)
    seen = {}
    upgrade._buildings(game, [None], ["gold"], {"gold": 9}, 2, None, upgrade.HOME, seen)
    assert seen.get("broken") and not seen.get("looked")
