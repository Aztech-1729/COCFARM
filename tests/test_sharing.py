"""Share codes (Discord, 4 Dec: "a config system for people in the server
to share armies, settings"): the settings worth sharing go in a line of
text; this PC's and this account's never do, and a code is checked as
it's read."""

import base64
import json
import zlib

import pytest

from farmbot import sharing
from farmbot.config import Config


def _private(cfg: Config) -> Config:
    cfg.device.serial = "127.0.0.1:5555"
    cfg.notify.telegram_token = "123:secret"
    cfg.web.token = "secret"
    cfg.storage.gold = 12_000_000
    cfg.bot.update_repo = "jdoe/COCFARM"
    cfg.bot.templates = "C:/Users/jdoe/pictures"
    return cfg


def _code(body: dict) -> str:
    packed = zlib.compress(json.dumps(body).encode())
    return sharing.PREFIX + base64.urlsafe_b64encode(packed).decode().rstrip("=")


def test_a_code_carries_the_settings_and_loads_them_elsewhere():
    mine = _private(Config())
    mine.attack.sides, mine.attack.waves, mine.attack.end_at_stars = ["sw", "se"], 3, 2
    mine.clan.donate_main = ["Archer"]
    mine.search.min_gold = 444_000
    code = sharing.make_code(mine, "all", "Ava's farming")
    shared = sharing.read_code("Here it is:\n" + code[:30] + "\n" + code[30:] + " ")  # (as Discord shows it)
    assert shared.part == "all" and shared.name == "Ava's farming"
    theirs = Config()
    theirs.device.serial, theirs.storage.gold, theirs.bot.update_repo = "127.0.0.1:16384", 5_000_000, "kit/COCFARM"
    loaded = sharing.applied(theirs, shared)
    assert loaded.attack.sides == ["sw", "se"] and loaded.attack.waves == 3 and loaded.attack.end_at_stars == 2
    assert loaded.clan.donate_main == ["Archer"] and loaded.search.min_gold == 444_000
    # Their PC's and account's own stay theirs.
    assert (loaded.device.serial, loaded.storage.gold, loaded.bot.update_repo) == \
        ("127.0.0.1:16384", 5_000_000, "kit/COCFARM")
    assert theirs.attack.waves != 3  # (a copy: the settings in use are untouched until loaded)


def test_nothing_private_goes_in_a_code():
    code = sharing.make_code(_private(Config()), "all")
    text = zlib.decompress(base64.urlsafe_b64decode(code[len(sharing.PREFIX):] + "==")).decode()
    for secret in ("secret", "5555", "12000000", "jdoe"):
        assert secret not in text
    body = json.loads(text)
    assert set(body["settings"]) == set(sharing.PARTS["all"])


def test_an_attack_code_carries_the_attack_settings_only():
    mine = Config()
    mine.attack.waves, mine.search.min_gold = 3, 444_000
    loaded = sharing.applied(Config(), sharing.read_code(sharing.make_code(mine, "attack")))
    assert loaded.attack.waves == 3 and loaded.search.min_gold == Config().search.min_gold


@pytest.mark.parametrize("settings", [
    {"notify": {"telegram_token": "123:x"}},  # a section never shared
    {"device": {"adb_path": "C:/evil.exe"}},
])
def test_a_code_with_settings_that_are_never_shared_is_turned_down(settings):
    with pytest.raises(ValueError, match="shouldn't"):
        sharing.read_code(_code({"part": "all", "name": "", "settings": settings}))


@pytest.mark.parametrize("key, value", [
    ("attack.waves", "lots"),  # another kind than here (an update changed it, or the code was)
    ("attack.sides", "sw"),
    ("attack.speed_up", 1),
    ("attack.sides", [1, {}]),  # inside a list too
    ("zone.exclude", [[0, 0, "x", 1]]),
    ("upgrade.plans", {"Ava": {"walls": [3]}}),
    ("search.min_gold", 10 ** 400),  # (too big for a number)
    ("search.min_gold", float("nan")),
    ("attack.hero_ability_delay", float("-inf")),
    ("attack.placement", "x" * 5000),
])
def test_a_setting_of_another_kind_is_skipped_and_the_rest_loads(key, value):
    section, name = key.split(".")
    settings = {section: {name: value}, "bot": {"collect_every": 3}}
    loaded = sharing.applied(Config(), sharing.read_code(_code({"part": "all", "name": "", "settings": settings})))
    assert getattr(getattr(loaded, section), name) == getattr(getattr(Config(), section), name)  # yours stays
    assert loaded.bot.collect_every == 3


def test_where_files_and_updates_come_from_are_never_taken_from_a_code():
    code = _code({"part": "all", "name": "", "settings": {"bot": {"update_repo": "jdoe/evil", "templates": "C:/x",
                                                                    "collect_every": 3}}})
    loaded = sharing.applied(Config(), sharing.read_code(code))
    assert loaded.bot.update_repo == Config().bot.update_repo and loaded.bot.templates == Config().bot.templates
    assert loaded.bot.collect_every == 3


@pytest.mark.parametrize("text", ["", "hello", sharing.PREFIX + "!!!", sharing.PREFIX + "abcd",
                                  _code({"part": "everything", "settings": {}}), _code(["a list"])])
def test_what_isnt_a_code_is_said_so(text):
    with pytest.raises(ValueError):
        sharing.read_code(text)


def test_a_code_made_to_break_the_reader_is_turned_down():
    raw = '{"part": "all", "name": ' + "[" * 100_000 + "]" * 100_000 + ', "settings": {}}'
    packed = zlib.compress(raw.encode())
    with pytest.raises(ValueError):
        sharing.read_code(sharing.PREFIX + base64.urlsafe_b64encode(packed).decode())


def test_a_code_too_big_unpacked_is_turned_down():
    huge = _code({"part": "all", "name": "x" * (sharing.MAX_SIZE * 2), "settings": {}})
    with pytest.raises(ValueError, match="too big"):
        sharing.read_code(huge)


def test_a_code_from_another_version_skips_settings_this_one_lacks():
    code = _code({"part": "attack", "name": "", "settings": {"attack": {"waves": 2, "not_a_setting_yet": 1}}})
    assert sharing.applied(Config(), sharing.read_code(code)).attack.waves == 2


def test_a_long_name_is_cut_short():
    shared = sharing.read_code(_code({"part": "attack", "name": "Ava " * 50, "settings": {}}))
    assert len(shared.name) <= 40


def test_every_bot_setting_shared_is_one_worth_sharing():
    """A new setting in the bot section goes in codes unless it's listed
    in NOT_SHARED: this list makes adding one a choice."""
    shared = set(json.loads(zlib.decompress(base64.urlsafe_b64decode(
        sharing.make_code(Config(), "all")[len(sharing.PREFIX):] + "==")))["settings"]["bot"])
    for key in shared:
        assert not any(word in key for word in ("path", "repo", "file", "folder", "templates", "token",
                                                "webhook", "serial", "history", "screens", "language", "theme"))
    assert not shared & set(sharing.NOT_SHARED["bot"])


def test_an_army_code_carries_only_the_army_and_its_name():
    mine = _private(Config())
    mine.attack.army = [{"id": 4000008, "count": 10}, {"id": 4000005, "count": 8}]
    mine.attack.army_name = "Max's mix"
    mine.attack.waves = 3
    shared = sharing.read_code(sharing.make_code(mine, "army", "Kit's army"))
    assert shared.part == "army" and shared.name == "Kit's army"
    assert shared.settings == {"attack": {"army": mine.attack.army, "army_name": "Max's mix"}}


def test_an_army_code_with_other_attack_settings_is_turned_down():
    body = {"part": "army", "name": "Kit", "settings": {"attack": {"army": [], "waves": 3}}}
    with pytest.raises(ValueError, match="shouldn't"):
        sharing.read_code(_code(body))
    with pytest.raises(ValueError, match="shouldn't"):
        sharing.read_code(_code({"part": "army", "name": "Kit", "settings": {"zone": {}}}))


def test_the_army_of_an_attack_code_can_be_taken():
    mine = Config()
    mine.attack.army = [{"id": 4000008, "count": 10}, {"id": 4000005, "count": 8}]
    mine.attack.army_name = "Ava's mix"
    named = sharing.army_of(sharing.read_code(sharing.make_code(mine, "attack", "Kit's setup")))
    assert named == ("Kit's setup", [{"id": 4000008, "count": 10}, {"id": 4000005, "count": 8}])
    unnamed = sharing.army_of(sharing.read_code(sharing.make_code(mine, "all")))
    assert unnamed == ("Ava's mix", [{"id": 4000008, "count": 10}, {"id": 4000005, "count": 8}])
    mine.attack.army_name = ""
    assert sharing.army_of(sharing.read_code(sharing.make_code(mine, "army")))[0] == "Shared army"


def test_a_code_without_an_army_has_none_to_take():
    assert sharing.army_of(sharing.read_code(sharing.make_code(Config(), "army", "Kit"))) is None
    assert sharing.army_of(sharing.read_code(sharing.make_code(Config(), "attack"))) is None
    assert sharing.army_of(sharing.read_code(_code({"part": "attack", "name": "", "settings": {}}))) is None


def test_while_the_army_is_switched_off_codes_neither_carry_nor_load_it(monkeypatch):
    from farmbot import army

    monkeypatch.setattr(army, "ENABLED", False)
    cfg = Config()
    cfg.attack.army = [{"id": 4000001, "count": 5}]
    cfg.attack.army_name = "Kit's army"
    shared = sharing.read_code(sharing.make_code(cfg, "attack"))
    assert "army" not in shared.settings["attack"] and "army_name" not in shared.settings["attack"]
    monkeypatch.setattr(army, "ENABLED", True)
    code = sharing.make_code(cfg, "attack")  # (made by a COCFARM with the army on)
    monkeypatch.setattr(army, "ENABLED", False)
    assert "army" not in sharing.read_code(code).settings["attack"]
