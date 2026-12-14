import cv2
import numpy as np

from farmbot import accounts
from farmbot.config import Config, load_config, save_config

H = 920
SCALE = H / accounts.BASE_HEIGHT


def village(name: str, seed: int = 0) -> np.ndarray:
    """A green, busy village with ``name`` in white at the top left."""
    rng = np.random.default_rng(seed)
    screen = np.zeros((H, 1600, 3), np.uint8)
    screen[:] = (40, 120, 50)
    screen += rng.integers(0, 40, screen.shape, dtype=np.uint8)
    x, y = round(95 * SCALE), round(57 * SCALE)
    cv2.putText(screen, name, (x, y), cv2.FONT_HERSHEY_DUPLEX, 0.75, (0, 0, 0), 4)  # the outline
    cv2.putText(screen, name, (x, y), cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 2)
    return screen


def test_the_same_name_matches_and_another_does_not():
    rex = accounts.name_mask(village("Rex", 1))
    assert rex is not None
    assert accounts.likeness(rex, accounts.name_mask(village("Rex", 2))) >= accounts.SAME
    for other in ("Chief", "Rexby", "Robin"):
        assert accounts.likeness(rex, accounts.name_mask(village(other))) < accounts.DIFFERENT


def test_names_one_letter_apart_are_different_accounts(tmp_path):
    """Discord, 4 Dec: accounts named alike ("Ivan 1.0", "Ivan 2.0") were taken
    for one another (over 0.85 alike as a whole), so a farm thought another
    played its account. One letter plainly another makes them two."""
    twins = ("Ava 1.0", "Ava 2.0", "Ava 3.0")
    for i, name in enumerate(twins):
        again = accounts.likeness(accounts.name_mask(village(name, 1)), accounts.name_mask(village(name, 2)))
        assert again >= accounts.SAME  # (the same name, read twice)
        for other in twins[i + 1:]:
            assert accounts.likeness(accounts.name_mask(village(name, 1)),
                                     accounts.name_mask(village(other, 2))) < accounts.DIFFERENT
    assert accounts.likeness(accounts.name_mask(village("Max007", 1)),
                             accounts.name_mask(village("Max008", 2))) < accounts.DIFFERENT
    profiles = accounts.Profiles(tmp_path / "profiles")
    config = Config()
    made = [accounts.for_account(profiles, config, accounts.name_mask(village(name, 3)), lambda m, n=name: n)
            for name in twins]
    assert made == [(name, True) for name in twins]  # a profile each
    for name in twins:  # and each account finds its own again
        assert profiles.match(accounts.name_mask(village(name, 4)))[0] == name


def test_no_name_no_mask():
    screen = village("")
    assert accounts.name_mask(screen) is None
    screen[:] = 255  # a white window over it: no letters to cut out either
    assert accounts.name_mask(screen) is None


def test_each_account_gets_its_own_profile(tmp_path):
    profiles = accounts.Profiles(tmp_path / "profiles")
    config = Config()
    config.storage.gold = 12_000_000
    first, made = accounts.for_account(profiles, config, accounts.name_mask(village("Rex")), lambda m: "Rex")
    assert made and first == "Rex"  # named after the account
    assert load_config(profiles.path(first)).storage.gold == 12_000_000  # the settings were this account's
    again, made = accounts.for_account(profiles, config, accounts.name_mask(village("Rex", 5)), lambda m: 1 / 0)
    assert again == first and not made
    second, made = accounts.for_account(profiles, config, accounts.name_mask(village("Chief")), lambda m: "")
    assert made and second == "Account 1"  # a name the OCR couldn't read
    third, made = accounts.for_account(profiles, config, accounts.name_mask(village("Robin")), lambda m: "rex")
    assert made and third == "rex 2"  # another account with a name already taken
    assert load_config(profiles.path(second)).storage.gold == 0  # its own storages are read again
    assert config.storage.gold == 12_000_000  # the settings in use are untouched


def test_profiles_keep_the_account_settings_and_share_the_pc_ones(tmp_path):
    main_path = tmp_path / "farmbot.toml"
    main = Config()
    main.device.serial = "127.0.0.1:5555"
    save_config(main, main_path)
    profiles = accounts.Profiles.beside(main_path)
    other = Config()
    other.builder.collect_every = 2
    profiles.create("Rex", other)
    main.profiles.active = "Rex"
    save_config(main, main_path)

    config = accounts.load_active(main_path)
    assert config.builder.collect_every == 2 and config.device.serial == "127.0.0.1:5555"
    config.builder.collect_every = 4  # the account's
    config.device.serial = "127.0.0.1:5565"  # the PC's
    accounts.save_active(config, main_path)
    assert load_config(profiles.path("Rex")).builder.collect_every == 4
    saved = load_config(main_path)
    assert saved.device.serial == "127.0.0.1:5565" and saved.builder.collect_every == Config().builder.collect_every

    held = Config()  # what the window and the bot hold on to
    held.bot.theme = "dark"
    accounts.take(load_config(profiles.path("Rex")), held)
    assert held.builder.collect_every == 4 and held.bot.theme == "dark"


def test_the_language_is_cocfarm_wide_not_the_profile_s(tmp_path):
    """The window's language is read from the main file at start-up, so a
    change made while a profile is active must land there, and an older
    profile file's language must not win over it."""
    main_path = tmp_path / "farmbot.toml"
    save_config(Config(), main_path)
    profiles = accounts.Profiles.beside(main_path)
    profiles.create("Ava", Config())  # an older profile: its file says "en"
    main = load_config(main_path)
    main.profiles.active = "Ava"
    save_config(main, main_path)

    config = accounts.load_active(main_path)
    config.bot.language = "de"
    accounts.save_active(config, main_path)
    assert load_config(main_path).bot.language == "de"
    assert accounts.load_active(main_path).bot.language == "de"

    held = Config()  # switching account keeps the window's language
    held.bot.language = "de"
    accounts.take(load_config(profiles.path("Ava")), held)
    assert held.bot.language == "de"


def test_a_profile_copied_to_another_keeps_its_storage_sizes(tmp_path):
    profiles = accounts.Profiles(tmp_path)
    shared = Config()
    shared.device.serial = "127.0.0.1:5555"
    main = Config()
    main.builder.collect_every = 3
    main.walls.keep_gold = 0.4
    main.storage.gold = 21_000_000
    alt = Config()
    alt.storage.gold = 8_000_000
    profiles.create("Rex", main)
    profiles.create("Alt", alt)
    profiles.copy("Rex", "Alt", shared)
    copied = load_config(profiles.path("Alt"))
    assert copied.builder.collect_every == 3 and copied.walls.keep_gold == 0.4
    assert copied.storage.gold == 8_000_000  # Alt's own storages
    assert load_config(profiles.path("Rex")).storage.gold == 21_000_000


def test_new_accounts_start_from_the_starred_profile(tmp_path):
    profiles = accounts.Profiles(tmp_path)
    starred = Config()
    starred.builder.collect_every = 2
    starred.storage.gold = 21_000_000
    profiles.create("Main", starred, accounts.name_mask(village("Main")))
    config = Config()  # the settings in use: another profile's
    config.builder.collect_every = 9
    config.profiles.active = "Other"
    config.profiles.default = "Main"
    name, made = accounts.for_account(profiles, config, accounts.name_mask(village("Chief")), lambda m: "Chief")
    fresh = load_config(profiles.path(name))
    assert made and fresh.builder.collect_every == 2  # the starred one's settings
    assert fresh.storage.gold == 0  # but its own storages, read again
    assert fresh.profiles.default == "Main" and fresh.profiles.active == ""
    config.profiles.default = "Gone"  # starred, then deleted: the settings in use
    name, made = accounts.for_account(profiles, config, accounts.name_mask(village("Robin")), lambda m: "Robin")
    assert made and load_config(profiles.path(name)).builder.collect_every == 9


def test_rename_and_delete(tmp_path):
    profiles = accounts.Profiles(tmp_path)
    profiles.create("Account 1", Config(), accounts.name_mask(village("Rex")))
    assert profiles.rename("Account 1", "Main: Rex") == "Main Rex"  # no characters Windows can't name a file with
    assert profiles.names() == ["Main Rex"] and profiles.mask("Main Rex") is not None
    profiles.create("Alt", Config())
    try:
        profiles.rename("Alt", "main rex")
        raise AssertionError("two profiles with one name")
    except ValueError:
        pass
    profiles.delete("Main Rex")
    assert profiles.names() == ["Alt"]


def test_the_bot_switches_profile_when_another_account_is_in(make_game):
    from farmbot.bot import Bot

    names = iter(["Rex"] * 3 + ["Chief"] * 10)
    game, _ = make_game(lambda d: village(next(names)))
    asked = []

    def on_account(mask, picture=None):
        asked.append(mask)
        return "Account 1" if len(asked) == 1 else "Account 2"

    bot = Bot(game, Config(), on_account=on_account)
    game.refresh()
    assert bot.check_account()  # the first look picks a profile
    bot._since_home_collect = 3
    game.refresh()
    assert not bot.check_account() and len(asked) == 1  # same name: nothing to ask
    game.refresh()
    assert bot.check_account() and len(asked) == 2  # another account
    assert bot._since_home_collect is None  # what it knew was about the other account


def test_windows_reads_the_player_name():
    import sys
    if sys.platform != "win32":
        return
    assert accounts.read_name(accounts.name_mask(village("Chief Bob"))) == "Chief Bob"


def test_a_builder_round_checks_the_account_after_sailing_over(make_game, monkeypatch):
    from farmbot import screens
    from farmbot.bot import Bot
    from farmbot.tasks import builder

    game, _ = make_game(lambda d: village("Rex"))
    cfg = Config()
    cfg.bot.mode = "builder"
    asked = []
    bot = Bot(game, cfg, on_account=lambda mask, picture=None: asked.append(mask) or "Rex")
    monkeypatch.setattr(screens, "settle", lambda g, steps=None: screens.Screen.HOME)
    monkeypatch.setattr(builder, "go_to_builder_base", lambda g: True)
    monkeypatch.setattr(bot, "ensure_game_running", lambda: None)

    def stop_here(*a, **k):
        raise RuntimeError("past the check")

    monkeypatch.setattr(builder, "collect_resources", stop_here)
    try:
        bot.builder_cycle()
    except RuntimeError:
        pass
    assert asked  # the round that started in the home village looked too


def test_an_account_made_without_its_name_is_named_once_it_is_read(tmp_path):
    # "Account 1": Windows couldn't read the name when the profile was made.
    profiles = accounts.Profiles(tmp_path / "profiles")
    profiles.create("Account 1", Config())
    profiles.create("Rex", Config())
    mask = np.zeros((10, 10), np.uint8)
    assert accounts.read_later(profiles, "Account 1", mask, namer=lambda m: "Max") == "Max"
    assert accounts.read_later(profiles, "Account 1", mask, namer=lambda m: "") is None  # still unreadable
    assert accounts.read_later(profiles, "Account 1", mask, namer=lambda m: "rex") is None  # another's name
    assert accounts.read_later(profiles, "Rex", mask, namer=lambda m: "Max") is None  # named already: left alone


def test_the_name_is_read_from_the_picture_and_else_the_mask(monkeypatch):
    import numpy as np
    from farmbot import accounts
    picture = np.full((26, 40), 128, np.uint8)
    picture[8:18, 14:26] = 250  # grey, not a 0/255 mask
    mask = np.zeros((10, 12), np.uint8)
    mask[2:8, 2:10] = 255
    reads = {"picture": "MOON", "mask": "W"}
    monkeypatch.setattr(accounts, "read_name", lambda m: reads["picture"] if m is picture else reads["mask"])
    assert accounts.namer_for(picture)(mask) == "MOON"
    reads["picture"] = ""
    assert accounts.namer_for(picture)(mask) == "W"  # the picture read nothing: the mask
    assert accounts.namer_for(None)(mask) == "W"


def test_the_name_picture_is_grey_with_room_around_it():
    import numpy as np
    from farmbot import accounts
    screen = np.full((672, 860, 3), 40, np.uint8)
    import cv2
    cv2.putText(screen, "ABC", (96, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)  # right of the badge
    picture = accounts.name_picture(screen)
    assert picture is not None and picture.ndim == 2 and len(np.unique(picture)) >= 2
    assert picture.shape[1] >= 44 and accounts.name_mask(screen) is not None


def test_a_second_farm_on_an_account_closes_its_game_and_stops(make_game, monkeypatch):
    # Farm 4 plays Rex; farm 3's emulator opened Rex too: farm 3 closes the
    # game (handing the account back) and stops, before its round.
    import pytest

    from farmbot import instances, screens
    from farmbot.bot import Bot, SameAccount

    monkeypatch.setattr(instances, "accounts_playing", {4: "Rex"})
    monkeypatch.setattr(instances, "current", lambda: 3)
    game, device = make_game(lambda d: village("Rex"))
    stopped = []
    monkeypatch.setattr(game.device, "stop_app", stopped.append)
    cfg = Config()
    cfg.bot.mode = "builder"  # (checked before sailing, too)
    bot = Bot(game, cfg, on_account=lambda mask, picture=None: "Rex")
    monkeypatch.setattr(screens, "settle", lambda g, steps=None: screens.Screen.HOME)
    monkeypatch.setattr(bot, "ensure_game_running", lambda: None)
    game.refresh()
    with pytest.raises(SameAccount, match=r"farm 4 \(in this or another COCFARM window\) is already playing the account Rex"):
        bot.cycle()
    assert stopped == [cfg.device.package]
    assert instances.accounts_playing == {4: "Rex"}  # still farm 4's


def test_each_farm_claims_its_own_account(monkeypatch):
    from farmbot import instances

    monkeypatch.setattr(instances, "accounts_playing", {})
    monkeypatch.setattr(instances, "current", lambda: 2)
    assert instances.claim_account("Rex") is None
    assert instances.claim_account("Rex") is None  # its own again
    monkeypatch.setattr(instances, "current", lambda: 3)
    assert instances.claim_account("Chief") is None
    assert instances.claim_account("Rex") == 2
    assert instances.accounts_playing == {2: "Rex", 3: "Chief"}


def test_rename_and_delete_carry_the_army_file(tmp_path):
    profiles = accounts.Profiles(tmp_path / "profiles")
    profiles.create("Ava", Config(), accounts.name_mask(village("Ava")))
    profiles.army_path("Ava").write_text("{}", encoding="utf-8")
    assert profiles.rename("Ava", "Max") == "Max"
    assert profiles.army_path("Max").exists() and not profiles.army_path("Ava").exists()
    profiles.delete("Max")
    assert not profiles.army_path("Max").exists()


def test_copied_previews_without_saving(tmp_path):
    profiles = accounts.Profiles(tmp_path / "profiles")
    ava, max_ = Config(), Config()
    ava.search.min_gold, max_.search.min_gold, max_.storage.gold = 1, 2, 8_000_000
    profiles.create("Ava", ava)
    profiles.create("Max", max_)
    before, after = profiles.copied("Ava", "Max", Config())
    assert before.search.min_gold == 2 and after.search.min_gold == 1
    assert after.storage == before.storage and after.storage.gold == 8_000_000
    assert load_config(profiles.path("Max")).search.min_gold == 2  # nothing saved yet
    profiles.copy("Ava", "Max", Config())
    assert load_config(profiles.path("Max")).search.min_gold == 1


def test_leading_colored_emoji_still_reads_name_mask():
    screen = np.zeros((H, 1600, 3), np.uint8)
    screen[:] = (45, 50, 55)
    x_text, y_text = round(108 * SCALE), round(57 * SCALE)  # col 16 > START_SLACK (12)
    cv2.putText(screen, "TRY AGAIN", (x_text, y_text), cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 2)
    assert accounts.name_mask(screen) is None  # no leading colored symbol: still rejected
    # Yellow bolt in the letter band just left of the white letters.
    bx, by = round(95 * SCALE), round(45 * SCALE)
    cv2.rectangle(screen, (bx, by), (bx + round(8 * SCALE), by + round(14 * SCALE)), (0, 220, 255), -1)
    mask = accounts.name_mask(screen)
    assert mask is not None
    assert accounts.likeness(mask, accounts.name_mask(screen)) >= accounts.SAME
