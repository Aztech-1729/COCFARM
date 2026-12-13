"""Switching accounts when full: the Switch ID list read (its white cards,
the names on them), the card picked, and the bot going on with the next
account until every one is full."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from farmbot import accounts, instances, screens
from farmbot.config import Config
from farmbot.tasks import switch_account
from farmbot.tasks.switch_account import Card

H, W = 920, 1177
CARDS = [(555, 156, 597, 143), (555, 333, 597, 143), (555, 582, 597, 142)]  # Ava, Max, then "Log in"


def switch_list() -> np.ndarray:
    """The Switch ID list as the game draws it: blue on the left, a light
    grey list on the right with white cards (rounded)."""
    screen = np.zeros((H, W, 3), np.uint8)
    screen[:, :530] = (140, 60, 20)
    screen[:, 530:] = (242, 242, 242)
    for x, y, w, h in CARDS:
        cv2.rectangle(screen, (x + 12, y), (x + w - 12, y + h), (255, 255, 255), -1)
        cv2.rectangle(screen, (x, y + 12), (x + w, y + h - 12), (255, 255, 255), -1)
        cv2.circle(screen, (x + 80, y + h // 2), 45, (90, 140, 200), -1)  # the avatar
        cv2.putText(screen, "Name", (x + 160, y + 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    return screen


LINES = [  # what the OCR reads there: (x, y, w, h, text)
    (700, 180, 270, 26, "SunnyPineapple"), (750, 220, 33, 18, "Ava"), (700, 260, 140, 16, "Town Hall: 12"),
    (700, 360, 300, 26, "QuietRiverFox"), (750, 400, 45, 18, "Max"), (700, 438, 140, 16, "Town Hall: 15"),
    (735, 645, 290, 26, "Log in to Supercell ID"), (800, 80, 130, 18, "SWITCH ID"),
]


def test_the_cards_are_found_by_their_shape():
    boxes = switch_account.card_boxes(switch_list())
    assert len(boxes) == 3
    for (x, y, w, _h), want in zip(boxes, CARDS):
        assert abs(x - want[0]) <= 2 and abs(y - want[1]) <= 2 and abs(w - want[2]) <= 3


def test_only_cards_with_names_are_accounts():
    cards = switch_account.cards_in(switch_account.card_boxes(switch_list()), LINES)
    assert [c.lines for c in cards] == [("SunnyPineapple", "Ava", "Town Hall: 12"),
                                        ("QuietRiverFox", "Max", "Town Hall: 15")]  # never "Log in" nor the title
    assert cards[0].names("Ava") and cards[0].names("ava") and not cards[0].names("Max")
    assert cards[1].names("Max") and not cards[1].names("")
    assert cards[0].key == "sunnypineapple"


def test_ocr_lines_are_parsed_and_scaled_back():
    out = "100 50 40 20\tAva\r\nbad line\n10 10 10\tshort\n300 120 80 24\tTown Hall: 9\n"
    assert accounts.parse_lines(out, zoom=2) == [(50, 25, 20, 10, "Ava"), (150, 60, 40, 12, "Town Hall: 9")]


def test_a_line_missed_without_the_emoji_is_read_again_as_shown(monkeypatch):
    # Read with the emoji taken out, Max's name is missed; read as it shows,
    # it's there. "Log in" read as two lines then stays no account.
    screen = switch_list()
    reads = []

    def read_lines(picture, zoom=1.0):
        coloured = bool((cv2.cvtColor(picture, cv2.COLOR_BGR2HSV)[:, :, 1] > 60).any())
        reads.append(coloured)
        lines = [(x - CARDS[0][0], y, w, h, text) for x, y, w, h, text in LINES]  # (read right of the cards' left)
        if not coloured:
            return [line for line in lines if line[4] != "Max"]
        return [*lines, (735 - CARDS[0][0], 610, 90, 18, "Help")]

    monkeypatch.setattr(accounts, "read_lines", read_lines)
    game = FakeGame()
    game.refresh = lambda: screen
    cards = switch_account.read_cards(game)
    assert [c.lines for c in cards] == [("SunnyPineapple", "Ava", "Town Hall: 12"),
                                        ("QuietRiverFox", "Max", "Town Hall: 15")]
    assert reads == [False, True]


def test_emoji_are_taken_out_whole_and_the_letters_kept():
    card = np.full((60, 200, 3), 255, np.uint8)
    cv2.putText(card, "Ab", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (120, 120, 120), 2)
    cv2.rectangle(card, (120, 15), (150, 45), (30, 180, 240), -1)  # an emoji: coloured...
    cv2.line(card, (120, 15), (150, 45), (150, 150, 150), 2)  # ...with grey in it
    plain = switch_account.without_emoji(card)
    assert (plain[10:50, 115:156] == 255).all()
    assert (plain[:, :100] == card[:, :100]).all()


def test_marks_left_of_an_emoji_are_dropped():
    assert switch_account.tidy("Gold — Label") == "Gold Label"
    assert switch_account.tidy("• Ko  oR *") == "Ko oR"
    assert switch_account.tidy("Ai: Easy") == "Ai: Easy" and switch_account.tidy("Baby.Carbon") == "Baby.Carbon"
    assert switch_account.tidy("* —") == ""


def test_a_list_read_whole_is_not_read_twice(monkeypatch):
    screen = switch_list()
    reads = []
    monkeypatch.setattr(accounts, "read_lines", lambda picture, zoom=1.0: reads.append(1) or
                        [(x - CARDS[0][0], y, w, h, text) for x, y, w, h, text in LINES])
    game = FakeGame()
    game.refresh = lambda: screen
    assert len(switch_account.read_cards(game)) == 2 and len(reads) == 1


class FakeGame:
    """Just what the switch does on the list: taps and swipes noted."""

    size = (W, H)

    def __init__(self):
        self.taps, self.swipes = [], []

    def has(self, name):
        return True

    def tap(self, x, y, jitter=0):
        self.taps.append((x, y))

    def swipe(self, *a):
        self.swipes.append(a)

    def wait(self, *a, **k):
        pass


def _card(name: str, y: int, scid: str | None = None) -> Card:
    return Card(555, y, 597, 143, (scid or f"{name}Id", name, "Town Hall: 10"))


def test_the_first_account_not_avoided_is_tapped(monkeypatch):
    game = FakeGame()
    monkeypatch.setattr(switch_account, "open_list", lambda g: True)
    monkeypatch.setattr(switch_account, "read_cards", lambda g: [_card("Ava", 156), _card("Max", 333)])
    picked = switch_account.switch(game, lambda c: c.names("Ava"))
    assert picked.names("Max") and game.taps == [(555 + 597 // 2, 333 + 143 // 2)]
    assert not game.swipes  # (the account was in view)


def test_with_every_account_avoided_the_list_is_closed(monkeypatch):
    game = FakeGame()
    closed = []
    monkeypatch.setattr(switch_account, "open_list", lambda g: True)
    monkeypatch.setattr(switch_account, "read_cards", lambda g: [_card("Ava", 156), _card("Max", 333)])
    monkeypatch.setattr(switch_account, "close_list", lambda g: closed.append(True))
    assert switch_account.switch(game, lambda c: True) is None
    assert closed and not game.taps
    assert not game.swipes  # every card in view, high on the screen: nothing more below


def test_a_long_list_is_scrolled_for_more(monkeypatch):
    game = FakeGame()
    pages = iter([[_card(n, 120 + 160 * i) for i, n in enumerate(("Ava", "Max", "Kit", "Lee"))],
                  [_card(n, 120 + 160 * i) for i, n in enumerate(("Kit", "Lee", "Sam", "Joy"))]])
    monkeypatch.setattr(switch_account, "open_list", lambda g: True)
    monkeypatch.setattr(switch_account, "read_cards", lambda g: next(pages))
    picked = switch_account.switch(game, lambda c: not c.names("Joy"))
    assert picked.names("Joy") and len(game.swipes) == 1
    x1, y1, x2, y2, _ = game.swipes[0]
    assert x1 == x2 and y1 > y2  # up the list: further down it shows


def test_nothing_is_tapped_when_the_list_does_not_open(monkeypatch):
    game = FakeGame()
    monkeypatch.setattr(switch_account, "open_list", lambda g: False)
    assert switch_account.switch(game, lambda c: False) is None and not game.taps


# ---- the bot


def _bot(make_game, monkeypatch, names: list[str], in_list: list[str], switch_on: bool = True,
         shown: dict[str, str] | None = None):
    """A bot on account names[0]; the game's list holds ``in_list`` (``shown``:
    an account's name as OCR reads it on its card). Each switch puts the
    account picked in the game."""
    from farmbot.bot import Bot
    from test_accounts import village

    playing = {"name": names[0]}
    lists = []
    game, _ = make_game(lambda d: village(playing["name"]))
    cfg = Config()
    monkeypatch.setattr(instances, "switching", lambda root=None: switch_on)
    bot = Bot(game, cfg, on_account=lambda mask, picture=None: playing["name"],
              on_switch_list=lambda names, whole, full: lists.append((names, whole, full)))
    monkeypatch.setattr(screens, "settle", lambda g, steps=None: screens.Screen.HOME)
    tried = []

    def switch(g, avoid, seen=None):
        cards = [_card((shown or {}).get(name, name), 156 + 160 * i, f"{name}Id") for i, name in enumerate(in_list)]
        if seen is not None:
            seen.extend(cards)
        for name, card in zip(in_list, cards):
            if not avoid(card):
                tried.append(name)
                playing["name"] = name
                return card
        return None

    monkeypatch.setattr(switch_account, "switch", switch)
    game.refresh()
    bot.check_account()
    bot.lists_seen = lists
    return bot, tried


def test_a_full_account_hands_over_to_the_next_until_all_are_full(make_game, monkeypatch):
    bot, tried = _bot(make_game, monkeypatch, ["Ava"], ["Ava", "Max", "Kit"])
    sent = []
    monkeypatch.setattr(bot.notifier, "send", lambda title, *a, **k: sent.append(title))
    assert bot._account == "Ava"
    assert bot._switch_when_full() and bot._account == "Max" and tried == ["Max"]
    assert "Switching accounts" in sent
    assert bot._switch_when_full() and bot._account == "Kit"
    assert not bot._switch_when_full()  # Ava, Max and Kit all full: the farm stops as before
    assert bot._full_accounts == {"Ava", "Max", "Kit"}


def test_an_account_another_farm_plays_is_left_alone(make_game, monkeypatch):
    bot, tried = _bot(make_game, monkeypatch, ["Ava"], ["Ava", "Max", "Kit"])
    monkeypatch.setattr(instances, "account_taken", lambda name: name == "Max")
    assert bot._switch_when_full() and bot._account == "Kit" and tried == ["Kit"]


def test_a_card_that_leads_back_to_the_same_account_is_not_tried_again(make_game, monkeypatch):
    # A renamed profile: no card's names say it, so the account in play is tapped once; the
    # game loads the same account, and that card isn't tapped again.
    bot, tried = _bot(make_game, monkeypatch, ["Ava"], ["Ava"])
    bot._account = "Main"
    assert not bot._switch_when_full()
    assert tried == ["Ava"] and bot._switch_dead == {"avaid"} and bot._account == "Main"


def test_a_switch_remembers_which_account_each_supercell_id_loads(make_game, monkeypatch, tmp_path):
    bot, _ = _bot(make_game, monkeypatch, ["Ava"], ["Ava", "Max"], shown={"Max": "Ko -i eR a"})
    bot._supercell_ids = accounts.SupercellIds(tmp_path / accounts.SUPERCELL_IDS)
    monkeypatch.setattr(bot.notifier, "send", lambda *a, **k: None)
    assert bot._switch_when_full() and bot._account == "Max"
    assert bot._supercell_ids.load() == {"maxid": "Max"}


def test_a_card_read_badly_is_known_by_its_supercell_id(make_game, monkeypatch, tmp_path):
    # Kit's name is emoji (read as noise), but its Supercell ID loaded Kit before,
    # and another farm plays Kit now: it's left alone.
    bot, tried = _bot(make_game, monkeypatch, ["Ava"], ["Ava", "Kit", "Max"], shown={"Kit": "Ko -i eR a"})
    bot._supercell_ids = accounts.SupercellIds(tmp_path / accounts.SUPERCELL_IDS)
    bot._supercell_ids.link("kitid", "Kit")
    monkeypatch.setattr(instances, "account_taken", lambda name: name == "Kit")
    monkeypatch.setattr(bot.notifier, "send", lambda *a, **k: None)
    assert bot._switch_when_full() and tried == ["Max"]


def test_supercell_ids_follow_a_profile_renamed_or_deleted(tmp_path):
    profiles = accounts.Profiles(tmp_path)
    ids = profiles.supercell_ids
    ids.link("avaid", "Ava")
    ids.link("maxid", "Max")
    ids.link("maxnewid", "Max")  # (one Supercell ID per account: the newer kept)
    assert ids.load() == {"avaid": "Ava", "maxnewid": "Max"}
    profiles.rename("Ava", "Eve")
    assert ids.load() == {"avaid": "Eve", "maxnewid": "Max"}
    profiles.delete("Max")
    assert ids.load() == {"avaid": "Eve"}


def test_switching_off_stops_as_before(make_game, monkeypatch):
    bot, tried = _bot(make_game, monkeypatch, ["Ava"], ["Ava", "Max"], switch_on=False)
    assert not bot._switch_when_full() and not tried and not bot._full_accounts


def test_a_full_storage_switches_before_stopping(make_game, monkeypatch):
    bot, _ = _bot(make_game, monkeypatch, ["Ava"], ["Ava", "Max"])
    monkeypatch.setattr(bot.notifier, "send", lambda *a, **k: None)
    assert bot._stop_storage_full(["gold", "elixir"]) is False
    assert not bot.storage_full and bot._account == "Max"  # the farm goes on, with Max
    assert bot._stop_storage_full(["gold", "elixir"]) is False
    assert bot.storage_full  # both full: it stops


def test_the_setting_is_kept_with_the_pc_not_the_account():
    assert "profiles" in accounts.SHARED_SECTIONS  # one account with it off would end the chain


def test_the_games_own_panel_counts_as_the_game_in_front(monkeypatch):
    # The Switch ID list is a window of its own: "Panel:<package>/..." in dumpsys.
    from farmbot.device import AdbDevice

    device = AdbDevice("127.0.0.1:5555", "adb", server_port=0)
    for focus, want in (
        ("  mCurrentFocus=Window{2b1 u0 Panel:com.supercell.clashofclans/com.supercell.titan.GameApp}",
         "com.supercell.clashofclans"),
        ("  mCurrentFocus=Window{9c u0 com.supercell.clashofclans/com.supercell.titan.GameApp}",
         "com.supercell.clashofclans"),
        ("  mCurrentFocus=Window{4d u0 com.android.launcher3/com.android.launcher3.Launcher}", "com.android.launcher3"),
    ):
        monkeypatch.setattr(device, "shell", lambda *a, f=focus: f)
        assert device.foreground_package() == want


def test_a_switch_list_left_open_is_closed_on_the_way_home():
    from farmbot.game import T
    from farmbot.tasks import village

    assert village.POPUP_BUTTONS[-1] == T.SWITCH_CLOSE and T.SWITCH_CLOSE in screens.POPUP_BUTTONS


def test_with_every_account_full_the_list_is_not_opened_every_round(make_game, monkeypatch):
    from farmbot import bot as botmod

    bot, tried = _bot(make_game, monkeypatch, ["Ava"], ["Ava", "Max"])
    monkeypatch.setattr(bot.notifier, "send", lambda *a, **k: None)
    looks = []
    real = switch_account.switch
    monkeypatch.setattr(switch_account, "switch", lambda g, avoid, seen=None: looks.append(1) or real(g, avoid, seen))
    bot.config.bot.keep_on_when_full = True
    assert bot._switch_when_full() and bot._account == "Max"
    assert not bot._switch_when_full()  # Ava and Max full: resting on Max
    opened = len(looks)
    for _ in range(3):  # the next rounds, resting
        assert bot._stop_storage_full(["gold"]) is False and bot.resting_full
    assert len(looks) == opened  # not looked at again round after round
    bot.game.clock.now += botmod.SWITCH_AGAIN  # an hour on: upgrades may have spent Ava's loot
    assert bot._switch_when_full() and bot._account == "Ava"


def test_the_bot_tells_the_window_which_accounts_the_list_shows(make_game, monkeypatch):
    bot, _ = _bot(make_game, monkeypatch, ["Ava"], ["Ava", "Max"])
    assert bot._switch_when_full()
    # Each card's village name, in the list's order; a card tapped (not all read, maybe); Ava full.
    assert bot.lists_seen == [(["Ava", "Max"], False, {"Ava"})]
    assert not bot._switch_when_full()  # Max full too: the whole list read, nothing tapped
    assert bot.lists_seen[-1] == (["Ava", "Max"], True, {"Ava", "Max"})


def test_a_cards_village_is_its_second_line():
    assert Card(0, 0, 9, 9, ("SunnyPineapple", "Ava", "Town Hall: 12")).village == "Ava"
    assert Card(0, 0, 9, 9, ("SunnyPineapple", "Town Hall: 12")).village == "SunnyPineapple"  # (one missed)


def test_each_run_reads_which_accounts_the_emulator_holds(make_game, monkeypatch):
    bot, _ = _bot(make_game, monkeypatch, ["Ava"], ["Ava", "Max"])
    monkeypatch.setattr(switch_account, "read_list", lambda g: [_card("Ava", 156), _card("Max", 316)])
    bot._read_switch_list()
    assert bot.lists_seen == [(["Ava", "Max"], True, set())] and bot._switch_accounts == 2


def test_an_emulator_with_one_account_does_not_open_the_list_when_full(make_game, monkeypatch):
    bot, tried = _bot(make_game, monkeypatch, ["Ava"], ["Ava"])
    monkeypatch.setattr(switch_account, "read_list", lambda g: [_card("Ava", 156)])
    bot._read_switch_list()
    assert not bot._switch_when_full() and not tried  # (nothing to switch to: the list isn't opened)


def test_a_list_that_does_not_open_is_tried_once_more(make_game, monkeypatch):
    bot, _ = _bot(make_game, monkeypatch, ["Ava"], ["Ava", "Max"])
    monkeypatch.setattr(switch_account, "read_list", lambda g: None)
    bot._read_switch_list()
    assert not bot._switch_list_read  # next round again
    bot._read_switch_list()
    assert bot._switch_list_read and bot._switch_accounts is None  # left: switching still tries when full


@pytest.mark.parametrize("read", [[], [_card("Ava", 156), Card(555, 333, 597, 143, ("MaxId", "Max"))]],
                         ids=["no cards", "a card read short"])
def test_a_list_read_badly_is_not_kept(make_game, monkeypatch, read):
    bot, _ = _bot(make_game, monkeypatch, ["Ava"], ["Ava", "Max"])
    monkeypatch.setattr(switch_account, "read_list", lambda g: read)
    bot._read_switch_list()
    bot._read_switch_list()
    assert not bot.lists_seen and bot._switch_accounts is None  # (nothing saved; it still switches when full)


def test_the_main_switch_reaches_every_farm(make_game, monkeypatch, tmp_path):
    real = instances.switching
    bot, _ = _bot(make_game, monkeypatch, ["Ava"], ["Ava", "Max"])
    monkeypatch.setattr(instances, "switching", real)
    monkeypatch.setattr(instances, "ROOT", tmp_path)  # (farm 1's folder: every farm's bot runs in COCFARM)
    assert not bot._switching()
    instances.save_switching(True)
    assert bot._switching()


def test_the_list_is_read_without_tapping_an_account(monkeypatch):
    game = FakeGame()
    monkeypatch.setattr(switch_account, "open_list", lambda g: True)
    monkeypatch.setattr(switch_account, "read_cards", lambda g: [_card("Ava", 156), _card("Max", 333)])
    monkeypatch.setattr(switch_account, "close_list", lambda g: None)
    cards = switch_account.read_list(game)
    assert [c.village for c in cards] == ["Ava", "Max"] and not game.taps


def test_the_switch_is_one_for_every_farm(tmp_path):
    assert not instances.switching(tmp_path)
    instances.save_switching(True, tmp_path)
    assert instances.switching(tmp_path)
    instances.save_switching(False, tmp_path)
    assert not instances.switching(tmp_path)


def test_settings_saved_with_the_old_per_farm_switch_still_load(tmp_path):
    from farmbot.config import load_config

    path = tmp_path / "farmbot.toml"
    path.write_text('[profiles]\nswitch_when_full = true\nswitch_list = ["Ava"]\n', encoding="utf-8")
    assert load_config(path).profiles.switch_list == ["Ava"]


def test_read_again_drops_what_the_run_knew(make_game, monkeypatch):
    bot, _ = _bot(make_game, monkeypatch, ["Ava"], ["Ava"])
    monkeypatch.setattr(switch_account, "read_list", lambda g: [_card("Ava", 156)])
    bot._read_switch_list()
    assert bot._switch_accounts == 1 and not bot._switch_when_full()  # (one account: no switching)
    bot._switch_none_at = 5.0
    bot.reread_switch_list.set()  # Read again on the Farms page: an account was added to the game
    bot._forget_switch_list()
    assert not bot.reread_switch_list.is_set() and not bot._switch_list_read
    assert bot._switch_accounts is None and bot._switch_none_at is None
    monkeypatch.setattr(switch_account, "read_list", lambda g: [_card("Ava", 156), _card("Max", 316)])
    bot._read_switch_list()
    assert bot._switch_accounts == 2 and bot.lists_seen[-1] == (["Ava", "Max"], True, set())


# ---- every builder busy (Close/pause between upgrades): another account farms meanwhile


def _busy_bot(make_game, monkeypatch, in_list):
    from datetime import datetime

    bot, tried = _bot(make_game, monkeypatch, [in_list[0]], in_list)
    clock = {"now": datetime(2026, 11, 12, 12)}
    bot._now = lambda: clock["now"]
    sent, stopped, rests = [], [], []
    monkeypatch.setattr(bot.notifier, "send", lambda title, *a, **k: sent.append(title))
    monkeypatch.setattr(bot.game.device, "stop_app", lambda package: stopped.append(package), raising=False)
    bot._rest = rests.append
    bot.checkpoint = lambda: None
    return bot, tried, clock, sent, stopped, rests


def test_every_builder_busy_switches_to_the_next_account_instead_of_pausing(make_game, monkeypatch):
    bot, tried, clock, sent, stopped, rests = _busy_bot(make_game, monkeypatch, ["Ava", "Max", "Kit"])
    t = clock["now"].timestamp()
    assert bot._close_or_pause_until(t + 7200) and bot._account == "Max"
    assert "Switching accounts" in sent and not stopped and not rests  # (no pause: Max farms)
    assert not bot._full_accounts and bot._busy_until == {"Ava": t + 7200}  # (busy, not full)
    assert bot._close_or_pause_until(t + 3600) and bot._account == "Kit"
    # Kit busy too: nothing to switch to, so the game closes until the first of them is free (Max's).
    assert bot._close_or_pause_until(t + 9000) and bot._account == "Kit"
    assert stopped and rests == [3600 + 60]


def test_a_full_account_waits_for_a_busy_one_then_switches_to_it(make_game, monkeypatch):
    from datetime import timedelta

    bot, tried, clock, sent, stopped, rests = _busy_bot(make_game, monkeypatch, ["Ava", "Max"])
    t = clock["now"].timestamp()
    assert bot._close_or_pause_until(t + 3600) and bot._account == "Max"
    # Max full; Ava's builders busy for an hour: not switched to, nor does the farm stop.
    assert bot._stop_storage_full(["gold", "elixir"]) is False
    assert not bot.storage_full and bot._account == "Max" and rests == [3660.0]
    clock["now"] += timedelta(hours=1, minutes=1)  # Ava's upgrade done
    assert bot._stop_storage_full(["gold", "elixir"]) is False
    assert bot._account == "Ava" and not bot.storage_full


def test_an_account_is_gone_back_to_once_its_upgrade_is_done(make_game, monkeypatch):
    from datetime import timedelta

    bot, tried, clock, sent, *_ = _busy_bot(make_game, monkeypatch, ["Ava", "Max"])
    t = clock["now"].timestamp()
    assert bot._close_or_pause_until(t + 3600) and bot._account == "Max"
    assert not bot._switch_back_when_free()  # (Ava still busy: Max farms on)
    clock["now"] += timedelta(hours=1, minutes=1)
    assert bot._switch_back_when_free() and bot._account == "Ava" and tried == ["Max", "Ava"]
    assert not bot._busy_until and not bot._switch_back_when_free()  # (once)


def test_with_switching_off_every_builder_busy_still_pauses(make_game, monkeypatch):
    bot, tried, clock, sent, stopped, rests = _busy_bot(make_game, monkeypatch, ["Ava", "Max"])
    monkeypatch.setattr(instances, "switching", lambda root=None: False)
    t = clock["now"].timestamp()
    assert bot._close_or_pause_until(t + 3600) and bot._account == "Ava" and not tried
    assert stopped and rests == [3660.0]
