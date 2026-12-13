"""The search's lockout and stuck-screen handling, and leaving a battle's result."""

import cv2
import numpy as np
import pytest

from farmbot import bot as bot_module
from farmbot.bot import Bot
from farmbot.config import Config
from farmbot.tasks import attack, search
from farmbot.vision import TemplateLibrary

from conftest import blank_screen, draw_button, fixture, patch
from test_flow import NEXT_AT, near, next_presses, scout_screen

RETURN_AT = (900, 300)


def white_screen():
    return np.full_like(blank_screen(), 250)


def tapped_return_home(device):
    return any(near(t, RETURN_AT[0] + 30, RETURN_AT[1] + 20) for t in device.taps)


def test_a_white_screen_where_a_base_should_be_is_the_lockout(make_game):
    game, _ = make_game(lambda d: white_screen())
    with pytest.raises(search.SearchBlocked, match="lockout screen detected"):
        search.search(game, Config().search, Config().regions)


def test_return_home_on_the_lockout_screen_is_pressed(make_game):
    def screens(device):
        screen = white_screen()
        draw_button(screen, "buttons/return_home", *RETURN_AT)
        return screen

    game, device = make_game(screens)
    with pytest.raises(search.SearchBlocked):
        search.search(game, Config().search, Config().regions)
    assert tapped_return_home(device)


def test_a_battle_result_instead_of_a_base_goes_home(make_game):
    def screens(device):
        screen = blank_screen()
        draw_button(screen, "buttons/return_home", *RETURN_AT)
        return screen

    game, device = make_game(screens)
    with pytest.raises(search.NextNotFound, match="battle result"):
        search.search(game, Config().search, Config().regions)
    assert tapped_return_home(device)


def test_no_next_is_its_own_error_after_the_longer_wait(make_game):
    game, _ = make_game(lambda d: blank_screen())
    start = game.clock()
    with pytest.raises(search.NextNotFound, match="next button never appeared"):
        search.search(game, Config().search, Config().regions)
    assert game.clock() - start >= search.NEXT_TIMEOUT


def test_a_missed_next_tap_is_tapped_again(make_game):
    # The first tap is lost (the same base shows again); the second works.
    bases = [(1_000, 1_000, 0), (1_000, 1_000, 0), (450_000, 380_000, 2_000)]
    game, device = make_game(lambda d: scout_screen(bases[min(next_presses(d), 2)]))
    assert search.search(game, Config().search, Config().regions) == search.Loot(450_000, 380_000, 2_000)
    assert next_presses(device) == 2


def test_two_bases_with_the_same_loot_are_not_a_stuck_search(make_game):
    def screens(device):
        n = next_presses(device)
        screen = scout_screen((450_000, 380_000, 2_000) if n >= 3 else (1_000, 1_000, 0))
        screen[300:700, 0:1600] = 60 + 50 * n  # another base each time
        return screen

    game, device = make_game(screens)
    assert search.search(game, Config().search, Config().regions).gold == 450_000
    assert next_presses(device) == 3


def test_stuck_search_says_the_next_tap_did_nothing(make_game):
    game, device = make_game(lambda d: scout_screen((1_000, 1_000, 0)))
    with pytest.raises(search.NextDidNothing, match="next tap did not change the base"):
        search.search(game, Config().search, Config().regions)
    assert next_presses(device) == 2  # tapped again once before giving up


def test_unreadable_loot_is_its_own_error(make_game):
    def screens(device):
        screen = blank_screen()
        draw_button(screen, "buttons/next", *NEXT_AT)
        return screen

    game, _ = make_game(screens)
    with pytest.raises(search.LootUnreadable, match="could not read available loot"):
        search.search(game, Config().search, Config().regions)


def test_next_is_looked_for_again_at_a_newly_measured_scale(make_game, monkeypatch):
    state = {"measured": False}

    def screens(device):
        # Next only matches once the scale is measured again (it was drawn at another size).
        return scout_screen((1, 1)) if state["measured"] else blank_screen()

    game, _ = make_game(screens)
    game.ui_scale = 1.0

    def recalibrate(name):
        assert name == "buttons/next"
        state["measured"] = True
        game.refresh()
        return True

    monkeypatch.setattr(game, "recalibrate", recalibrate)
    start = game.clock()
    assert search._wait_for_base(game)
    assert search.RECALIBRATE_AFTER <= game.clock() - start < search.NEXT_TIMEOUT


def test_lockout_closes_the_game_for_three_to_five_minutes(make_game):
    def screens(device):
        screen = blank_screen()
        if device.started:
            draw_button(screen, "buttons/battle", 200, 400)
        return screen

    waits = []
    for seed in range(3):
        game, device = make_game(screens)
        game.rng.seed(seed)
        stop = device.stop_app

        def stop_app(package, device=device, stop=stop):
            stop(package)
            device.package = "com.android.launcher"

        device.stop_app = stop_app
        start = game.clock()
        Bot(game, Config())._wait_out_blocked(search.SearchBlocked("unable"))
        waits.append(game.clock() - start)
        assert device.started
    assert all(bot_module.BLOCKED_WAIT <= w <= bot_module.BLOCKED_WAIT_MAX + 60 for w in waits)
    assert len({round(w) for w in waits}) > 1  # not the same wait every time


def test_no_result_screen_after_a_battle_is_its_own_error(make_game, monkeypatch, tmp_path):
    monkeypatch.setattr(attack, "RESULT_SCREENS", tmp_path / "results")

    def screens(device):
        screen = scout_screen((50_000, 40_000))
        draw_button(screen, "buttons/end_battle", 100, 700)
        return screen

    game, _ = make_game(screens)
    cfg = Config()
    cfg.attack.battle_timeout = 1
    with pytest.raises(attack.ResultNotFound, match="result screen not detected"):
        attack.finish_battle(game, cfg)
    assert list((tmp_path / "results").glob("*.png"))  # the screen it couldn't leave is kept


def test_return_home_is_pressed_until_the_result_goes(make_game):
    state = {"taps": 0}

    def screens(device):
        screen = blank_screen()
        if state["taps"] < 2:  # the first tap is missed
            draw_button(screen, "buttons/return_home", *RETURN_AT)
        return screen

    def on_tap(x, y):
        if near((x, y), RETURN_AT[0] + 30, RETURN_AT[1] + 20):
            state["taps"] += 1

    game, _ = make_game(screens, on_tap=on_tap)
    assert attack.return_home(game)
    assert state["taps"] == 2


def test_a_picture_can_have_other_looks_beside_it(tmp_path):
    cv2.imwrite(str(tmp_path / "next.png"), patch(1))
    (tmp_path / "next").mkdir()
    cv2.imwrite(str(tmp_path / "next" / "mumu.png"), patch(2))
    library = TemplateLibrary(tmp_path)
    assert [p.name for p in library.paths("next")] == ["next.png", "mumu.png"]


def test_an_ad_is_closed_with_its_x_never_its_okay(make_game):
    from farmbot.tasks import village

    badge, okay = (900, 200), (900, 600)  # top-left corners

    def screens(device):
        screen = blank_screen()
        if not device.taps:
            draw_button(screen, "buttons/remove_ads", *badge)
            draw_button(screen, "buttons/okay", *okay)
        return screen

    game, device = make_game(screens)
    assert village.clear_popups(game) == 1
    (x, y), = device.taps
    assert x > badge[0] + 60 and abs(y - (badge[1] + 20)) < 5  # right of the badge: its X
    assert not near((x, y), okay[0] + 30, okay[1] + 20)



def _real_game(real_vision, screens, taps):
    from conftest import FakeClock, FakeDevice
    from farmbot.game import Game

    clock = FakeClock()
    return Game(FakeDevice(screens, lambda x, y: taps.append((x, y))), real_vision, sleep=clock.sleep,
                clock=clock, reference_height=920)


def _refresh_tapped(taps):
    return len(taps) == 1 and 690 < taps[0][0] < 770 and 545 < taps[0][1] < 595  # Refresh, not Cancel


def test_the_new_content_window_is_refreshed_and_the_search_starts_again(real_vision):
    # Seen on Max (18 Nov 2026): after Attack!, "New Content: Builder needs a
    # moment to add new game data to the village... Choose Refresh to reload".
    # Waiting for Next timed out, and the game was restarted as a failed round.
    window, home, taps = fixture("new_content.webp"), fixture("home.webp"), []
    game = _real_game(real_vision, lambda d: (home if taps else window).copy(), taps)
    with pytest.raises(search.GameRefreshed):
        search._wait_for_base(game)
    assert _refresh_tapped(taps)
    assert game.clock() < search.NEW_CONTENT_RELOAD  # (the village was seen: not waited out)


def test_the_new_content_window_on_the_village_is_refreshed_too(real_vision):
    from farmbot.tasks import village

    window, taps = fixture("new_content.webp"), []
    game = _real_game(real_vision, lambda d: window.copy() if not taps else fixture("home.webp"), taps)
    assert village.clear_popups(game, rounds=2) == 1
    assert _refresh_tapped(taps)



def test_an_unanswered_attack_on_the_army_window_is_tapped_again(real_vision):
    # Max, 18 Nov 2026: the My Army window (after Find a Match) stayed up after
    # its Attack! was tapped, by the bot and by hand; a second tap went through.
    from conftest import FakeClock, FakeDevice
    from farmbot.game import Game

    window, base = fixture("army_window_2026.webp"), fixture("sceneries/jungle.webp")
    taps = []
    clock = FakeClock()
    game = Game(FakeDevice(lambda d: base if taps else window, lambda x, y: taps.append((x, y))), real_vision,
                sleep=clock.sleep, clock=clock, reference_height=920, ui_scale=1.0, window_scale=0.94,
                picture_scales={"buttons/attack": 0.66})  # as every 860x672 config has it
    assert search._wait_for_base(game)
    assert len(taps) == 1 and 960 < taps[0][0] < 1075 and 670 < taps[0][1] < 715
    assert clock() < search.ARMY_RETAP + 2


def test_the_army_windows_attack_button_after_find_a_match_is_found(real_vision):
    # Find a Match opens the "My Army" window; its Attack! (bottom right)
    # starts the search (Max, live). Matched at the configs' scale.
    from conftest import FakeClock, FakeDevice
    from farmbot.game import Game, T

    screen = fixture("army_window_2026.webp")
    clock = FakeClock()
    game = Game(FakeDevice(lambda d: screen, lambda x, y: None), real_vision, sleep=clock.sleep, clock=clock,
                reference_height=920, ui_scale=1.0, window_scale=0.94, picture_scales={"buttons/attack": 0.66})
    game.refresh()
    found = game.find(T.ARMY_ATTACK)
    assert found is not None
    x, y = found.point
    assert 960 < x < 1075 and 670 < y < 715
