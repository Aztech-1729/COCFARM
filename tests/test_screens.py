"""Naming the screen on show, and getting back to a village from it."""

import pytest

from farmbot.game import Game, T
from farmbot.screens import Screen, StuckError, identify, settle

from conftest import blank_screen, draw_button, fixture


class _Still:
    def __init__(self, screen):
        self.screen = screen

    def screenshot(self):
        return self.screen


# Real screens, most saved when a round failed: each is a case the bot once
# got wrong, kept so it stays fixed.
REAL_SCREENS = {
    "home.webp": Screen.HOME,
    "bb_village.webp": Screen.BUILDER,  # straight after loading: the boat is under the resource bars
    "bb_village_dragged.webp": Screen.BUILDER,
    "bb_start_attack.webp": Screen.POPUP,  # the builder Battle button looks like the home one
    "chest_room.webp": Screen.CHEST,  # the chest's glow used to hide the window picture
    "chest_room_kitchen.webp": Screen.CHEST,  # November 2026: a kitchen, no window (found by its Skip)
    "chest_reward_kitchen.webp": Screen.CHEST,  # its reward, under a bigger Continue
    "chest_room_star_bonus.webp": Screen.CHEST,  # the Star Bonus chest after Claim: "Tap!", no Skip
    "star_bonus_claim.webp": Screen.POPUP,  # November 2026: "Star Bonus received!" closed by Claim, no Okay
    "home_nov2026.webp": Screen.HOME,  # November 2026's update
    "storage_box_gold.webp": Screen.HOME,  # a resource bar's box open over the village
    "pick_reward.webp": Screen.REWARD,  # covers a battle
    "battle_live.webp": Screen.BATTLE,
    "scout.webp": Screen.BATTLE,
    "bb_ready.webp": Screen.BATTLE,
    "bb_stage2.webp": Screen.BATTLE,
    "loading.webp": Screen.UNKNOWN,
    "inactive.webp": Screen.POPUP,  # "Anyone there?" after being idle: Reload Game
    "connection_error.webp": Screen.POPUP,  # "Connection error" while loading: Try Again
}


@pytest.mark.parametrize("name, expected", REAL_SCREENS.items())
def test_real_screens_are_named(real_vision, name, expected):
    game = Game(_Still(fixture(name)), real_vision, reference_height=920)
    assert identify(game) is expected


def test_settle_clears_a_popup_and_returns_home(make_game):
    state = {"popup": True}

    def screens(device):
        screen = blank_screen()
        draw_button(screen, "buttons/battle", 200, 400)
        if state["popup"]:
            draw_button(screen, "buttons/okay", 1000, 500)
        return screen

    def on_tap(x, y):
        if 1000 <= x <= 1060 and 500 <= y <= 540:
            state["popup"] = False

    game, _ = make_game(screens, on_tap=on_tap)
    assert identify(game) is Screen.POPUP
    assert settle(game) is Screen.HOME


def test_settle_reloads_after_being_disconnected_for_inactivity(real_vision):
    from farmbot.game import T

    class Device:  # the real "Anyone there?" popup until Reload Game is tapped, then the village
        def __init__(self):
            self.screen, self.taps = fixture("inactive.webp"), []

        def screenshot(self):
            return self.screen

        def tap(self, x, y):
            self.taps.append((x, y))
            if abs(x - button.x) <= button.w // 2 and abs(y - button.y) <= button.h // 2:
                self.screen = fixture("home.webp")

    device = Device()
    game = Game(device, real_vision, reference_height=920, sleep=lambda s: None)
    button = game.find(T.RELOAD)
    assert button is not None
    assert settle(game) is Screen.HOME and len(device.taps) == 1


def test_settle_leaves_the_results_screen(make_game):
    state = {"home": False}

    def screens(device):
        screen = blank_screen()
        if state["home"]:
            draw_button(screen, "buttons/battle", 200, 400)
        else:
            draw_button(screen, "buttons/return_home", 900, 700)
        return screen

    def on_tap(x, y):
        if 900 <= x <= 960 and 700 <= y <= 740:
            state["home"] = True

    game, _ = make_game(screens, on_tap=on_tap)
    assert settle(game) is Screen.HOME


def test_settle_gives_up_on_a_screen_it_does_not_know(make_game):
    game, _ = make_game(lambda d: blank_screen())
    with pytest.raises(StuckError, match="unknown screen"):
        settle(game)


def test_a_free_confirm_notice_is_closed_but_never_one_showing_gems(real_vision):
    # "The Event has ended ... Confirm" blocks the village; it costs nothing.
    # A Confirm window showing a gem might spend gems: it's left alone.
    import cv2

    from conftest import REPO_TEMPLATES, FakeClock, FakeDevice, fixture
    from farmbot.game import Game
    from farmbot.tasks import village

    def press(screen):
        taps = []
        clock = FakeClock()
        game = Game(FakeDevice(lambda d: screen, lambda x, y: taps.append((x, y))), real_vision,
                    sleep=clock.sleep, clock=clock, reference_height=920)
        village.clear_popups(game, rounds=1)
        return taps

    notice = fixture("event_ended.webp")
    [(x, y)] = press(notice)
    assert 500 < x < 680 and 650 < y < 735  # Confirm
    priced = notice.copy()
    gem = cv2.imread(str(REPO_TEMPLATES / "icons" / "gem.png"))
    small = cv2.resize(gem, None, fx=0.7, fy=0.7)
    priced[600:600 + small.shape[0], 700:700 + small.shape[1]] = small  # "... 50 [gem]"
    assert press(priced) == []


def test_settle_closes_a_battle_menu_left_open_with_back(make_game):
    state = {"menu": True}

    def screens(device):
        screen = blank_screen()
        if state["menu"]:
            draw_button(screen, "buttons/find_match", 300, 600)
        else:
            draw_button(screen, "buttons/battle", 200, 400)
        return screen

    game, device = make_game(screens)
    device.back = lambda: state.update(menu=False) or True
    assert settle(game) is Screen.HOME and not state["menu"]


def test_settle_closes_the_clan_chat_left_open(make_game):
    """Seen live (13 Dec): a step stopped with the clan chat open over the
    village, and settle gave up on it (the village's buttons under it)."""
    state = {"chat": True}

    def screens(device):
        screen = blank_screen()
        if state["chat"]:
            draw_button(screen, "buttons/close_chat", 520, 400)
        else:
            draw_button(screen, "buttons/battle", 200, 400)
        return screen

    def on_tap(x, y):
        if 500 <= x <= 600 and 380 <= y <= 480:
            state["chat"] = False

    game, _ = make_game(screens, on_tap=on_tap)
    assert settle(game) is Screen.HOME and not state["chat"]


def test_settle_never_presses_back_outside_the_battle_menu(make_game):
    pressed = []
    game, device = make_game(lambda device: blank_screen())
    device.back = lambda: pressed.append(1) or True
    with pytest.raises(StuckError):
        settle(game, steps=2)
    assert not pressed


def test_the_kitchen_chest_rooms_continue_is_found(real_vision):
    # November 2026: Continue under the chest's reward got bigger.
    game = Game(_Still(fixture("chest_reward_kitchen.webp")), real_vision, reference_height=920)
    found = game.find(T.CONTINUE)
    assert found is not None and abs(found.x - 577) <= 10 and abs(found.y - 692) <= 10


def test_the_star_bonus_is_claimed(real_vision):
    from farmbot.tasks.village import clear_popups

    class Device(_Still):
        def __init__(self, screen):
            super().__init__(screen)
            self.taps = []

        def tap(self, x, y):
            self.taps.append((x, y))

    device = Device(fixture("star_bonus_claim.webp"))
    game = Game(device, real_vision, reference_height=920)
    clear_popups(game, rounds=1)
    assert device.taps and all(abs(x - 616) <= 30 and abs(y - 696) <= 20 for x, y in device.taps[:1])


def test_settle_claims_the_daily_reward_instead_of_closing_it(tmp_path):
    # Closed on its X, the "Daily Reward!" opened again on every load and the
    # farm ended in Problem ("couldn't get back to a village", issue #45).
    import cv2

    from farmbot.vision import TemplateLibrary, Vision
    from conftest import FakeClock, FakeDevice, paste, patch

    pictures = {"buttons/battle": 1, "buttons/daily_reward_claim": 40, "buttons/close": 41}
    for picture, seed in pictures.items():
        (tmp_path / picture).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(tmp_path / f"{picture}.png"), patch(seed))
    state = {"reward": True, "closed": 0}

    def screens(device):
        screen = blank_screen()
        paste(screen, patch(pictures["buttons/battle"]), 200, 400)
        if state["reward"]:
            paste(screen, patch(pictures["buttons/daily_reward_claim"]), 600, 600)
            paste(screen, patch(pictures["buttons/close"]), 1300, 150)
        return screen

    def on_tap(x, y):
        if 600 <= x <= 660 and 600 <= y <= 640:
            state["reward"] = False
        if 1300 <= x <= 1360 and 150 <= y <= 190:
            state["closed"] += 1  # (the game would show it again on the next load)

    clock = FakeClock()
    game = Game(FakeDevice(screens, on_tap), Vision(TemplateLibrary(tmp_path), default_threshold=0.9),
                sleep=clock.sleep, clock=clock, ui_scale=1.0)
    assert identify(game) is Screen.POPUP
    assert settle(game) is Screen.HOME and state["closed"] == 0


def test_the_clan_chats_request_button_is_found(real_vision):
    # November 2026: Request moved right in a new bar (a sticker button before Challenge's).
    from farmbot.tasks import clan

    game = Game(_Still(fixture("clan_chat_nov2026.webp")), real_vision, reference_height=920)
    found = game.find(T.REQUEST, region=game.region(clan.REQUEST_AREA))
    assert found is not None and abs(found.x - 450) <= 10
    assert game.find(T.CLOSE_CHAT) is not None
