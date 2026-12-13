"""Emptying the Clan Castle before a request (clan.empty_castle), on the
game's own screens (Nov 2026): Battle → Edit Army → the castle row's bin →
"Remove troops?" Okay."""

from pathlib import Path

import cv2
import pytest

from farmbot.config import ClanConfig
from farmbot.tasks import clan

SHOTS = Path(__file__).parent / "fixtures" / "castle_empty"
if not SHOTS.is_dir():  # (screenshots aren't published: they show players' names)
    pytest.skip("the castle_empty screenshots aren't available", allow_module_level=True)
SCREENS = {name: cv2.imread(str(SHOTS / f"{name}.png"))
           for name in ("village", "menu", "army_full", "remove", "army_empty", "army_cooldown", "request_window")}

# Where each tap leads, by screen: (x, y) of the button → the next screen.
MOVES = {
    "village": [((85, 880), "menu")],
    "menu": [((123, 876), None)],  # Edit Army: the army window, full or empty
    "army_full": [((869, 605), "remove"), ((1064, 633), "request_window"), ((1083, 213), "menu")],
    "remove": [((731, 567), "army_empty")],
    "army_empty": [((1064, 633), "request_window"), ((1083, 213), "menu")],
    "army_cooldown": [((1083, 213), "menu")],  # (its request button shows a gem price: never tapped)
    "request_window": [((745, 611), None)],  # Send: back to the army window
}
NEAR = 30


def _castle(make_game, full=True, army=None):
    state = {"screen": "village", "army": army or ("army_full" if full else "army_empty"), "taps": []}

    def on_tap(x, y):
        for (bx, by), to in MOVES[state["screen"]]:
            if abs(x - bx) <= NEAR and abs(y - by) <= NEAR:
                state["taps"].append(state["screen"])
                state["screen"] = to or state["army"]
                if to == "army_empty":
                    state["army"] = "army_empty"
                return

    game, device = make_game(lambda d: SCREENS[state["screen"]], on_tap)

    def back():
        if state["screen"] == "menu":
            state["screen"] = "village"
    device.back = back
    return game, state




def test_a_full_castle_is_emptied_and_the_village_shown_again(real_vision):
    from conftest import FakeClock, FakeDevice
    from farmbot.game import Game
    import random

    def make(screens, on_tap=None):
        device = FakeDevice(screens, on_tap)
        clock = FakeClock()
        game = Game(device, real_vision, sleep=clock.sleep, clock=clock, ui_scale=1.0, reference_height=920)
        game.rng = random.Random(0)
        return game, device

    game, state = _castle(make)
    assert clan.empty_castle(game) is True
    assert "remove" in state["taps"]  # the bin's question was answered with Okay
    assert state["screen"] == "village"


def test_an_empty_castle_is_left_and_closed(real_vision):
    from conftest import FakeClock, FakeDevice
    from farmbot.game import Game
    import random

    def make(screens, on_tap=None):
        device = FakeDevice(screens, on_tap)
        clock = FakeClock()
        game = Game(device, real_vision, sleep=clock.sleep, clock=clock, ui_scale=1.0, reference_height=920)
        game.rng = random.Random(0)
        return game, device

    game, state = _castle(make, full=False)
    assert clan.empty_castle(game) is False
    assert "army_empty" in state["taps"]  # its X closed it
    assert state["screen"] == "village"


def _make(real_vision):
    from conftest import FakeClock, FakeDevice
    from farmbot.game import Game
    import random

    def make(screens, on_tap=None):
        device = FakeDevice(screens, on_tap)
        clock = FakeClock()
        game = Game(device, real_vision, sleep=clock.sleep, clock=clock, ui_scale=1.0, reference_height=920)
        game.rng = random.Random(0)
        return game, device
    return make


def test_the_army_window_empties_the_castle_and_requests_in_one_trip(real_vision):
    game, state = _castle(_make(real_vision))
    assert clan.request_from_army(game, ClanConfig(request_troops=True, empty_castle=True)) is True
    assert state["taps"][:4] == ["village", "menu", "army_full", "remove"]  # emptied first...
    assert "request_window" in state["taps"]  # ...then Send
    assert state["army"] == "army_empty" and state["screen"] == "village"


def test_on_cooldown_nothing_is_removed_or_sent(real_vision):
    game, state = _castle(_make(real_vision), army="army_cooldown")
    assert clan.request_from_army(game, ClanConfig(request_troops=True, empty_castle=True)) is False
    assert "remove" not in state["taps"] and "request_window" not in state["taps"]
    assert state["screen"] == "village"


def test_without_emptying_the_army_window_only_requests(real_vision):
    game, state = _castle(_make(real_vision))
    assert clan.request_from_army(game, ClanConfig(request_troops=True)) is True
    assert "remove" not in state["taps"] and "request_window" in state["taps"]
    assert state["army"] == "army_full" and state["screen"] == "village"
