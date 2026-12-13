"""Getting past screens no picture knows, by their buttons' words."""

from farmbot import wordbuttons
from farmbot.geometry import Rect
from farmbot.screens import Screen, settle

from conftest import blank_screen, draw_button


def test_only_safe_words_are_buttons():
    assert wordbuttons.safe_word("Skip") == "skip"
    assert wordbuttons.safe_word("Tap to continue") == "tap to continue"
    assert wordbuttons.safe_word("Tap anywhere to continue") == "tap anywhere to continue"
    assert wordbuttons.safe_word("CONTINUE") == "continue"
    assert wordbuttons.safe_word("Contirue") == "continue"  # the OCR's misreading
    assert wordbuttons.safe_word("Claim Reward!") == "claim reward"
    for never in ("Okay", "Buy", "Upgrade", "Do you want to quit the game?", "Find a Match", "Battle", ""):
        assert wordbuttons.safe_word(never) is None, never
    assert wordbuttons.safe_word("Close the window to continue now") is None  # a sentence, not a button


def test_the_first_safe_word_by_its_order_is_picked():
    lines = [(Rect(10, 10, 50, 20), "Treasure Hunt"), (Rect(900, 800, 60, 30), "Close"),
             (Rect(1050, 720, 50, 25), "Skip")]
    assert wordbuttons.find(lines) == ("skip", Rect(1050, 720, 50, 25))
    assert wordbuttons.find([(Rect(0, 0, 10, 10), "Okay")]) is None


def test_settle_gets_past_a_new_screen_by_its_words(make_game, monkeypatch):
    state = {"new": True}

    def screens(device):
        screen = blank_screen()
        if not state["new"]:
            draw_button(screen, "buttons/battle", 200, 400)
        return screen

    def on_tap(x, y):
        if abs(x - 1100) <= 30 and abs(y - 730) <= 15:
            state["new"] = False

    monkeypatch.setattr(wordbuttons, "read", lambda image: [(Rect(1075, 717, 50, 26), "Skip")] if state["new"] else [])
    game, device = make_game(screens, on_tap=on_tap)
    assert settle(game) is Screen.HOME
    assert any(abs(x - 1100) <= 30 for x, _ in device.taps)
