"""The carry-over question is asked on the loading card, not in a box."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QLabel, QPushButton

from farmbot import splash


def _press(words, inspect_card=None):
    def go():
        card = splash._splash
        for button in card.findChildren(QPushButton):
            if button.text() == words and button.isVisible():
                # Capture before clicking in the same event. Independent timers
                # can fire out of order when Windows is busy creating the card.
                if inspect_card is not None:
                    inspect_card()
                button.click()
                return
        raise AssertionError(f"no {words!r} button on the card")
    QTimer.singleShot(50, go)


def test_no_card_asks_nothing(monkeypatch):
    monkeypatch.setattr(splash, "_splash", None)
    assert splash.ask("Bring them over?", ["Yes", "No"]) is None


def test_the_card_asks_takes_the_click_and_goes_back_to_loading():
    card = splash.show()
    assert card is not None
    seen = {}

    def look():
        seen["texts"] = [label.text() for label in card.findChildren(QLabel) if label.isVisible()]
        seen["click_through"] = bool(card.windowFlags() & Qt.WindowType.WindowTransparentForInput)
        seen["asking"] = card.asking

    _press("Start fresh", look)
    assert splash.ask("Your farms are in another folder. Bring them over?",
                      ["Bring them over", "Start fresh"], detail=r"C:\old\COCFARM") == 1
    assert seen == {"texts": ["Your farms are in another folder. Bring them over?", r"C:\old\COCFARM"],
                    "click_through": False, "asking": True}
    # Back to the loading card: click-through again, its question gone.
    assert card.windowFlags() & Qt.WindowType.WindowTransparentForInput
    assert not card.asking and card.mask().isEmpty()
    _press("Bring them over")
    assert splash.ask("Again?", ["Bring them over", "Start fresh"]) == 0
    splash.close()


def test_choices_that_say_what_they_do_are_full_width_rows_and_the_card_fits_them():
    card = splash.show()
    seen = {}

    def look():
        rows = [b for b in card.findChildren(QPushButton) if b.isVisible() and not b.text()]
        close = next(b for b in card.findChildren(QPushButton) if b.text() == "Close")
        seen["rows"] = [[label.text() for label in row.findChildren(QLabel)] for row in rows]
        seen["full_width"] = len({row.width() for row in rows}) == 1 and rows[0].width() > close.width() * 3
        seen["main"] = rows[0].isDefault()
        seen["fits"] = all(row.geometry().bottom() < close.geometry().top() for row in rows) and \
            card.mask().boundingRect().contains(close.mapTo(card, close.rect().bottomRight()))
        rows[1].click()
    QTimer.singleShot(50, look)
    choices = [("Start anyway", "Try once more."), ("Go back to 1.13.0", "No download."),
               ("Download again", "Replaces broken files."), "Close"]
    assert splash.ask("COCFARM didn't finish starting last time.", choices, detail="farmbot.log") == 1
    assert seen == {"rows": [["Start anyway", "Try once more."], ["Go back to 1.13.0", "No download."],
                             ["Download again", "Replaces broken files."]],
                    "full_width": True, "main": True, "fits": True}
    splash.close()
