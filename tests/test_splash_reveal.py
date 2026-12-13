"""Opening: the card grows into the window and fades without stalling, so
the window's other start-up work waits until it has gone."""

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from farmbot import splash


def _wait(until, seconds=5.0):
    end = time.monotonic() + seconds
    while not until() and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.005)
    return until()


def test_work_waits_until_the_card_has_gone(monkeypatch):
    monkeypatch.setattr(splash, "_waiting", [])
    splash.application()
    splash.show()
    window = QWidget()
    window.resize(400, 300)
    done = []
    splash.finish(window)
    assert splash.leaving()
    splash.after(lambda: done.append("whats new"))
    assert done == []  # not while the card fades: it would pause there
    assert _wait(lambda: done)
    assert not splash.leaving()
    splash.after(lambda: done.append("later"))  # once it's gone: at once
    assert done == ["whats new", "later"]
    window.close()


def test_with_no_card_nothing_waits():
    assert not splash.leaving()
    done = []
    splash.after(lambda: done.append(1))
    assert done == [1]
