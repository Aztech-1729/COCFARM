"""The December 2026 Craft Event's free Home Village orders."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import cv2
import numpy as np

from farmbot import screens
from farmbot.game import Game, T
from farmbot.geometry import Rect
from farmbot.vision import Match

log = logging.getLogger(__name__)

EVENT_START = datetime(2026, 12, 10, 8, tzinfo=timezone.utc)
EVENT_END = datetime(2026, 12, 22, 8, tzinfo=timezone.utc)
PICTURES = (T.CRAFT_STATION, T.CRAFT_EVENT, T.CRAFT_ORDER, T.CRAFT_MISSING, T.CRAFT_CLOSE)
# Fractions of the normalized frame. The paid column starts beyond the free slots.
TITLE = (0.06, 0.09, 0.30, 0.32)
BOARD_CLOSE = (0.83, 0.03, 0.98, 0.35)
MISSING_TITLE = (0.20, 0.18, 0.72, 0.46)
MISSING_CLOSE = (0.63, 0.19, 0.81, 0.46)
FREE_SLOTS = ((0.36, 0.35, 0.56, 0.55), (0.56, 0.35, 0.78, 0.55),
              (0.36, 0.56, 0.56, 0.81), (0.56, 0.56, 0.78, 0.81))


def available(game: Game, now: datetime) -> bool:
    return EVENT_START <= now.astimezone(timezone.utc) < EVENT_END and all(game.has(p) for p in PICTURES)


def _region(game: Game, bounds: tuple[float, float, float, float]) -> Rect:
    w, h = game.size
    left, top, right, bottom = bounds
    x, y = round(left * w), round(top * h)
    return Rect(x, y, round(right * w) - x, round(bottom * h) - y)


def _pixels(game: Game, match: Match) -> np.ndarray:
    x, y = match.x - match.w // 2, match.y - match.h // 2
    return game.screen[y:y + match.h, x:x + match.w]


def _visible(game: Game, picture: str, bounds: tuple[float, float, float, float],
             threshold: float = 0.90) -> Match | None:
    # A dimmed title can still correlate well through the modal backdrop.
    matches = [match for match in game.find_all(picture, threshold, _region(game, bounds))
               if np.mean(np.min(_pixels(game, match), axis=2) >= 205) >= 0.015]
    return matches[0] if len(matches) == 1 else None


def _home(game: Game) -> bool:
    return (_visible(game, T.BATTLE, (0, 0.70, 0.25, 1.0)) is not None and
            screens.identify(game, refresh=False) is screens.Screen.HOME)


def _board(game: Game) -> Match | None:
    if _visible(game, T.CRAFT_EVENT, TITLE) is None:
        return None
    return _visible(game, T.CRAFT_CLOSE, BOARD_CLOSE)


def _settle(game: Game) -> None:
    game.wait(0.8, exact=True)
    game.refresh()


def _materials(game: Game, button: Match) -> np.ndarray:
    left = button.x - button.w // 2
    return game.screen[button.y - 3 * button.h:button.y - button.h, left:left + button.w]


def fulfill_orders(game: Game) -> None:
    """Collect at the station, then visit each of the four free slots once."""
    game.refresh()
    if not _home(game):
        return
    for _ in range(2):  # the first tap can collect materials instead of opening Orders
        stations = game.find_all(T.CRAFT_STATION, 0.90, _region(game, (0, 0, 0.73, 0.54)))
        if len(stations) != 1:
            return
        game.tap_match(stations[0])
        _settle(game)
        close = _board(game)
        if close is not None:
            break
        if not _home(game):
            raise RuntimeError("Craft Orders board did not open")
    else:
        return

    attempted = short = 0
    for slot in FREE_SLOTS:
        order = _visible(game, T.CRAFT_ORDER, slot, threshold=0.85)
        if order is None:
            continue
        blue, green, red = cv2.split(_pixels(game, order).astype(np.int16))
        if np.mean((green > red + 12) & (green > blue + 25)) < 0.2:
            continue
        before = _materials(game, order).copy()
        game.tap_once(*order.point)
        attempted += 1
        for _ in range(2):  # allow a slower popup or replacement tile to appear
            _settle(game)
            if _visible(game, T.CRAFT_MISSING, MISSING_TITLE) is not None:
                dismiss = _visible(game, T.CRAFT_CLOSE, MISSING_CLOSE)
                if dismiss is None:
                    raise RuntimeError("Craft materials popup has no recognized close button")
                game.tap_match(dismiss)
                short += 1
                _settle(game)
                close = _board(game)
                break
            close = _board(game)
            if close is not None and np.mean(cv2.absdiff(before, _materials(game, order))) >= 3:
                break
        else:
            # No verified change. Close Orders if it is still visible.
            if close is not None:
                break
        if close is None:
            raise RuntimeError("Craft Orders board did not return after an attempt")

    game.tap_match(close)
    _settle(game)
    if not _home(game):
        raise RuntimeError("Craft Orders board did not close")
    log.info("Craft Event: tried %d free order(s), %d reported missing materials", attempted, short)
