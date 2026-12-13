"""Craft Event inputs against synthetic screens, with no emulator or game artwork."""

from datetime import timedelta
import random
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from conftest import FakeClock, FakeDevice
from farmbot.bot import Bot
from farmbot.game import Game, T
from farmbot.tasks import craft
from farmbot.vision import TemplateLibrary, Vision


ORDERS = [(530, 430), (775, 430), (530, 600), (775, 600)]
BOARD_CLOSE = (1085, 215)
POPUP_CLOSE = (850, 320)
STATION = (365, 117)


@pytest.fixture
def event(tmp_path):
    rng = np.random.default_rng(93)
    tiles = {}

    def picture(name, size, colour=(60, 60, 60)):
        w, h = size
        # Different shapes with bright strokes for the actual matcher.
        pattern = rng.integers(0, 60, (h // 4, w // 4), dtype=np.uint8)
        image = (cv2.resize(pattern, (w, h), interpolation=cv2.INTER_NEAREST)[:, :, None] + colour).astype(np.uint8)
        cv2.line(image, (w // 4, h // 2), (3 * w // 4, h // 2), (250, 250, 250), thickness=4)
        path = tmp_path / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), image)
        tiles[name] = image

    def place(image, key, point):
        sprite = tiles[key]
        h, w = sprite.shape[:2]
        x, y = point[0] - w // 2, point[1] - h // 2
        image[y:y+h, x:x+w] = sprite

    picture(T.BATTLE + "/label", (50, 21))
    picture(T.CRAFT_STATION + "/anvil", (52, 40))
    picture(T.CRAFT_EVENT, (130, 30))
    picture(T.CRAFT_ORDER, (129, 42), (30, 155, 60))
    picture(T.CRAFT_MISSING, (340, 32))
    picture(T.CRAFT_CLOSE + "/red", (48, 48), (25, 40, 175))
    home = np.full((920, 1177, 3), 35, np.uint8)
    place(home, T.BATTLE + "/label", (75, 881))
    place(home, T.CRAFT_STATION + "/anvil", STATION)
    board = (home // 2).copy()
    place(board, T.CRAFT_EVENT, (200, 277))
    for position in (*ORDERS, (1020, 600)):  # even a perfect match in the paid column is skipped
        place(board, T.CRAFT_ORDER, position)
    place(board, T.CRAFT_CLOSE + "/red", BOARD_CLOSE)
    missing = board // 2
    place(missing, T.CRAFT_MISSING, (585, 320))
    place(missing, T.CRAFT_CLOSE + "/red", POPUP_CLOSE)
    changed = board.copy()
    changed[306:340, 495:560] = 205  # changed materials in the first slot; button still green

    def replay(frames):
        device = FakeDevice(lambda device: frames[len(device.taps)])
        device.tap_once = device.tap
        clock = FakeClock()
        game = Game(device, Vision(TemplateLibrary(tmp_path)), ui_scale=1, clock=clock, sleep=clock.sleep,
                    rng=random.Random(0))
        return game, device

    return SimpleNamespace(replay=replay, home=home, board=board, missing=missing, changed=changed)


def _near(taps, targets):
    assert len(taps) == len(targets)
    assert all(abs(x - tx) <= 12 and abs(y - ty) <= 12 for (x, y), (tx, ty) in zip(taps, targets))


def test_free_orders_from_home_and_dismiss_their_popups(event):
    frames = [event.home, event.home, event.board, *([event.missing, event.board] * 4), event.home]
    game, device = event.replay(frames)
    bot = SimpleNamespace(game=game, _now=lambda: craft.EVENT_START, _centred=lambda: None)
    Bot._craft_orders(bot)
    expected = [STATION, STATION]
    for order in ORDERS:
        expected += [order, POPUP_CLOSE]
    _near(device.taps, [*expected, BOARD_CLOSE])


def test_changed_order_reveals_another_order_in_the_same_slot(event):
    game, device = event.replay([event.home, event.board, event.changed,
                                *([event.missing, event.changed] * 3), event.home])
    craft.fulfill_orders(game)
    _near(device.taps, [STATION, ORDERS[0], ORDERS[1], POPUP_CLOSE, ORDERS[2], POPUP_CLOSE,
                        ORDERS[3], POPUP_CLOSE, BOARD_CLOSE])


def test_unchanged_order_is_never_retried_in_the_same_pass(event):
    game, device = event.replay([event.home, event.board, event.board, event.home])
    craft.fulfill_orders(game)
    _near(device.taps, [STATION, ORDERS[0], BOARD_CLOSE])


def test_unrecognized_popup_stops_the_pass(event):
    unknown = event.missing.copy()
    unknown[300:340, 400:760] = 10  # the known missing-materials title is gone
    game, device = event.replay([event.home, event.board, unknown])
    with pytest.raises(RuntimeError, match="Orders board did not return"):
        craft.fulfill_orders(game)
    _near(device.taps, [STATION, ORDERS[0]])


@pytest.mark.parametrize("now", [craft.EVENT_START - timedelta(seconds=1), craft.EVENT_END])
def test_outside_event_window_skips_the_job_before_touching_the_game(now):
    assert not craft.available(None, now)


def test_missing_picture_disables_the_job():
    game = SimpleNamespace(has=lambda name: name != T.CRAFT_MISSING)
    assert not craft.available(game, craft.EVENT_START)
