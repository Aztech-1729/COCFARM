"""The Craft Event's free orders, on drawn screens (no game artwork): looked
at every few hours while the station is in the village, crafted only once a
material is full, every free order in one visit, never Refresh or the paid one."""

from datetime import datetime, timedelta
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from conftest import blank_screen, paste
from farmbot.bot import Bot
from farmbot.game import T
from farmbot.tasks import craft

STATION = (365, 160)
TITLE = (200, 280)
BOARD_X = (1085, 215)
ORDERS = [(530, 430), (775, 430), (530, 600), (775, 600)]
PAID = (1020, 600)
FULL = [(110, 680), (300, 680)]
WINDOW_X = (850, 330)


def patch(seed: int, w: int, h: int) -> np.ndarray:
    """A picture that only matches itself, in blocks (plain noise blurs to
    nothing on the matcher's half-size first look)."""
    blocks = np.random.default_rng(seed).integers(0, 256, (h // 4 + 1, w // 4 + 1, 3), dtype=np.uint8)
    return cv2.resize(blocks, ((w // 4 + 1) * 4, (h // 4 + 1) * 4), interpolation=cv2.INTER_NEAREST)[:h, :w]


@pytest.fixture
def event(template_root, make_game):
    pictures = {
        T.CRAFT_STATION + "/anvil": patch(31, 52, 40),
        T.CRAFT_EVENT: patch(32, 130, 30),
        T.CRAFT_ORDER: patch(33, 110, 24),
        T.CRAFT_FULL: patch(34, 24, 24),
        T.CLOSE + "/red": patch(35, 44, 44),
    }
    for name, image in pictures.items():
        path = template_root / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), image)
    refresh, locked = patch(36, 110, 24), patch(37, 110, 24)  # a crafted order's gem Refresh; the paid order

    def place(screen, image, point):
        h, w = image.shape[:2]
        paste(screen, image, point[0] - w // 2, point[1] - h // 2)

    def home():
        screen = blank_screen()
        place(screen, pictures[T.CRAFT_STATION + "/anvil"], STATION)
        return screen

    def board(free=4, full=1, done=None):
        """The board with its first ``4 - free`` orders crafted (Refresh in
        their place), or the orders numbered in ``done``."""
        done = set(range(4 - free)) if done is None else done
        screen = blank_screen()
        place(screen, pictures[T.CRAFT_EVENT], TITLE)
        place(screen, pictures[T.CLOSE + "/red"], BOARD_X)
        for i, point in enumerate(ORDERS):
            place(screen, refresh if i in done else pictures[T.CRAFT_ORDER], point)
        place(screen, locked, PAID)
        for point in FULL[:full]:
            place(screen, pictures[T.CRAFT_FULL], point)
        return screen

    def window(over):
        screen = over.copy()
        place(screen, pictures[T.CLOSE + "/red"], WINDOW_X)
        return screen

    def replay(frames):
        # The screen after each tap: frames[number of taps so far].
        game, device = make_game(lambda device: frames[min(len(device.taps), len(frames) - 1)])
        device.tap_once = device.tap
        return game, device

    return SimpleNamespace(replay=replay, home=home, board=board, window=window)


def _near(taps, targets):
    assert len(taps) == len(targets), taps
    assert all(abs(x - tx) <= 12 and abs(y - ty) <= 12 for (x, y), (tx, ty) in zip(taps, targets)), taps


def test_a_full_material_crafts_every_free_order_in_one_visit(event):
    frames = [event.home(), *(event.board(free=n) for n in (4, 3, 2, 1, 0)), event.home()]
    game, device = event.replay(frames)
    assert craft.craft_orders(game) == 4
    # Each Craft in turn, then the board's X: never a Refresh, never the paid order.
    _near(device.taps, [STATION, *ORDERS, BOARD_X])


def test_nothing_full_closes_the_board_untouched(event):
    game, device = event.replay([event.home(), event.board(full=0), event.home()])
    assert craft.craft_orders(game) == 0
    _near(device.taps, [STATION, BOARD_X])


def test_a_tap_that_collects_materials_is_followed_by_one_that_opens_the_board(event):
    frames = [event.home(), event.home(), event.board(free=1), event.board(free=0), event.home()]
    game, device = event.replay(frames)
    assert craft.craft_orders(game) == 1
    _near(device.taps, [STATION, STATION, ORDERS[3], BOARD_X])


def test_missing_materials_window_is_closed_and_that_order_left(event):
    two = event.board(free=2)
    crafted_last = event.board(done={0, 1, 3})
    frames = [event.home(), two, event.window(two), two, crafted_last, event.home()]
    game, device = event.replay(frames)
    assert craft.craft_orders(game) == 1
    # The third order (first free) can't be made: its window's X, then the fourth.
    _near(device.taps, [STATION, ORDERS[2], WINDOW_X, ORDERS[3], BOARD_X])


def test_an_order_that_stays_is_not_tapped_again(event):
    game, device = event.replay([event.home(), event.board(free=1), event.board(free=1), event.home()])
    assert craft.craft_orders(game) == 0
    _near(device.taps, [STATION, ORDERS[3], BOARD_X])


def test_no_station_no_event_no_taps(event):
    game, device = event.replay([blank_screen()])
    assert craft.craft_orders(game) is None
    assert device.taps == []


def test_a_board_that_never_opens_stops_the_job(event):
    game, device = event.replay([event.home()])
    with pytest.raises(RuntimeError, match="didn't open"):
        craft.craft_orders(game)
    _near(device.taps, [STATION, STATION])


def _bot(game, now, on=True):
    clock = SimpleNamespace(now=now)
    bot = SimpleNamespace(game=game, _now=lambda: clock.now, _centred=lambda: None, _craft_after=None,
                          config=SimpleNamespace(bot=SimpleNamespace(craft_event=on)))
    return bot, clock


def test_the_board_is_looked_at_every_few_hours_not_every_round(event):
    frames = [event.home(), event.board(full=0), event.home(), event.board(full=0), event.home()]
    game, device = event.replay(frames)
    bot, clock = _bot(game, datetime(2027, 12, 12, 9))
    Bot._craft_orders(bot)
    Bot._craft_orders(bot)  # the next round: too soon
    assert len(device.taps) == 2
    clock.now += craft.LOOK_EVERY + timedelta(minutes=1)
    Bot._craft_orders(bot)
    assert len(device.taps) == 4


def test_switched_off_touches_nothing(event):
    game, device = event.replay([event.home(), event.board()])
    bot, _ = _bot(game, datetime(2026, 12, 12, 9), on=False)
    Bot._craft_orders(bot)
    assert device.taps == []
