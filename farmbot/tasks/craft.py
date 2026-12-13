"""The Craft Event: a Crafting Station in the home village for a couple of
weeks (December 2026, and like it every year), its free orders crafted from
materials the station makes.

The station is looked at every few hours, never on a date: when it isn't in
the village the event isn't on, and nothing is tapped. On the Orders board,
a red "!" by a material's count means it's full (more would be wasted): only
then is every free order crafted, in one visit, until none is left that the
materials allow. Craft Pass, Trade, the paid column (a gold Craft with a
lock) and Refresh (a green button too, but it costs gems) are never tapped.
"""

from __future__ import annotations

import logging
from datetime import timedelta

from farmbot.game import Game, T
from farmbot.vision import Match

log = logging.getLogger(__name__)

LOOK_EVERY = timedelta(hours=3)  # the board looked at, at most this often
PICTURES = (T.CRAFT_STATION, T.CRAFT_EVENT, T.CRAFT_ORDER, T.CRAFT_FULL)
STATION_LIKENESS = 0.85  # the anvil (its grass left out): 0.95+ live, 0.47 at best elsewhere
TITLE_LIKENESS = 0.9
# The free Craft button's word and arrow on its green: 0.97+ live; the paid
# column's locked gold Craft 0.73, the gem Refresh left by a crafted order lower.
ORDER_LIKENESS = 0.9
FULL_LIKENESS = 0.85  # the red "!" by a full material: 0.94+ live, the box's badge outside the board 0.67
CLOSE_LIKENESS = 0.8
SETTLE = 0.8  # after each tap, for the board or a window to show
OPEN_TAPS = 2  # a tap on the station collects what it made, if anything: then it's tapped again
MAX_CRAFTS = 8  # crafts tried in one visit at most (the board has four free orders)
SAME_SPOT = 0.5  # of a button's width (and its height up or down): a match that close is the same button


def available(game: Game) -> bool:
    """Every picture the job needs is there."""
    return all(game.has(p) for p in PICTURES)


def station(game: Game) -> Match | None:
    """The Crafting Station on the current screenshot: the event is on."""
    found = game.find_all(T.CRAFT_STATION, STATION_LIKENESS)
    return found[0] if len(found) == 1 else None


def _board(game: Game) -> tuple[Match, Match] | None:
    """The Orders board's title and its red X, if the board is up."""
    title = game.find(T.CRAFT_EVENT, TITLE_LIKENESS)
    if title is None:
        return None
    # Its X: the one to the right of the title and level with the board's top.
    closes = [m for m in game.find_all(T.CLOSE, CLOSE_LIKENESS) if m.x > title.x and m.y < title.y]
    if not closes:
        return None
    return title, min(closes, key=lambda m: title.y - m.y)


def _on_board(match: Match, title: Match, close: Match) -> bool:
    """``match`` is inside the board: right of its title's left edge, left of
    its X, below its top (the board's own bounds, read off the two)."""
    return title.x - title.w <= match.x <= close.x and match.y > close.y


def _full(game: Game, title: Match, close: Match) -> int:
    """How many materials show the red "!" of a full one."""
    return sum(_on_board(m, title, close) for m in game.find_all(T.CRAFT_FULL, FULL_LIKENESS))


def _orders(game: Game, title: Match, close: Match) -> list[Match]:
    """The free orders' Craft buttons, top row first."""
    found = [m for m in game.find_all(T.CRAFT_ORDER, ORDER_LIKENESS) if _on_board(m, title, close)]
    return sorted(found, key=lambda m: (round(m.y / max(m.h, 1)), m.x))


def _same(a: tuple[int, int], b: Match) -> bool:
    return abs(a[0] - b.x) <= SAME_SPOT * b.w and abs(a[1] - b.y) <= b.h


def _settle(game: Game) -> None:
    game.wait(SETTLE, exact=True)
    game.refresh()


def _open(game: Game, anvil: Match) -> tuple[Match, Match]:
    for _ in range(OPEN_TAPS):
        game.tap_match(anvil)
        _settle(game)
        board = _board(game)
        if board is not None:
            return board
        found = station(game)  # (materials collected: the station is still there)
        if found is None:
            break
        anvil = found
    raise RuntimeError("the Crafting Station's Orders board didn't open")


def _dismiss(game: Game, board_close: Match) -> bool:
    """Close a window over the board (materials missing): its red X, not the
    board's. False if there's none."""
    others = [m for m in game.find_all(T.CLOSE, CLOSE_LIKENESS)
              if abs(m.x - board_close.x) > m.w or abs(m.y - board_close.y) > m.h]
    if not others:
        return False
    game.tap_match(max(others, key=lambda m: m.score))
    _settle(game)
    return True


def craft_orders(game: Game) -> int | None:
    """Open the Orders board; with a material full, craft every free order
    the materials allow; close it. The number crafted, or None when the
    station isn't in the village (the event isn't on)."""
    game.refresh()
    anvil = station(game)
    if anvil is None:
        return None
    title, close = _open(game, anvil)
    full = _full(game, title, close)
    crafted = tried = 0
    if not full:
        log.info("Craft Event: no material full yet; nothing crafted")
    skip: list[tuple[int, int]] = []  # buttons that didn't craft (materials missing)
    while full and tried < MAX_CRAFTS:
        left = [m for m in _orders(game, title, close) if not any(_same(p, m) for p in skip)]
        if not left:
            break
        order = left[0]
        game.tap_once(*order.point)
        tried += 1
        _settle(game)
        if _dismiss(game, close):
            # A window over the board, with its own red X: materials missing.
            # (A dimmed board still matches, so its second X is the sign.)
            skip.append(order.point)
            board = _board(game)
            if board is None:
                raise RuntimeError("the Craft board didn't come back after a window over it")
            title, close = board
            continue
        board = _board(game)
        if board is None:
            raise RuntimeError("the Craft board went away after a Craft")
        title, close = board
        if any(_same(order.point, m) for m in _orders(game, title, close)):
            # Still a Craft button there: it didn't craft. (A crafted order
            # leaves Refresh, for gems, never tapped.)
            skip.append(order.point)
            continue
        crafted += 1
    if full:
        log.info("Craft Event: crafted %d free order(s) (%d material(s) were full)", crafted, full)
    game.tap_match(close)
    _settle(game)
    if _board(game) is not None:
        raise RuntimeError("the Craft board didn't close")
    return crafted
