"""Removing the builder base's obstacles: the first base's trees, Groves,
Trunks and Tree Stumps, the second base's roots and ponds.

Each base is looked at from where the camera stops when dragged to the
map's edge (the first base down and right, the second up and left): the
same view every time, so each base's outline on the screen is fixed. The
second base runs on under the buttons at the bottom and right, so once its
own view has nothing left the map is dragged once more to show the rest.

The map pictures only choose where to tap. What is selected decides: its
panel must show the Remove button, one gold or elixir icon over it and a
price a builder base obstacle costs in that resource, and the resource
must then drop by exactly that price. Removing one needs no free builder,
so they go one after another.
"""
from __future__ import annotations

import difflib
import logging
from dataclasses import replace
from collections.abc import Callable

import cv2
import numpy as np

from farmbot import redact
from farmbot.game import Game, Stopped, T, view_shift
from farmbot.geometry import Rect
from farmbot.tasks import builder
from farmbot.tasks.search import Loot
from farmbot.vision import Match

log = logging.getLogger(__name__)

VIEW = (1177, 920)
MAP = "builder/obstacles/map"  # one folder: every obstacle's pictures (which one doesn't matter)
REMOVE = "obstacles/remove"  # the Remove button is the home village's
ICONS = {"gold": "builder/obstacles/gold", "elixir": "builder/obstacles/elixir"}
SEARCH = Rect(0, 0, 1177, 920)
# Each base's outline in its own view (the camera at the map's edge). An
# obstacle can stand on the grass round a base's floor, so the outline
# runs a little past the outermost ones seen; the scenery beyond (its
# pines, the cliffs' roots) and the gate between the bases stay out (a
# tap on the gate takes the camera to the other base).
FIRST_BASE = np.array([(537, -38), (1033, 335), (573, 680), (77, 308)], np.int32)
SECOND_BASE = np.array([(637, 228), (1133, 600), (680, 940), (183, 568)], np.int32)
# The buttons over the map: an obstacle this near one is left (its tap could land on the button).
HUD = (Rect(15, 25, 110, 110), Rect(15, 155, 190, 85), Rect(18, 405, 108, 110), Rect(15, 728, 145, 185),
       Rect(176, 822, 334, 95), Rect(810, 822, 195, 95), Rect(1018, 695, 145, 218),
       Rect(1052, 405, 112, 112), Rect(880, 15, 290, 155))
HUD_MARGIN = 8
# The second base's south and east under the buttons: the map dragged
# this way (it moves some 1.3 times as far) shows them; how far it went is
# measured, not assumed.
SECOND_LOOK = (-155, -155)
LOOK_FROM = (588, 386)
# Real obstacles came to .77 to 1 of their pictures, nothing else on
# either base above .55; a Small Root's picture is small (the floor came
# to .68 of it, the roots to .80 and more).
CONFIDENCE = .70
PICTURE_CONFIDENCE = {"small_root": .75}
SAME_SPOT = 14  # px: two pictures matching this near each other found the same obstacle
PANEL_CONFIDENCE = .90
TITLE = Rect(385, 646, 408, 46)  # the selected obstacle's name, over its panel (wide: "Overgrown Pond")
ACTION = Rect(460, 750, 175, 50)  # Remove: in the middle, or on the left beside a Move button
CURRENCY = Rect(480, 703, 136, 66)
PANEL = Rect(380, 636, 420, 175)  # the selected obstacle's name and buttons, over the map
# What each costs (seen on BOB, Dec 2026). A price not here isn't paid:
# the obstacle is left, its name and price logged.
NAMES = ("Small Tree", "Tree", "Big Tree", "Grove", "Trunk", "Tree Stump",
         "Small Root", "Root", "Large Root", "Large Pond", "Overgrown Pond")
PRICES = {"elixir": {500, 1_000, 2_000, 10_000, 15_000, 20_000, 30_000, 80_000},
          "gold": {60_000, 90_000}}
TRIES = 4  # candidates tapped in turn without one paid: then this view is done
ROUND_MAX = 60
MOVES = 3  # times a view that moved is put back
GONE = 1.0  # s: a removed obstacle fades off the map


def pictures(game: Game) -> bool:
    return all(game.has(key) for key in (MAP, REMOVE, *ICONS.values()))


def _cutoff(match: Match) -> float:
    stem = match.name.rsplit("/", 1)[-1].split("-")[0]
    return PICTURE_CONFIDENCE.get(stem, CONFIDENCE)


def _on_base(match: Match, outline: np.ndarray, shift: tuple[int, int]) -> bool:
    if cv2.pointPolygonTest(outline + np.array(shift, np.int32), (float(match.x), float(match.y)), False) < 0:
        return False
    left, top = match.x - match.w // 2 - HUD_MARGIN, match.y - match.h // 2 - HUD_MARGIN
    right, bottom = match.x + (match.w + 1) // 2 + HUD_MARGIN, match.y + (match.h + 1) // 2 + HUD_MARGIN
    return not any(left < r.x + r.w and r.x < right and top < r.y + r.h and r.y < bottom for r in HUD)


def on_map(game: Game, outline: np.ndarray, shift: tuple[int, int] = (0, 0)) -> list[Match]:
    """The obstacles the pictures find on the base, best first."""
    lowest = min([CONFIDENCE, *PICTURE_CONFIDENCE.values()])
    found: list[Match] = []
    for m in sorted(game.find_all(MAP, lowest, SEARCH), key=lambda m: -m.score):
        if m.score >= _cutoff(m) and _on_base(m, outline, shift) and not any(
                abs(m.x - f.x) <= SAME_SPOT and abs(m.y - f.y) <= SAME_SPOT for f in found):
            found.append(m)
    return found


def _name(game: Game) -> str | None:
    """The selected obstacle's name, as near as the letters read."""
    r = TITLE
    band = game.screen[r.y:r.y + r.h, r.x:r.x + r.w]
    lines = redact.read_text(redact.light_text(band), 2.0)
    if not lines:
        return None
    text = " ".join(t for _, t in lines).strip().casefold()
    names = {n.casefold(): n for n in NAMES}
    close = difflib.get_close_matches(text, list(names), n=1, cutoff=.6)
    return names[close[0]] if close else None


def quote(game: Game) -> tuple[Match, str, int, str | None] | None:
    """The selected obstacle's Remove button, currency, price and name,
    if its panel shows one Remove, one icon over it and a price read."""
    if game.size != VIEW:
        return None
    actions = game.find_all(REMOVE, PANEL_CONFIDENCE, ACTION)
    if len(actions) != 1 or min(actions[0].w, actions[0].h) < 10:
        return None
    action = actions[0]
    icons = [(currency, icon) for currency, key in ICONS.items()
             for icon in game.find_all(key, PANEL_CONFIDENCE, CURRENCY)
             if abs(icon.x - action.x) <= 8 and 25 <= action.y - icon.y <= 45]
    if len(icons) != 1:
        return None
    currency, icon = icons[0]
    price = game.read_number(Rect(icon.x - 49, icon.y - 49, 98, 30), T.LOOT_FONT)
    if price is None:
        return None
    return action, currency, price, _name(game)


def _under_panel(match: Match) -> bool:
    """Whether ``match`` is where the selected obstacle's panel shows."""
    r = PANEL
    return r.x - HUD_MARGIN <= match.x <= r.x + r.w + HUD_MARGIN and r.y - HUD_MARGIN <= match.y <= r.y + r.h + HUD_MARGIN


def _view_kept(before: np.ndarray, after: np.ndarray) -> bool:
    if before.shape != after.shape:
        return False
    shift = view_shift(before, after)
    return shift is not None and max(map(abs, shift)) <= 6


def remove_one(game: Game, outline: np.ndarray, read_bank: Callable[[], Loot | None],
               keep: dict[str, int], checkpoint: Callable[[], None], shift: tuple[int, int],
               passed: list[tuple[int, int]]) -> str | None:
    """Select obstacles on the base in turn until one can be paid for, pay
    and verify the debit. ``passed``: spots already tapped that weren't
    paid for (added to). "removed", "moved" (the view moved: put it back
    and look again) or None (nothing more here)."""
    checkpoint()
    if not builder.in_builder_base(game):
        return None
    candidates = [m for m in on_map(game, outline, shift)
                  if not any(abs(m.x - x) <= SAME_SPOT and abs(m.y - y) <= SAME_SPOT for x, y in passed)]
    reference = game.screen.copy()
    for target in candidates[:TRIES]:
        game.tap_match(target)
        game.wait(0.5)
        checkpoint()
        before = read_bank()
        if not builder.in_builder_base(game, refresh=False):
            raise Stopped("Builder base obstacles: a tap left the builder base")
        if not _view_kept(reference, game.screen):
            log.info("Builder base obstacles: the view moved; putting it back")
            return "moved"
        found = quote(game) if before is not None else None
        second = found is None and before is not None and not _under_panel(target)
        if second:  # (it was still selected, and the tap dropped it: once more brings it back)
            game.tap_match(target)
            game.wait(0.5)
            if not _view_kept(reference, game.refresh()):
                return "moved"
            found = quote(game)
        if found is not None:
            action, currency, price, name = found
            label = name or "obstacle"
            balance = getattr(before, currency)
            if price not in PRICES[currency]:  # (the name, often misread, is only told)
                log.info("Builder base obstacles: left a %s quoted %d %s (not one known)", name or "?", price, currency)
            elif balance - price < keep.get(currency, 0):
                log.info("Builder base obstacles: %s costs %d %s; keeping %d", label, price, currency,
                         keep.get(currency, 0))
            else:
                _pay(game, read_bank, action, label, currency, price, before)
                game.wait(GONE)
                return "removed"
        passed.append((target.x, target.y))
        if second and found is None:
            continue  # (tapped twice: nothing left selected)
        if _under_panel(target):
            game.deselect(always=True)  # (a tap there now would land on the panel: its Remove, say)
        else:
            game.tap_match(target)  # (tapped again, what's selected is dropped)
            game.wait(0.5)
    return None


def _pay(game: Game, read_bank: Callable[[], Loot | None], action: Match, label: str, currency: str,
         price: int, before: Loot) -> None:
    """Tap Remove once and see the one exact debit; anything else stops the run."""
    balance = getattr(before, currency)
    expected = replace(before, **{currency: balance - price})
    unresolved = f"Builder base {label} removal debit could not be verified; stopping this run."
    try:
        game.tap_once(action.x, action.y)
        log.info("Builder base %s: Remove for %d %s", label, price, currency)
        deadline = game.clock() + 12
        last = None
        while game.clock() < deadline:
            game.wait(0.7, exact=True)
            actual = read_bank()
            if not builder.in_builder_base(game, refresh=False):
                break
            if actual == expected and actual == last:
                log.info("Builder base %s removed: %d %s (%d to %d)", label, price, currency,
                         balance, balance - price)
                return
            last = actual
    except Stopped:
        log.warning(unresolved)
        raise
    except Exception as exc:
        log.warning(unresolved)
        raise Stopped(unresolved) from exc
    log.warning(unresolved)
    raise Stopped(unresolved)


def _clear(game: Game, outline: np.ndarray, read_bank: Callable[[], Loot | None], keep: dict[str, int],
           checkpoint: Callable[[], None], view: Callable[[], tuple[int, int] | None]) -> int:
    """Remove what can be paid for in one view. ``view`` brings the camera
    there and says how far the base is from its own view (None: lost)."""
    shift = view()
    removed, passed, moves = 0, [], 0
    for _ in range(ROUND_MAX):
        if shift is None:
            log.info("Builder base obstacles: couldn't tell where the view went; leaving the rest of it")
            break
        done = remove_one(game, outline, read_bank, keep, checkpoint, shift, passed)
        if done == "removed":
            removed += 1
        elif done == "moved" and moves < MOVES:
            moves += 1
            shift = view()
        else:
            break
    return removed


def remove_obstacles(game: Game, read_bank: Callable[[], Loot | None], keep: dict[str, int],
                     checkpoint: Callable[[], None]) -> int:
    """Remove what obstacles can be paid for on both bases, keeping
    ``keep`` of each resource. Ends on the first base. Returns how many."""
    if not pictures(game):
        return 0
    game.zoom_out()

    def first() -> tuple[int, int]:
        builder._to_first_base(game)
        return (0, 0)

    def second() -> tuple[int, int]:
        builder._to_second_base(game)
        return (0, 0)

    def look() -> tuple[int, int] | None:
        builder._to_second_base(game)
        own = game.refresh().copy()
        game._drag_view(*LOOK_FROM, *SECOND_LOOK)
        return view_shift(own, game.refresh())

    removed = _clear(game, FIRST_BASE, read_bank, keep, checkpoint, first)
    removed += _clear(game, SECOND_BASE, read_bank, keep, checkpoint, second)
    removed += _clear(game, SECOND_BASE, read_bank, keep, checkpoint, look)
    builder._to_first_base(game)
    builder.memory(game).on_second = False
    if removed:
        log.info("Builder base: %d obstacle%s removed", removed, "" if removed == 1 else "s")
    return removed
