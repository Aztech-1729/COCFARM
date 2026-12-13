"""Building an army on My Army (Battle, Edit Army), the army window's first tab.

Each row (troops, spells, siege machines) that isn't already what's wanted
is emptied with its bin (``T.ARMY_BIN`` on the row's label line, its
"Remove ...?" answered with Okay), then filled from its picker: a tap on
the row opens it, each wanted card is found by its picture
(``tasks.army``'s pictures) while the picker is swiped sideways, and is
tapped as many times as wanted, the row's label checked after each unit.
The window's red X closes the picker. Wanted heroes go into the columns of
heroes that aren't wanted, each picked by its picture in that column's
Select Hero window; equipment and pets are left alone. A unit or hero the
game won't give (its card grey, or not there) is left out and logged. My
Army is read again at the end; if it isn't what was wanted (less what was
left out), or anything else went wrong, the old army is built back the
same way.

Nothing is tapped that costs anything: never Boost Army or Boost Heroes,
never a grey card (locked, not boosted, or no room), only cards found by
their picture, the rows' bins and their Okay, the rows themselves, the
picker's X and the hero columns' portraits.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

from farmbot.game import T
from farmbot.geometry import Rect
from farmbot.tasks import army as A

if TYPE_CHECKING:
    from farmbot.game import Game

log = logging.getLogger(__name__)

Entry = dict  # {"id": int, "count": int}

PICKER_SWIPES = 8  # swipes at most towards a picker's end (and twice that back)
PICKER_SHARE = 0.4  # of the picker's width: one swipe (a swipe flings the cards further: ~1.3x)
PICKER_SWIPE_MS = 800
PICKER_SETTLE = 1.0  # s for the picker to stop after a swipe
PICKER_POLLS = 6  # looks for a picker opening or closing,
POLL = 0.5  # s apart
DARK = 75  # a picker's panel is darker than this (its brightest channel), its cards brighter
CARD_MIN = 60  # px: a picker card is at least this wide and tall
WHOLE = 0.9  # of the widest card: a card this wide shows whole (one cut by the panel's edge is narrower)
TALL = 1.35  # of its width: a card is no taller than this (a siege machine's is ~1.2; two cards run together ~2)
CARD_TAP = 0.6  # of a card's height: where it is tapped (its "i" is in the top right)
TAP_GAP = 0.15  # s between taps on a card
TOP_UPS = 2  # times a unit that didn't all take is tapped again
BIN_LINE = 1.5  # label heights: a row's bin stands this close to its label's line
CONFIRM_POLLS = 6  # looks for the bin's "Remove ...?" Okay
CONFIRM_AREA = (0.25, 0.45, 0.5, 0.3)  # of the width and height (x, y, w, h): where the question's Okay is
CLOSE_AREA = 0.35  # of the height: the window's X is in the top right, above this
CHOICE_ROW = (5, 10)  # label heights under the troop label: Select Hero's lower row (the heroes to choose)
CHOICE_BRIGHT = 120  # a hero's card is brighter than this (the window's grey isn't)
CHOICE_WIDTH = (0.6, 0.95)  # of a hero column's width: a hero card's
CHECKBOX = 1.0  # of a hero card's height: its checkbox, under it (tapped to pick the hero)


class BuildError(Exception):
    """The army couldn't be built: the message says what and where."""


@dataclass(frozen=True)
class _Card:
    rect: Rect
    unit: int | None
    grey: bool


def _rows_of(entries: list[Entry]) -> dict[str, dict[int, int]]:
    """Each row's units and their counts (order left aside)."""
    from farmbot import army

    out: dict[str, dict[int, int]] = {row: {} for row in A.ROWS}
    for e in entries:
        kind = army.kind_of(e["id"])
        if kind in out:
            out[kind][e["id"]] = out[kind].get(e["id"], 0) + e["count"]
    return out


def _heroes_of(entries: list[Entry]) -> list[int]:
    from farmbot import army

    return list(dict.fromkeys(e["id"] for e in entries if army.kind_of(e["id"]) == "hero"))


def _wants_rows(wanted: list[Entry]) -> bool:
    """Whether ``wanted`` has any troop, spell or siege machine (with none,
    only heroes: the rows are left as they are)."""
    return any(_rows_of(wanted).values())


def _matches(read: list[Entry], wanted: list[Entry], heroes: bool, rows: bool = True) -> bool:
    """Whether the army ``read`` is ``wanted``: (with ``rows``) the same
    units and counts in each row, and (with ``heroes``) every wanted hero in
    a column (a column can't be left empty, so one not needed keeps its hero)."""
    if rows and _rows_of(read) != _rows_of(wanted):
        return False
    return not heroes or set(_heroes_of(wanted)) <= set(_heroes_of(read))


def _overlap(a: Rect, b: Rect) -> bool:
    return a.x < b.x + b.w and b.x < a.x + a.w and a.y < b.y + b.h and b.y < a.y + a.h


def _used(game: Game, label: Rect) -> int | None:
    """The n of the row's "n/m" label at ``label`` as it reads now (with
    its picker open too: the picked row's label stays lit). None if it
    can't be read."""
    from farmbot import wordbuttons

    def _read(lines):
        for rect, text in lines:
            m = A.LABEL.match(re.sub(r"\s+", "", str(text)))
            if m and _overlap(rect, label) and int(m.group(1)) <= int(m.group(2)):  # (not "395/352": a 4 misread)
                return int(m.group(1))
        return None

    screen = game.refresh()
    used = _read(A._glyph_labels(screen, getattr(game, "vision", None)))
    if used is None:
        try:
            used = _read(wordbuttons.read(screen) or [])
        except Exception:  # (no OCR on this Windows)
            pass
    return used


def _poll(game: Game, name: str, polls: int, region: Rect | None = None, gone: bool = False):
    """The picture ``name`` once it shows (or, with ``gone``, True once it
    doesn't), looking ``polls`` times; None (False) if it never does."""
    for i in range(polls):
        game.refresh()
        found = game.find(name, region=region) if region is not None else game.find(name)
        if gone and found is None:
            return True
        if not gone and found is not None:
            return found
        if i + 1 < polls:
            game.wait(POLL)
    return False if gone else None


def _window_shows(game: Game) -> bool:
    game.refresh()
    return game.find(T.CASTLE_ROW) is not None


def _close_picker(game: Game) -> None:
    """A picker (or a bin's question) closed by the window's red X, when one
    is open: the army window's Clan Castle row then shows again. Never taps
    the X with no picker open (that X closes the army window)."""
    if _window_shows(game):
        return
    w, h = game.size
    close = game.find(T.CLOSE, region=Rect(w // 2, 0, w - w // 2, int(h * CLOSE_AREA)))
    if close is None:
        raise BuildError("the army window isn't showing, and no picker's X is (not tapping)")
    game.tap(close.x, close.y)
    game.screen = None
    if _poll(game, T.CASTLE_ROW, PICKER_POLLS) is None:
        raise BuildError("the picker didn't close")


# ---------------------------------------------------------------------------
# The rows


def _empty_row(game: Game, row: str, label: Rect, band: Rect, holds: bool) -> None:
    """The row emptied with its bin (on its label's line, over the row's
    cards: never the Clan Castle's, under the army) and Okay. ``holds``:
    the row was read holding units (no bin then is a failure)."""
    if not _window_shows(game):
        raise BuildError("the army window isn't showing (not tapping)")
    top = int(label.y - BIN_LINE * label.h)
    found = game.find(T.ARMY_BIN, region=Rect(band.x, top, band.w, label.y + label.h - top + int(BIN_LINE * label.h)))
    if found is None:
        used = _used(game, label)
        if used == 0 or (used is None and not holds):
            return  # (an empty row's bin is dim: nothing to remove)
        raise BuildError(f"the {row} row's bin isn't found")
    game.tap(found.x, found.y)
    game.screen = None
    w, h = game.size
    area = Rect(int(w * CONFIRM_AREA[0]), int(h * CONFIRM_AREA[1]), int(w * CONFIRM_AREA[2]), int(h * CONFIRM_AREA[3]))
    okay = _poll(game, T.OKAY, CONFIRM_POLLS, region=area)
    if okay is None or game.find(T.CASTLE_ROW) is not None:  # (the question dims the window: no Okay elsewhere)
        raise BuildError(f"the {row} row's bin didn't ask to remove them (not tapping)")
    game.tap(okay.x, okay.y)
    game.screen = None
    if _poll(game, T.CASTLE_ROW, PICKER_POLLS) is None:
        raise BuildError(f"the {row} row's \"Remove ...?\" didn't close")
    if _used(game, label) not in (0, None):
        raise BuildError(f"the {row} row isn't empty after its bin")
    log.info("Army: emptied the %s row", row)


def _panel(screen: np.ndarray, below: int) -> Rect | None:
    """The open picker's panel: the widest dark area under the rows."""
    area = screen[below:]
    if area.size == 0:
        return None
    dark = (area.max(axis=2) < DARK).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(dark)
    if count < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, 4]))
    x, y, w, h = (int(v) for v in stats[i, :4])
    return Rect(x, below + y, w, h) if w >= screen.shape[1] // 2 else None


def _picker_cards(screen: np.ndarray, panel: Rect, row: str, pictures) -> list[_Card]:
    """The picker's cards that show whole, left to right: each one's unit
    (by its picture, among the row's kind) and whether it's grey."""
    area = screen[panel.y:panel.y + panel.h, panel.x:panel.x + panel.w]
    count, _, stats, _ = cv2.connectedComponentsWithStats((area.max(axis=2) >= DARK).astype(np.uint8))
    boxes = [tuple(int(v) for v in stats[i, :4]) for i in range(1, count)
             if CARD_MIN <= stats[i, 2] < panel.w // 2 and stats[i, 3] >= CARD_MIN]
    if not boxes:
        return []
    widest = max(w for _, _, w, _ in boxes)
    out = []
    for x, y, w, h in sorted(boxes, key=lambda b: (b[0], b[1])):
        if w < WHOLE * widest or h > TALL * w:
            continue
        rect = Rect(panel.x + x, panel.y + y, w, h)
        card = screen[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w]
        out.append(_Card(rect, A._best(A._art(screen, rect), pictures, (row,)), A._grey(card)))
    return out


def _moved(before: np.ndarray, after: np.ndarray, panel: Rect) -> bool:
    return A._moved(before, after, panel)


def _picker_shows(game: Game, panel: Rect, below: int) -> None:
    """Raises BuildError unless the picker is still open where it opened:
    the army window's Clan Castle row hidden, the picker's dark panel there
    (a picker that closed leaves the Clan Castle row under its cards' place)."""
    screen = game.refresh()
    shown = _panel(screen, below)
    if game.find(T.CASTLE_ROW) is not None or shown is None or not _overlap(shown, panel):
        raise BuildError("the picker isn't open any more (not tapping)")


def _swipe_picker(game: Game, panel: Rect, below: int, cards: list[_Card], towards_end: bool) -> None:
    _picker_shows(game, panel, below)
    y = cards[0].rect.y + cards[0].rect.h // 2 if cards else panel.y + panel.h // 2
    right = panel.x + int(panel.w * (0.5 + PICKER_SHARE / 2))
    left = panel.x + int(panel.w * (0.5 - PICKER_SHARE / 2))
    start, end = (right, left) if towards_end else (left, right)
    game.swipe(start, y, end, y, PICKER_SWIPE_MS)
    game.wait(PICKER_SETTLE)
    game.screen = None


def _tap_card(game: Game, card: _Card, times: int, panel: Rect, below: int) -> None:
    """The card tapped ``times`` times, the picker checked to be open before
    each tap."""
    x, y = card.rect.x + card.rect.w // 2, card.rect.y + int(card.rect.h * CARD_TAP)
    for _ in range(times):
        _picker_shows(game, panel, below)
        game.tap(x, y)
        game.wait(TAP_GAP)
    game.screen = None


def _add(game: Game, row: str, card: _Card, unit: int, count: int, label: Rect, panel: Rect, below: int) -> None:
    """``count`` of ``unit`` added by tapping its card, checked against the
    row's label (its housing times the count): a few taps lost are tapped
    again. A label that reads what no number of taps could give (more than
    asked, or not a whole number of the unit) is a misread: left to the
    final read (live, "145" read "195", and the OCR read "155" as "65")."""
    from farmbot import army

    size = army.housing(unit)
    before = _used(game, label)
    _tap_card(game, card, count, panel, below)
    if before is None or not isinstance(size, int) or size <= 0:
        return  # (the final read checks it)
    for attempt in range(TOP_UPS + 1):
        now = _used(game, label)
        if now is None:
            return
        short = before + size * count - now
        if short == 0:
            return
        if short < 0 or short % size or short > size * count:
            log.info("Army: the %s row's label reads %d after %d %s (%d before): left to the final read",
                     row, now, count, A._name(unit), before)
            return
        if attempt < TOP_UPS:
            log.info("Army: %d %s didn't take; tapping again", short // size, A._name(unit))
            _tap_card(game, card, short // size, panel, below)
    raise BuildError(f"the {row} row didn't take all the {A._name(unit)} asked")


def _fill_row(game: Game, row: str, wanted: dict[int, int], label: Rect, band: Rect, below: int, pictures,
              skipped: set[int] | None = None) -> None:
    """The row's picker opened (a tap on the row), each wanted unit's card
    found (swiping the picker towards its end, then back) and tapped its
    count, the picker closed again by the window's X. A unit whose card is
    grey (locked, not boosted, or no room) or isn't in the picker is left
    out and noted in ``skipped`` (with none given, it fails the build)."""
    if not _window_shows(game):
        raise BuildError("the army window isn't showing (not tapping)")
    game.tap(band.x + band.w // 2, band.y + band.h // 2)
    game.screen = None
    panel, cards, screen = None, [], None
    for i in range(PICKER_POLLS):
        screen = game.refresh()
        if game.find(T.CASTLE_ROW) is None:
            panel = _panel(screen, below)
            cards = _picker_cards(screen, panel, row, pictures) if panel is not None else []
            if cards:
                break
        if i + 1 < PICKER_POLLS:
            game.wait(POLL)
    if not cards:
        raise BuildError(f"the {row} picker didn't open")
    try:
        todo = dict(wanted)
        towards_end, swipes, turned = True, 0, False
        while True:
            for unit in list(todo):
                card = next((c for c in cards if c.unit == unit), None)
                if card is None:
                    continue
                if card.grey:
                    if skipped is None:
                        raise BuildError(f"{A._name(unit)} can't be added: its card is grey (locked, not boosted, or no room)")
                    log.warning("Army: %s left out: its card is grey (locked, not boosted, or no room)", A._name(unit))
                    skipped.add(unit)
                    todo.pop(unit)
                    continue
                _add(game, row, card, unit, todo.pop(unit), label, panel, below)
                screen = game.refresh()
                cards = _picker_cards(screen, panel, row, pictures)
            if not todo:
                return
            if swipes >= PICKER_SWIPES * (2 if turned else 1):
                moved = False
            else:
                _swipe_picker(game, panel, below, cards, towards_end)
                swipes += 1
                after = game.refresh()
                moved = _moved(screen, after, panel)
                screen = after
                cards = _picker_cards(screen, panel, row, pictures)
            if not moved:
                if turned:
                    names = ", ".join(A._name(unit) for unit in todo)
                    if skipped is None:
                        raise BuildError(f"no card for {names} in the {row} picker")
                    log.warning("Army: %s left out: no card for it in the %s picker", names, row)
                    skipped.update(todo)
                    return
                towards_end, swipes, turned = False, 0, True
    finally:
        _close_picker(game)


def _build_rows(game: Game, have: dict[str, dict[int, int]] | None, want: dict[str, dict[int, int]],
                skipped: set[int] | None = None) -> None:
    """Each row that isn't what's wanted emptied and filled (``have`` None:
    what the rows hold isn't known; every row is emptied and filled).
    ``skipped``: as ``_fill_row``'s."""
    pictures = A._library_pictures(game)
    for row in A.ROWS:
        if have is not None and have[row] == want[row]:
            continue
        _, _, read, bands = A._layout(game)
        if row not in bands:
            if want[row]:
                raise BuildError(f"My Army has no {row} row")
            continue
        label, band = read[row][0], bands[row]
        below = max(b.y + b.h for b in bands.values())
        if have is None or have[row]:
            _empty_row(game, row, label, band, have is not None)
        if want[row]:
            _fill_row(game, row, want[row], label, band, below, pictures, skipped)
            log.info("Army: the %s row filled", row)


# ---------------------------------------------------------------------------
# The heroes


def _choices(screen: np.ndarray, column: Rect, troop: Rect, pictures) -> list[_Card]:
    """The heroes Select Hero offers for ``column`` (its lower row: the
    column's own hero and those in no column), left to right."""
    y0 = int(troop.y + CHOICE_ROW[0] * troop.h)
    area = screen[y0:y0 + int(CHOICE_ROW[1] * troop.h), column.x:column.x + 6 * column.w]
    if area.size == 0:
        return []
    count, _, stats, _ = cv2.connectedComponentsWithStats((area.max(axis=2) > CHOICE_BRIGHT).astype(np.uint8))
    low, high = (share * column.w for share in CHOICE_WIDTH)
    out = []
    for i in range(1, count):
        x, y, w, h = (int(v) for v in stats[i, :4])
        if low <= w <= high and low <= h <= high:
            rect = Rect(column.x + x, y0 + y, w, w)
            card = screen[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w]
            out.append(_Card(rect, A._best(A._art(screen, rect), pictures, ("hero",)), A._grey(card)))
    return sorted(out, key=lambda c: c.rect.x)


def _top_hero(screen: np.ndarray, column: Rect, troop: Rect, pictures) -> int | None:
    """The hero Select Hero shows at its top (the column's hero)."""
    return A._window_hero(screen, column, troop, pictures)


def _pick_hero(game: Game, n: int, hero: int, pictures, skipped: set[int] | None = None,
               picked=None) -> bool:
    """``hero`` put in the ``n``th hero column: its Select Hero window
    opened (a tap on its portrait) and seen open (a hero at its top), the
    hero's card's checkbox tapped (``picked()`` called straight after, so
    the change is undone even if it isn't confirmed), the window's top
    checked to show it, the window closed (the same tap, only while the
    window is seen open). A hero that isn't offered or is grey is left out
    and noted in ``skipped``, its column left as it is (False); with no
    ``skipped`` given, it fails the build."""
    screen, _, read, _ = A._layout(game)
    troop = read["troop"][0]
    columns = A._hero_columns(screen, troop)
    if n >= len(columns):
        raise BuildError(f"the {A._ordinal(n + 1)} hero column isn't found")
    column = columns[n]
    spot = (column.x + column.w // 2, int(troop.y + A.HERO_TAP * troop.h))
    if game.find(T.CASTLE_ROW) is None or not A._purple_at(screen, column, spot[1]):
        raise BuildError("a hero's portrait isn't where its column is (not tapping)")
    game.tap(*spot)
    game.screen = None

    def shows(screen: np.ndarray) -> bool:
        return _top_hero(screen, column, troop, pictures) is not None

    try:
        game.wait(A.HERO_WAIT)
        screen = game.refresh()
        if not shows(screen):
            raise BuildError(f"the {A._ordinal(n + 1)} hero column's Select Hero window didn't open (not tapping)")
        card = next((c for c in _choices(screen, column, troop, pictures) if c.unit == hero), None)
        why = ("it isn't offered in Select Hero (not unlocked, or in another column)" if card is None
               else "its card is grey (upgrading)" if card.grey else None)
        if why is not None:
            if skipped is None:
                raise BuildError(f"{A._name(hero)} can't be picked: {why}")
            log.warning("Army: %s left out: %s", A._name(hero), why)
            skipped.add(hero)
            return False
        game.tap(card.rect.x + card.rect.w // 2, card.rect.y + int(card.rect.h * CHECKBOX))
        game.screen = None
        if picked is not None:
            picked()
        game.wait(A.HERO_WAIT)
        if _top_hero(game.refresh(), column, troop, pictures) != hero:
            raise BuildError(f"{A._name(hero)} didn't go into the {A._ordinal(n + 1)} hero column")
        log.info("Army: %s in the %s hero column", A._name(hero), A._ordinal(n + 1))
        return True
    finally:
        A._close_select_hero(game, spot, shows)


def _set_heroes(game: Game, columns: list[int], wanted: list[int], changes: list[tuple[int, int, int]],
                skipped: set[int] | None = None) -> None:
    """Each wanted hero not in a column put in the column of a hero not
    wanted (``columns``: each column's hero, updated); every change noted
    in ``changes`` (column, hero before, hero after) to undo it, as soon as
    its hero is tapped. A hero that can't be picked: as ``_pick_hero``'s."""
    missing = [hero for hero in wanted if hero not in columns]
    spare = [n for n, hero in enumerate(columns) if hero not in wanted]
    if len(missing) > len(spare):
        raise BuildError(f"{len(wanted)} heroes wanted, My Army has {len(columns)} hero columns")
    pictures = A._library_pictures(game)
    for hero, n in zip(missing, spare):
        if _pick_hero(game, n, hero, pictures, skipped,
                      picked=lambda n=n, hero=hero: changes.append((n, columns[n], hero))):
            columns[n] = hero


# ---------------------------------------------------------------------------


def _build(game: Game, have: dict[str, dict[int, int]] | None, wanted: list[Entry],
           columns: list[int] | None, changes: list, skipped: set[int] | None = None) -> None:
    if _wants_rows(wanted):  # (heroes alone: the rows aren't touched)
        _build_rows(game, have, _rows_of(wanted), skipped)
    heroes = _heroes_of(wanted)
    if heroes and columns is not None:
        _set_heroes(game, columns, heroes, changes, skipped)


def _game_gone() -> tuple[type[BaseException], ...]:
    """What ends the build with nothing left to tap (Stop pressed, the
    game or the emulator gone, the game logged out or on its break)."""
    from farmbot import screens
    from farmbot.device import DeviceError, GameNotInstalled, GaveUp
    from farmbot.game import Stopped

    return Stopped, DeviceError, GameNotInstalled, GaveUp, screens.NotLoggedIn, screens.MaintenanceBreak


def _put_back(game: Game, old: list[Entry], changes: list[tuple[int, int, int]], heroes: bool, rows: bool) -> bool:
    """The old army built again (the rows that aren't it, when ``rows``
    were built, then the hero columns changed back); True if My Army then
    reads it."""
    _close_picker(game)
    if rows:
        try:
            have = _rows_of(A.read_army(game, heroes=False)[0])
        except A.ArmyReadError as exc:
            log.info("Army: My Army can't be read before putting the old army back (%s): emptying every row", exc)
            have = None
        _build_rows(game, have, _rows_of(old))
    pictures = A._library_pictures(game)
    for n, before, _ in reversed(changes):
        _pick_hero(game, n, before, pictures)
    now, _ = A.read_army(game, heroes=heroes)
    return _matches(now, old, heroes)


def build_army(game: Game, wanted: list[Entry], fit=None) -> tuple[bool | None, dict[str, int] | None]:
    """My Army made ``wanted`` (an army that fits: ``army.fit``'s), the
    army window opened and closed again after. ``fit``: given each row's
    room as My Army shows it, the army that fits it (called once My Army
    is read, so an army is fitted to the space even when none was seen
    before). A unit or hero the game won't give (its card grey or not
    there) is left out and logged; the rest is built. Returns the result
    and each row's room as My Army shows it (None if it was never read):
    True: My Army is ``wanted`` less what was left out (the same units and
    counts in each row, every wanted hero in a column; with no heroes
    wanted, the heroes are left as they are); False: it couldn't be built
    (or nothing of its rows could be) and the old army was put back; None:
    the window didn't open, My Army couldn't be read, or the old army
    couldn't be put back either (logged as a warning). Anything else that
    goes wrong once the rows are changed puts the old army back too; Stop,
    or the game gone, ends it where it is (said in the log)."""
    from farmbot.tasks import clan

    if clan._open_army(game) is None:
        log.warning("Army: the army window didn't open; the army is left as it is")
        return None, None
    heroes, rows = bool(_heroes_of(wanted)), _wants_rows(wanted)
    try:
        try:
            old, space = A.read_army(game, heroes=heroes)
        except A.ArmyReadError as exc:
            log.warning("Army: My Army can't be read (%s); the army is left as it is", exc)
            return None, None
        from farmbot import army

        if fit is not None and wanted and space:
            fitted = fit(space)
            if fitted != wanted:
                log.info("Army: fitted to My Army's space (%s): %s", space, army.describe(fitted) or "nothing")
            if not fitted:
                log.warning("Army: nothing of the army fits My Army's space: My Army is left as it is")
                return True, space
            wanted = fitted
            rows = _wants_rows(wanted)
            heroes = heroes and bool(_heroes_of(wanted))
        if not wanted or _matches(old, wanted, heroes, rows):
            return True, space

        log.info("Army: building %s (My Army has %s)", army.describe(wanted), army.describe(old))
        columns = _heroes_of(old) if heroes else None
        changes: list[tuple[int, int, int]] = []
        skipped: set[int] = set()
        gone = _game_gone()
        try:
            _build(game, _rows_of(old), wanted, columns, changes, skipped)
            built = [e for e in wanted if e["id"] not in skipped]
            if rows and not _wants_rows(built):
                raise BuildError("none of its troops, spells or siege machines could be added")
            if _rows_of(wanted)["troop"] and not _rows_of(built)["troop"]:
                raise BuildError("none of its troops could be added (no army to attack with)")
            _close_picker(game)
            now, _ = A.read_army(game, heroes=heroes)
            if _matches(now, built, heroes, rows):
                log.info("Army: My Army is %s", army.describe(now))
                if skipped:
                    log.warning("Army: built without %s (the game didn't offer them)",
                                ", ".join(A._name(unit) for unit in skipped))
                return True, space
            problem = f"My Army reads {army.describe(now)}"
        except (BuildError, A.ArmyReadError) as exc:
            problem = str(exc)
        except gone:
            log.warning("Army: stopped while building: My Army may be half built until the bot tries again")
            raise
        except Exception as exc:
            problem = f"{type(exc).__name__}: {exc}"
            log.debug("Army: the build failed", exc_info=True)
        log.warning("Army: the army couldn't be built (%s); putting the old army back", problem)
        try:
            if _put_back(game, old, changes, heroes, rows):
                log.warning("Army: the old army is put back (%s)", army.describe(old))
                return False, space
            log.warning("Army: the old army couldn't be put back either: My Army isn't %s", army.describe(old))
        except gone:
            log.warning("Army: stopped while putting the old army back: My Army may be half built until the bot "
                        "tries again")
            raise
        except Exception as exc:
            log.warning("Army: the old army couldn't be put back either (%s)", exc)
        return None, space
    finally:
        try:
            _close_picker(game)
        except BuildError:
            pass
        clan._close_army(game)
