"""Switching the army to one of the game's saved recipes.

The army window (Battle, Edit Army) has a Saved Recipes tab: armies the
player saved, each under its name ("Army 1", or one they gave it) with a
Use button that makes it the army. An attack setup can name one
(``attack.recipe``): the bot opens the tab, finds the recipe by its name
and presses its Use. Everything is found by its words (Windows' OCR), not
by where it sits: the tab, the names and the buttons, so recipes moved
about, renamed or added keep working, and so does a window the game
redraws.

The list can also be read (``read_recipes``): each recipe shows as a panel
with its name and totals on top ("340/352" troops, spells, siege machines,
Clan Castle), its troops', spells' and siege machines' cards in a row
under them (each with an "xN"), then its heroes' portraits, their
equipment and pets, and right of a castle icon its Clan Castle troops
(left out). A panel whose cards don't add up to its totals is kept, but
marked unreadable.
"""

from __future__ import annotations

import difflib
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from farmbot.geometry import Rect

if TYPE_CHECKING:
    from farmbot.game import Game

log = logging.getLogger(__name__)

TAB = "saved recipes"
EDIT = "edit"
NAME_LIKENESS = 0.9  # a name read this close to the one asked for is it ("Army 1" and "Army 2" are 0.83 apart)
# The OCR reads these letters for the digits they look like ("ARMY S" for Army 5): both
# sides are compared with them as digits.
LOOKALIKES = str.maketrans({"s": "5", "o": "0", "l": "1", "i": "1", "z": "2", "b": "8"})
# A recipe's buttons, under its name: Use, Edit, Share, one above the other.
# The OCR reads Edit (dark letters) but seldom Use (white on green): Use is the
# green button right above the recipe's Edit.
EDIT_BELOW = (2.0, 12.0)  # its Edit is this many name heights below its name (one row of a recipe is ~16)
GREEN_HUE = (35, 85)  # the buttons' green (OpenCV hue)
GREEN_SATURATION = 80  # (the buttons' lit top half is paler: ~100)
GREEN_VALUE = 120
GREEN_SHARE = 0.35  # of a pixel row across the button: green enough to be the button
SCROLLS = 6  # times the list is scrolled looking for the name
TAB_READS = 3  # reads for the tab's words (the window still sliding in reads as nothing)
READ_GAP = 0.7  # s between them
TAB_WAIT = 1.5  # s for the tab to show its recipes
USE_WAIT = 1.5  # s after Use
SCROLL_WAIT = 1.0  # s for the list to stop after a swipe
# Reading the list (read_recipes): sizes are in the panel's own measures (its
# name's and Edit's heights, its cards' size), never in pixels.
LIST_SCROLLS = 40  # swipes at most down the whole list (a swipe moves it about one recipe)
NAME_ABOVE = (5.5, 9.5)  # Edit heights: a recipe's name stands this far above its Edit (a card's "xN" less, the tabs more)
CARDS_LEFT = 3  # name heights: the cards start this far left of the name (past the row's icon, left of the name's pencil)
BUTTON_GAP = 4  # px: the cards end this far left of the buttons' column
PORTRAIT = 3.5  # name heights: a piece of the hero row this tall and wide is a portrait (or a Clan Castle card; equipment and pets are smaller)
ICON_SIZE = (0.8, 2.2)  # name heights: the castle icon's size (~1.5; equipment icons are about as big, but not white)
ICON_WHITE = 0.35  # share of the castle icon's pixels that are white (~0.45: its edges are blurred)
WHITE_SATURATION, WHITE_VALUE = 60, 200
COUNT_FONT = "fonts/recipe"  # the cards' "xN" glyphs (grey, with their dark rims): x.png, 0.png...9.png, 11.png (two 1s run together)
FONT_CARD = 56  # px: the card size the glyphs were taken at
COUNT_CORNER = (0.6, 0.3)  # of a card: its "xN", from its top left corner
X_LIKENESS = 0.6  # the "x" glyph matched at least this well
GLYPH_LIKENESS = 0.55  # a digit glyph matched at least this well may be one
GLYPH_KEEP = 0.7  # ...and is kept only if it adds to the read: matched better than this (past the digits, the card's art matches some glyph a little)
GLYPH_OVERLAP = 2  # px at FONT_CARD: glyphs' rims overlap this much
GLYPH_SLACK = 1  # px at FONT_CARD: how far off its place the next glyph may be
COUNT_DIGITS = 3
SAME_SLOT = 2.5  # name heights: header numbers this close (their middles) are one total
HEADER_NAME = 18  # px: the header made this many times its name's height before its digits are read (~1.5 times)


def plain(text: str) -> str:
    """``text`` as names are compared: lower case, letters, digits and single spaces."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(text).lower())).strip()


def _alike(text: str) -> str:
    return plain(text).translate(LOOKALIKES)


def find_name(lines: list[tuple[Rect, str]], name: str) -> Rect | None:
    """Where the recipe called ``name`` shows among the OCR's ``lines``:
    the line saying just that name (or all but a letter of it), the closest
    one if several come near. None if none does."""
    wanted = _alike(name)
    if not wanted:
        return None
    best, score = None, NAME_LIKENESS
    for rect, text in lines:
        read = _alike(text)
        if re.findall(r"\d+", read) != re.findall(r"\d+", wanted):
            continue  # (its numbers must be the same: "Army 11" is near "Army 1" letter for letter)
        likeness = 1.0 if read == wanted else difflib.SequenceMatcher(None, read, wanted).ratio()
        if likeness >= score and (best is None or likeness > score):
            best, score = rect, likeness
    return best


def _edit_for(lines: list[tuple[Rect, str]], name: Rect) -> Rect | None:
    """The recipe's Edit button: the nearest "Edit" right of its name and a
    little below it (never the next recipe's, further down)."""
    low, high = EDIT_BELOW
    found = [r for r, text in lines if plain(text) == EDIT and r.x > name.x + name.w
             and low * name.h <= r.y - name.y <= high * name.h]
    return min(found, key=lambda r: r.y) if found else None


def _green_above(screen: np.ndarray, edit: Rect, name: Rect) -> Rect | None:
    """The green button right above the Edit at ``edit`` (its recipe's Use):
    the run of green pixel rows nearest above Edit's own button, across
    Edit's words. None if none is (the button off screen)."""
    import cv2

    x0, x1 = max(edit.x - edit.w // 2, 0), edit.x + edit.w + edit.w // 2
    top = name.y + name.h
    column = cv2.cvtColor(screen[top:edit.y, x0:x1], cv2.COLOR_BGR2HSV)
    if column.size == 0:
        return None
    hue, sat, val = column[..., 0], column[..., 1], column[..., 2]
    green = (hue >= GREEN_HUE[0]) & (hue <= GREEN_HUE[1]) & (sat >= GREEN_SATURATION) & (val >= GREEN_VALUE)
    rows = green.mean(axis=1) >= GREEN_SHARE
    # Edit's own button reaches up from its words: skip its green, then the gap above it.
    y = len(rows) - 1
    while y >= 0 and rows[y]:
        y -= 1
    while y >= 0 and not rows[y]:
        y -= 1
    bottom = y
    while y >= 0 and rows[y]:
        y -= 1
    if bottom < 0 or bottom - y < edit.h:
        return None  # (no button, or only a sliver of one: cut off by the list's top)
    return Rect(x0, top + y + 1, x1 - x0, bottom - y)


def _tab(lines: list[tuple[Rect, str]]) -> Rect | None:
    return next((r for r, text in lines if plain(text) == TAB), None)


def _read(game: Game) -> list[tuple[Rect, str]]:
    from farmbot import wordbuttons

    return wordbuttons.read(game.refresh())


def _tap(game: Game, rect: Rect) -> None:
    game.tap(rect.x + rect.w // 2, rect.y + rect.h // 2)
    game.screen = None


def use_recipe(game: Game, name: str) -> bool | None:
    """Make the saved recipe ``name`` the army (Battle, Edit Army, Saved
    Recipes, its Use), the army window closed again after. True once Use
    was pressed; False if no recipe of that name shows (none is used);
    None if it couldn't be done (the window didn't open, no OCR)."""
    from farmbot.tasks import clan

    band = clan._open_army(game)
    if band is None:
        return None
    try:
        if not _open_tab(game):
            return None
        last = None
        for _ in range(SCROLLS + 1):
            lines = _read(game)
            spot = find_name(lines, name)
            edit = _edit_for(lines, spot) if spot is not None else None
            use = _green_above(game.screen, edit, spot) if edit is not None else None
            if use is not None:
                _tap(game, use)
                game.wait(USE_WAIT)
                log.info("Army: the saved recipe \"%s\" is the army now", name)
                return True
            seen = [plain(t) for _, t in lines]
            if seen == last:
                break  # the end of the list: scrolling moves nothing
            last = seen
            _scroll(game, lines)
        log.warning("Army: no saved recipe called \"%s\" (Battle, Edit Army, Saved Recipes): the army is left "
                    "as it is", name)
        return False
    finally:
        clan._close_army(game)


def _open_tab(game: Game) -> bool:
    """The army window's Saved Recipes tab tapped. False if it doesn't show
    (or the screen's words can't be read)."""
    tab = None
    for _ in range(TAB_READS):
        try:
            tab = _tab(_read(game))
        except Exception as exc:  # (no OCR on this Windows)
            log.warning("Army recipe: the screen's words can't be read here (%s)", exc)
            return False
        if tab is not None:
            break
        game.wait(READ_GAP)
    if tab is None:
        log.info("Army recipe: the army window shows no \"Saved Recipes\" tab")
        return False
    _tap(game, tab)
    game.wait(TAB_WAIT)
    return True


def _scroll(game: Game, lines: list[tuple[Rect, str]]) -> None:
    """The recipe list up by about two recipes, dragged by the middle of
    its names' column."""
    edits = [r for r, t in lines if plain(t) == EDIT and r.x > game.size[0] // 2]
    if len(edits) >= 2:
        top, bottom = min(r.y for r in edits), max(r.y for r in edits)
        x = min(r.x for r in edits) - 3 * min(r.w for r in edits)  # (on the units, left of the buttons)
    else:
        w, h = game.size
        x, top, bottom = w // 2, h // 3, 2 * h // 3
    game.swipe(x, bottom, x, top, 600)
    game.wait(SCROLL_WAIT)
    game.screen = None


# ---------------------------------------------------------------------------
# Reading the list


def _is_total(text: str) -> bool:
    return "/" in str(text)


def _green_rows(screen: np.ndarray, x0: int, x1: int, y0: int, y1: int):
    """Which pixel rows from ``y0`` to ``y1`` are the buttons' green across
    ``x0``..``x1``."""
    import cv2

    column = cv2.cvtColor(screen[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    if column.size == 0:
        return []
    hue, sat, val = column[..., 0], column[..., 1], column[..., 2]
    green = (hue >= GREEN_HUE[0]) & (hue <= GREEN_HUE[1]) & (sat >= GREEN_SATURATION) & (val >= GREEN_VALUE)
    return list(green.mean(axis=1) >= GREEN_SHARE)


def _share_bottom(screen: np.ndarray, edit: Rect) -> int | None:
    """The bottom of the green button right under the Edit at ``edit`` (its
    recipe's Share), when it shows whole: as tall as Edit's own button and
    ending above the screen's bottom. None if it doesn't (the list cuts it
    off: the recipe's rows aren't all on screen)."""
    x0, x1 = max(edit.x - edit.w * 3 // 4, 0), edit.x - edit.w // 4  # (the buttons' left, clear of their words: Share's is wider)
    rows = _green_rows(screen, x0, x1, edit.y, screen.shape[0])
    y = 0
    while y < len(rows) and rows[y]:  # (Edit's own button, under its words)
        y += 1
    edit_bottom = y
    up = _green_rows(screen, x0, x1, max(edit.y - 4 * edit.h, 0), edit.y)
    above = 0
    while above < len(up) and up[len(up) - 1 - above]:
        above += 1
    own = above + edit_bottom  # (Edit's button: its green over its words, and from them down)
    while y < len(rows) and not rows[y]:
        y += 1
    start = y
    while y < len(rows) and rows[y]:
        y += 1
    if y >= len(rows) or y - start < 0.9 * own:
        return None
    return edit.y + y


def _name_for(lines: list[tuple[Rect, str]], edit: Rect, below: int = 0) -> tuple[Rect, str] | None:
    """The name of the recipe whose Edit is at ``edit``: the leftmost line
    on the topmost row of those whose Edit it is (as _edit_for finds it),
    NAME_ABOVE above it and under ``below`` (the tabs); a total
    ("340/352") is never one."""
    low, high = NAME_ABOVE
    found = [(r, t) for r, t in lines if not _is_total(t) and plain(t) and plain(t) != EDIT and r.y >= below
             and low * edit.h <= edit.y - r.y <= high * edit.h and _edit_for(lines, r) == edit]
    if not found:
        return None
    top = min(r.y for r, _ in found)
    return min(((r, t) for r, t in found if r.y - top <= r.h), key=lambda f: f[0].x)


def panels(lines: list[tuple[Rect, str]], screen: np.ndarray) -> list[Rect]:
    """The recipe panels fully on screen, top to bottom: each from its
    name's row to the bottom of its Share (its last row ends there), found
    by its Edit and its name over it (under the window's tabs)."""
    out = []
    tab = _tab(lines)
    below = tab.y + tab.h if tab is not None else 0  # (a name scrolled under the tabs: "My Army" isn't it)
    for edit in sorted((r for r, t in lines if plain(t) == EDIT and r.x > screen.shape[1] // 2), key=lambda r: r.y):
        name = _name_for(lines, edit, below)
        if name is None:
            continue
        bottom = _share_bottom(screen, edit)
        if bottom is None:
            continue
        rect = name[0]
        x = max(rect.x - CARDS_LEFT * rect.h, 0)
        out.append(Rect(x, rect.y, edit.x + edit.w - x, bottom - rect.y))
    return out


def _panel_name(lines: list[tuple[Rect, str]], panel: Rect) -> tuple[Rect, str, Rect] | None:
    """The name of the recipe in ``panel`` (where it is, and what it says)
    and its Edit."""
    mine = [(r, t) for r, t in lines if panel.x <= r.x + r.w // 2 < panel.x + panel.w
            and panel.y <= r.y + r.h // 2 < panel.y + panel.h]
    edit = next((r for r, t in mine if plain(t) == EDIT and r.x > panel.x + panel.w // 2), None)
    found = _name_for(mine, edit) if edit is not None else None
    return (found[0], re.sub(r"\s+", " ", str(found[1])).strip(), edit) if found else None


def _header_glyphs(screen: np.ndarray, vision, region: Rect, unit: int) -> list[tuple[float, str]]:
    """The header's totals read from their digits ("n/m", and each one's
    middle): the header made bigger first, its name HEADER_NAME high (its
    digits are smaller than My Army's, and a "1" is a line too thin to be
    one at their size)."""
    import cv2

    from farmbot.tasks import army as A

    h, w = screen.shape[:2]
    x0, y0 = max(region.x, 0), max(region.y, 0)
    crop = screen[y0:min(region.y + region.h, h), x0:min(region.x + region.w, w)]
    if crop.size == 0:
        return []
    zoom = HEADER_NAME / max(unit, 1)
    big = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    return [(x0 + (r.x + r.w / 2) / zoom, t) for r, t in A._glyph_labels(big, vision, Rect(0, 0, big.shape[1], big.shape[0]))]


def _totals(lines: list[tuple[Rect, str]], screen: np.ndarray, vision, name: Rect, edit: Rect) -> dict[str, list[int]]:
    """The header's used numbers, as read (the OCR's, each total's digits'):
    "troop", "spell", "siege" -> the n of each reading of its "n/m". The
    totals stand left to right (troops, spells, siege machines when the
    Workshop is built, the Clan Castle's)."""
    region = Rect(name.x + name.w, name.y - name.h, edit.x - name.x - name.w, 3 * name.h)
    found: list[tuple[float, int]] = []  # (middle, n): the OCR's
    for r, t in lines:
        if not (region.y <= r.y + r.h // 2 < region.y + region.h and r.x >= region.x and r.x < edit.x):
            continue
        text = str(t).lower().translate(LOOKALIKES)
        for m in re.finditer(r"(\w+)\s*/\s*(\w+)", text):
            if m.group(1).isdigit():
                found.append((r.x + r.w * (m.start() + m.end()) / 2 / max(len(text), 1), int(m.group(1))))
    glyphs = sorted((middle, t.split("/")[0]) for middle, t in _header_glyphs(screen, vision, region, name.h))
    slots: list[list[tuple[float, int]]] = []
    if len(glyphs) in (3, 4):  # (each total's digits found: the OCR's readings go to the nearest)
        slots = [[(middle, int(n))] if n.isdigit() else [(middle, -1)] for middle, n in glyphs]
        for middle, n in found:
            near = min(slots, key=lambda slot: abs(slot[0][0] - middle))
            if abs(near[0][0] - middle) <= 2 * SAME_SLOT * name.h:
                near.append((middle, n))
    else:
        for middle, n in sorted(found + [(m, int(n)) for m, n in glyphs if n.isdigit()]):
            if slots and middle - slots[-1][-1][0] <= SAME_SLOT * name.h:
                slots[-1].append((middle, n))
            else:
                slots.append([(middle, n)])
    roles = {4: ("troop", "spell", "siege", "castle"), 3: ("troop", "spell", "castle")}.get(len(slots), ())
    return {role: [n for _, n in slot if n >= 0] for role, slot in zip(roles, slots) if role != "castle"}


@lru_cache(maxsize=4)
def _glyphs(root: str) -> tuple[tuple[str, np.ndarray], ...]:
    """The cards' "xN" glyphs (COUNT_FONT): (text, grey picture). Raises
    FileNotFoundError if there are none."""
    import cv2

    from farmbot import imagefile

    out = []
    for path in sorted((Path(root) / COUNT_FONT).glob("*.png")):
        image = imagefile.read(str(path), cv2.IMREAD_GRAYSCALE)
        if image is not None:
            out.append((path.stem, image.astype(np.float32)))
    if not any(text == "x" for text, _ in out):
        raise FileNotFoundError(f"no glyphs in {Path(root) / COUNT_FONT}")
    return tuple(out)


def _match(area: np.ndarray, glyph: np.ndarray) -> tuple[float, tuple[int, int]]:
    import cv2

    if area.shape[0] < glyph.shape[0] or area.shape[1] < glyph.shape[1] or float(area.std()) < 1.0:
        return -1.0, (0, 0)
    _, score, _, at = cv2.minMaxLoc(cv2.matchTemplate(area, glyph, cv2.TM_CCOEFF_NORMED))
    return float(score), at


def _count(screen: np.ndarray, card: Rect, vision) -> int | None:
    """The card's "xN": its "x" found in the card's top left, then the
    digits after it, each where the last one's rim ends. Of the ways the
    glyphs can be read there, the one they match best (each digit kept
    only if it matches better than GLYPH_KEEP: past the digits, the card's
    art matches a glyph a little). None if no "x" shows."""
    import cv2

    from farmbot.tasks import army as A

    root = getattr(getattr(vision, "library", None), "root", None) or A._default_root()
    try:
        glyphs = _glyphs(str(root))
    except FileNotFoundError:
        return A._count(screen, card, [], vision)  # (the digit font's way, at My Army's size)
    scale = card.w / FONT_CARD
    if abs(scale - 1) > 0.05:
        glyphs = tuple((t, cv2.resize(g, (max(round(g.shape[1] * scale), 1), max(round(g.shape[0] * scale), 1))))
                       for t, g in glyphs)
    wide, high = COUNT_CORNER
    area = cv2.cvtColor(screen[card.y:card.y + int(card.h * high) + 1, card.x:card.x + int(card.w * wide)],
                        cv2.COLOR_BGR2GRAY).astype(np.float32)
    x_glyph = next(g for t, g in glyphs if t == "x")
    score, (x, y) = _match(area, x_glyph)
    if score < X_LIKENESS:
        return None
    overlap, slack = round(GLYPH_OVERLAP * scale), max(round(GLYPH_SLACK * scale), 1)
    digits = [(t, g) for t, g in glyphs if t.isdigit()]

    def ways(left: int, room: int):
        yield "", 0.0
        for text, glyph in digits:
            if len(text) > room:
                continue
            h, w = glyph.shape
            x0, y0 = max(left - slack, 0), max(y - slack, 0)
            score, at = _match(area[y0:y + h + slack, x0:left + w + slack], glyph)
            if score < GLYPH_LIKENESS:
                continue
            for rest, more in ways(x0 + at[0] + w - overlap, room - len(text)):
                yield text + rest, score - GLYPH_KEEP + more

    text, _ = max(ways(x + x_glyph.shape[1] - overlap, COUNT_DIGITS), key=lambda way: way[1])
    return int(text) if text and int(text) > 0 else None


def _heroes(screen: np.ndarray, band: Rect, pictures, unit: int) -> tuple[list[int | None], bool]:
    """The heroes' portraits in the hero row ``band``, left of the castle
    icon (the Clan Castle's troops are right of it): each one's hero (None
    for one no picture is like), and whether the castle icon was found.
    Sizes are in ``unit``s (the recipe's name's height): a portrait is a
    piece of the row PORTRAIT tall and wide; the icon a small white one."""
    import cv2

    from farmbot.tasks import army as A

    area = screen[band.y:band.y + band.h, band.x:band.x + band.w]
    if area.size == 0:
        return [], False
    piece = (np.abs(area.astype(np.int16) - np.array(A.PANEL_BGR, np.int16)).max(axis=2) > A.PANEL_TOLERANCE)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(piece.astype(np.uint8))
    boxes = [(int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3]), i) for i in range(1, count)]
    hsv = cv2.cvtColor(area, cv2.COLOR_BGR2HSV)
    white = (hsv[..., 1] <= WHITE_SATURATION) & (hsv[..., 2] >= WHITE_VALUE)
    low, high = ICON_SIZE
    icons = [x for x, y, w, h, i in boxes if low * unit <= max(w, h) <= high * unit
             and float(white[labels == i].mean()) >= ICON_WHITE]
    portraits = sorted((x, y, w, h) for x, y, w, h, _ in boxes if min(w, h) >= PORTRAIT * unit)
    icon = max(icons) if icons else None  # (the rightmost: an equipment icon left of it may be whitish)
    if icon is not None:
        portraits = [p for p in portraits if p[0] + p[2] <= icon]
    heroes = [A._best(A._art(screen, Rect(band.x + x, band.y + y, w, h)), pictures, ("hero",))
              for x, y, w, h in portraits]
    return heroes, icon is not None


def _unread(name: str, why: str) -> tuple[str, None, bool]:
    log.info("Saved recipe \"%s\": %s: kept, but not read", name, why)
    return name, None, True


def read_panel(screen: np.ndarray, lines: list[tuple[Rect, str]], panel: Rect, pictures, vision) -> tuple[str, list | None, bool]:
    """The recipe in ``panel`` (see panels): (its name, its army, False),
    the army as entries ({"id", "count"}: troops, spells and siege
    machines left to right, then the heroes, one each); (its name, None,
    True) if it can't be read for sure: a card no picture is like, a count
    or a total that can't be read, or cards that don't add up to the
    header's totals (the reason is logged). Taps nothing."""
    from farmbot import army
    from farmbot.tasks import army as A

    found = _panel_name(lines, panel)
    if found is None:
        return _unread("?", "its name or Edit can't be found")
    rect, name, edit = found
    right = edit.x - edit.w - BUTTON_GAP
    top = rect.y + rect.h + rect.h // 2
    entries: list[dict] = []
    seen = set()
    for n, (card, shown, _cut) in enumerate(A._cards_in(screen, Rect(panel.x, top, right - panel.x, edit.y + edit.h // 2 - top)), 1):
        art, visible = A._shown_art(screen, card, shown)
        unit = A._best(art, pictures, ("troop", "spell", "siege"), visible)
        if unit is None:
            return _unread(name, f"a card the bot has no picture for (the {A._ordinal(n)})")
        if unit in seen:
            return _unread(name, f"two cards look like the same unit ({A._name(unit)})")
        seen.add(unit)
        count = _count(screen, card, vision)
        if count is None:
            return _unread(name, f"the count on a card can't be read (the {A._ordinal(n)}, {A._name(unit)})")
        entries.append({"id": unit, "count": count})
    totals = _totals(lines, screen, vision, rect, edit)
    if "troop" not in totals:
        return _unread(name, "its totals can't be read")
    for kind in ("troop", "spell", "siege"):
        mine_ = [e for e in entries if army.kind_of(e["id"]) == kind]
        sizes = [army.housing(e["id"]) for e in mine_]
        if any(size is None for size in sizes):
            continue  # (a unit whose space isn't known: this total can't be checked)
        total = sum(size * e["count"] for size, e in zip(sizes, mine_))
        read = totals.get(kind, [0])
        if total not in read:
            return _unread(name, f"its {kind}s read {total} used, its header says {'/'.join(map(str, sorted(set(read))))}")
    hero_top = edit.y + edit.h // 2
    heroes, icon = _heroes(screen, Rect(panel.x, hero_top, right - panel.x, panel.y + panel.h - hero_top), pictures,
                           rect.h)
    if not icon:
        return _unread(name, "the castle icon (where its Clan Castle troops start) can't be found")
    if None in heroes:
        return _unread(name, f"a hero the bot has no picture for (the {A._ordinal(heroes.index(None) + 1)})")
    entries += [{"id": hero, "count": 1} for hero in heroes]
    return name, entries, False


def read_recipes(game: Game) -> list[tuple[str, list | None, bool]] | None:
    """Every saved recipe (Battle, Edit Army, Saved Recipes), in the game's
    order: (its name, its army, unreadable) as read_panel reads it, the
    list scrolled down until a scroll shows no new name. A recipe read
    unreadable is read again if it shows again. None if the window or the
    tab didn't open, or the list didn't end. The army window is closed
    after."""
    from farmbot.tasks import army as A
    from farmbot.tasks import clan

    if clan._open_army(game) is None:
        return None
    try:
        if not _open_tab(game):
            return None
        pictures = A._library_pictures(game)
        vision = getattr(game, "vision", None)
        out: dict[str, tuple[str, list | None, bool]] = {}
        for _ in range(LIST_SCROLLS + 1):
            lines = _read(game)
            new = False
            for panel in panels(lines, game.screen):
                found = _panel_name(lines, panel)
                key = _alike(found[1]) if found else None
                if key is None or (key in out and not out[key][2]):
                    continue
                new = new or key not in out
                out[key] = read_panel(game.screen, lines, panel, pictures, vision)
            if not new:
                return list(out.values())
            _scroll(game, lines)
        log.warning("Saved recipes: the list didn't end after %d scrolls: not read", LIST_SCROLLS)
        return None
    finally:
        clan._close_army(game)
