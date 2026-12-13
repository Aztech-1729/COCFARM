"""Reading the army off the army window's My Army tab (Battle, Edit Army).

Each card is told by its picture (``templates/army/<unit>.png``: the
card's art, without its count, level or housing space), its count by the
"xN" in its top left, and each row's space by its "n/m" label. The rows
are found from their labels (troops on top, spells and siege machines side
by side under them), not from fixed places. The heroes are read from each
hero column's Select Hero window, which shows the hero's own face whatever
skin the column shows (and the columns' portraits move).

The OCR reads the troops' label ("352/352") but seldom a label of ones
("11/11", "1/3") and never the cards' "xN": those are read from their
digits (My Army's digit glyphs, ``fonts/army``, and ``fonts/request``'s
"/"), as the troop bar's counts are in battle.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from farmbot import gamedata, units
from farmbot.game import T
from farmbot.geometry import Rect

if TYPE_CHECKING:
    from farmbot.game import Game

log = logging.getLogger(__name__)

Entry = dict  # {"id": int, "count": int}


class ArmyReadError(Exception):
    """My Army couldn't be read: the message says what and where."""


ROWS = ("troop", "spell", "siege")
FOLDER = T.ARMY_CARDS  # one picture per unit: <units.slug(name)>.png (or <slug>@<look>.png, another look)
CARD_LIKENESS = 0.8  # a card is the unit whose picture it looks at least this much like
CARD = 100  # px: cards are compared at this size (My Army's are ~81, the pickers' ~110)
ART = (0.26, 0.72, 0.28, 0.78)  # the card's art: top, bottom, left, right shares (no count, level, housing or "i")
SLACK = 5  # px at CARD: how far off its place the art may sit
GREY_SATURATION = 25  # a card or picture this unsaturated (on average) is greyed: compared in grey
PANEL_BGR = (55, 72, 108)  # the rows' brown
PANEL_TOLERANCE = 45  # a pixel this far from it (any channel) is a card's
CARD_COLUMN = 0.35  # share of a band's pixel column that is card: a card's column
CARD_ROW = 0.5  # ...of a pixel row across the cards: a card's row
ROW_GAP = 6  # px: card rows broken for no more than this are still one card
SIZE_SHORT = 0.85  # of the cards' size in the other rows: a row's cards found smaller are cut short by art in
# the rows' own brown (a Totem Spell's): taken at that size from their top
ROW_EDGE = 3  # px: ...but a run thinner than this at its top or bottom (a line: the card's shadow, the siege row's 2 px rim) isn't the card's
SLIVER = 0.3  # of a card's width: a run of card columns narrower than this is a mark, not a card
EDGE_JUMP = 35  # brightness: a card's left edge (its shadow, then its frame)
EDGE_SHARE = 0.5  # of the cards' height: that much of a pixel column brightening sharply is an edge
EDGE_SLACK = 3  # px: edges this far off the cards' even spacing are still in line
PITCH = (0.55, 1.15)  # of a card's width: the cards' spacing (squeezed together, or side by side)
SURE_EDGES = 3  # edges in line enough on their own (fewer: the cards must also end where the row does)
COVER_EDGE = 3  # px at CARD: the next card's shadow, past the part that shows
MIN_SHOWN = 12  # px at CARD: a picture showing less than this many columns isn't compared
SCROLLS = 8  # swipes at most along one row
WHOLE = 0.9  # of a card: shown this much at the end of a row that doesn't scroll, it's whole (the card's size is a guess)
SCROLL_SHARE = 0.4  # of the row's width: one swipe (less than what shows, so no card is skipped)
SCROLL_WAIT = 1.0  # s for a row to stop after a swipe
SAME_ROW = 2.0  # mean pixel difference below which a row didn't move (its end)
LABEL = re.compile(r"^(\d+)/(\d+)$")
COUNT = re.compile(r"^[xX×]\s*(\d+)$")
SAME_LINE = 1.0  # label heights: labels this close in height stand on one line
SAME_COLUMN = 3.0  # label heights: the spell label stands this close under the troop label
CARDS_LEFT = 2.5  # label heights: a row's cards start this far left of its label (its icon)
SIEGE_LEFT = 5  # troop labels' heights: the siege row's start, left of its label's right end
RIGHT_EDGE = 0.94  # of the width: the rows end here (then the window's edge and the village)
LABEL_AREA = (0.25, 0.70)  # of the height: where the rows' labels are
FRAME_HEIGHT = 920  # the game's frame (Game normalizes every screen to 1177x920)
GLYPH_HEIGHT = (7, 16)  # px: a label's digit
SLASH_LIKENESS = 0.6
DIGIT_LIKENESS = 0.45
DIGIT_WIDTH = 0.75  # of its height: a digit's width (a "1" is narrower)
JOINED = 1.25  # of its height: a piece this wide is digits run together
JOINED_MAYBE = 1.0  # ...and one this wide may be ("15" joined is 1.1, a "0" with a sliver of its neighbour too): cut if the halves read better
CUT_SLACK = 0.4  # of a digit's share: how far from the even cut the emptiest column is looked for
THIN = 1  # px: a glyph piece's column with no more than this is a seam between two glyphs
COUNT_FONT = "fonts/count"
ARMY_FONT = "fonts/army"  # My Army's own digits (labels and "xN"): with the battle bar's alone, a 4 read as a 9
SLASH_FONT = "fonts/request"  # (its "/" is slash.png)
BADGE_SATURATION, BADGE_VALUE = 100, 150  # a white piece standing on colour this strong and bright is on the red "!" badge
THIN_LINE = 2  # px: a piece no wider than this on a label's line is the badge's edge, not a digit
BADGE_SHORT, BADGE_TALL = 0.78, 3  # of / px over the line's usual height: pieces shorter or taller are the badge's, not digits
COUNT_VALUE = 215  # a card's "xN" is this bright: the paler seam where its digits touch ("x10") isn't
COUNT_AREA = (0.48, 0.25)  # of a card: its "xN", from its top left corner
COUNT_GAP = 0.8  # a gap wider than this (of a glyph's height) ends the "xN"
COUNT_TALL = 1.5  # and so does a first digit taller than this (of the "x"'s height)
DIGIT_TALL = 1.2  # or a later digit taller than this (of the first digit's)
HERO_HUE = (100, 140)  # a hero column's purple (OpenCV hue)
HERO_SATURATION = 90
HERO_VALUE = 50
HERO_ROW = 3.75  # label heights under the troop label: the hero columns' tops
HERO_ROWS = 8  # label heights: the pixel rows from there looked across (a hero's head breaks one row's purple)
HERO_TAP = 17  # label heights under the troop label: the middle of a hero's portrait
HERO_GAP = 2  # px: purple broken for no more than this is still one column (the columns stand ~6 px apart)
HERO_MIN = 5  # label heights: a hero column is at least this wide
HERO_WINDOW = (-6, 11, 6)  # the Select Hero window's top row: from 6 label heights above the troop label, 11 high, 6 columns wide
HERO_WAIT = 1.0  # s for the Select Hero window to open or close


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


# A name the game gives two ids: the one the home village's export lists
# (BOB's lists Meteor Golem 4000177, not 4000167).
HOME_IDS = {"meteor_golem": 4000177}


@lru_cache(maxsize=1)
def picture_ids() -> dict[str, int]:
    """Each unit's picture name (its slug) -> its game id. A name the game
    gives two ids keeps the home village's: HOME_IDS, or else the first
    (the Builder Base's Baby Dragon is the second)."""
    out: dict[str, int] = dict(HOME_IDS)
    for table in (gamedata.HEROES, gamedata.SPELLS, gamedata.TROOPS):
        for unit_id, name in table.items():
            out.setdefault(units.slug(name), unit_id)
    return out


def picture_name(unit_id: int) -> str:
    """The picture's name for a unit id (either id of a name with two):
    army/<this>.png."""
    from farmbot import army

    return units.slug(army.name_of(unit_id))


def has_picture(unit_id: int, root: str | Path | None = None) -> bool:
    """Whether the library at ``root`` (templates/ by default) has a picture
    of the unit (army/<name>.png, or another look, army/<name>@<look>.png):
    without one the bot can't pick it. Looked up on disk each time, so a
    picture added on the Pictures page counts at once."""
    folder = Path(root or _default_root()) / FOLDER
    name = picture_name(unit_id)
    return (folder / f"{name}.png").is_file() or any(folder.glob(f"{name}@*.png"))


def _default_root() -> Path:
    return Path(__file__).resolve().parents[2] / "templates"


def _art_size() -> tuple[int, int]:
    top, bottom, left, right = ART
    return int(CARD * right) - int(CARD * left), int(CARD * bottom) - int(CARD * top)


def _grey(image: np.ndarray) -> bool:
    return float(cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1].mean()) < GREY_SATURATION


@lru_cache(maxsize=4)
def _pictures(root: str) -> tuple[tuple[int, np.ndarray, np.ndarray, bool], ...]:
    """(id, picture, its grey, greyed) for every picture in ``root``/army,
    at the art's size."""
    from farmbot import imagefile

    out = []
    ids = picture_ids()
    for path in sorted((Path(root) / FOLDER).glob("*.png")):
        unit_id = ids.get(path.stem.split("@")[0])
        image = imagefile.read(str(path), cv2.IMREAD_COLOR)
        if unit_id is None or image is None:
            log.warning("Army pictures: %s names no unit", path.name)
            continue
        image = cv2.resize(image, _art_size(), interpolation=cv2.INTER_AREA)
        out.append((unit_id, image, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), _grey(image)))
    return tuple(out)


def _likeness(area: np.ndarray, area_grey: np.ndarray, greyed: bool, picture: tuple) -> float:
    """How alike the picture is to the best place in ``area``: in colour,
    or in grey when either is greyed (a full row greys the picker)."""
    _, image, grey, picture_greyed = picture
    if greyed or picture_greyed:
        return float(cv2.matchTemplate(area_grey, grey, cv2.TM_CCOEFF_NORMED).max())
    return float(cv2.matchTemplate(area, image, cv2.TM_CCOEFF_NORMED).max())


def _best(area: np.ndarray, pictures, kinds: tuple[str, ...] | None = None, shown: int | None = None) -> int | None:
    """The unit among ``pictures`` (of ``kinds``) most like ``area``, at
    least CARD_LIKENESS; with ``shown``, only the pictures' first ``shown``
    columns are compared (the next card covers the rest)."""
    from farmbot import army

    greyed, area_grey = _grey(area), cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
    best, score = None, CARD_LIKENESS
    for picture in pictures:
        if kinds and army.kind_of(picture[0]) not in kinds:
            continue
        if shown is not None:
            unit, image, grey, picture_greyed = picture
            picture = (unit, image[:, :shown], grey[:, :shown], picture_greyed)
        if picture[1].shape[0] > area.shape[0] or picture[1].shape[1] > area.shape[1]:
            continue
        likeness = _likeness(area, area_grey, greyed, picture)
        if likeness > score:
            best, score = picture[0], likeness
    return best


def _art(screen: np.ndarray, rect: Rect) -> np.ndarray:
    """The card at ``rect`` made CARD square, and its art with SLACK round it."""
    h, w = screen.shape[:2]
    x0, y0 = max(rect.x, 0), max(rect.y, 0)
    card = screen[y0:min(rect.y + rect.h, h), x0:min(rect.x + rect.w, w)]
    card = cv2.resize(card, (CARD, CARD), interpolation=cv2.INTER_AREA)
    top, bottom, left, right = ART
    return card[max(int(CARD * top) - SLACK, 0):int(CARD * bottom) + SLACK,
                max(int(CARD * left) - SLACK, 0):int(CARD * right) + SLACK]


def card_id(screen: np.ndarray, rect: Rect, root: str | Path | None = None) -> int | None:
    """The unit on the card at ``rect`` (a My Army card or a picker's):
    the id of the picture it looks most like, at least CARD_LIKENESS;
    None if none does. Greyed cards are compared in grey."""
    return _best(_art(screen, rect), _pictures(str(root or _default_root())))


# ---------------------------------------------------------------------------
# The labels ("n/m")


def _labels(lines: list[tuple[Rect, str]], height: int = FRAME_HEIGHT) -> dict[str, tuple[Rect, int]]:
    """Each row's label and its room (the m of "n/m"); see _label_lines."""
    return {row: (rect, room) for row, (rect, _, room) in _label_lines(lines, height).items() if row != "hero"}


def _label_lines(lines: list[tuple[Rect, str]], height: int = FRAME_HEIGHT) -> dict[str, tuple[Rect, int, int]]:
    """Each row's label, its n and its room m ("n/m"). The first line of
    labels is the troops' (the rightmost: the heroes' "4/4" stands left of
    it), the next the spells' (under it) and the siege machines' (right of
    the spells'); the Clan Castle's, under them, are not the army's.
    Only lines in LABEL_AREA count (the tabs' "19/19" above is no row's).
    The heroes' label ("hero"), when read, is the leftmost on the troops' line."""
    low, high = (int(height * share) for share in LABEL_AREA)
    found = sorted(((r, int(m.group(1)), int(m.group(2))) for r, t in lines
                    if low <= r.y <= high and (m := LABEL.match(re.sub(r"\s+", "", str(t))))),
                   key=lambda f: f[0].y)
    rows: list[list[tuple[Rect, int]]] = []
    for label in found:
        if rows and abs(label[0].y - rows[-1][0][0].y) <= SAME_LINE * max(label[0].h, 1):
            rows[-1].append(label)
        else:
            rows.append([label])
    if not rows:
        raise ArmyReadError("the troops' space can't be read")
    troop = max(rows[0], key=lambda f: f[0].x)
    out = {"troop": troop}
    heroes = [f for f in rows[0] if f[0].x + f[0].w < troop[0].x]
    if heroes:
        out["hero"] = min(heroes, key=lambda f: f[0].x)
    below = rows[1] if len(rows) > 1 else []
    spell = next((f for f in below if abs(f[0].x - troop[0].x) <= SAME_COLUMN * troop[0].h), None)
    if spell is None:
        raise ArmyReadError("the spells' space can't be read")
    out["spell"] = spell
    right = [f for f in below if f[0].x > spell[0].x + spell[0].w]
    if right:
        out["siege"] = min(right, key=lambda f: f[0].x)
    return out


def read_space(lines: list[tuple[Rect, str]], height: int = FRAME_HEIGHT) -> dict[str, int]:
    """Each row's room: the m of its "n/m" label among the OCR's ``lines``
    (troops, spells, and siege machines once the Workshop is built).
    Raises ArmyReadError if the troops' or spells' can't be read."""
    return {row: room for row, (_, room) in _labels(lines, height).items()}


def _thin_split(mask: np.ndarray) -> list[np.ndarray]:
    """A piece cut where a column holds a pixel or none: two "1"s touching
    by a corner ("11" read as a "0" otherwise; a "0" is closed top and bottom)."""
    filled = (mask > 0).sum(axis=0)
    for x in range(2, mask.shape[1] - 2):
        if filled[x] <= THIN and filled[:x].max() > 2 * THIN and filled[x + 1:].max() > 2 * THIN:
            return _thin_split(mask[:, :x]) + _thin_split(mask[:, x + 1:])
    return [mask]


def _split(masks: list[tuple[int, np.ndarray]], font=None) -> list[np.ndarray]:
    """Glyphs run together ("52") cut apart: a piece much wider than a digit
    (for its height) is that many digits, cut near each even share where
    the column is emptiest at its top and bottom: two glyphs touch by their
    middles (a "1" is narrower: "10" cut in halves reads "13"; a "0"'s
    hole is empty in the middle only). With ``font``, a piece only a little
    wider than a digit is cut in two if the two read better than it does."""
    out = []
    for mask in (piece for _, whole in masks for piece in _thin_split(whole)):
        h, w = mask.shape
        if font is not None and JOINED_MAYBE * h <= w < JOINED * h:
            two = _cut(mask, 2)
            if min(font.classify(m)[1] for m in two) > font.classify(mask)[1]:
                out += two
            else:
                out.append(mask)
            continue
        out += _cut(mask, max(2, round(w / (DIGIT_WIDTH * h))) if w >= JOINED * h else 1)
    return out


def _cut(mask: np.ndarray, parts: int) -> list[np.ndarray]:
    """``mask`` cut in ``parts`` glyphs (see _split)."""
    h, w = mask.shape
    if parts > 1:
        step = w / parts
        on = mask > 0
        filled, rim = on.sum(axis=0), on[:max(h // 4, 1)].sum(axis=0) + on[h - max(h // 4, 1):].sum(axis=0)
        cuts = [0]
        for i in range(1, parts):
            even = round(i * step)
            near = range(max(cuts[-1] + 1, round(even - CUT_SLACK * step)), min(w - 1, round(even + CUT_SLACK * step)) + 1)
            cuts.append(min(near, key=lambda x: (rim[x], filled[x], abs(x - even))) if near else even)
        cuts.append(w)
        return [mask[:, a:b] for a, b in zip(cuts, cuts[1:])]
    return [mask]


def _digits(masks: list[np.ndarray], font) -> str:
    out = ""
    for mask in masks:
        char, score = font.classify(mask)
        out += char if char.isdigit() and score >= DIGIT_LIKENESS else "?"
    return out


def _digit_font(vision):
    """My Army's digits (``fonts/army``), or the battle bar's (``fonts/count``)
    if they aren't there: not both, as one of the battle bar's 9s is more
    like My Army's 4 than its own 4s are. Raises FileNotFoundError if
    neither is there."""
    try:
        return vision.font(ARMY_FONT)
    except FileNotFoundError:
        return vision.font(COUNT_FONT)


def _on_badge(area_hsv: np.ndarray, labels: np.ndarray, stat, i: int) -> bool:
    """Whether the white piece ``i`` stands on bright colour: the red "!"
    badge a label gets beside it while its row isn't full (it read as a "1"
    or "?" after the room), not a label's dark outline or the rows' brown."""
    x, y, w, h = (int(v) for v in stat[:4])
    x0, y0 = max(x - 2, 0), max(y - 2, 0)  # (a little around it: a 1 px line of the badge's edge fills its own box)
    box = (slice(y0, y + h + 2), slice(x0, x + w + 2))
    around = area_hsv[box][labels[box] != i]
    badge = (around[:, 1] > BADGE_SATURATION) & (around[:, 2] > BADGE_VALUE)
    return around.size > 0 and float(badge.mean()) > 0.5


def _glyph_labels(screen: np.ndarray, vision, region: Rect | None = None) -> list[tuple[Rect, str]]:
    """The "n/m" labels read from their digits: white glyphs on one line
    with a "/" among them; in ``region`` (by default My Army's LABEL_AREA)."""
    try:
        digits, slashes = _digit_font(vision), vision.font(SLASH_FONT)
    except (AttributeError, FileNotFoundError):
        return []
    h, w = screen.shape[:2]
    if region is None:
        x0, y0, x1, y1 = 0, int(h * LABEL_AREA[0]), int(w * RIGHT_EDGE), int(h * LABEL_AREA[1])
    else:
        x0, y0 = max(region.x, 0), max(region.y, 0)
        x1, y1 = min(region.x + region.w, w), min(region.y + region.h, h)
    if x1 <= x0 or y1 <= y0:
        return []
    area = cv2.cvtColor(screen[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    white = ((area[..., 1] <= 70) & (area[..., 2] >= 190)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(white)
    low, high = GLYPH_HEIGHT
    pieces = sorted((int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3]), i)
                    for i in range(1, count)
                    if low <= stats[i, 3] <= high and stats[i, 2] <= 3 * stats[i, 3] and stats[i, 4] >= 8
                    and not _on_badge(area, labels, stats[i], i))
    groups: list[list[tuple]] = []
    for piece in pieces:
        x, y, pw, ph, _ = piece
        for group in groups:
            gx, gy, gw, gh, _ = group[-1]
            if abs((y + ph) - (gy + gh)) <= 2 and 0 <= x - (gx + gw) <= 0.8 * ph:
                group.append(piece)
                break
        else:
            groups.append([piece])
    out = []
    for group in groups:
        usual = float(np.median([p[3] for p in group]))  # (the "!" badge's bar is shorter, its edges thin lines)
        group = [p for p in group if p[2] > THIN_LINE and BADGE_SHORT * usual <= p[3] <= usual + BADGE_TALL]
        if len(group) < 3:
            continue
        masks = [(x, ((labels[y:y + ph, x:x + pw] == i) * 255).astype(np.uint8)) for x, y, pw, ph, i in group]

        def _is_slash(mask) -> bool:
            char, score = slashes.classify(mask)
            return char.startswith("slash") and score >= SLASH_LIKENESS

        slash = next((k for k, (_, m) in enumerate(masks) if 0 < k < len(masks) - 1 and _is_slash(m)), None)
        if slash is None:
            continue
        n, m = _digits(_split(masks[:slash], digits), digits), _digits(_split(masks[slash + 1:], digits), digits)
        left, right = group[0][0], group[-1][0] + group[-1][2]
        top = min(p[1] for p in group)
        rect = Rect(x0 + left, y0 + top, right - left, max(p[1] + p[3] for p in group) - top)
        out.append((rect, f"{n}/{m}"))
    return out


def _with_glyph_labels(lines: list[tuple[Rect, str]], screen: np.ndarray, vision) -> list[tuple[Rect, str]]:
    """The OCR's lines, and the labels it missed read from their digits."""
    def _overlap(a: Rect, b: Rect) -> bool:
        return a.x < b.x + b.w and b.x < a.x + a.w and a.y < b.y + b.h and b.y < a.y + a.h

    read = [r for r, t in lines if LABEL.match(re.sub(r"\s+", "", str(t)))]
    return list(lines) + [(r, t) for r, t in _glyph_labels(screen, vision) if not any(_overlap(r, o) for o in read)]


# ---------------------------------------------------------------------------
# The cards


def _bands(labels: dict[str, tuple[Rect, int]], width: int) -> dict[str, Rect]:
    """Where each row's cards are: under its label, from its icon to the
    next row's (or the window's edge)."""
    troop, spell = labels["troop"][0], labels["spell"][0]
    siege = labels.get("siege", (None,))[0]
    right = int(width * RIGHT_EDGE)
    pitch = spell.y - troop.y

    def left(label: Rect) -> int:
        return max(int(label.x - CARDS_LEFT * label.h), 0)

    out = {"troop": Rect(left(troop), troop.y + troop.h + 2, right - left(troop), spell.y - troop.y - troop.h - 4)}
    # (the siege row from its label's right end: the OCR may take the label's icon in with it)
    siege_left = max(siege.x + siege.w - int(SIEGE_LEFT * troop.h), 0) if siege is not None else None
    spell_right = siege_left - 2 if siege is not None else right
    top = spell.y + spell.h + 2
    start = min(left(spell), left(troop))  # (the rows' cards start in line; the spell label sits further right)
    out["spell"] = Rect(start, top, spell_right - start, pitch - spell.h - 4)
    if siege is not None:
        out["siege"] = Rect(siege_left, top, right - siege_left, pitch - spell.h - 4)
    return out


def _card_rows(card: np.ndarray, size_hint: int | None = None) -> tuple[int, int]:
    """The cards' top and size (they're square) in a band's card mask: the
    longest run of pixel rows across the card columns. ``size_hint``: the
    cards' size in the other rows (all My Army's cards are one size): a run
    much shorter is a card whose art is the panel's colour, so its top and
    that size."""
    columns = card.mean(axis=0) > CARD_COLUMN
    if not columns.any():
        return 0, 0
    rows = card[:, columns].mean(axis=1) > CARD_ROW
    runs: list[list[int]] = []  # [first, last] pixel rows
    for y, on in enumerate(rows):
        if not on:
            continue
        if runs and y == runs[-1][1] + 1:
            runs[-1][1] = y
        else:
            runs.append([y, y])
    blocks: list[list[list[int]]] = []  # (art the panel's colour breaks a few rows: the Wall Wrecker's)
    for run in runs:
        if blocks and run[0] - blocks[-1][-1][1] <= ROW_GAP + 1:
            blocks[-1].append(run)
        else:
            blocks.append([run])
    top, size = 0, 0
    for block in blocks:
        while len(block) > 1 and block[-1][1] - block[-1][0] + 1 < ROW_EDGE:
            block.pop()  # (a thin line under or over the card: its shadow)
        while len(block) > 1 and block[0][1] - block[0][0] + 1 < ROW_EDGE:
            block.pop(0)
        if block[-1][1] - block[0][0] + 1 > size:
            top, size = block[0][0], block[-1][1] - block[0][0] + 1
    if size_hint and 0 < size < SIZE_SHORT * size_hint:
        first = next(b[0][0] for b in blocks if b[-1][1] - b[0][0] + 1 >= ROW_EDGE)  # (the top card rows: its frame)
        if first + size_hint <= card.shape[0]:
            return first, size_hint
    return top, size


def _edges(area: np.ndarray, top: int, size: int) -> list[int]:
    """Where a card's left edge may be: pixel columns where, down most of
    the cards' height, the picture brightens sharply (a card's dark shadow
    and light frame, drawn over the card before it)."""
    value = cv2.cvtColor(area[top + 4:top + size - 4], cv2.COLOR_BGR2HSV)[..., 2].astype(np.int16)
    if value.shape[1] < 3:
        return []
    jump = ((value[:, 1:] - value[:, :-1]) > EDGE_JUMP).mean(axis=0)
    return [i + 1 for i in range(len(jump)) if jump[i] > EDGE_SHARE
            and (i == 0 or jump[i] >= jump[i - 1]) and (i == len(jump) - 1 or jump[i] >= jump[i + 1])]


def _lefts(edges: list[int], first: int, last: int, size: int) -> list[int]:
    """The cards' left edges: evenly spaced (the game squeezes a row's cards
    together, each over the one before, when they don't fit side by side),
    so the spacing and start that put the most edges in line, from the
    first card column ``first`` to the last ``last``."""
    best, score = None, (0, 0.0)
    for i, a in enumerate(edges):
        for b in edges[i + 1:]:
            pitch = b - a
            if not PITCH[0] * size <= pitch <= PITCH[1] * size:
                continue
            fits = sum(1 for e in edges if abs((e - a) / pitch - round((e - a) / pitch)) * pitch <= EDGE_SLACK)
            end = a + ((last - SLIVER * size - a) // pitch) * pitch + size  # (where the last card would end)
            if fits < SURE_EDGES and abs(end - (last + 1)) > 2 * EDGE_SLACK:
                continue  # (two edges alone, and the cards wouldn't end where the row does: a picture's own edge)
            off = abs((a - first) / pitch - round((a - first) / pitch)) * pitch  # (its start in line with the first card)
            if (fits, -off) > score:
                best, score = (a, pitch), (fits, -off)
    if best is None:
        return [first] if last - first + 1 >= SLIVER * size else []
    a, pitch = best
    k = -int((a - first) // pitch) - 1
    out = []
    while a + k * pitch <= last - SLIVER * size:
        if out and out[-1] + size >= last + 1 - EDGE_SLACK:
            break  # (the card before already reaches the row's end)
        x = round(a + k * pitch)
        if x >= first - EDGE_SLACK:
            out.append(max(x, first))
        k += 1
    return out


def card_size(screen: np.ndarray, bands: dict[str, Rect]) -> int | None:
    """The size of My Army's cards (one size in every row): the largest
    found in ``bands`` (a card's art only ever makes one look smaller)."""
    sizes = []
    for band in bands.values():
        area = screen[band.y:band.y + band.h, band.x:band.x + band.w]
        if area.size:
            card = np.abs(area.astype(np.int16) - np.array(PANEL_BGR, np.int16)).max(axis=2) > PANEL_TOLERANCE
            sizes.append(_card_rows(card)[1])
    return max(sizes, default=0) or None


def _cards_in(screen: np.ndarray, band: Rect, size_hint: int | None = None) -> list[tuple[Rect, int, bool]]:
    """The cards in a row's ``band``, left to right: each card (square, as
    tall as the run of card-coloured pixel rows), how much of it shows (the
    next card covers the rest), and whether the row's end cuts it off. A
    card cut off at the row's start is left out (it was read before the
    row scrolled)."""
    area = screen[band.y:band.y + band.h, band.x:band.x + band.w]
    if area.size == 0:
        return []
    card = np.abs(area.astype(np.int16) - np.array(PANEL_BGR, np.int16)).max(axis=2) > PANEL_TOLERANCE
    top, size = _card_rows(card, size_hint)
    if size == 0:
        return []
    columns = np.where(card[top:top + size].mean(axis=0) > CARD_COLUMN)[0]
    first, last = int(columns[0]), int(columns[-1])
    lefts = _lefts(_edges(area, top, size), first, last, size)
    out = []
    for i, x in enumerate(lefts):
        shown = (lefts[i + 1] - x) if i + 1 < len(lefts) else size
        cut = i + 1 == len(lefts) and x + size > last + 1 + EDGE_SLACK
        if cut:
            shown = last + 1 - x
        out.append((Rect(band.x + x, band.y + top, size, size), min(shown, size), cut))
    return out


def _shown_art(screen: np.ndarray, card: Rect, shown: int) -> tuple[np.ndarray, int | None]:
    """The card's art (see _art) and, when the next card covers part of it,
    how many of the picture's columns show (None: all)."""
    area = _art(screen, card)
    _, _, left, right = ART
    visible = int(shown * CARD / max(card.w, 1)) - COVER_EDGE - int(CARD * left) - SLACK
    if visible >= int(CARD * right) - int(CARD * left):
        return area, None
    visible = max(visible, 1)
    return area[:, :visible + 2 * SLACK], visible


def _count(screen: np.ndarray, card: Rect, lines: list[tuple[Rect, str]], vision, shown: int | None = None) -> int | None:
    """The "xN" in ``card``'s top left: as the OCR read it, or from its digits."""
    corner = Rect(card.x, card.y, int(card.w * 0.6), int(card.h * 0.4))
    for r, t in lines:
        m = COUNT.match(str(t).strip())
        cx, cy = r.x + r.w // 2, r.y + r.h // 2
        if m and corner.x <= cx < corner.x + corner.w and corner.y <= cy < corner.y + corner.h:
            return int(m.group(1))
    from farmbot import text

    try:
        font = _digit_font(vision)
    except (AttributeError, FileNotFoundError):
        return None
    w, h = COUNT_AREA
    width = min(int(card.w * w), (shown or card.w) - 3)
    area = Rect(card.x + 2, card.y + 2, width, int(card.h * h))
    for bright in (COUNT_VALUE, text.TextStyle().min_value):  # (a pale card's art, the Freeze's, hides the "xN" at the first)
        found = text.pieces(screen, area, text.TextStyle(min_value=bright))
        pieces = []
        for i, (x, mask) in enumerate(found):  # (up to a wide gap or a taller piece: past it is the card's art)
            tall = found[0][1].shape[0] * COUNT_TALL if i < 2 else found[1][1].shape[0] * DIGIT_TALL  # (to the "x"; to the first digit)
            if i and (x - (found[i - 1][0] + found[i - 1][1].shape[1]) > COUNT_GAP * mask.shape[0] or mask.shape[0] > tall):
                break
            pieces.append(mask)
        if len(pieces) < 2:
            continue
        digits = _digits(_split([(0, p) for p in pieces[1:]], font), font)  # (the first is the "x")
        if digits.isdigit() and 0 < int(digits) < 1000:
            return int(digits)
    return None


def _swipe(game: Game, band: Rect, cards: list[tuple[Rect, int, bool]], towards_end: bool) -> None:
    """The row's cards dragged sideways (towards its end: leftwards) by
    SCROLL_SHARE of the row's width."""
    y = cards[0][0].y + cards[0][0].h // 2 if cards else band.y + band.h // 2
    left = band.x + int(band.w * (0.5 - SCROLL_SHARE / 2))
    right = band.x + int(band.w * (0.5 + SCROLL_SHARE / 2))
    start, end = (right, left) if towards_end else (left, right)
    game.swipe(start, y, end, y, 600)
    game.wait(SCROLL_WAIT)
    game.screen = None


def _moved(before: np.ndarray, after: np.ndarray, band: Rect) -> bool:
    a = before[band.y:band.y + band.h, band.x:band.x + band.w].astype(np.int16)
    b = after[band.y:band.y + band.h, band.x:band.x + band.w].astype(np.int16)
    return float(np.abs(a - b).mean()) >= SAME_ROW


def _read_row(game: Game, screen: np.ndarray, band: Rect, row: str, lines, vision, pictures,
              size_hint: int | None = None) -> list[Entry]:
    """A row's units and counts, left to right. A row with more units than
    fit is swiped along to its end and read at each stop (a unit shows once
    in a row: one seen again is the same card), then swiped back."""
    found: dict[int, int] = {}
    swipes, stuck = 0, False
    try:
        while True:
            cards = _cards_in(screen, band, size_hint)
            if stuck:  # (the row doesn't scroll: a card it cut barely is whole after all)
                if any(cut and shown < WHOLE * card.w for card, shown, cut in cards):
                    raise ArmyReadError(f"the {row} row has more cards than show and doesn't scroll")
                cards = [(card, shown, False) for card, shown, _ in cards]
            before, again, here = set(found), False, set()
            for card, shown, cut in cards:
                if cut:
                    continue
                n = _ordinal(len(found) + 1)
                area, visible = _shown_art(screen, card, shown)
                unit = None if visible is not None and visible < MIN_SHOWN else _best(area, pictures, (row,), visible)
                if unit is None:
                    raise ArmyReadError(f"a {row} card the bot has no picture for (the {n})")
                if unit in here:  # (a unit shows once in a row: two cards can't both be it)
                    raise ArmyReadError(f"two {row} cards look like the same unit ({_name(unit)})")
                here.add(unit)
                if unit in found:
                    again = again or unit in before
                    continue
                count = _count(screen, card, lines if swipes == 0 else [], vision, shown)
                if count is None:
                    raise ArmyReadError(f"the count on a {row} card can't be read (the {n})")
                found[unit] = count
            if swipes and not again:  # (no card read before shows: the swipe went past some unread)
                raise ArmyReadError(f"the {row} row scrolled past cards it hadn't read")
            if not any(cut for _, _, cut in cards) or swipes >= SCROLLS:
                if any(cut for _, _, cut in cards):
                    raise ArmyReadError(f"the {row} row didn't reach its end after {SCROLLS} swipes")
                break
            _swipe(game, band, cards, towards_end=True)
            swipes += 1
            after = game.refresh()
            stuck = not _moved(screen, after, band)
            screen = after
    finally:
        for _ in range(swipes):  # (back to its start)
            before = game.refresh()
            _swipe(game, band, _cards_in(before, band, size_hint), towards_end=False)
            if not _moved(before, game.refresh(), band):
                break
    return [{"id": unit, "count": count} for unit, count in found.items()]


def _name(unit: int) -> str:
    from farmbot import army

    return army.name_of(unit) or str(unit)


def _check_row(row: str, entries: list[Entry], used: int) -> None:
    """The row's read against its label's n (the room its units take): the
    units' housing times their counts, when every unit's housing is known;
    else at least some unit when n isn't 0. Raises ArmyReadError naming
    the row on a mismatch (a card missed, a count misread)."""
    from farmbot import army

    if used > 0 and not entries:
        raise ArmyReadError(f"the {row} row reads empty, its label says {used} used")
    sizes = [army.housing(e["id"]) for e in entries]
    if entries and all(isinstance(size, int) and size > 0 for size in sizes):
        total = sum(size * e["count"] for size, e in zip(sizes, entries))
        if total != used:
            raise ArmyReadError(f"the {row} row reads {total} used, its label says {used}")


def _glyph_counts(read: dict[str, tuple[Rect, int, int]], screen: np.ndarray, vision) -> dict[str, tuple[Rect, int, int]]:
    """The labels' n as their digits read, where they read whole: the OCR
    misreads a label's n more often than its room ("53/11" for "10/11")."""
    def _overlap(a: Rect, b: Rect) -> bool:
        return a.x < b.x + b.w and b.x < a.x + a.w and a.y < b.y + b.h and b.y < a.y + a.h

    glyphs = _glyph_labels(screen, vision)
    out = {}
    for row, (rect, n, room) in read.items():
        for r, t in glyphs:
            m = LABEL.match(t)
            if m and _overlap(r, rect) and int(m.group(2)) == room and int(m.group(1)) <= room:  # ("395/352": a 4 misread)
                n = int(m.group(1))
                break
        out[row] = (rect, n, room)
    return out


# ---------------------------------------------------------------------------
# The heroes


def _hero_columns(screen: np.ndarray, troop: Rect) -> list[Rect]:
    """The hero columns, left of the troops: runs of their purple across the
    pixel rows near their tops."""
    y = int(troop.y + HERO_ROW * troop.h)
    right = max(int(troop.x - CARDS_LEFT * troop.h), 0)
    hsv = cv2.cvtColor(screen[y:y + int(HERO_ROWS * troop.h), :right], cv2.COLOR_BGR2HSV)
    purple = ((hsv[..., 0] >= HERO_HUE[0]) & (hsv[..., 0] <= HERO_HUE[1]) & (hsv[..., 1] >= HERO_SATURATION)
              & (hsv[..., 2] >= HERO_VALUE)).any(axis=0)  # (purple in any of the rows; the gaps between columns in none)
    runs: list[list[int]] = []
    for x, on in enumerate(purple):
        if not on:
            continue
        if runs and x - runs[-1][1] <= HERO_GAP:
            runs[-1][1] = x
        else:
            runs.append([x, x])
    return [Rect(a, y, b - a + 1, 1) for a, b in runs if b - a + 1 >= HERO_MIN * troop.h]


def _purple_at(screen: np.ndarray, column: Rect, y: int) -> bool:
    """Whether the hero column's purple shows across ``column`` at pixel row ``y``."""
    if not 0 <= y < screen.shape[0]:
        return False
    hsv = cv2.cvtColor(screen[y:y + 1, column.x:column.x + column.w], cv2.COLOR_BGR2HSV)[0]
    purple = ((hsv[:, 0] >= HERO_HUE[0]) & (hsv[:, 0] <= HERO_HUE[1]) & (hsv[:, 1] >= HERO_SATURATION)
              & (hsv[:, 2] >= HERO_VALUE))
    return bool(purple.any())


def _window_hero(screen: np.ndarray, column: Rect, troop: Rect, pictures) -> int | None:
    """The hero a Select Hero window opened from ``column`` shows at its top
    (the column's hero), None when no hero shows there: no Select Hero
    window is open (the army window shows nothing like a hero there), or
    its hero has no picture."""
    above, high, wide = HERO_WINDOW
    y0 = max(int(troop.y + above * troop.h), 0)
    return _best(screen[y0:y0 + int(high * troop.h), column.x:column.x + wide * column.w], pictures, ("hero",))


def _close_select_hero(game: Game, spot: tuple[int, int], shows) -> None:
    """Select Hero closed by the tap that opened it (on the column's
    portrait), only once it's seen open (``shows(screen)``): a tap with it
    closed would open it instead, or land on whatever the game shows now."""
    if not shows(game.refresh()):
        log.info("My Army: no Select Hero window shows: not tapping to close it")
        return
    game.tap(*spot)
    game.screen = None
    game.wait(HERO_WAIT)


def _hero(game: Game, column: Rect, troop: Rect, pictures) -> int | None:
    """The hero in ``column``: its Select Hero window opened (a tap on its
    portrait), the hero's card at the window's top read, the window closed
    again (the same tap, once the window is seen open)."""
    spot = (column.x + column.w // 2, int(troop.y + HERO_TAP * troop.h))
    if not _purple_at(game.refresh(), column, spot[1]):
        raise ArmyReadError("a hero's portrait isn't where its column is (not tapping)")
    game.tap(*spot)
    game.screen = None
    try:
        game.wait(HERO_WAIT)
        return _window_hero(game.refresh(), column, troop, pictures)
    finally:
        _close_select_hero(game, spot, lambda screen: _window_hero(screen, column, troop, pictures) is not None)


# ---------------------------------------------------------------------------


def _layout(game: Game) -> tuple[np.ndarray, list[tuple[Rect, str]], dict[str, tuple[Rect, int, int]], dict[str, Rect]]:
    """My Army as it shows now: the screen, the OCR's lines, each row's
    label (its rect, n and room; the heroes' too, as "hero", when read)
    and where each row's cards are."""
    from farmbot import wordbuttons

    screen = game.refresh()
    try:
        lines = wordbuttons.read(screen) or []
    except Exception as exc:  # (no OCR on this Windows: the labels are read from their digits)
        log.warning("My Army: the screen's words can't be read here (%s)", exc)
        lines = []
    vision = getattr(game, "vision", None)
    read = _label_lines(_with_glyph_labels(lines, screen, vision), screen.shape[0])
    read = _glyph_counts(read, screen, vision)
    labels = {row: (rect, room) for row, (rect, _, room) in read.items() if row != "hero"}
    return screen, lines, read, _bands(labels, screen.shape[1])


def library_root(game: Game | None) -> Path:
    """Where the game's pictures are (templates/ by default)."""
    root = getattr(getattr(getattr(game, "vision", None), "library", None), "root", None)
    return Path(root or _default_root())


def _library_pictures(game: Game):
    return _pictures(str(library_root(game)))


def read_army(game: Game, heroes: bool = True) -> tuple[list[Entry], dict[str, int]]:
    """The army on My Army (the army window open on it, with no picker or
    Select Hero window open: an open one dims the rest of the window, and
    the heroes' taps would close it rather than open theirs): its troops,
    spells and siege machines with their counts, then its heroes (one
    each; left out with ``heroes=False``, which taps nothing), and each
    row's room. Raises ArmyReadError naming what couldn't be read."""
    if game.find(T.CASTLE_ROW) is None:  # (the Clan Castle's row, under the army: what clan._open_army waits for)
        raise ArmyReadError("the army window isn't open")
    screen, lines, read, bands = _layout(game)
    vision = getattr(game, "vision", None)
    space = {row: room for row, (_, _, room) in read.items() if row != "hero"}
    pictures = _library_pictures(game)
    army: list[Entry] = []
    size = card_size(screen, bands)
    for row, band in bands.items():
        entries = _read_row(game, screen, band, row, lines, vision, pictures, size)
        _check_row(row, entries, read[row][1])
        army += entries
    if not heroes:
        log.info("My Army: %s", army)
        return army, space
    labels = {row: (rect, room) for row, (rect, _, room) in read.items() if row != "hero"}
    screen = game.refresh()
    troop = labels["troop"][0]
    columns = _hero_columns(screen, troop)
    if "hero" in read:
        if len(columns) != read["hero"][1]:
            raise ArmyReadError(f"{len(columns)} hero columns found, the heroes' label says {read['hero'][1]}")
    elif columns:
        raise ArmyReadError("the heroes' label can't be read")
    for n, column in enumerate(columns, 1):
        hero = _hero(game, column, troop, pictures)
        if hero is None:
            raise ArmyReadError(f"a hero the bot has no picture for, or its Select Hero window didn't open "
                                f"(the {_ordinal(n)})")
        army.append({"id": hero, "count": 1})
    log.info("My Army: %s", army)
    return army, space
