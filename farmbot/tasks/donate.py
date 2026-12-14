"""Donating to Clan Castle requests from the donate window.

The window (Donation Resource) shows two rows of troop cards, with the
siege machines at their end, and a row of spells; both scroll sideways.
The bot pages along a row while a unit it wants hasn't shown yet (not when
the request names its units, nor when nothing on show is in colour: all
further along is grey then), flicks the troop rows to their end for the
siege machines, and back to their start to fill with what it paged past.
A main unit that gets nothing is logged with why.
A card in colour can be donated, a grey one can't (it doesn't fit, it's
not unlocked, or there's no resource for it; when a request names units,
those come first in the window and are the only ones in colour). Each tap
gives one unit and costs the elixir or dark elixir on the card.

The bot gives the player's main troops first, in their order, while they're
in colour; then (if asked) fills what's left with the biggest troop that
still fits; then the siege machine and spells picked. With no main troops
picked, it gives the preset army of the requester's Clan Castle level,
read from the room the request's bubble shows (see farmbot/castle.py). It never
donates while the window is set to pay with gems. Every tap is checked to
have given a unit (the window's counters change); one that didn't means
the request filled up from others' donations, and it's left at once.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from collections.abc import Sequence

import cv2
import numpy as np

from farmbot.castle import Castle, castle_for, preset
from farmbot.config import ClanConfig
from farmbot.game import Game, T
from farmbot.geometry import Rect
from farmbot.text import Font, TextStyle, pieces
from farmbot.units import BY_NAME, BY_SLUG

log = logging.getLogger(__name__)

# The donate window, in bot coordinates when its title is at TITLE_Y.
TITLE_Y = 185
TROOP_ROWS = ((268, 382), (386, 500))
SPELL_ROWS = ((553, 667),)
PANEL_X = (455, 1125)
GAP_BGR = np.array([205, 210, 210])  # the light grey between cards
GAP_RUN = 3  # px: a gap is at least this wide (about 5); a thinner run is a card's own light grey (a greyed-out one has plenty)
CARD_W = (78, 92)
ART = (0.05, 0.5, 0.06, 0.94)  # the card's picture: top, bottom, left, right shares (no level, no price)
SAME_UNIT = 0.7  # picture likeness to name a card
IN_COLOUR = 45  # mean saturation of a card's picture: in colour (donatable), below: greyed out
MAX_TAPS = 60  # taps on one request at most, whatever happens

# The request's bubble in chat, left of its Donate button: "0/55" troops,
# "0/3" spells, "1/2" siege machines, grey on dark grey. Their room is the
# requester's Clan Castle. (The window's own "Donate Troops: 0/25" is how
# much one player may give, not the castle.)
ROOM_X = {"troops": (-321, -241), "spells": (-206, -146), "siege": (-126, -71)}  # from the button's centre
ROOM_Y = (-14, 12)
ROOM_TEXT = TextStyle(max_saturation=50, min_value=100, min_area=4)
# Then brighter only: on LDPlayer the text is sharper and brighter, and at
# 100 its edges join the "0" and "/" of "0/50".
ROOM_TEXT_BRIGHT = TextStyle(max_saturation=50, min_value=170, min_area=4)
ROOM_HEIGHT = 14  # px: taller pieces are the icons, not text
ROOM_GAP = 4  # px: a wider gap ends a word; the number is the last one
ROOM_SCORE = 0.72  # a digit not learned yet scores about 0.65 against the nearest one
ROOM_FONT = "fonts/request"  # its "/" is slash.png
ROOM_SCREENS = Path("screens/donate_room")  # bubbles that couldn't be read, to learn their digits from

# Timings, in seconds (more above).
STILL_POLL = 0.1  # between looks while a row comes to rest
OPEN_POLL = 0.15  # between looks for the window's cards


@dataclass(frozen=True)
class DonateCard:
    name: str | None  # None: a unit without a picture yet
    x: int
    y: int
    w: int
    h: int
    available: bool

    @property
    def center(self) -> tuple[int, int]:
        """The card's middle, where a tap donates it."""
        return (self.x + self.w // 2, self.y + self.h // 2)

    @property
    def housing(self) -> int:
        """The unit's housing space (0 if unknown)."""
        unit = BY_NAME.get(self.name or "")
        return unit.housing if unit else 0


def _art(card: np.ndarray) -> np.ndarray:
    h, w = card.shape[:2]
    top, bottom, left, right = ART
    return card[int(h * top):int(h * bottom), int(w * left):int(w * right)]


@lru_cache(maxsize=4)
def _pictures(folder: str) -> tuple[tuple[str, np.ndarray], ...]:
    """Every unit picture under ``folder``, grey (a greyed-out card must
    still be recognised)."""
    out = []
    for path in sorted(Path(folder).glob("*.png")):
        unit = BY_SLUG.get(path.stem.split("@")[0])  # super_miner@2.png: another picture of it
        image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
        if unit and image is not None:
            out.append((unit.name, image))
    return tuple(out)


def name_card(card: np.ndarray, pictures: list[tuple[str, np.ndarray]]) -> str | None:
    """The unit whose picture ``card`` looks most like among ``pictures``,
    or None if none looks enough alike."""
    art = cv2.cvtColor(_art(card), cv2.COLOR_BGR2GRAY)
    best, best_score = None, SAME_UNIT
    for name, picture in pictures:
        sized = cv2.resize(art, (picture.shape[1], picture.shape[0]))
        score = float(cv2.matchTemplate(sized, picture, cv2.TM_CCOEFF_NORMED)[0, 0])
        if score > best_score:
            best, best_score = name, score
    return best


def _columns(screen: np.ndarray, y0: int, y1: int) -> list[tuple[int, int]]:
    """Left and right edge of each whole card in a row, from the gaps between them."""
    x0, x1 = PANEL_X
    band = screen[y0 + 7:y1 - 7, x0:x1].astype(np.int16)
    gap = list((np.abs(band - GAP_BGR).max(axis=2) < 14).mean(axis=0) > 0.5)
    # A greyed-out card's picture can have a stripe as light as the gap:
    # not a gap unless it's as wide as one (or the card is split and lost).
    i = 0
    while i < len(gap):
        if gap[i]:
            end = i
            while end < len(gap) and gap[end]:
                end += 1
            if end - i < GAP_RUN and i > 0 and end < len(gap):
                gap[i:end] = [False] * (end - i)
            i = end
        else:
            i += 1
    out, start = [], None
    for i, is_gap in enumerate([*gap, True]):
        if not is_gap and start is None:
            start = i
        elif is_gap and start is not None:
            if CARD_W[0] <= i - start <= CARD_W[1]:
                out.append((x0 + start, x0 + i))
            start = None
    return out


def read_cards(screen: np.ndarray, rows: Sequence[tuple[int, int]], pictures: list[tuple[str, np.ndarray]],
               dy: int = 0) -> list[DonateCard]:
    """The donate window's cards in ``rows`` (moved down ``dy``), each named
    and marked whether it can be given (in colour)."""
    cards = []
    for y0, y1 in rows:
        y0, y1 = y0 + dy, y1 + dy
        for left, right in _columns(screen, y0, y1):
            card = screen[y0:y1, left:right]
            saturation = float(cv2.cvtColor(_art(card), cv2.COLOR_BGR2HSV)[:, :, 1].mean())
            cards.append(DonateCard(name_card(card, pictures), left, y0, right - left, y1 - y0,
                                    saturation >= IN_COLOUR))
    return cards


def pays_with_gems(screen: np.ndarray, cards: list[DonateCard]) -> bool:
    """True if the cards' prices are in gems (the green gem icon) rather
    than elixir or dark elixir."""
    for c in cards:
        icon = screen[c.y + int(c.h * 0.82):c.y + int(c.h * 0.96), c.x + int(c.w * 0.78):c.x + c.w - 3]
        hsv = cv2.cvtColor(icon, cv2.COLOR_BGR2HSV)
        green = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 85) & (hsv[:, :, 1] > 120) & (hsv[:, :, 2] > 120)
        if icon.size and green.mean() > 0.25:
            return True
    return False


def choose(cards: list[DonateCard], main: list[str], fill: bool) -> DonateCard | None:
    """The next card to tap: the first main unit in colour, else (with
    ``fill``) the biggest troop in colour (units without a known housing
    last; siege machines only when picked), else none."""
    available = [c for c in cards if c.available]
    for name in main:
        for c in available:
            if c.name == name:
                return c
    troops = [c for c in available if not _siege(c)]
    if fill and troops:
        return max(troops, key=lambda c: c.housing)
    return None


def names_units(*groups: list[DonateCard]) -> bool:
    """True if the open request names the units it wants: those lead the
    troops' and spells' cards in colour (column by column), the rest grey.
    A request that doesn't has every card you can give in colour."""
    shown = [[c.available for c in sorted(cards, key=lambda c: (c.x, c.y))] for cards in groups]
    return (any(any(s) for s in shown) and not all(all(s) for s in shown)
            and all(s == sorted(s, reverse=True) for s in shown))


# The "Requested:" strip of a request that names its units: their icons, in a
# row above the room line, left of the Donate button (and of the donate window,
# so it's still on show while that's open: an icon goes once its units are given).
REQUESTED = (-345, -130, 365, 80)  # x, y, w, h from the Donate button's centre
ICON_W = (45, 90)  # px: an icon's width (narrower is a sliver, wider two touching)
ICON_SPLIT = 3  # columns between two pieces of one icon at most (icons sit 2 apart)
ICON_ONE = 75  # px: two pieces merged are one icon only up to this wide (an icon is ~69; more: the next one's edge)
CHAT_HEADER = (20, 10, 350, 50)  # x, y, w, h: the clan chat's header bar (the clan's name)...
CHAT_DIMMED = 100  # ...is about 130 bright, 65 behind an open donate window (the chat's at half brightness)
ICON_SATURATION, ICON_VALUE = 80, 80  # an icon's pixel: coloured or light (the strip is dark grey, about 35)
ICON_ROW = 0.1  # share of a row that's icon (one icon of the strip's five is 0.18)
ICON_SHOWN = 0.4  # share of a column, within the icons' rows, that's icon
ICON_SCALES = (0.75, 0.82, 0.88, 0.94, 1.0)  # a unit's picture against an icon's width
SAME_ICON = 0.55  # picture likeness to name an icon (the right one scores 0.6-0.8, the next 0.5 at most)


def requested_units(screen: np.ndarray, button: tuple[int, int],
                    pictures: Sequence[tuple[str, np.ndarray]], cards: Sequence[DonateCard] = ()) -> list[str]:
    """The units the request whose Donate button is at ``button`` still
    asks for, from its bubble's icons (none if it names none, or they
    can't be told). Each icon is named by the units' pictures, or failing
    that by the donate window's ``cards`` on ``screen`` (an icon is its
    card's picture, smaller: some don't frame the unit as the pictures do)."""
    x, y, w, h = REQUESTED
    x0, y0 = max(button[0] + x, 0), max(button[1] + y, 0)
    strip = screen[y0:button[1] + y + h, x0:button[0] + x + w]
    if strip.size == 0:
        return []
    hx, hy, hw, hh = CHAT_HEADER
    if float(screen[hy:hy + hh, hx:hx + hw].mean()) < CHAT_DIMMED:
        # The donate window is open: the chat behind it is shown at half brightness.
        strip = cv2.convertScaleAbs(strip, alpha=2)
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    icon = (hsv[:, :, 1] > ICON_SATURATION) | (hsv[:, :, 2] > ICON_VALUE)
    ys = np.flatnonzero(icon.mean(axis=1) > ICON_ROW)
    if ys.size == 0:
        return []
    band = icon[ys[0]:ys[-1] + 1]
    shown = band.mean(axis=0) > ICON_SHOWN
    grey = cv2.cvtColor(strip[ys[0]:ys[-1] + 1], cv2.COLOR_BGR2GRAY)
    runs: list[list[int]] = []
    i = 0
    while i < len(shown):
        if not shown[i]:
            i += 1
            continue
        end = i
        while end < len(shown) and shown[end]:
            end += 1
        if runs and i - runs[-1][1] <= ICON_SPLIT and end - runs[-1][0] <= ICON_ONE:
            runs[-1][1] = end  # one icon with a dark band down it (an Earthquake Spell's): seen split in two
        else:
            runs.append([i, end])
        i = end
    names = []
    for start, end in runs:
        if ICON_W[0] <= end - start <= ICON_W[1]:
            name = _name_icon(grey[:, start:end], pictures) or _card_for_icon(grey[:, start:end], screen, cards)
            if name:
                names.append(name)
    return names


def _name_icon(icon: np.ndarray, pictures: Sequence[tuple[str, np.ndarray]]) -> str | None:
    best, best_score = None, SAME_ICON
    for name, picture in pictures:
        ph, pw = picture.shape
        for scale in ICON_SCALES:
            w = int(icon.shape[1] * scale)
            h = int(ph * w / pw)
            if not w or h > icon.shape[0] or w > icon.shape[1]:
                continue
            score = float(cv2.matchTemplate(icon, cv2.resize(picture, (w, h)), cv2.TM_CCOEFF_NORMED).max())
            if score > best_score:
                best, best_score = name, score
    return best


CARD_PORTRAIT = (0.04, 0.7, 0.08, 0.92)  # a card's unit (no price): top, bottom, left, right shares
CARD_TO_ICON = (0.7, 0.73, 0.76, 0.79, 0.82)  # an icon's size against its card's
SAME_CARD = 0.65  # likeness of a card's unit to an icon to name it (the right one 0.75, others 0.57 at most)


def _card_for_icon(icon: np.ndarray, screen: np.ndarray, cards: Sequence[DonateCard]) -> str | None:
    best, best_score = None, SAME_CARD
    top, bottom, left, right = CARD_PORTRAIT
    for c in cards:
        if not c.name:
            continue
        card = cv2.cvtColor(screen[c.y:c.y + c.h, c.x:c.x + c.w], cv2.COLOR_BGR2GRAY)
        unit = card[int(c.h * top):int(c.h * bottom), int(c.w * left):int(c.w * right)]
        for scale in CARD_TO_ICON:
            sized = cv2.resize(unit, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if sized.shape[0] > icon.shape[0] or sized.shape[1] > icon.shape[1]:
                continue
            score = float(cv2.matchTemplate(icon, sized, cv2.TM_CCOEFF_NORMED).max())
            if score > best_score:
                best, best_score = c.name, score
    return best


def _siege(card: DonateCard) -> bool:
    return card.name in BY_NAME and BY_NAME[card.name].kind == "siege"


def asked_siege(cards: list[DonateCard]) -> list[str]:
    """The siege machines a request names: the ones in colour with a troop
    after them. One not asked for sits at the rows' end, after every troop;
    one the request names comes with the units it names, at the rows' start
    (alone, before every troop in colour; after troops it names; or after
    grey ones it named that were given already)."""
    order = sorted(cards, key=lambda c: (c.x, c.y))
    return [c.name for i, c in enumerate(order) if c.available and _siege(c)
            and any(o.name in BY_NAME and BY_NAME[o.name].kind == "troop" for o in order[i + 1:])]


def _title_dy(game: Game) -> int | None:
    match = game.find(T.DONATE_WINDOW)
    return None if match is None else match.y - TITLE_Y


def read_room(screen: np.ndarray, font: Font, button: tuple[int, int], kind: str) -> int | None:
    """The room for one kind ("troops", "spells", "siege") in the bubble of
    the request whose Donate button is at ``button``, or ``None`` if it
    can't be read."""
    read = read_room_used(screen, font, button, kind, used=False)
    return None if read is None else read[1]


def read_room_used(screen: np.ndarray, font: Font, button: tuple[int, int], kind: str,
                   used: bool = True) -> tuple[int | None, int] | None:
    """(given so far, room) for one kind in the bubble, as :func:`read_room`;
    with ``used`` false only the room is read (given is ``None``)."""
    (x0, x1), (y0, y1) = ROOM_X[kind], ROOM_Y
    region = Rect(button[0] + x0, button[1] + y0, x1 - x0, y1 - y0)
    for style in (ROOM_TEXT, ROOM_TEXT_BRIGHT):
        read = _room(screen, font, region, style, used)
        if read is not None:
            return read
    return None


def _room(screen: np.ndarray, font, region: Rect, style: TextStyle,
          used: bool = False) -> tuple[int | None, int] | None:
    word: list[np.ndarray] = []
    end = None
    for x, mask in pieces(screen, region, style):
        if mask.shape[0] > ROOM_HEIGHT:
            continue
        if end is not None and x - end > ROOM_GAP:
            word = []
        word.append(mask)
        end = x + mask.shape[1]
    # Only the room, after the "/", has to be read (what's given so far can
    # have any digit; the room is one of a few numbers).
    read = [font.classify(mask) for mask in word]
    slashes = [i for i, (char, score) in enumerate(read) if char == "slash" and score >= ROOM_SCORE]
    if not slashes or any(score < ROOM_SCORE for _, score in read[slashes[-1] + 1:]):
        return None
    room = "".join(char for char, _ in read[slashes[-1] + 1:])
    if not room.isdigit():
        return None
    if not used:
        return None, int(room)
    # What's given so far (only small numbers, as for the siege room, are
    # sure to read: the font has the digits the rooms need).
    before = read[:slashes[-1]]
    given = "".join(char for char, _ in before)
    if not before or any(score < ROOM_SCORE for _, score in before) or not given.isdigit():
        return None
    return int(given), int(room)


def read_castle(game: Game, screen: np.ndarray, button: tuple[int, int]) -> Castle | None:
    """The requester's Clan Castle, from the room its request's bubble shows."""
    try:
        font = game.vision.font(ROOM_FONT)
    except (FileNotFoundError, ValueError):
        return None
    troops, spells, siege = (read_room(screen, font, button, kind) for kind in ("troops", "spells", "siege"))
    castle = castle_for(troops, spells, siege) if troops is not None else None
    if castle is None:
        log.info("Couldn't read the Clan Castle's room (the screen is kept to learn its digits from)")
        from farmbot.tasks.village import _keep_screen

        _keep_screen(ROOM_SCREENS, screen)
        return None
    log.info("Clan Castle level %d: room for %d troops, %d spells, %d siege; units come at level %d at most",
             castle.level, castle.troops, castle.spells, castle.siege, castle.lab_cap)
    return castle


# What changes in the window when a tap gives a unit: the "Donate Troops:
# n/N" and "Donate Spells: n/N" counters (under their labels) and the strip
# of what's been given, at the bottom. A tap that changes none of them was
# turned down (the request filled up from others' donations meanwhile).
COUNTERS = ((455, 238, 320, 26), (455, 518, 320, 26), (455, 712, 670, 100))  # x, y, w, h with the title at TITLE_Y
CHANGED = 40  # a pixel this much brighter or darker in any channel has changed...
CHANGED_PIXELS = 4  # ...and this many of them is a donation that went through (a still window changes none: one thin digit is enough)
TAP_LOOKS = (0.12, 0.15, 0.2, 0.3)  # s between looks for a tap's donation to show (0.77 s in all)
# The first of them is the pause before the next tap too: a person's, so it
# follows "Waits run a touch longer" and tiredness (the others are polls).
OPEN_LOOKS = 6  # looks (0.15 s apart) for the window's cards to show once it opens

# Scrolling a row of cards sideways. A drag that slows to a stop before it
# lifts moves the row by its own length (no fling), so a page overlaps the
# one before by a couple of cards (a card cut by the panel's edge isn't
# read). To the end (the siege machines), quick flicks.
PAGE_DRAG = 400  # px; the row moves about 270 of it (the touch slop takes the rest): three cards
PAGE_MS = 650
FLICK = 560
FLICK_MS = 160
SCROLL_SETTLE = 0.25  # s before the first look at a row let go of...
STILL_LOOKS = 8  # ...then looks (0.1 s apart) until it's at rest: two the same
ROW_RESTING = 1.0  # mean change of the row's pixels between two looks below which it's at rest
MAX_PAGES = 16  # drags along one row at most (flicks to its end or start too)
ROW_STILL = 3.0  # mean change of the row's pixels below which a drag moved nothing: its end


class Refused(Exception):
    """A tap that gave nothing: the request is full (others filled it), or
    the game turned the donation down."""

    def __init__(self, given: int):
        super().__init__(f"donation refused after {given} unit(s)")
        self.given = given


def _counters(screen: np.ndarray, dy: int) -> list[np.ndarray]:
    h, w = screen.shape[:2]
    out = []
    for x, y, cw, ch in COUNTERS:
        y0, y1 = max(0, y + dy), min(h, y + dy + ch)
        out.append(screen[y0:y1, x:min(w, x + cw)].astype(np.int16))
    return out


def went_through(before: np.ndarray, after: np.ndarray, dy: int) -> bool:
    """True if a donation shows between two looks at the window: a counter
    or the strip of given units changed."""
    changed = 0
    for a, b in zip(_counters(before, dy), _counters(after, dy)):
        if a.shape == b.shape and a.size:
            changed += int((np.abs(a - b).max(axis=2) >= CHANGED).sum())
    return changed >= CHANGED_PIXELS


def _title_on(game: Game, screen: np.ndarray | None) -> int | None:
    """The window's offset on this very screenshot (``None``: closed)."""
    if screen is None:
        return None
    match = game.vision.find(screen, T.DONATE_WINDOW)
    return None if match is None else match.y - TITLE_Y


def _row_band(rows, dy: int) -> tuple[int, int]:
    return rows[0][0] + dy + 7, rows[-1][1] + dy - 7


def _drag_row(game: Game, rows, dy: int, distance: int, ms: int, slow_end: bool) -> None:
    """Drag a row of cards ``distance`` px to the left (negative: to the
    right, back to its start), along the gap between the two troop rows (or
    a spell card's top edge): long enough never to read as a tap on a card."""
    y = ((rows[0][1] + rows[1][0]) // 2 if len(rows) > 1 else rows[0][0] + 10) + dy
    x1 = PANEL_X[1] - 50 if distance > 0 else PANEL_X[0] + 50
    x2 = x1 - distance
    drag = getattr(game.device, "drag", None)
    if slow_end and drag is not None:
        # Along the row, slowing down, then held still a moment before
        # lifting: the row stops where the finger does.
        game.check_in_front()
        steps = 14
        points = [(round((x1 + (x2 - x1) * (1 - (1 - i / steps) ** 2)) * game.scale), round(y * game.scale))
                  for i in range(steps + 1)]
        points += [points[-1]] * 4
        if drag(points, ms):
            game.screen = None
            return
    game.swipe(x1, y, x2, y, ms)


def _at_rest(game: Game, rows, dy: int) -> np.ndarray:
    """The screen once a row let go of has stopped (a flick coasts, and
    may bounce at the row's end): two looks in a row the same."""
    y0, y1 = _row_band(rows, dy)
    x0, x1 = PANEL_X
    game.wait(SCROLL_SETTLE, exact=True)
    last = game.refresh()
    for _ in range(STILL_LOOKS):
        game.wait(STILL_POLL, exact=True)
        now = game.refresh()
        if _title_on(game, now) != dy:
            return now
        band = (slice(y0, y1), slice(x0, x1))
        if float(np.abs(now[band].astype(np.int16) - last[band].astype(np.int16)).mean()) < ROW_RESTING:
            return now
        last = now
    return last


def scroll_row(game: Game, rows: Sequence[tuple[int, int]], dy: int, to_end: bool = False, back: bool = False) -> np.ndarray | None:
    """Move a row of cards on (a page, or a flick towards its end; ``back``:
    a flick towards its start); the screen after, or ``None`` if it didn't
    move (it was at that end) or the window closed."""
    before = game.screen if game.screen is not None else game.refresh()
    y0, y1 = _row_band(rows, dy)
    x0, x1 = PANEL_X
    if back:
        _drag_row(game, rows, dy, -FLICK, FLICK_MS, slow_end=False)
    elif to_end:
        _drag_row(game, rows, dy, FLICK, FLICK_MS, slow_end=False)
    else:
        _drag_row(game, rows, dy, PAGE_DRAG, PAGE_MS, slow_end=True)
    after = _at_rest(game, rows, dy)
    if _title_on(game, after) != dy:
        return None
    moved = float(np.abs(after[y0:y1, x0:x1].astype(np.int16) - before[y0:y1, x0:x1].astype(np.int16)).mean())
    return after if moved >= ROW_STILL else None


def _flick_along(game: Game, rows, dy: int, back: bool = False) -> np.ndarray:
    """Flick a row to its end (``back``: its start) until it stops moving;
    the screen after."""
    for _ in range(MAX_PAGES):
        if scroll_row(game, rows, dy, to_end=not back, back=back) is None:
            break
    return game.screen if game.screen is not None else game.refresh()


def _give(game: Game, rows, main: list[str], fill: bool, pictures, limit: int,
          counts: dict[str, int | None] | None = None, to_end: bool = False, asked: bool = False,
          why: str = "each", told: set | None = None) -> int:
    """Donate from one set of rows (troops or spells) until nothing more
    should or can be given; with ``counts``, at most that many of each main
    unit (``None``: as many as fit). The row is paged through while a main
    unit wanted hasn't shown yet; ``to_end`` goes to the row's end first
    (the siege machines). ``asked``: the request names its units (they lead
    the row, in colour), so the row isn't paged: what's further is grey.
    Each tap is checked to have given a unit: one that didn't raises
    :class:`Refused`. Returns how many units were given; a main unit that
    got none is logged with why (``why``: "each", "named" for units the
    request names, "any" for one line if none of ``main`` was given)."""
    left = {name: count for name, count in (counts or {}).items() if count is not None}

    def wanted() -> list[str]:
        return [n for n in main if left.get(n, 1) > 0]

    given = pages = 0
    seen: set[str | None] = set()  # every unit on show so far (paging stops once the wanted ones have)
    coloured: set[str | None] = set()  # ...and the ones of them in colour
    gave: dict[str | None, int] = {}
    went_back = False

    def fill_behind() -> bool:
        # Filling would give something seen in colour on a page left behind.
        return fill and pages > 0 and not went_back and any(
            n not in main and not (n in BY_NAME and BY_NAME[n].kind == "siege") for n in coloured)

    screen = game.refresh()
    dy = _title_on(game, screen)
    if dy is not None and to_end:
        # Straight to the row's end, unless what's wanted is in colour
        # where the window opens (a request that names it may put it first).
        here = read_cards(screen, rows, pictures, dy)
        if not any(c.available and c.name in main for c in here):
            screen = _flick_along(game, rows, dy)
    elif dy is not None and not any(c.available for c in read_cards(screen, rows, pictures, dy)):
        # Nothing in colour where the window opens, the cheapest units
        # included: this kind's room is full (or there's no elixir).
        # Paging on would find only grey cards.
        if main or fill:
            kind = "spell" if rows == SPELL_ROWS else "troop"
            log.info("No %s can be given: every card is greyed out (%s)", kind,
                     f"the request asks for no {kind}s" if asked
                     else "the request has no room left for them, or there isn't the elixir")
        return 0
    while given < limit:
        dy = _title_on(game, screen)
        if dy is None:
            break  # the window closed: the request is full
        cards = read_cards(screen, rows, pictures, dy)
        seen.update(c.name for c in cards)
        coloured.update(c.name for c in cards if c.available)
        card = choose(cards, wanted(), fill)
        unseen = [] if asked else [n for n in wanted() if n not in seen]
        if card is None and not unseen and fill_behind():
            # Paged on to a main unit that's grey there, and what can be
            # given was further back: back to the row's start to fill.
            went_back = True
            seen.update(wanted())
            screen = _flick_along(game, rows, dy, back=True)
            continue
        if card is None or (card.name not in main and unseen):
            # A main unit wanted may be further along the row: page on to
            # it (filling waits until every one has shown, or the row ends).
            if not unseen:
                break
            moved = scroll_row(game, rows, dy) if pages < MAX_PAGES else None
            pages += 1
            if moved is not None:
                screen = moved
                continue
            # None: the row's end, or the window closed as it moved. The screen
            # from before the scroll can't tell those apart: the one after can.
            screen = game.screen if game.screen is not None else game.refresh()
            if card is None and not fill_behind():
                break
            seen.update(wanted())  # the row's end: fill from here (or from its start, above)
            continue
        name = card.name
        log.info("Donating %s", name or "an unknown unit")
        # Give it while it stays in colour (and stays the best choice).
        retried = False
        while given < limit:
            game.tap(*card.center)
            game.screen = None
            after = screen
            for i, pause in enumerate(TAP_LOOKS):
                game.wait(pause, exact=i > 0)
                after = game.refresh()
                if _title_on(game, after) != dy or went_through(screen, after, dy):
                    break
            if _title_on(game, after) != dy:
                # It closed: the request filled (this tap may have been the last).
                return given + 1 if went_through(screen, after, dy) else given
            if not went_through(screen, after, dy):
                # Once more if it's still there in colour (a tap the game
                # missed); a second that gives nothing: the request is full.
                here = read_cards(after, rows, pictures, dy)
                again = next((c for c in here if c.name == name and c.available and abs(c.x - card.x) < 20), None)
                if retried or again is None:
                    raise Refused(given)
                retried, card, screen = True, again, after
                continue
            given += 1
            gave[name] = gave.get(name, 0) + 1
            if name in left:
                left[name] -= 1
            screen = after
            here = read_cards(screen, rows, pictures, dy)
            card = next((c for c in here if c.name == name and c.available and abs(c.x - card.x) < 20), None)
            if card is None or choose(here, wanted(), fill) != card:
                break  # greyed out, given enough, or something better is on show now
    if given < limit and _title_on(game, game.screen if game.screen is not None else game.refresh()) is not None:
        if why == "any":
            if not any(gave.values()):
                log.info("Not donating a siege machine: none in colour (each greyed out, or the request's room went)")
            return given
        for name in main:
            if not gave.get(name) and (told is None or name not in told):
                if told is not None:
                    told.add(name)  # once a request, not once a round
                if why != "named" or name in coloured:
                    reason = why_not(name, seen, coloured, asked, fill)
                elif name in seen:
                    reason = ("greyed out: below the level the request allows (\"Only allow highest level "
                              "donations\"), or not enough elixir / dark elixir")
                else:
                    reason = "its card wasn't found in the window (its picture wasn't recognised, or not unlocked)"
                log.info("Not donating %s: %s", name, reason)
    return given


def _give_requested(game: Game, rows, kinds: tuple[str, ...], pictures, limit: int,
                    button: tuple[int, int]) -> int:
    """Give what the request's bubble names (of ``kinds``) from ``rows``, one
    of each at a time, the bubble looked at again after each round: an icon
    goes once its units are given (how many it wants isn't read). The game
    keeps their room for them, so they're given before the rest. Returns how
    many units were given (:class:`Refused` as :func:`_give`)."""
    given, told = 0, set()
    while given < limit:
        screen = game.screen if game.screen is not None else game.refresh()
        dy = _title_on(game, screen)
        if dy is None:
            break
        cards = read_cards(screen, rows, pictures, dy)
        names = [n for n in requested_units(screen, button, pictures, cards)
                 if n in BY_NAME and BY_NAME[n].kind in kinds]
        if not names:
            break
        try:
            n = _give(game, rows, names, False, pictures, limit - given, dict.fromkeys(names, 1), asked=True,
                      why="named", told=told)
        except Refused as refused:
            raise Refused(given + refused.given) from None
        if not n:
            break
        given += n
        game.screen = None
    return given


SIEGE_NAMES = [u.name for u in BY_NAME.values() if u.kind == "siege"]


def siege_room_left(game: Game, request: np.ndarray | None, button: tuple[int, int] | None) -> bool:
    """The request's bubble shows room left for a siege machine (given less
    than its room). Unread, or no bubble: no."""
    if request is None or button is None:
        return False
    try:
        font = game.vision.font(ROOM_FONT)
    except (FileNotFoundError, ValueError):
        return False
    read = read_room_used(request, font, button, "siege")
    return read is not None and read[0] is not None and read[0] < read[1]


def why_not(name: str, seen: set, coloured: set, asked: bool, fill: bool) -> str:
    """Why a main unit got nothing, as far as the window tells: no card for
    it, or a grey one (which looks the same whatever the reason)."""
    if name in coloured:
        return "the request had no room left for it"
    if name not in seen and not asked:
        return "no card for it in the window (not unlocked yet, or its picture wasn't recognised)"
    if asked:  # (grey, or further along the row, which isn't paged through then)
        return ("greyed out: the request asks for other units" +
                ("" if fill else " (\"Fill the rest\" is off, so those aren't given either)"))
    return "greyed out: no room left for it in the request, not unlocked, or not enough elixir / dark elixir"


def wait_for_cards(game: Game) -> int | None:
    """Once the window's title shows, a few quick looks until its cards do
    (they slide in with it). Its offset, or ``None`` if it closed."""
    for _ in range(OPEN_LOOKS):
        screen = game.refresh()
        dy = _title_on(game, screen)
        if dy is None:
            return None
        if _columns(screen, TROOP_ROWS[0][0] + dy, TROOP_ROWS[0][1] + dy):
            return dy
        game.wait(OPEN_POLL, exact=True)
    return _title_on(game, game.screen)


def donate_open_window(game: Game, cfg: ClanConfig, request: np.ndarray | None = None,
                       button: tuple[int, int] | None = None) -> int:
    """Fill the request whose donate window is open. ``request`` is the
    chat before it opened and ``button`` its Donate button there (to read
    the castle's room from the bubble). Returns units given; a request that
    turns a donation down (full meanwhile) is left at once."""
    dy = wait_for_cards(game)
    if dy is None:
        return 0
    pictures = _pictures(str(Path(game.vision.library.root) / T.DONATE_ITEM_DIR))
    screen = game.screen
    troops, spell_cards = read_cards(screen, TROOP_ROWS, pictures, dy), read_cards(screen, SPELL_ROWS, pictures, dy)
    if pays_with_gems(screen, troops + spell_cards):
        log.warning("The donate window is set to pay with gems: not donating (switch it back to elixir)")
        return 0
    limit = MAX_TAPS
    # No main troops picked: the preset army of the requester's castle
    # level. A request that names its units shows only those in colour, so
    # the preset's others are passed over and the filling gives those.
    # With donate_by picked in the window, the lists aren't used: "same" gives
    # donate_army to every request, "level" the castle level's preset (troops,
    # spells and siege alike).
    main_picked, siege_picked, spells_picked = ([], [], []) if cfg.donate_by else \
        (cfg.donate_main, cfg.donate_siege, cfg.donate_spells)
    if cfg.donate_by == "same":
        castle, plan = None, preset(cfg.donate_army)
    else:
        castle = None if main_picked or request is None or button is None else read_castle(game, request, button)
        plan = preset(cfg.donate_presets.get(str(castle.level), [])) if castle else {}

    def of(kind: str, picked: list[str]) -> list[str]:
        return [n for n in picked or list(plan) if BY_NAME.get(n) and BY_NAME[n].kind == kind]

    given = 0
    if request is not None and button is not None:
        named = requested_units(request, button, pictures, troops + spell_cards)
        if named:
            log.info("The request asks for: %s", ", ".join(named))
            # Those first, whatever's picked: the room left after is for the rest.
            for rows, kinds in ((TROOP_ROWS, ("troop", "siege")), (SPELL_ROWS, ("spell",))):
                if not any(BY_NAME[n].kind in kinds for n in named if n in BY_NAME):
                    continue
                try:
                    given += _give_requested(game, rows, kinds, pictures, limit - given, button)
                except Refused as refused:
                    given += refused.given
                if _title_on(game, game.screen if game.screen is not None else game.refresh()) is None:
                    return given  # it closed: full
    siege = of("siege", siege_picked)
    spells = of("spell", spells_picked)
    # A request that names its units has them first in colour, the rest
    # grey: the rows aren't paged through then (nothing further can be given).
    asked = names_units(troops, spell_cards)
    if asked:
        log.info("The request names the units it wants: %s", ", ".join(sorted(
            {c.name or "an unknown unit" for c in troops + spell_cards if c.available})))
    if cfg.donate_fill:
        # A siege machine the request names is given like the troops and
        # spells it names, picked or not: the filling never gives one, so a
        # request for siege machines alone got nothing.
        siege += [n for n in asked_siege(troops) if n not in siege]
    # Spells: the ones picked; filling them too only when the request names
    # its units (then what's in colour is what it asked for).
    fill_spells = cfg.donate_fill and asked
    steps = [(TROOP_ROWS, of("troop", main_picked), cfg.donate_fill, plan, False, asked)]
    if siege:
        # Siege machines sit at the end of the troop rows: only the ones picked.
        steps.append((TROOP_ROWS, siege, False, None if siege_picked else plan, True, asked))
    if spells or fill_spells:
        steps.append((SPELL_ROWS, spells, fill_spells, None if spells_picked else plan, False, asked))
    if cfg.donate_fill and siege_room_left(game, request, button):
        # Filling: room left for a siege machine (none picked, named, or in
        # the castle's preset, or those not in colour): any one in colour at
        # the row's end. Nothing's paged: they're all there.
        steps.append((TROOP_ROWS, [n for n in SIEGE_NAMES if n not in siege], False, None, True, True, "any"))
    for rows, main, fill, counts, to_end, no_paging, *why in steps:
        if given >= limit:
            break
        try:
            given += _give(game, rows, main, fill, pictures, limit - given, counts, to_end, no_paging, *why)
        except Refused as refused:
            # That kind's room is full: troops, siege machines and spells each
            # have their own (a request full of troops can still take its
            # siege machine; Discord, 4 Dec). Full of everything, the window
            # closes by itself.
            given += refused.given
            kind = "spells" if rows == SPELL_ROWS else "siege machines" if to_end else "troops"
            log.info("No more %s for this request (the game turned one down)", kind)
        if _title_on(game, game.screen if game.screen is not None else game.refresh()) is None:
            break  # it closed: full
    return given
