"""Signs the game in to another of the accounts saved on this device:
profile (the level badge, top left) → Settings → the round arrows beside
Supercell ID's "Open" → Switch ID. That list has a white card per account
(its Supercell ID name, the village's name, its Town Hall), and tapping one
loads that account at once.

The cards are found by their shape (white and wide on the list's grey) and
their words read with Windows' OCR, so no wording is needed. Only a card
with its names read (two lines or more) is ever tapped: never the pencil
above the list (it edits the list) nor "Log in to Supercell ID" below it
(one line). The list is left with its X, never Back."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from collections.abc import Callable

import cv2
import numpy as np

from farmbot import accounts
from farmbot.game import Game, T
from farmbot.tasks.village import close_all_windows

log = logging.getLogger(__name__)

PROFILE_AT = (68, 75)  # the player's level badge, top left (as tasks/export.py)
NEEDED = (T.SETTINGS_TAB, T.SWITCH_ACCOUNT, T.SWITCH_CLOSE)

CARD_WHITE = 250  # the cards' white (the list around them is a light grey)
CARD_MIN_WIDTH = 0.3  # of the screen's width
CARD_HEIGHT = (0.08, 0.3)  # of the screen's height
OCR_HEIGHT = 1344  # the list is read at this height: its small grey names are missed smaller
NAME_SATURATION = 40  # above it a pixel is colour (emoji, icons), not the names' black and grey
EMOJI_PAD = 2  # px around an emoji's coloured parts also made white
MAX_SWIPES = 6  # the list scrolls with many accounts (Supercell ID keeps up to about 20)
MORE_BELOW = 0.7  # the last account's card ends below this share of the screen: the list may go on

# Timings, in seconds.
SETTINGS_TIMEOUT = 4  # for the profile window, then the list, to show
LIST_WAIT = 1.5  # the list sliding in
LIST_POLL = 0.5  # between looks for it
SWIPE_WAIT = 1.0  # the list coming to rest after a swipe
CLOSE_WAIT = 1.0


@dataclass(frozen=True)
class Card:
    """One account in the list: where it is, and the lines read on it."""

    x: int
    y: int
    w: int
    h: int
    lines: tuple[str, ...]

    @property
    def key(self) -> str:
        """What tells it apart across looks: its first line (the Supercell ID
        name, the biggest letters)."""
        return simple(self.lines[0])

    @property
    def village(self) -> str:
        """The village's name: the line under the Supercell ID name (the
        first line when fewer were read)."""
        return self.lines[1] if len(self.lines) >= 3 else self.lines[0]

    @property
    def label(self) -> str:
        return " · ".join(self.lines[:2])

    def names(self, name: str) -> bool:
        """One of its lines is ``name`` (a profile's, named after the village)."""
        wanted = simple(name)
        return bool(wanted) and any(simple(line) == wanted for line in self.lines)


def simple(text: str) -> str:
    """``text`` lowercased, without spaces or marks: OCR's spacing and dots vary."""
    return re.sub(r"[\W_]+", "", text.lower())


def card_boxes(screen: np.ndarray) -> list[tuple[int, int, int, int]]:
    """The list's white cards (x, y, w, h), top to bottom."""
    height, width = screen.shape[:2]
    grey = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY) if screen.ndim == 3 else screen
    white = (grey >= CARD_WHITE).astype(np.uint8)
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w >= CARD_MIN_WIDTH * width and CARD_HEIGHT[0] * height <= h <= CARD_HEIGHT[1] * height \
                and cv2.contourArea(contour) >= 0.8 * w * h:  # a card is a filled box (rounded corners)
            boxes.append((x, y, w, h))
    return sorted(boxes, key=lambda b: b[1])


def cards_in(boxes: list[tuple[int, int, int, int]], lines: list[tuple[int, int, int, int, str]]) -> list[Card]:
    """The cards with the lines read inside them; only those with two
    lines or more (an account's: names, not a lone "Log in")."""
    cards = []
    for x, y, w, h in boxes:
        inside = sorted((ly, lx, text) for lx, ly, lw, lh, text in lines
                        if x <= lx + lw / 2 <= x + w and y <= ly + lh / 2 <= y + h)
        if len(inside) >= 2:
            cards.append(Card(x, y, w, h, tuple(text for _, _, text in inside)))
    return cards


def without_emoji(screen: np.ndarray) -> np.ndarray:
    """``screen`` with each coloured thing (an emoji, the game's icon, the
    avatar) made white over its whole box: the names' letters are black and
    grey. Read so, a name of emoji keeps its words, with a space where each
    emoji was (an emoji beside the letters reads as a stray letter, or makes
    OCR miss the whole line)."""
    if screen.ndim != 3:
        return screen
    colour = (cv2.cvtColor(screen, cv2.COLOR_BGR2HSV)[:, :, 1] > NAME_SATURATION).astype(np.uint8)
    colour = cv2.dilate(colour, np.ones((3, 3), np.uint8))  # (an emoji's parts as one)
    plain = screen.copy()
    _, _, stats, _ = cv2.connectedComponentsWithStats(colour)
    for x, y, w, h, _ in stats[1:]:  # (its grey parts too: a sword's blade, a cup's rim)
        plain[max(0, y - EMOJI_PAD):y + h + EMOJI_PAD, max(0, x - EMOJI_PAD):x + w + EMOJI_PAD] = 255
    return plain


def tidy(text: str) -> str:
    """A line read without the marks left of an emoji (a lone "—", "•" or
    "*"): only its words, one space apart."""
    return " ".join(word for word in text.split() if any(ch.isalnum() for ch in word))


def read_cards(game: Game) -> list[Card]:
    """The accounts the list shows now, read with the emoji taken out. A card
    read so with a line missing is read again as it shows."""
    screen = game.refresh()
    boxes = card_boxes(screen)
    if not boxes:
        return []
    left = min(b[0] for b in boxes)
    zoom = OCR_HEIGHT / screen.shape[0]

    def read(picture: np.ndarray) -> list[Card]:
        lines = [(x + left, y, w, h, tidy(text))
                 for x, y, w, h, text in accounts.read_lines(picture[:, left:], zoom)]
        return cards_in(boxes, [line for line in lines if line[4]])

    cards = read(without_emoji(screen))
    if any(len(c.lines) < 3 for c in cards):
        again = {(c.x, c.y): c for c in read(screen)}
        # Only a card already found (two lines or more) is completed: never "Log in" made one.
        cards = [c if len(again.get((c.x, c.y), c).lines) <= len(c.lines) else again[(c.x, c.y)]
                 for c in cards]
    return cards


def open_list(game: Game) -> bool:
    """Profile → Settings → the round arrows: the Switch ID list shows. False
    (with the windows closed) if it didn't."""
    tab = None
    for _ in range(2):  # (a popup may take the first tap)
        game.tap(*PROFILE_AT)
        tab = game.wait_for(T.SETTINGS_TAB, timeout=SETTINGS_TIMEOUT)
        if tab is not None:
            break
    if tab is None:
        log.info("Switch account: the profile didn't open")
        return False
    game.tap_match(tab)
    arrows = game.wait_for(T.SWITCH_ACCOUNT, timeout=SETTINGS_TIMEOUT)
    if arrows is None:
        log.info("Switch account: no switch button in Settings (no Supercell ID on this device?)")
        close_all_windows(game)
        return False
    game.tap_match(arrows)
    deadline = game.clock() + SETTINGS_TIMEOUT
    while not _list_open(game):
        if game.clock() >= deadline:
            log.info("Switch account: the list of accounts didn't open")
            close_all_windows(game)
            return False
        game.wait(LIST_POLL, exact=True)
    game.wait(LIST_WAIT)
    return True


def _list_open(game: Game) -> bool:
    """The Switch ID list shows: its X, or its white cards (Supercell's own
    window, drawn at its own size: the X may not match on every screen)."""
    screen = game.refresh()
    return game.find(T.SWITCH_CLOSE) is not None or bool(card_boxes(screen))


def close_list(game: Game) -> None:
    """The list's X, then the profile window's."""
    game.refresh()
    if game.click(T.SWITCH_CLOSE):
        game.wait(CLOSE_WAIT)
    close_all_windows(game)


def read_list(game: Game) -> list[Card] | None:
    """Every account in the list, in its order (opened, read to its end and
    closed again: nothing tapped), or None if it didn't open."""
    if not all(game.has(n) for n in NEEDED) or not open_list(game):
        return None
    cards: list[Card] = []
    _pick(game, lambda card: True, cards, reading=True)
    return cards


def switch(game: Game, avoid: Callable[[Card], bool], seen_cards: list[Card] | None = None) -> Card | None:
    """Opens the list and taps the first account ``avoid`` doesn't turn
    down (scrolling down for more): the game then loads it. Returns that
    card, or None (no other account, or the list didn't open: closed again).
    ``seen_cards`` gets every card read on the way, in the list's order."""
    if not all(game.has(n) for n in NEEDED) or not open_list(game):
        return None
    return _pick(game, avoid, seen_cards)


def _pick(game: Game, avoid: Callable[[Card], bool], seen_cards: list[Card] | None,
          reading: bool = False) -> Card | None:
    """The list open: taps the first account ``avoid`` doesn't turn down, or
    (none) closes the list. Returns the card tapped."""
    seen: set[str] = set()
    for i in range(MAX_SWIPES + 1):
        cards = read_cards(game)
        if seen_cards is not None:
            seen_cards.extend(c for c in cards if c.key not in {s.key for s in seen_cards})
        for card in cards:
            if card.key not in seen and not avoid(card):
                log.info("Switch account: to %s", card.label)
                game.tap(card.x + card.w // 2, card.y + card.h // 2)
                return card
        new = {c.key for c in cards} - seen
        seen |= new
        bottom, top = (cards[-1], cards[0]) if cards else (None, None)
        if not new or i == MAX_SWIPES or bottom.y + bottom.h < MORE_BELOW * game.size[1]:
            break  # (every account in view: the list doesn't scroll)
        x = bottom.x + bottom.w // 2
        game.swipe(x, bottom.y + bottom.h // 2, x, top.y, 700)  # (a long drag: not a tap)
        game.wait(SWIPE_WAIT)
    log.info("Switch account: %d account(s) in the list%s", len(seen), "" if reading else ", none to switch to")
    close_list(game)
    return None
