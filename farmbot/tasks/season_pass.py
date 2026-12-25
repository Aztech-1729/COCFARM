"""Claim unlocked Season Pass / Gold Pass rewards (Silver and Gold tracks).

Opens the Season Pass shield button right of Battle when its red notification
badge is showing, verifies the ``Pass Rewards`` tab is open, and taps every
unlocked neon-green ``Claim!`` badge inside the reward track area.

Safety:
- Never taps the left-side ``Unlock Big Perks!`` purchase card (restricted to
  ``x >= 0.28 * w`` and neon-green ``Claim!`` text mask matching).
- Never taps locked rewards, ``Sell``/gem prompts, or any popup button other
  than ``buttons/close`` (top-right X).
- Tracks attempted spots and stops cleanly when a reward stays unclaimable
  (e.g. full storages or magic items already at cap).
- Always closes the Season Pass screen before returning.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import TYPE_CHECKING

import cv2
import numpy as np

from farmbot.game import Game, T
from farmbot.geometry import Rect

if TYPE_CHECKING:
    from farmbot.vision import Match

log = logging.getLogger(__name__)

LOOK_EVERY = timedelta(hours=1)
PICTURES = (T.SEASON_PASS_BTN, T.SEASON_PASS_REWARDS, T.SEASON_PASS_CLAIM)

BTN_LIKENESS = 0.85
TAB_LIKENESS = 0.85
CLAIM_LIKENESS = 0.72  # real hits: 0.817-1.000; noise/purchase card <= 0.384
CLOSE_LIKENESS = 0.80

# HSV mask isolating the bright neon-green "Claim!" text over any reward icon.
CLAIM_HSV_LOW = (42, 170, 190)
CLAIM_HSV_HIGH = (75, 255, 255)

# Red notification badge on the button's top-right corner.
BADGE_RED = 80
SAME_DIGITS = 0.75

# Track bounds as shares of screen width / height (excludes left purchase card).
TRACK_LEFT = 0.26
TRACK_RIGHT = 0.99
TRACK_TOP = 0.16
TRACK_BOTTOM = 0.78

MAX_CLAIMS = 20
MAX_SWIPES_PER_DIR = 6
MAX_CHEST_TAPS = 10
SAME_SPOT = 45  # px radius for deduplicating or skipping tried Claim! hits
SAME_TRACK = 2.5  # mean gray diff below which the track stopped scrolling

OPEN_WAIT = 1.6
SETTLE_WAIT = 0.9
SWIPE_WAIT = 0.8
CLOSE_WAIT = 0.8


def available(game: Game) -> bool:
    """True when all Season Pass template pictures are present."""
    return all(game.has(p) for p in PICTURES)


def _button_region(game: Game) -> Rect:
    w, h = game.size
    return Rect(0, int(h * 0.78), int(w * 0.38), h - int(h * 0.78))


def find_button(game: Game) -> Match | None:
    """Find the Silver/Gold Pass shield button in the bottom-left bar."""
    if not game.has(T.SEASON_PASS_BTN):
        return None
    return game.find(T.SEASON_PASS_BTN, BTN_LIKENESS, region=_button_region(game))


# Brown "seen but unclaimed" badge sits on the button's top-left corner.
BADGE_BROWN = 250


def badge(screen: np.ndarray, btn: Match) -> np.ndarray | None:
    """Return the notification badge mask on ``btn`` (red top-right or brown top-left), or None."""
    h, w = screen.shape[:2]
    # 1. Bright red badge (new/unviewed rewards) on top-right corner.
    x0 = max(btn.x, 0)
    y0 = max(round(btn.y - 1.6 * btn.h), 0)
    x1 = min(round(btn.x + 1.3 * btn.w), w)
    y1 = min(btn.y + 4, h)
    area = screen[y0:y1, x0:x1]
    if area.size > 0:
        hsv = cv2.cvtColor(area, cv2.COLOR_BGR2HSV)
        red = ((hsv[:, :, 0] <= 8) | (hsv[:, :, 0] >= 172)) & (hsv[:, :, 1] >= 150) & (hsv[:, :, 2] >= 150)
        if int(red.sum()) >= BADGE_RED:
            ys, xs = np.nonzero(red)
            inside = hsv[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            white = (inside[:, :, 1] <= 70) & (inside[:, :, 2] >= 200)
            sub_red = red[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            return np.where(white, 255, np.where(sub_red, 128, 0)).astype(np.uint8)
    # 2. Dark brown badge (already viewed, still unclaimed rewards) on top-left corner.
    lx0 = max(round(btn.x - 1.1 * btn.w), 0)
    ly0 = max(round(btn.y - 1.6 * btn.h), 0)
    lx1 = min(round(btn.x - 0.1 * btn.w), w)
    ly1 = min(round(btn.y - 0.3 * btn.h), h)
    larea = screen[ly0:ly1, lx0:lx1]
    if larea.size > 0:
        lhsv = cv2.cvtColor(larea, cv2.COLOR_BGR2HSV)
        brown = (lhsv[:, :, 0] >= 4) & (lhsv[:, :, 0] <= 24) & (lhsv[:, :, 1] >= 90) & (lhsv[:, :, 2] >= 80) & (lhsv[:, :, 2] <= 170)
        if int(brown.sum()) >= BADGE_BROWN:
            ys, xs = np.nonzero(brown)
            inside = lhsv[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            text = inside[:, :, 2] >= 175
            sub_brown = brown[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            return np.where(text, 255, np.where(sub_brown, 64, 0)).astype(np.uint8)
    return None


def same_badge(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    """Whether two badge masks represent the same notification count."""
    if a is None or b is None:
        return a is None and b is None
    if abs(a.shape[0] - b.shape[0]) > 3 or abs(a.shape[1] - b.shape[1]) > 3:
        return False
    b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
    wa, wb = a == 255, b == 255
    both = int((wa | wb).sum())
    return both == 0 or int((wa & wb).sum()) / both >= SAME_DIGITS


def claim_mask(bgr: np.ndarray) -> np.ndarray:
    """Binary mask isolating bright neon-green ``Claim!`` lettering."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    low = np.array(CLAIM_HSV_LOW, dtype=np.uint8)
    high = np.array(CLAIM_HSV_HIGH, dtype=np.uint8)
    return cv2.inRange(hsv, low, high)


def _track_rect(shape: tuple[int, ...]) -> Rect:
    h, w = shape[:2]
    x0 = int(w * TRACK_LEFT)
    y0 = int(h * TRACK_TOP)
    return Rect(x0, y0, int(w * TRACK_RIGHT) - x0, int(h * TRACK_BOTTOM) - y0)


def find_claims(screen: np.ndarray, tmpl_mask: np.ndarray) -> list[tuple[int, int, float]]:
    """Locate ``Claim!`` badge centres inside the safe reward track, left to right."""
    if tmpl_mask.ndim == 3:
        tmpl_mask = cv2.cvtColor(tmpl_mask, cv2.COLOR_BGR2GRAY)
    rect = _track_rect(screen.shape)
    crop = screen[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w]
    if crop.shape[0] < tmpl_mask.shape[0] or crop.shape[1] < tmpl_mask.shape[1]:
        return []
    mask = claim_mask(crop)
    res = cv2.matchTemplate(mask, tmpl_mask, cv2.TM_CCOEFF_NORMED)
    th, tw = tmpl_mask.shape[:2]
    hits: list[tuple[int, int, float]] = []
    work = res.copy()
    while True:
        _, score, _, (lx, ly) = cv2.minMaxLoc(work)
        if score < CLAIM_LIKENESS:
            break
        cx = rect.x + lx + tw // 2
        cy = rect.y + ly + th // 2
        hits.append((cx, cy, float(score)))
        x0, y0 = max(lx - tw // 2, 0), max(ly - th // 2, 0)
        work[y0:y0 + th, x0:x0 + tw] = -1.0
    hits.sort(key=lambda item: (item[0], item[1]))
    return hits


def _claim_template(game: Game) -> np.ndarray | None:
    if not game.has(T.SEASON_PASS_CLAIM):
        return None
    pics = game.vision.library.get(T.SEASON_PASS_CLAIM)
    if not pics:
        return None
    img = pics[0][1]
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _is_open(game: Game) -> bool:
    return bool(game.has(T.SEASON_PASS_REWARDS) and game.find(T.SEASON_PASS_REWARDS, TAB_LIKENESS))


def _close_pass(game: Game) -> None:
    """Close the Season Pass window (or any popup above it) via the red X only."""
    for _ in range(3):
        game.refresh()
        if find_button(game) is not None and not _is_open(game):
            return
        closes = game.find_all(T.CLOSE, CLOSE_LIKENESS) if game.has(T.CLOSE) else []
        if not closes:
            return
        # Prefer the lower popup X first; top-right X closes the pass itself.
        target = max(closes, key=lambda m: (m.y, m.x))
        game.tap_match(target)
        game.wait(CLOSE_WAIT)


def _handle_chest_or_popup(game: Game) -> bool:
    """Handle an event chest opening (including its Continue button) or a popup.

    Returns True if a chest room / Continue reward screen was handled.
    """
    from farmbot.tasks import village

    if _is_open(game):
        return False
    cont_btn = game.find(T.CONTINUE) if game.has(T.CONTINUE) else None
    if village.in_chest_room(game) or cont_btn is not None:
        w, h = game.size
        for _ in range(MAX_CHEST_TAPS):
            if _is_open(game) or find_button(game) is not None:
                return True
            if game.has(T.CONTINUE):
                cont = game.find(T.CONTINUE)
                if cont is not None:
                    game.tap_match(cont)
                    game.wait(SETTLE_WAIT)
                    game.refresh()
                    continue
            if village.in_chest_room(game):
                village.open_event_chests(game)
                game.wait(SETTLE_WAIT)
                game.refresh()
                continue
            game.tap(w // 2, h // 2, jitter=10)
            game.wait(SETTLE_WAIT)
            game.refresh()
        return True
    # Any popup over the pass (e.g. "Storage Full" / "Sell for gems") is closed with X only.
    closes = game.find_all(T.CLOSE, CLOSE_LIKENESS) if game.has(T.CLOSE) else []
    if closes:
        popup_x = max(closes, key=lambda m: m.y)
        if popup_x.y > game.size[1] * 0.12:
            log.info("Season Pass: closing popup over reward (storage or cap full)")
            game.tap_match(popup_x)
            game.wait(CLOSE_WAIT)
            game.refresh()
    return False


def _track_gray(screen: np.ndarray) -> np.ndarray:
    rect = _track_rect(screen.shape)
    return cv2.cvtColor(screen[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w], cv2.COLOR_BGR2GRAY)


def _moved(before: np.ndarray, after: np.ndarray) -> float:
    if before.shape != after.shape or before.size == 0:
        return 0.0
    return float(np.abs(after.astype(np.int16) - before.astype(np.int16)).mean())


def _same_spot(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return abs(a[0] - b[0]) <= SAME_SPOT and abs(a[1] - b[1]) <= SAME_SPOT


def claim_rewards(game: Game, require_badge: bool = True) -> int:
    """Open the Season Pass and claim all unlocked rewards.

    When ``require_badge`` is True, returns 0 immediately unless the button's
    red notification badge is visible.
    """
    if not available(game):
        return 0
    tmpl = _claim_template(game)
    if tmpl is None:
        return 0
    game.refresh()
    btn = find_button(game)
    if btn is None:
        return 0
    if require_badge and badge(game.screen, btn) is None:
        return 0

    game.tap_match(btn)
    game.wait(OPEN_WAIT)
    game.refresh()
    if not _is_open(game):
        log.info("Season Pass: screen did not open")
        _close_pass(game)
        return 0

    claimed = 0
    w, h = game.size
    swipe_y = h // 2
    try:
        skipped: list[tuple[int, int]] = []
        for direction in ("left", "right"):
            swipes = 0
            while claimed < MAX_CLAIMS and swipes <= MAX_SWIPES_PER_DIR:
                if not _is_open(game):
                    break
                hits = [
                    (cx, cy, sc)
                    for cx, cy, sc in find_claims(game.screen, tmpl)
                    if not any(_same_spot((cx, cy), s) for s in skipped)
                ]
                if hits:
                    cx, cy, sc = hits[0]
                    log.debug("Season Pass: tapping Claim! at (%d, %d) score=%.3f", cx, cy, sc)
                    before_count = len(find_claims(game.screen, tmpl))
                    game.tap(cx, cy, jitter=4)
                    game.wait(SETTLE_WAIT)
                    game.refresh()
                    got_chest = _handle_chest_or_popup(game)
                    after_count = len(find_claims(game.screen, tmpl)) if _is_open(game) else 0
                    if got_chest or after_count < before_count:
                        claimed += 1
                        skipped.clear()
                        log.info("Season Pass: claimed reward #%d", claimed)
                    else:
                        skipped.append((cx, cy))
                        log.info("Season Pass: reward at (%d, %d) could not be claimed (full or capped); skipping", cx, cy)
                    continue
                if swipes == MAX_SWIPES_PER_DIR:
                    break
                before = _track_gray(game.screen)
                if direction == "left":
                    # Reveal older rewards to the left (drag right).
                    game.swipe(int(w * 0.36), swipe_y, int(w * 0.84), swipe_y, 500)
                else:
                    # Reveal later rewards to the right (drag left).
                    game.swipe(int(w * 0.84), swipe_y, int(w * 0.36), swipe_y, 500)
                swipes += 1
                game.wait(SWIPE_WAIT)
                game.refresh()
                if _moved(before, _track_gray(game.screen)) < SAME_TRACK:
                    break
                skipped.clear()
    finally:
        _close_pass(game)
    if claimed:
        log.info("Season Pass: claimed %d reward(s)", claimed)
    return claimed
