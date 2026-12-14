"""Home-village chores: popups, resource collection, training."""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING
from collections.abc import Callable

import cv2
import numpy as np

from farmbot import bubbles, imagefile, redact
from farmbot.config import WallsConfig
from farmbot.game import Game, Stopped, T, view_scale, view_shift
from farmbot.geometry import Rect
from farmbot.tasks.build_list import (LIST_BOTTOM_FROM_BOTTOM, LIST_PAGE, LIST_STEP, LIST_SWIPE_FROM_BOTTOM,
                                      LIST_SWIPE_X, LIST_TOP, MAX_SORTED_SCROLLS, SLOW_SWIPE_MS,
                                      asks_for_gems, free_builders, green_confirm, list_still, open_tab, set_filter,
                                      shows_gems)
from farmbot.tasks.search import Loot
from farmbot.text import TextStyle

if TYPE_CHECKING:
    from farmbot.vision import Match, TemplateLibrary

log = logging.getLogger(__name__)

# Buttons that dismiss interruptions, in the order they are tried (the Daily
# Reward's Claim before Close: closed, the window comes back on every load).
POPUP_BUTTONS = (T.TRY_AGAIN, T.RELOAD, T.RETURN_HOME, T.BB_RETURN_HOME, T.BB_OKAY, T.CONTINUE, T.STAR_BONUS_CLAIM,
                 T.DAILY_REWARD_CLAIM, T.OKAY, T.CLOSE, T.SWITCH_CLOSE)  # (the last: the Switch ID list left open)

# The chest sits this far below the chest room's window picture (the top
# half of the window: a chest's glow covers the rest), in the picture's own heights. It opens after about four taps; tapping on once the
# reward shows skips past its Continue button, so taps stop as soon as it appears.
CHEST_BELOW_WINDOW = 3.0
CHEST_MAX_TAPS = 6
CHEST_MAX_REWARDS = 8
CHEST_TAP_GAP = 0.45  # s between taps on a chest (it shakes for about this long)
CHEST_AFTER = 3.0  # s after a Continue for the next reward, chest or the village


CHEST_MIDDLE = (0.5, 0.49)  # where a chest sits in a room without the window, in the screen's width and height
SKIP_AREA = (0.75, 0.70)  # the chest room's Skip is right of and below these shares of the screen
TAP_AREA = (0.3, 0.1, 0.4, 0.4)  # where "Tap!" over a chest may be: left, top, width, height (shares)

# Waits, in seconds (timeouts: how long a button may take to show).
CHEST_POLL = 0.5  # between looks for a chest or the village back
CHEST_CONTINUE_WAIT = 1.5  # for Continue once a chest's taps are done
CHEST_SKIP_SETTLE = 1.5  # after Skip on a chest that didn't open with taps
CHEST_SKIP_CONTINUE = 10  # for Continue after that Skip
REWARD_POLL = 0.3  # between looks for the next reward
REWARD_PICK_SETTLE = 2.6  # s a reward popup may take to close after its card's tap
REWARD_LOOK = 0.3  # s between looks for it gone
REWARD_TAPS = 2  # taps on the card before leaving the popup for the next look
OBSTRUCTED_SETTLE = 1.0  # after the obstructed-layout window's Attack
RATE_DIALOG_SETTLE = 1  # after Never on Google Play's rating dialog
AD_CLOSE_SETTLE = 1.5  # after an ad's X
POPUP_SETTLE = 1.5  # after each popup button pressed
STAR_CHEST_POLL = 0.5  # between looks for the Star Bonus's chest
RELOAD_WAIT = 20.0  # s after Reload / Try Again for the game to come back (the village or a popup)
RELOAD_AFTER = 2.0  # s more once it's back: "Welcome Back Chief!" can come a moment after the village
SURRENDER_OK_TIMEOUT = 4
RETURN_HOME_TIMEOUT = 10
RETURN_HOME_SETTLE = 3  # after Return Home, for the village to load
COLLECT_SETTLE = 0.8  # after a tap on a collector's bubble
WALL_VIEW_POLL = 0.4  # between looks at the walls (and ~0.2 s for the screenshot)
COUNTERS_SETTLE = 1.5  # the resource counters run down to what's left
WALL_LIST_OPEN = 4  # for the Build list to open, to find walls
WALL_LIST_SETTLE = 1.2  # the Build list open, before reading it
WALL_BUTTONS_FADE = 0.6  # the buttons fade in
WALL_WINDOW_SETTLE = 1.5  # after the wall upgrade window opens
ANY_POLL = 0.5  # between looks, waiting for any of several buttons
WALL_BUTTON_TIMEOUT = 4  # for the Upgrade button under a tapped wall
UPGRADE_MORE_TIMEOUT = 3
ADD_WALL_TIMEOUT = 4  # for the Add Wall buttons after Upgrade More
ADD_WALL_SETTLE = 0.4  # the Add Wall buttons shown, before the first tap
ADD_WALL_TAP_GAP = 0.4  # after each +1 or +10
CONFIRM_POLL = 0.5  # between looks for the walls' confirm button
CLOSE_SETTLE = 0.8  # after each Close, before looking for another window
GRAVESTONE_FADE = 3  # gravestones fade out
CART_COLLECT_TIMEOUT = 3  # for the loot cart's Collect
CART_SETTLE = 1.5  # after collecting the loot cart
CASTLE_LOOK_GAP = 1  # between looks for the Clan Castle (a troop walking past can cover it)
TREASURY_TIMEOUT = 2  # for the Treasury button after a tap near the castle
TREASURY_OPEN = 4  # for the Treasury window
TREASURY_CONFIRM_TIMEOUT = 3  # for "Collect Resources?"
TREASURY_SETTLE = 1.5  # after its Okay


def chest_room(game: Game, refresh: bool = False) -> tuple[Match, bool] | None:
    """The chest room's window picture (the chest is under it), its Skip
    button or the "Tap!" over its chest, whichever shows: ``(match,
    is_window)``, or ``None``. Skip and "Tap!" are the same in every room,
    whatever the event's scenery."""
    if refresh:
        game.refresh()
    if game.has(T.EVENT_CHEST):
        room = game.find(T.EVENT_CHEST)
        if room is not None:
            return room, True
    if game.has(T.CHEST_SKIP):
        w, h = game.size
        skip = game.find(T.CHEST_SKIP, region=Rect(int(w * SKIP_AREA[0]), int(h * SKIP_AREA[1]),
                                                   w - int(w * SKIP_AREA[0]), h - int(h * SKIP_AREA[1])))
        if skip is not None:
            return skip, False
    if game.has(T.CHEST_TAP):
        w, h = game.size
        tap = game.find(T.CHEST_TAP, region=Rect(int(w * TAP_AREA[0]), int(h * TAP_AREA[1]),
                                                 int(w * TAP_AREA[2]), int(h * TAP_AREA[3])))
        if tap is not None:
            return tap, False
    return None


DISCONNECTS = (T.RELOAD, T.TRY_AGAIN)  # the windows that cover a game that lost its connection


def disconnected(game: Game) -> bool:
    """A "Reload Game" or "Try Again" window on the current screen: the game
    was idle too long, or lost its connection. Nothing under it takes taps
    (a chest room under it would be tapped for minutes)."""
    return any(game.has(name) and game.find(name) for name in DISCONNECTS)


def in_chest_room(game: Game, refresh: bool = False) -> bool:
    """Whether a chest room shows (:func:`chest_room`)."""
    return chest_room(game, refresh) is not None


def open_event_chests(game: Game, limit: int = 3) -> int:
    """During events a chest can follow the battle result (or show when the
    game opens): tap it until the reward shows, then press Continue. If no
    reward shows, Skip. Returns how many were opened."""
    if not game.has(T.CONTINUE) or not any(game.has(n) for n in (T.EVENT_CHEST, T.CHEST_SKIP, T.CHEST_TAP)):
        return 0
    if disconnected(game):  # (its Reload Game first: see clear_popups)
        return 0
    opened = 0
    for _ in range(limit):
        found = None
        deadline = game.clock() + 4
        while found is None:
            found = chest_room(game, refresh=True)
            if found is None:
                # The village back: a chest comes before it, never after it.
                if game.clock() >= deadline or game.find(T.BATTLE):
                    break
                game.wait(CHEST_POLL)
        if found is None:
            break
        room, is_window = found
        log.info("Opening an event chest")
        if is_window:
            x, y = room.x, round(room.y + CHEST_BELOW_WINDOW * room.h)
        else:
            x, y = round(game.size[0] * CHEST_MIDDLE[0]), round(game.size[1] * CHEST_MIDDLE[1])
        for _ in range(CHEST_MAX_TAPS):
            game.tap(x, y, jitter=5)
            game.wait(CHEST_TAP_GAP, exact=True)  # (a look between taps: one more once it's open skips its reward)
            game.refresh()
            if game.find(T.CONTINUE):
                break
        if not game.find(T.CONTINUE) and not game.wait_for(T.CONTINUE, timeout=CHEST_CONTINUE_WAIT):
            skip = chest_room(game, refresh=True)
            if skip is not None and skip[0].name.startswith(T.CHEST_SKIP):
                log.info("The chest didn't open with taps: pressing Skip")
                game.tap(skip[0].x, skip[0].y)
                game.wait(CHEST_SKIP_SETTLE)
        if not game.click_when_visible(T.CONTINUE, timeout=CHEST_SKIP_CONTINUE):
            log.info("No Continue button after the chest")
        opened += 1
        # A chest can hold several rewards, each with its own Continue; done
        # once the village shows; another chest is opened next.
        if not _after_chest(game):
            break
    return opened


def _after_chest(game: Game) -> bool:
    """After a chest's Continue: press each further reward's Continue until
    the village shows. True if another chest is waiting to be opened."""
    for _ in range(CHEST_MAX_REWARDS):
        deadline = game.clock() + CHEST_AFTER
        while True:
            game.wait(REWARD_POLL, exact=True)
            game.refresh()
            if game.find(T.BATTLE):
                return False
            if game.click(T.CONTINUE):
                break
            if chest_room(game) is not None:
                return True
            if game.clock() >= deadline:
                return False
    return False


# "Pick a Reward!": event cards offered in battle (at 30%, 50% and 100%
# damage). The rightmost card is always taken; cards are found by their
# frames (light grey, or gold for a special one), which run their full
# height (the rewards themselves vary).
REWARD_CARDS = (150, 480)  # band below the banner centre the frames usually span, bot px (30% and 50%)
# The 100% popup sits under the Victory ribbon: a smaller banner, its cards starting just 46 px
# below it and running taller (live, 12 Dec 2026). So the frames are measured on the screen:
# columns light for one long unbroken run, anywhere in this band below the banner's centre.
REWARD_FRAMES_SEARCH = (20, 560)
REWARD_FRAME_RUN = 250  # px a frame column's light run is at least (cards are 360-390 tall)
REWARD_FRAME_LIGHT = 190  # a frame pixel's lowest channel
REWARD_FRAME_SHARE = 0.9  # of the band a frame column is light for
REWARD_RIGHTMOST = (315, 315)  # fallback: rightmost card's centre from the banner's
# "Recommended": the card the game marks with its thumbs-up, an orange corner at its top
# right (from PR 47, kachauu: one 0.21 orange, a card's own art at most 0.09).
REWARD_THUMB = (70, 140, -5, 60)  # the corner: x from a card's centre, y from the frames' top (bot px)
REWARD_FRAMES_TOP = REWARD_CARDS[0] - 20  # the frames' top below the banner's centre when not measured
REWARD_THUMB_SHARE = 0.12  # of that corner orange for a thumbs-up
REWARD_AFTERGLOW = 4.5  # s after a popup closed its banner may flicker back: not a new one
REWARD_SLOT_NEAR = 100  # px from a slot's centre a card is that slot's
REWARD_SETTLE_LOOKS = 2  # more looks while the cards still slide in (fewer found than before)
REWARD_SETTLE_GAP = 0.6  # s between them


def _frame_light(band: np.ndarray) -> np.ndarray:
    """Where ``band`` looks like a card's frame: light grey, or gold on a special reward."""
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    gold = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 30) & (hsv[:, :, 1] > 100) & (hsv[:, :, 2] > 220)
    return (band.min(axis=2) > REWARD_FRAME_LIGHT) | gold


def reward_frames(screen: np.ndarray, banner_y: int) -> tuple[int, int] | None:
    """The top and bottom of the reward cards' frames (screen rows), measured: the
    columns light for one long unbroken run below the banner. None if none is."""
    top = max(0, banner_y + REWARD_FRAMES_SEARCH[0])
    bottom = min(screen.shape[0], banner_y + REWARD_FRAMES_SEARCH[1])
    if bottom - top < REWARD_FRAME_RUN:
        return None
    light = _frame_light(screen[top:bottom])
    run = np.zeros(light.shape[1], int)
    best, start = np.zeros_like(run), np.zeros_like(run)
    for y, row in enumerate(light):  # (each column's longest run of light rows)
        run = np.where(row, run + 1, 0)
        longer = run > best
        best, start = np.where(longer, run, best), np.where(longer, y - run + 1, start)
    cols = np.flatnonzero(best >= REWARD_FRAME_RUN)
    if not cols.size:
        return None
    return top + int(np.median(start[cols])), top + int(np.median(start[cols] + best[cols]))


def reward_cards(screen: np.ndarray, _banner_x: int, banner_y: int) -> list[tuple[int, int]]:
    """Centres of the reward cards (left to right) under the banner."""
    frames = reward_frames(screen, banner_y)
    if frames is None:
        top, bottom = banner_y + REWARD_CARDS[0], min(banner_y + REWARD_CARDS[1], screen.shape[0])
    else:  # (a few px in from the frames' ends: their corners are round)
        top, bottom = frames[0] + 15, frames[1] - 15
    if bottom - top < 50:
        return []
    light = _frame_light(screen[top:bottom]).mean(axis=0) >= REWARD_FRAME_SHARE
    edges = []
    xs = np.flatnonzero(light)
    for run in np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1) if xs.size else []:
        edges.append(int(run.mean()))
    # Frames come in pairs (a card's left and right side), cards 150+ px wide.
    cards = []
    i = 0
    while i + 1 < len(edges):
        if edges[i + 1] - edges[i] >= 150:
            cards.append(((edges[i] + edges[i + 1]) // 2, (top + bottom) // 2))
            i += 2
        else:
            i += 1
    return cards


REWARD_SCREENS = Path("screens/rewards")  # the last few reward screens, to check the pick
WALL_SCREENS = Path("screens/walls")  # the last few walls that showed no Upgrade button
SCREENS_KEPT = 10


def _keep_screen(folder: Path, screen: np.ndarray | None) -> None:
    """Keep ``screen`` in ``folder`` (the last SCREENS_KEPT of them), for a look later."""
    if screen is None:
        return
    try:
        folder.mkdir(parents=True, exist_ok=True)
        old = sorted(folder.glob("*.png"))
        for path in old[:max(0, len(old) - SCREENS_KEPT + 1)]:
            path.unlink()
        imagefile.write(str(folder / f"{datetime.now():%Y%m%d-%H%M%S}.png"), screen)
    except OSError:
        log.debug("Couldn't keep a screen in %s", folder, exc_info=True)


def _keep_reward_screen(screen: np.ndarray) -> None:
    _keep_screen(REWARD_SCREENS, screen)


def recommended_card(screen: np.ndarray, cards: list[tuple[int, int]], banner_y: int) -> int | None:
    """Which card the game marks with its thumbs-up (the rightmost if several do), or None if none does.
    A card greyed out "Full!" isn't among ``cards``, so the one taken is never full."""
    frames = reward_frames(screen, banner_y)
    top = frames[0] if frames is not None else banner_y + REWARD_FRAMES_TOP
    marked = []
    for i, (x, _) in enumerate(cards):
        x1, x2 = max(0, x + REWARD_THUMB[0]), min(screen.shape[1], x + REWARD_THUMB[1])
        y1, y2 = max(0, top + REWARD_THUMB[2]), min(screen.shape[0], top + REWARD_THUMB[3])
        if x2 <= x1 or y2 <= y1:
            continue
        hsv = cv2.cvtColor(screen[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        orange = (hsv[..., 0] >= 5) & (hsv[..., 0] <= 22) & (hsv[..., 1] > 120) & (hsv[..., 2] > 150)
        if orange.mean() >= REWARD_THUMB_SHARE:
            marked.append(i)
    return marked[-1] if marked else None


def _settled_cards(game: Game, banner: Rect) -> tuple[list[tuple[int, int]], Rect | None]:
    """The popup's cards once they've all slid in: looked at again while a look
    finds more than the one before (one or two found mid-slide). The banner None:
    the popup was gone on a look again (it had closed: nothing to tap)."""
    cards = reward_cards(game.screen, banner.x, banner.y)
    for _ in range(REWARD_SETTLE_LOOKS):
        if len(cards) >= 3:
            break
        game.wait(REWARD_SETTLE_GAP)
        game.refresh()
        again = game.find(T.PICK_REWARD)
        if again is None:
            return [], None
        more = reward_cards(game.screen, again.x, again.y)
        if len(more) <= len(cards):
            break
        cards, banner = more, again
    return cards, banner


def reward_choice(game: Game) -> str:
    """Which card this battle's next popup takes (attack.reward_first/second/final,
    put on the game by the battle; "recommended" outside one)."""
    picks = getattr(game, "reward_picks", None) or ("recommended",)
    seen = getattr(game, "rewards_seen", 0)
    return picks[min(seen, len(picks) - 1)]


def pick_reward(game: Game) -> bool:
    """On a "Pick a Reward!" screen, take the card set for this popup (left,
    middle or right). True if it did; ``game.reward_picked`` is then set, for
    the battle to place a troop it brought."""
    if not game.has(T.PICK_REWARD):
        return False
    closed = getattr(game, "reward_closed_at", None)
    if closed is not None and game.clock() - closed < REWARD_AFTERGLOW:
        return False  # (the last one's banner flickering back as it closes: no new popup, 12 Dec, live)
    banner = game.find(T.PICK_REWARD)
    if banner is None:
        return False
    cards, banner = _settled_cards(game, banner)
    if banner is None:
        # Gone on the look again: a closing popup's banner seen a last time. The fallback tap (the right
        # card's place) would land on the base and drop troops there (live, 12 Dec: 5 s after one closed).
        log.info("Reward popup: gone on a second look; nothing tapped")
        return False
    if 0 < len(cards) < 3:
        log.info("Reward popup: %d card(s) can be taken (the others greyed out: \"Full!\")", len(cards))
    choice = reward_choice(game)
    if choice == "recommended":
        marked = recommended_card(game.screen, cards, banner.y) if cards else None
        if marked is None:
            log.info("Reward popup: no card shows the game's thumbs-up; the right one")
        choice, index = ("recommended", marked) if marked is not None else ("right", -1)
    elif cards:
        # Its own slot (left, middle or right of the banner), not its place among the cards found: a card
        # greyed out "Full!" isn't found, and "middle" of the two left must still be the middle one.
        aim = banner.x + {"left": -1, "middle": 0, "right": 1}[choice] * REWARD_RIGHTMOST[0]
        index = min(range(len(cards)), key=lambda i: (abs(cards[i][0] - aim), -cards[i][0]))
        if abs(cards[index][0] - aim) > REWARD_SLOT_NEAR:
            log.info("Reward popup: the %s card is greyed out (\"Full!\"); the nearest other one instead", choice)
    else:
        index = -1
    if cards:
        x, y = cards[index]
    else:  # (the frames not found: the right one, where it always is)
        choice, (x, y) = "right", (banner.x + REWARD_RIGHTMOST[0], banner.y + REWARD_RIGHTMOST[1])
    number = getattr(game, "rewards_seen", 0) + 1
    log.info("Reward popup %d: picking the %s card (of %s) at x=%d", number, choice, len(cards) or "?", x)
    _keep_reward_screen(game.screen)
    for _ in range(REWARD_TAPS):
        game.tap(x, y, jitter=10)
        if _reward_gone(game):
            # Counted only once it's gone: a tap the game missed leaves this popup's
            # choice for the next look, not the next popup's.
            game.rewards_seen, game.reward_picked = number, True
            game.reward_closed_at = game.clock()
            return True
        log.info("Reward popup %d: still showing after the tap; tapping the %s card again", number, choice)
    return True  # (still showing: its choice is kept for the next look, not counted
    # as this popup's pick; callers check their deadlines before looping on this)


def _reward_gone(game: Game) -> bool:
    """The popup closed within REWARD_PICK_SETTLE s of the tap (looked at often)."""
    until = game.clock() + REWARD_PICK_SETTLE
    while True:
        game.wait(REWARD_LOOK)
        game.refresh()
        if game.find(T.PICK_REWARD) is None:
            return True
        if game.clock() >= until:
            return False


def attack_despite_obstructed_layout(game: Game) -> bool:
    """"Defensive Layout obstructed" (now and then, after asking for a
    battle: obstacles block the defensive layout): press its Attack. True if
    it was showing."""
    if not game.has(T.LAYOUT_OBSTRUCTED) or not game.find(T.LAYOUT_OBSTRUCTED):
        return False
    log.info("Defensive layout obstructed; attacking anyway")
    if not game.click(T.OBSTRUCTED_ATTACK):
        log.warning("The obstructed-layout window's Attack button wasn't found")
        return False
    game.wait(OBSTRUCTED_SETTLE)
    return True


def _confirm_is_free(game: Game) -> bool:
    """A "Confirm" window (e.g. "The Event has ended") may be pressed only
    when it costs nothing: no gem anywhere in it. Gem spends never go
    through the bot."""
    button = game.find(T.CONFIRM)
    if button is None:
        return False
    if not game.has(T.GEM):
        return False  # can't check for gems, so don't risk it
    [(_, gem)] = game.vision.library.get(T.GEM)[:1]
    if shows_gems(game.screen, 120, button.y + button.h, gem):
        log.warning("A Confirm window shows gems; leaving it alone")
        return False
    return True


def close_rate_dialog(game: Game) -> bool:
    """Google Play's "Rate Clash of Clans" dialog covers the game, whose
    buttons don't answer while it's open: NEVER closes it for good."""
    if not (game.has(T.RATE_TITLE) and game.has(T.RATE_NEVER) and game.find(T.RATE_TITLE)):
        return False
    if not game.click(T.RATE_NEVER):
        return False
    log.info("Closed Google Play's \"Rate Clash of Clans\" dialog (Never)")
    game.wait(RATE_DIALOG_SETTLE)
    return True


AD_CLOSE_RIGHT = 0.74  # an ad's X: this many "Remove Ads" badge widths right of the badge's middle


def close_ad(game: Game) -> bool:
    """An ad in the game ("Remove Ads" at its top right): close it with the
    small X beside that badge. Its Okay and its picture both open the
    advertised game in the Play Store. True if one was closed."""
    if not game.has(T.REMOVE_ADS):
        return False
    badge = game.find(T.REMOVE_ADS)
    if badge is None:
        return False
    log.info("Closing an ad with its X (never its Okay, which opens the ad)")
    game.tap(badge.x + round(AD_CLOSE_RIGHT * badge.w), badge.y)
    game.wait(AD_CLOSE_SETTLE)
    return True


def clear_popups(game: Game, rounds: int = 5) -> int:
    """Press any known dismiss/reconnect button until none is visible."""
    pressed = 0
    for _ in range(rounds):
        game.refresh()
        if close_ad(game):  # before Okay, which is on ads too
            pressed += 1
            continue
        if pick_reward(game):
            pressed += 1
            continue
        if close_rate_dialog(game):
            pressed += 1
            continue
        if in_chest_room(game) and not disconnected(game):
            pressed += open_event_chests(game)
            continue
        from farmbot.tasks.search import refresh_for_new_content

        if refresh_for_new_content(game):
            pressed += 1
            continue
        hit = next((b for b in POPUP_BUTTONS if game.has(b) and game.click(b)), None)
        if hit is None and game.has(T.CONFIRM) and _confirm_is_free(game):
            hit = T.CONFIRM if game.click(T.CONFIRM) else None
        if hit is None:
            break
        log.info("Dismissed popup via %s", hit)
        pressed += 1
        game.wait(POPUP_SETTLE)
        if hit == T.STAR_BONUS_CLAIM:
            _await_star_chest(game)
        if hit in (T.RELOAD, T.TRY_AGAIN):
            _await_reload(game)
    return pressed


def _await_reload(game: Game) -> None:
    """After Reload or Try Again the game loads again for a few seconds:
    looked for until the village or a popup shows, so the next round of
    :func:`clear_popups` sees what the reload brings up ("Welcome Back
    Chief!") instead of stopping on the loading screen (2 Dec: a search
    then failed, "battle button not visible")."""
    deadline = game.clock() + RELOAD_WAIT
    while game.clock() < deadline:
        game.refresh()
        if game.find(T.BATTLE) or any(game.has(b) and game.find(b) for b in POPUP_BUTTONS):
            game.wait(RELOAD_AFTER, exact=True)
            return
        game.wait(ANY_POLL, exact=True)


STAR_CHEST_WAIT = 7.0  # s after the Star Bonus's Claim for its chest ("Tap!") to show


def _await_star_chest(game: Game) -> None:
    """The Star Bonus chest comes a moment after its window's Claim (the
    village can show in between): looked for a few seconds, so the next
    round of :func:`clear_popups` opens it instead of stopping, the chest
    left over the Battle button."""
    deadline = game.clock() + STAR_CHEST_WAIT
    while not in_chest_room(game, refresh=True) and game.clock() < deadline:
        game.wait(STAR_CHEST_POLL, exact=True)


def leave_battle(game: Game) -> bool:
    """If a scouting or battle screen is still showing (say, after an error
    mid-search), end it and go home rather than failing until a restart."""
    game.refresh()
    if not game.find(T.END_BATTLE):
        return False
    log.warning("Still on a battle screen; ending it")
    game.click(T.END_BATTLE)
    # Scouting goes straight home; a started battle asks first, then shows results.
    if game.has(T.SURRENDER_OK):
        game.click_when_visible(T.SURRENDER_OK, timeout=SURRENDER_OK_TIMEOUT)
    if game.has(T.RETURN_HOME):
        game.click_when_visible(T.RETURN_HOME, timeout=RETURN_HOME_TIMEOUT)
    game.wait(RETURN_HOME_SETTLE)
    return True


COLLECTOR_PICTURES = {"gold": T.COLLECT_GOLD, "elixir": T.COLLECT_ELIXIR, "dark": T.COLLECT_DARK}
COLLECTOR_THRESHOLD = 0.8  # the bubbles sit over busy village art


# The village's own buttons (clan chat, the attack log, Battle, Build, the
# shop, the profile, the resource bars): boxes as shares of the screen, x0, y0, x1, y1.
SIDE_BUTTONS = ((0.0, 0.0, 0.12, 1.0), (0.88, 0.0, 1.0, 1.0), (0.0, 0.80, 1.0, 1.0),
                (0.0, 0.0, 0.25, 0.15), (0.74, 0.0, 1.0, 0.30))


def near_side_buttons(x: int, y: int, width: int, height: int) -> bool:
    """(x, y) is on or beside one of the village's own buttons: a bubble
    there is left for one nearer the middle (19 Nov: a Dark Elixir
    bubble beside the chat button opened the clan chat)."""
    fx, fy = x / width, y / height
    return any(x0 <= fx <= x1 and y0 <= fy <= y1 for x0, y0, x1, y1 in SIDE_BUTTONS)


def collect_resources(game: Game, kinds: tuple[str, ...] = ("gold", "elixir", "dark")) -> list[str]:
    """Empty full collectors (and the ice cube): one tap on a bubble
    collects every collector of that kind, so each kind in ``kinds`` with a
    bubble showing is tapped once. Bubbles are found by their pale frame
    and the loot's colour in it (farmbot/bubbles.py, the same for every
    player); a kind's picture, if taught, is the fallback. Returns the
    kinds collected."""
    collected = []
    for kind in kinds:
        screen = game.refresh()
        h, w = screen.shape[:2]
        seen = [b for b in bubbles.find(screen) if b.kind == kind and not near_side_buttons(b.x, b.y, w, h)]
        if seen:
            # The one nearest the middle (any one collects them all).
            best = min(seen, key=lambda b: abs(b.x - w / 2) + abs(b.y - h / 2))
            game.tap(best.x, best.y)
            game.wait(COLLECT_SETTLE)
            collected.append(kind)
            continue
        name = COLLECTOR_PICTURES.get(kind)
        if name is None or not game.has(name):
            continue
        found = [m for m in game.find_all(name, threshold=COLLECTOR_THRESHOLD)
                 if not near_side_buttons(m.x, m.y, w, h)]
        if not found:
            continue
        bubble = min(found, key=lambda m: abs(m.x - w / 2) + abs(m.y - h / 2))
        game.tap_match(bubble)
        game.wait(COLLECT_SETTLE)
        collected.append(kind)
    if collected:
        log.info("Collected %s", ", ".join(collected))
    return collected


WALL_ICON_OFFSET = (30, -50)  # cost icon (coin or drop) relative to an Upgrade button's text
UPGRADE_TEXT_HEIGHT = 14  # the Upgrade text's height that offset goes with (phones draw it bigger)


def _icon_offset(match, offset: tuple[int, int] = WALL_ICON_OFFSET, height: int = UPGRADE_TEXT_HEIGHT) -> tuple[int, int]:
    """``offset`` scaled to the size the Upgrade button was found at."""
    size = match.h / height
    return round(offset[0] * size), round(offset[1] * size)
GOLD_HUE, ELIXIR_HUE = (15, 35), (135, 165)


def cost_kind(screen: np.ndarray, x: int, y: int, offset: tuple[int, int] = WALL_ICON_OFFSET) -> str | None:
    """"gold" or "elixir": the colour of the cost icon above an Upgrade button."""
    dx, dy = offset
    patch = screen[max(y + dy - 5, 0):y + dy + 5, max(x + dx - 5, 0):x + dx + 5]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hue, sat, val = (float(np.median(hsv[:, :, i])) for i in range(3))
    if sat < 120 or val < 150:
        return None  # pale: a button's background, not a coin or drop ("Upgrade More" has no price)
    if GOLD_HUE[0] <= hue <= GOLD_HUE[1]:
        return "gold"
    if ELIXIR_HUE[0] <= hue <= ELIXIR_HUE[1]:
        return "elixir"
    return None


def wall_budget(use: str, loot: Loot, keep: dict[str, int]) -> list[str]:
    """Resources that may go on walls (``use``), the one with most to spare
    above what's kept first; one without an amount to keep is left alone."""
    spare = {k: getattr(loot, k) - keep[k] for k in ("gold", "elixir") if k in keep}
    allowed = [k for k in spare if use in (k, "both") and spare[k] > 0]
    return sorted(allowed, key=lambda k: -spare[k])


# The walls in the Buildings & Heroes list (its geometry is in build_list.py).
# Unsorted, they're one block in it, dearest first ("Wall x 10 3 000 000" ...
# "Wall x 85 1 000 000"), with other buildings above and below.
PRICE_RECHECK = 10  # rounds skipped for the price last seen before the list is looked at again
MAX_WALLS = 100  # selected at once at most (as many as the spare covers, up to this)
ROW_PITCH = 4.1  # rows are this many "Wall x" heights apart (82 px at 860 x 672)
MAX_STEPS = 6  # short swipes to reach the block's first or last wall
ROW_BELOW = 1.6  # a row's price ends this many "Wall x" heights below its text
# A row's price, in "Wall x" heights from the middle of its "Wall x" text.
PRICE_X, PRICE_Y, PRICE_W, PRICE_H = 9.5, 0.4, 7, 1.4


def _walls_in_view(game: Game) -> list:
    """The "Wall x N" rows on show once the list has stopped gliding, top
    to bottom (two looks a moment apart agree)."""
    game.refresh()
    before = sorted(game.find_all(T.WALL_SUGGESTION), key=lambda m: m.y)
    for _ in range(5):
        game.wait(WALL_VIEW_POLL)
        game.refresh()
        walls = sorted(game.find_all(T.WALL_SUGGESTION), key=lambda m: m.y)
        if [m.y // 4 for m in walls] == [m.y // 4 for m in before]:
            return walls
        before = walls
    return before


def find_wall_entry(game: Game) -> Match | None:
    """Scroll the Buildings & Heroes list to the walls and return the row to
    tap: the block's last wall, the cheapest. ``None`` if there are no walls
    or the block's end couldn't be brought into view."""
    w, h = game.size
    x, y = w - LIST_SWIPE_X, h - LIST_SWIPE_FROM_BOTTOM
    bottom = h - LIST_BOTTOM_FROM_BOTTOM
    walls = _walls_in_view(game)
    for _ in range(MAX_SORTED_SCROLLS):
        if walls:
            break
        before = game.screen.copy()
        # Overlapping, slow pages keep a short wall block from being skipped.
        distance = min(LIST_PAGE, max(1, y - LIST_TOP))
        game.swipe(x, y, x, y - distance, duration_ms=SLOW_SWIPE_MS)
        walls = _walls_in_view(game)
        if walls:
            break
        if list_still(before, game.screen):
            return None
    else:
        return None
    for _ in range(MAX_STEPS):
        pitch = ROW_PITCH * walls[0].h
        # A whole row below the bottom wall that isn't a wall: it's the last.
        if walls[-1].y + pitch + walls[-1].h < bottom:
            return walls[-1]
        before = game.screen.copy()
        game.swipe(x, y, x, y - LIST_STEP, duration_ms=SLOW_SWIPE_MS)
        moved = _walls_in_view(game)
        if not moved:
            return None  # went past the block: never tap where a wall used to be
        if list_still(before, game.screen):
            # In the builder base the cheapest wall can be the final row.
            # No row below it will appear, even after another swipe.
            last = moved[-1]
            return last if last.y + round(ROW_BELOW * last.h) < bottom else None
        walls = moved
    return None


def first_wall(game: Game) -> Match | None:
    """In a sorted list, scroll down to the first "Wall x N" row and return
    it once its whole row shows; ``None`` if the list ends without one."""
    w, h = game.size
    x, y = w - LIST_SWIPE_X, h - LIST_SWIPE_FROM_BOTTOM
    bottom = h - LIST_BOTTOM_FROM_BOTTOM
    walls = _walls_in_view(game)
    for _ in range(MAX_SORTED_SCROLLS):
        if walls and walls[0].y + round(ROW_BELOW * walls[0].h) < bottom:
            return walls[0]
        before = game.screen
        # Short swipes, slow enough not to glide: a single wall row can't be skipped.
        game.swipe(x, y, x, y - (LIST_STEP if walls else LIST_PAGE), duration_ms=SLOW_SWIPE_MS)
        walls = _walls_in_view(game)
        if list_still(before, game.screen):
            return walls[0] if walls else None  # the list's end
    return None


def _price_rect(entry) -> Rect:
    h = entry.h
    return Rect(entry.x + round(PRICE_X * h), entry.y + round(PRICE_Y * h), round(PRICE_W * h), round(PRICE_H * h))


def wall_price(game: Game, entry: Match) -> int | None:
    """The price on a "Wall x N" row of the list (right of it, a little lower),
    white or red (the game's red: short of one resource; the builder base's
    walls take either, so the other may pay)."""
    r = _price_rect(entry)
    price = game.read_number(r, T.LOOT_FONT)
    if price is None and game.screen is not None:
        whitened = game.screen.copy()
        box = whitened[max(r.y, 0):r.y + r.h, max(r.x, 0):r.x + r.w]
        box[_red_digits(box)] = 255
        price = game.vision.read_number(whitened, r, T.LOOT_FONT)
    return price


def _red_digits(box: np.ndarray) -> np.ndarray:
    """The pixels of a price box in the game's red digits."""
    b, g, red = (box[..., i].astype(np.int16) for i in range(3))
    return (red > 150) & (red - g > 60) & (red - b > 60)


RED_PRICE_SHARE = 0.05  # of the price's box in red digits: more than there is to pay with


def price_is_red(game: Game, entry: Match) -> bool:
    """True if the row's price shows in the game's red: there isn't enough
    to pay it (the digits are white when there is)."""
    r = _price_rect(entry)
    box = game.screen[max(r.y, 0):r.y + r.h, max(r.x, 0):r.x + r.w].astype(np.int16)
    if box.size == 0:
        return False
    b, g, red = box[..., 0], box[..., 1], box[..., 2]
    return float(((red > 200) & (red - g > 80) & (red - b > 80)).mean()) > RED_PRICE_SHARE


def upgrade_walls(game: Game, cfg: WallsConfig, read_resources: Callable[..., Loot | None],
                  keep: dict[str, int], full: set[str] | None = None, known: dict | None = None,
                  last: bool = False, handed: dict | None = None) -> int:
    """Spend spare gold or elixir on walls, all in one go: Build → scroll to
    the cheapest "Wall x N" (the game selects one of those walls) → Upgrade More until as many are
    selected as the spare covers at the row's price → Upgrade → Confirm
    (or Okay); then again in the other resource, if it has some to spare
    too (most to spare first), in the list still open. ``keep``: how
    much of each resource stays (not known: none of it goes). ``full``: the
    full storages, for ``only_when_full``. ``known``: kept between calls,
    it learns the wall's price, so the list isn't opened while the spare
    can't pay for one wall. ``last``: a battle comes next, which zooms out
    and centres its own view, so the walls are left as they are (selected,
    zoomed in on). ``handed``: the upgrades just before left Buildings &
    Heroes open (see upgrade.upgrade), with the resources left and the free
    builders: the walls go on in it, rather than closing it and opening it
    again. Returns how many walls were upgraded."""
    list_open = bool(handed)
    needed = (T.BUILD, T.WALL_SUGGESTION, T.UPGRADE, T.UPGRADE_CONFIRM, T.CLOSE)

    def skip() -> int:
        if list_open:
            close_all_windows(game)
        return 0

    if not cfg.enabled or not all(game.has(n) for n in needed):
        return skip()
    # A wall needs a free builder: with the counter above Build at "0/7",
    # or "1/7" under a goblin (the Goblin Builder, for gems), opening the list
    # would only end in an upgrade that doesn't go through. (The upgrades
    # read it before opening the list, and kept one builder for the walls.)
    if (handed["builders"] if list_open else free_builders(game)) == 0:
        log.info("Walls: no free builder")
        return skip()
    known = {} if known is None else known
    if list_open:
        loot = handed["loot"]
    else:
        # Selecting a wall zooms in on it, and over busy buildings the resource
        # numbers can't be read: zoomed out when they don't read (a pinch
        # finger on a building left selected would move it). Back from a
        # battle they read as the village is: it's left be.
        game.deselect()
        loot = read_resources()
        if not loot:
            game.zoom_out()
            loot = read_resources()
    budget = wall_budget(cfg.use, loot, keep) if loot else []
    if cfg.only_when_full:
        budget = [k for k in budget if k in (full or set())]
    if not budget:
        unknown = [k for k in ("gold", "elixir") if cfg.use in (k, "both") and k not in keep]
        log.info("Walls: %s", f"how much {' and '.join(unknown)} the storages hold isn't known yet" if unknown
                 else "nothing to spare above what's kept" + (" (or not full)" if cfg.only_when_full else ""))
        return skip()
    pays = known.get("pays")
    if pays and not set(budget) <= pays:
        # Low walls take gold only: elixir comes at a higher wall level.
        # Looked at again every PRICE_RECHECK rounds.
        if known.get("pays_skips", 0) >= PRICE_RECHECK:
            known["pays_skips"] = 0
        else:
            known["pays_skips"] = known.get("pays_skips", 0) + 1
            left = [k for k in budget if k in pays]
            log.info("Walls: they take only %s so far, not %s", " or ".join(sorted(pays)),
                     " or ".join(k for k in budget if k not in pays))
            if not left:
                return skip()
            budget = left
    if not payable(loot, budget, keep, known):
        return skip()
    in_list = False
    if list_open:
        # The upgrades left another tab or filter on: the walls' tab, sorted
        # Cost Min (the cheapest wall first). Without the filter's pictures,
        # the list is opened afresh, unfiltered.
        open_tab(game, "buildings")
        in_list = set_filter(game, sort=T.SORT_COST_MIN)
        if not in_list:
            close_all_windows(game)
    start, upgraded = loot, {}
    try:
        for i, kind in enumerate(budget):
            if i and not payable(loot, [kind], keep, known):
                continue
            count, price, loot, in_list = _upgrade_walls(game, cfg, loot, [kind], keep, known, in_list)
            if count:
                upgraded[kind] = (count, price)
    finally:
        # Selecting a wall moved the camera to it and zoomed in, and the
        # walls just upgraded stay selected: close the list and, unless a
        # battle is next, drop them and zoom out.
        close_all_windows(game)
        if not last:
            game.deselect()
            game.zoom_out()
    if not upgraded:
        return 0
    game.wait(COUNTERS_SETTLE)
    return walls_done(start, read_resources(), upgraded)


def walls_done(before: Loot, after: Loot | None, upgraded: dict[str, tuple[int, int | None]],
                what: str = "wall") -> int:
    """Log the walls upgraded with each resource (``upgraded``: how many
    were selected, at what price), from what the storages lost once the
    list was closed; if that can't be read, or doesn't add up, as many as
    were selected. Returns how many."""
    spent = {k: getattr(before, k) - getattr(after, k) for k in upgraded} if after else {}
    believable = bool(spent) and all(0 <= spent[k] <= count * (price or spent[k]) * 1.05
                                     for k, (count, price) in upgraded.items())
    done = 0
    for kind, (count, price) in upgraded.items():
        if not believable:
            log.info("Upgraded %d %s%s with %s (couldn't read what was spent)", count, what,
                     "" if count == 1 else "s", kind)
        elif spent[kind] == 0:
            log.info("%s upgrade with %s didn't go through (no free builder?)", what.capitalize(), kind)
            count = 0
        else:
            count = round(spent[kind] / price) if price else count
            log.info("Upgraded %d %s%s with %s (%s)", count, what, "" if count == 1 else "s", kind,
                     f"{spent[kind]:,}")
        done += count
    return done


def payable(loot: Loot | None, budget: list[str], keep: dict[str, int], known: dict,
             what: str = "Walls") -> bool:
    """Whether one of ``budget``'s resources pays for a wall at the price
    last seen (not seen yet: it may). Every PRICE_RECHECK rounds skipped,
    the list is looked at anyway: new walls can be cheaper."""
    if loot is None:
        return False
    price = known.get("price")
    spare = {k: getattr(loot, k) - keep[k] for k in budget}
    if not price or any(v >= price for v in spare.values()) or known.get("skips", 0) >= PRICE_RECHECK:
        known["skips"] = 0
        return any(v > 0 for v in spare.values())
    known["skips"] = known.get("skips", 0) + 1
    log.info("%s: %s spare, a wall costs %s", what,
             " and ".join(f"{v:,} {k}" for k, v in spare.items()), f"{price:,}")
    return False


def _upgrade_walls(game: Game, cfg: WallsConfig, loot: Loot, budget: list[str], keep: dict[str, int],
                   known: dict, in_list: bool = False) -> tuple[int, int | None, Loot, bool]:
    """One resource's walls. ``in_list``: Buildings & Heroes is still open
    from the last pass (its filter set). Returns how many walls were
    selected and paid for, at what price, the resources left after (as
    paid: the numbers beside the open list can't be read reliably), and
    whether the list is still open."""
    if not in_list:
        close_all_windows(game)
        game.refresh()
        if not game.click(T.BUILD) or not game.wait_for(T.CLOSE, timeout=WALL_LIST_OPEN):
            log.info("Walls: the Build list didn't open")
            return 0, None, loot, False
        game.wait(WALL_LIST_SETTLE)
    # Sorted Cost Min, the first wall down the list is the cheapest; without
    # the filter's pictures, it's the last of the walls where the game lists
    # them by itself. A list still open is still sorted.
    if (in_list and game.has(T.SORT_COST_MIN)) or set_filter(game, sort=T.SORT_COST_MIN):
        entry = first_wall(game)
    else:
        entry = find_wall_entry(game)
    if entry is None:
        log.info("No wall to upgrade in the list")
        return 0, None, loot, in_list
    price = wall_price(game, entry)
    red = not price and price_is_red(game, entry)
    if price:
        known["price"] = price
        short = {k: getattr(loot, k) - keep[k] for k in budget}
        if all(v < price for v in short.values()):
            # Not enough for one: don't select it (the list would close).
            log.info("Walls: %s spare, a wall costs %s",
                     " and ".join(f"{v:,} {k}" for k, v in short.items()), f"{price:,}")
            return 0, None, loot, True
    if not select_wall(game, entry):
        log.info("Walls: no Upgrade button under the wall (%.2f alike)", game.likeness(T.UPGRADE))
        _keep_screen(WALL_SCREENS, game.screen)
        return 0, None, loot, False
    game.wait(WALL_BUTTONS_FADE)
    game.refresh()
    buttons ={cost_kind(game.screen, m.x, m.y, _icon_offset(m)): m for m in game.find_all(T.UPGRADE)}
    takes = {k for k in buttons if k in ("gold", "elixir")}
    if takes:
        known["pays"] = takes  # what this wall's buttons cost
    kind = next((k for k in budget if k in buttons), None)
    if kind is None:
        log.info("Walls: no upgrade payable with %s (buttons cost %s)", budget, list(buttons))
        return 0, None, loot, False
    spare = getattr(loot, kind) - keep[kind]
    if not price:
        # Unread: the price last seen. Never tap Upgrade without knowing it's
        # paid for (short of loot, the game offers to make it up in gems).
        price = known.get("price")
        if not price:
            log.info("Walls: %s", "not enough to pay for one (its price shows red)" if red
                     else "couldn't read the price; trying again next round")
            return 0, None, loot, False
        log.info("Walls: couldn't read the price; it was %s", f"{price:,}")
    count = min(MAX_WALLS, spare // price)
    if count < 1:
        log.info("Walls: %s %s spare, a wall costs %s", f"{spare:,}", kind, f"{price:,}")
        return 0, None, loot, False
    if count > 1 and not (game.has(T.UPGRADE_MORE) and game.has(T.ADD_WALL)):
        count = 1
    if count > 1:
        count = select_more(game, count)
    game.refresh()
    buttons = {cost_kind(game.screen, m.x, m.y, _icon_offset(m)): m for m in game.find_all(T.UPGRADE)}
    if kind not in buttons:
        log.info("Walls: the %s Upgrade button went away", kind)
        return 0, None, loot, False
    game.tap_match(buttons[kind])
    confirmed = _confirm_walls(game)
    if confirmed is None:
        return 0, None, loot, False  # it asked for gems (logged): left unpaid
    if not confirmed:
        log.info("Walls: the upgrade window didn't open (Confirm %.2f, Okay %.2f alike)",
                 game.likeness(T.UPGRADE_CONFIRM), game.likeness(T.OKAY))
        return 0, None, loot, False
    game.wait(WALL_WINDOW_SETTLE)
    # Buildings & Heroes stays open, for the other resource's walls.
    left = getattr(loot, kind) - count * price if price else getattr(loot, kind)
    return count, price, replace(loot, **{kind: left}), True


def _wait_for_any(game: Game, names: str | tuple[str, ...], timeout: float):
    """The first of ``names`` to show within ``timeout`` (one name: ``game.wait_for``)."""
    if isinstance(names, str):
        return game.wait_for(names, timeout=timeout)
    names = [n for n in names if game.has(n)]
    deadline = game.clock() + timeout
    while True:
        game.refresh()
        match = next((m for n in names if (m := game.find(n)) is not None), None)
        if match is not None or game.clock() >= deadline:
            return match
        game.wait(ANY_POLL, exact=True)


def select_wall(game: Game, entry: Match, button: str | tuple[str, ...] = T.UPGRADE) -> bool:
    """Tap a "Wall x N" row: the game selects one of those walls, its
    Upgrade button (``button``, or any of several looks) under it. A tap the
    list took as the end of a glide shows no button: the row is tapped once more."""
    game.tap_match(entry)
    if _wait_for_any(game, button, timeout=WALL_BUTTON_TIMEOUT):
        return True
    rows = game.find_all(T.WALL_SUGGESTION)
    row = min(rows, key=lambda m: abs(m.y - entry.y), default=None)
    if row is None or abs(row.y - entry.y) > row.h:
        return False  # the list closed (or moved): not some other row
    log.info("Walls: the list stayed open; tapping the wall again")
    game.tap_match(row)
    return _wait_for_any(game, button, timeout=WALL_BUTTON_TIMEOUT) is not None


def select_more(game: Game, count: int) -> int:
    """Upgrade More switches to picking more walls of the same level: Add
    Wall +10 (left; only while ten more are left) and +1 each add that
    many to the selection. Returns how many are selected (1 if the Add Wall
    buttons didn't show: Upgrade then upgrades the one selected)."""
    if not game.click_when_visible(T.UPGRADE_MORE, timeout=UPGRADE_MORE_TIMEOUT):
        log.info("Walls: no Upgrade More button (%.2f alike); upgrading one wall", game.likeness(T.UPGRADE_MORE))
        return 1
    if not game.wait_for(T.ADD_WALL, timeout=ADD_WALL_TIMEOUT):
        log.info("Walls: the Add Wall buttons didn't show after Upgrade More (%.2f alike); upgrading one wall",
                 game.likeness(T.ADD_WALL))
        return 1
    game.wait(ADD_WALL_SETTLE)
    selected = 1
    while selected < count:
        game.refresh()
        # In reading order (row by row): the buttons come after Remove Wall, +10 then +1,
        # in one row at home and over two rows in the builder base (+10 above, +1 below).
        buttons = _reading_order(game.find_all(T.ADD_WALL))
        if not buttons:
            break
        # Two buttons: +10 first, +1 last; one: +1 (fewer than ten left).
        ten = len(buttons) > 1 and count - selected >= 10
        game.tap_match(buttons[0] if ten else buttons[-1])
        selected += 10 if ten else 1
        log.debug("Walls: +%d (%d of %d selected)", 10 if ten else 1, selected, count)
        game.wait(ADD_WALL_TAP_GAP)
    return selected


def _reading_order(matches: list) -> list:
    """Row by row (matches less than a height apart share a row), left to right."""
    rows: list[list] = []
    for m in sorted(matches, key=lambda m: m.y):
        if rows and m.y - rows[-1][0].y < m.h:
            rows[-1].append(m)
        else:
            rows.append([m])
    return [m for row in rows for m in sorted(row, key=lambda m: m.x)]


def _confirm_walls(game: Game, timeout: float = 4) -> bool | None:
    """Accept the window Upgrade opens: for one wall, its green Confirm
    (never the grey one that spends a Hammer); after Upgrade More, an
    "Upgrade Walls" question with Okay. Whichever shows is pressed, so it
    doesn't matter how many walls ended up selected. ``None``: it asked
    for gems, and was left alone."""
    okay = game.has(T.OKAY)
    deadline = game.clock() + timeout
    while True:
        game.refresh()
        confirm = green_confirm(game) if game.has(T.UPGRADE_CONFIRM) else None
        if confirm is None and okay:
            confirm = game.find(T.OKAY)
        if confirm is not None:
            if asks_for_gems(game, confirm.y):
                log.warning("Walls: the upgrade asks for gems; leaving it alone")
                _keep_screen(WALL_SCREENS, game.screen)
                return None
            game.tap_match(confirm)
            return True
        if game.clock() >= deadline:
            return False
        game.wait(CONFIRM_POLL)


def close_all_windows(game: Game) -> None:
    """Close whatever is still open: the confirm window, then Buildings & Heroes."""
    for _ in range(2):
        game.refresh()
        if not game.click(T.CLOSE):
            break
        game.wait(CLOSE_SETTLE)


def deselect(game: Game) -> None:
    """Leave nothing selected, even a building being upgraded (no Upgrade
    button shows under it): see ``Game.deselect``."""
    game.deselect(always=True)


OBSTACLE_VIEW = (1177, 920)
# The whole zoomed-out village, down to its southern tip. The map pictures
# are cut out of the ground (see-through around the obstacle), so the
# scenery's grass doesn't count; its trees and rocks outside the village
# are left out by the village's own diamond.
OBSTACLE_MAP = Rect(100, 55, 977, 790)
# The game doesn't put the loaded village in quite the same place on every
# emulator (one had it some 60 px higher than another), so the diamond has
# that much room all round; the boat and the airship beyond it stay out.
OBSTACLE_VILLAGE = np.array([(588, 14), (1185, 468), (588, 922), (-9, 468)], np.int32)
OBSTACLE_HUD = (Rect(0, 395, 130, 230), Rect(1050, 395, 127, 130), Rect(0, 760, 160, 160),
                Rect(270, 820, 240, 100), Rect(800, 820, 377, 100))
HUD_MARGIN = 8  # an obstacle this near a button is left (its tap could land on the button)
# The village's left and right corners sit under the buttons (the Free!
# gems button on the right, the shield and Battle ones on the left): once
# the centred view has nothing left, the map is dragged this far each way
# in turn to look behind them, then put back.
OBSTACLE_LOOKS = ((-230, 0), (230, 0))
OBSTACLE_PUT_BACK = 4  # drags at most to put the map back after a look (two did, each way, on BOB)
OBSTACLE_TITLE = Rect(445, 646, 288, 46)
# Remove sits in the middle of the panel, or on its left when a Move
# button (with an obstacle-moving Magic Item) is beside it.
OBSTACLE_ACTION = Rect(460, 750, 175, 50)
OBSTACLE_CURRENCY = Rect(480, 703, 136, 66)
OBSTACLE_CONFIDENCE = .90
GEM_BOX_MAP_CONFIDENCE = .80  # The selected title and payment controls still use the stricter check.
# A Bush is a plain round blob: grass in sunny sceneries came to .88 of it
# (a real one .94 to 1; a Tree's crown, .90, is told apart by the Tree's picture).
# A Trunk in a hazy scenery (BOB's teal one: tinted over) came to .84 to .86
# of its picture; the selected panel's title still decides it is a Trunk.
OBSTACLE_MAP_CONFIDENCE = {"gem_box": GEM_BOX_MAP_CONFIDENCE, "bush": .92, "trunk": .84}
# A hazy scenery (BOB's teal one) drifts its fog over the village: the same
# small pine or Mushroom is tinted differently each time, .62 to 1 of its
# picture (none of the village's other spots came above .55). Its own
# pictures (named "haze") count from here; the selected panel's title still
# decides it is that obstacle before anything is paid.
OBSTACLE_HAZE_CONFIDENCE = .60
# The Gem Box's own (averaged over the fog's tints): .80 to .91 on it, .53
# at most anywhere else; one more candidate and no Gem Box is removed.
GEM_BOX_HAZE_CONFIDENCE = .70
SAME_SPOT = 12  # px: two pictures matching this near each other found the same obstacle
MAP_KINDS = ("gem_box", "stone", "tree", "bush", "trunk", "mushroom")
OBSTACLE_TRIES = 3  # obstacles selected in turn when one can't be paid for (its price red: too dear)
# Obstacles go one after another in a round: removing one needs no free
# builder (none busy: no gems asked) and no wait. A cap all the same.
OBSTACLE_ROUND_MAX = 60
OBSTACLE_GONE = 1.0  # after a verified removal: the obstacle fades off the map
OBSTACLE_REMOVE = "obstacles/remove"
OBSTACLE_PRICES = {"Gem Box": (1_000,), "Stone": (500, 10_000, 20_000),
                   "Tree": (2_000, 7_500, 10_000), "Bush": (250,), "Trunk": (1_000,), "Mushroom": (100,)}
MUSHROOM_PRICE_STYLE = TextStyle(max_saturation=60, min_value=225)



def obstacle_pictures(game: Game, kind: str) -> bool:
    return all(game.has(key) for key in (f"obstacles/map/{kind}", f"obstacles/title/{kind}",
                                         OBSTACLE_REMOVE, "obstacles/gold", "obstacles/elixir"))


def _obstacle_view_offset(before: np.ndarray, after: np.ndarray) -> tuple[int, int] | None:
    if before.shape != after.shape:
        return None
    shift, scale = view_shift(before, after), view_scale(before, after)
    if shift is None or max(map(abs, shift)) > 6 or scale is None or not .99 <= scale <= 1.01:
        return None
    return shift


def _obstacle_title_line(image: np.ndarray, zoom: float) -> tuple[Rect, str] | None:
    lines = redact.read_text(image, zoom)
    if lines and len(lines) == 1:
        box, text = lines[0]
        return box, text.strip().casefold()
    return None


def _same_title_bounds(box: Rect, other: Rect) -> bool:
    return max(abs(other.x - box.x), abs(other.y - box.y),
               abs(other.x + other.w - box.x - box.w),
               abs(other.y + other.h - box.y - box.h)) <= 4


def _obstacle_bright_title(band: np.ndarray, light: np.ndarray, box: Rect, label: str) -> bool:
    """Read the whole ordinary obstacle title when the first mask confuses its letters."""
    # Inspect the middle of the title line for additional letters. The map
    # behind the title can show bright foliage above it or isolated specks.
    ink = (light[:, :, 0] == 0).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    line = ink[box.y + 4:box.y + box.h - 4]
    if not line.any():
        return False
    outside = line.copy()
    outside[:, max(0, box.x - 4):box.x + box.w + 4] = 0
    if outside.any():
        if label != "Tree":
            return False
        # On south-edge Trees, small foliage highlights can show beside the
        # title. Keep refusing anything tall enough to be part of a letter.
        _, _, components, _ = cv2.connectedComponentsWithStats(outside)
        if any(components[1:, cv2.CC_STAT_HEIGHT] > 5):
            return False

    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    zoom = 2.5 if label == "Tree" else 1.5
    expected = label.casefold()
    for minimum_value in ((210, 200) if label == "Tree" else (210,)):
        bright = np.where((hsv[..., 2] > minimum_value) & (hsv[..., 1] < 120), 0, 255).astype(np.uint8)
        title = _obstacle_title_line(cv2.cvtColor(bright, cv2.COLOR_GRAY2BGR), zoom)
        if title is not None and title[1] == expected and _same_title_bounds(box, title[0]):
            return True
    return False


def _obstacle_payment(game: Game, title_key: str, label: str, currency: str) -> tuple[Match, int] | None:
    """Prove the full title, unique action, currency and amount in one frame."""
    if game.size != OBSTACLE_VIEW:
        return None
    titles = game.find_all(title_key, OBSTACLE_CONFIDENCE, OBSTACLE_TITLE)
    actions = game.find_all(OBSTACLE_REMOVE, OBSTACLE_CONFIDENCE, OBSTACLE_ACTION)
    if len(titles) != 1 or len(actions) != 1:
        return None
    action = actions[0]
    if min(action.w, action.h) < 10:
        return None
    icons = [(kind, icon) for kind in ("gold", "elixir")
             for icon in game.find_all(f"obstacles/{kind}", OBSTACLE_CONFIDENCE, OBSTACLE_CURRENCY)
             if abs(icon.x - action.x) <= 6 and 27 <= action.y - icon.y <= 43]
    if len(icons) != 1 or icons[0][0] != currency:
        return None
    r = OBSTACLE_TITLE
    band = game.screen[r.y:r.y + r.h, r.x:r.x + r.w]
    light = redact.light_text(band)
    if _title_alone(light, titles[0]):
        title = None  # the title picture is the whole line: no reading needed
    else:
        title = _obstacle_title_line(light, 2.0)
        if title is None:
            return None
    if title is not None and not _ocr_title_ok(band, light, title, label):
        return None
    return _obstacle_price(game, action, icons[0][1], label)


TITLE_SURE = .97  # a cut-out title this sure is the word itself


def _title_alone(light: np.ndarray, title: Match) -> bool:
    """Whether the selected obstacle's title is just the word its picture
    shows: the picture all but certain, centred, its letters filling it,
    and no other letter-sized pale mark beside it on the line (a seasonal
    name has another word there). Reading the letters can fail on a short
    word (Bush reads "busy", or nothing); labels and glowing buildings
    further off on the map don't count."""
    r = OBSTACLE_TITLE
    if title.score < TITLE_SURE or abs(title.x - (r.x + r.w / 2)) > 6:
        return False
    x0, x1 = title.x - title.w // 2 - r.x, title.x + (title.w + 1) // 2 - r.x
    y0, y1 = title.y - title.h // 2 - r.y, title.y + (title.h + 1) // 2 - r.y
    ink = (light[:, :, 0] == 0).astype(np.uint8)
    _, _, marks, _ = cv2.connectedComponentsWithStats(ink)
    inside, beside = [], []
    for left, top, width, height, _ in marks[1:]:
        if height < .5 * title.h or top < y0 - 4 or abs(top + height - y1) > 4:
            continue  # not a letter on the title's line (its letters share the baseline)
        if left >= x0 - 5 and left + width <= x1 + 5:
            inside.append((left, left + width))
        elif left + width > x0 - TITLE_WORD_GAP and left < x1 + TITLE_WORD_GAP:
            beside.append((left, left + width))
    if beside or not inside:
        return False
    return abs(min(a for a, _ in inside) - x0) <= 5 and abs(max(b for _, b in inside) - x1) <= 5


TITLE_WORD_GAP = 30  # px: another word of the same title starts this close


def _ocr_title_ok(band: np.ndarray, light: np.ndarray, title: tuple[Rect, str], label: str) -> bool:
    """The read title line is the whole, plain ``label``."""
    r = OBSTACLE_TITLE
    box, text = title
    if abs(box.x + box.w / 2 - r.w / 2) > 6:
        return False
    expected = label.casefold()
    if text != expected and not (
            label in ("Stone", "Tree", "Trunk") and _obstacle_bright_title(band, light, box, label)):
        if label not in ("Stone", "Tree"):
            return False
        # A short match can sit inside a longer seasonal title. The fallback
        # must cover the same band, with no pale glyphs outside the first OCR box.
        pale = light[:, :, 0] == 0
        line = pale[max(0, box.y - 4):box.y + box.h + 4, max(0, box.x - 4):box.x + box.w + 4]
        if not pale.any() or pale.sum() != line.sum():
            return False
        gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        # Gray OCR can read the same whole line, with a zero on an ordinary Stone.
        title = _obstacle_title_line(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), 2.0)
        gray_title = "st0ne" if label == "Stone" else expected
        if label == "Stone" and (title is None or title[1] != gray_title):
            raised = cv2.createCLAHE(clipLimit=6, tileGridSize=(16, 16)).apply(gray)
            title = _obstacle_title_line(cv2.cvtColor(raised, cv2.COLOR_GRAY2BGR), 2.5)
            gray_title = expected
        if title is None or title[1] != gray_title or not _same_title_bounds(box, title[0]):
            return False
    return True


def _obstacle_price(game: Game, action: Match, icon: Match, label: str) -> tuple[Match, int] | None:
    """The Remove button and its quoted price, if the price is one ``label`` costs."""
    price_line = Rect(icon.x - 49, icon.y - 43, 98, 26)
    if label == "Mushroom":
        # The price is white. Ignore colored panel detail beside the digits.
        price = game.read_number(price_line, T.LOOT_FONT, MUSHROOM_PRICE_STYLE)
    else:
        price = game.read_number(Rect(icon.x - 49, icon.y - 49, 98, 30), T.LOOT_FONT)
        if price is None and label == "Stone":
            # Keep the full width of the quote and exclude the nearby title pixels.
            price = game.read_number(price_line, T.LOOT_FONT)
    expected_prices = OBSTACLE_PRICES.get(label, ())
    return (action, price) if price is not None and price in expected_prices else None


def _in_village(match: Match, shift: tuple[int, int] = (0, 0)) -> bool:
    """On the village (not the scenery round it), and not under a button.
    ``shift``: how far the map has been dragged from the centred view (the
    buttons stay where they are)."""
    village = OBSTACLE_VILLAGE + np.array(shift, np.int32)
    if cv2.pointPolygonTest(village, (float(match.x), float(match.y)), False) < 0:
        return False
    # Its whole box, and a margin round it, clear of the buttons: a Mushroom
    # tucked against the Free! gems button (its middle just outside) had
    # the tap open the shop (a button's touch area is a little bigger).
    left, top = match.x - match.w // 2 - HUD_MARGIN, match.y - match.h // 2 - HUD_MARGIN
    right, bottom = match.x + (match.w + 1) // 2 + HUD_MARGIN, match.y + (match.h + 1) // 2 + HUD_MARGIN
    return not any(left < r.x + r.w and r.x < right and top < r.y + r.h and r.y < bottom for r in OBSTACLE_HUD)


def _hazy(match: Match) -> bool:
    """A map picture cut in a hazy scenery (its name says "haze")."""
    return "haze" in match.name.rsplit("/", 1)[-1]


def obstacles_on_map(game: Game, kind: str, shift: tuple[int, int] = (0, 0)) -> list[Match]:
    """``kind``'s obstacles on the zoomed-out Home village, best first. A
    spot another kind's picture matches better is that other kind (a
    Bush's round blob also fits inside a Tree's crown)."""
    found = []
    for m in sorted(game.find_all(f"obstacles/map/{kind}", _lowest(kind), OBSTACLE_MAP), key=lambda m: -m.score):
        # (Each picture's matches come on their own: two pictures on one
        # obstacle are one, the better kept.)
        if _in_village(m, shift) and _passes(kind, m) and not any(
                abs(m.x - f.x) <= SAME_SPOT and abs(m.y - f.y) <= SAME_SPOT for f in found):
            found.append(m)
    others = [other for other in MAP_KINDS if other != kind and game.has(f"obstacles/map/{other}")]
    kept = []
    for match in found:
        around = Rect(match.x - match.w // 2 - 12, match.y - match.h // 2 - 12, match.w + 24, match.h + 24)
        # Only another kind's picture that passes its own cutoff counts: a
        # Stone's .68 (the haze's rocks all came to .77 to .80 of one) had
        # thrown out a pine's .60.
        if not any(other_match.score > match.score and _passes(other, other_match)
                   for other in others
                   for other_match in game.find_all(f"obstacles/map/{other}", max(match.score, _lowest(other)), around)):
            kept.append(match)
    return kept


def _lowest(kind: str) -> float:
    return min(OBSTACLE_MAP_CONFIDENCE.get(kind, OBSTACLE_CONFIDENCE), OBSTACLE_HAZE_CONFIDENCE)


def _passes(kind: str, match: Match) -> bool:
    """Whether a map match is sure enough for ``kind`` (its haze pictures
    have a cutoff of their own)."""
    if _hazy(match):
        return match.score >= (GEM_BOX_HAZE_CONFIDENCE if kind == "gem_box" else OBSTACLE_HAZE_CONFIDENCE)
    return match.score >= OBSTACLE_MAP_CONFIDENCE.get(kind, OBSTACLE_CONFIDENCE)


def remove_home_obstacle(game: Game, kind: str, read_bank: Callable[[], Loot | None],
                         keep: int, checkpoint: Callable[[], None], shift: tuple[int, int] = (0, 0)) -> bool:
    """Select a matching Home obstacle and verify one exact resource debit.
    ``shift``: how far the map has been dragged from the centred view."""
    from farmbot import screens

    checkpoint()
    if screens.identify(game) is not screens.Screen.HOME or game.size != OBSTACLE_VIEW:
        return False
    gem_box = kind == "gem_box"
    label = "Gem Box" if gem_box else kind.capitalize()
    currency = "gold" if kind == "stone" else "elixir"
    candidates = obstacles_on_map(game, kind, shift)
    if not candidates or (gem_box and len(candidates) != 1):
        return False
    # The map chooses where to look. The selected panel decides whether it is
    # payable: one that isn't (a big Tree's price too dear) leaves the next.
    # One that can't be paid for is tapped again, which drops it (no Build
    # list): left selected, its panel would hide the village's southern
    # obstacles, and the next tap on it would drop it instead of selecting.
    reference = game.screen.copy()
    for target in sorted(candidates, key=lambda match: (-match.score, match.y, match.x))[:OBSTACLE_TRIES]:
        game.tap_match(target)
        game.wait(0.5)
        checkpoint()
        before = read_bank()
        if screens.identify(game, refresh=False) is not screens.Screen.HOME:
            raise screens.StuckError(f"Could not verify Home after selecting {label}")
        quote = None if before is None else _obstacle_payment(game, f"obstacles/title/{kind}", label, currency)
        if before is None or _obstacle_view_offset(reference, game.screen) is None:
            # The bank unread, or the view moved: the other spots are stale. The one
            # just tapped stays selected otherwise, its panel over the southern
            # obstacles the next kind looks for (and tapping it again could miss).
            deselect(game)
            return False
        if quote is not None and getattr(before, currency) - quote[1] >= keep:
            break
        game.tap_match(target)
        game.wait(0.5)
    else:
        return False
    action, price = quote
    balance = getattr(before, currency)
    remaining = balance - price

    # Stop this run on uncertainty. The normal ADB tap can retry during reconnect.
    expected = replace(before, **{currency: remaining})
    unresolved = f"{label} removal debit could not be verified; stopping this run."
    try:
        game.tap_once(action.x, action.y)
        log.info("%s Remove dispatched for %d %s", label, price, currency)
        deadline = game.clock() + 12
        last = None
        while game.clock() < deadline:
            game.wait(0.7, exact=True)
            actual = read_bank()
            if screens.identify(game, refresh=False) is not screens.Screen.HOME:
                break
            if actual == expected and actual == last:
                log.info("%s removal debit verified: %d %s (balance %d to %d)",
                         label, price, currency, balance, remaining)
                return True
            last = actual
    except Stopped:
        log.warning(unresolved)
        raise
    except Exception as exc:
        log.warning(unresolved)
        raise Stopped(unresolved) from exc
    log.warning(unresolved)
    raise Stopped(unresolved)


CART_BELOW_LABEL = 1.9  # the cart sits this many label heights below its label


def clear_gravestones(game: Game) -> bool:
    """Tap a gravestone (left by an attacker's troops) if one shows: one
    tap clears them all. True if one was tapped."""
    if not game.has(T.GRAVESTONE):
        return False
    game.refresh()
    stone = game.find(T.GRAVESTONE, threshold=COLLECTOR_THRESHOLD)
    if stone is None:
        return False
    game.tap_match(stone)
    game.wait(GRAVESTONE_FADE)
    game.refresh()
    left = len(game.find_all(T.GRAVESTONE, threshold=COLLECTOR_THRESHOLD))
    if left:
        log.info("Tapped a gravestone; %d still show", left)
    else:
        log.info("Cleared the gravestones")
    deselect(game)  # a building next to it may have been tapped instead
    return True


def collect_loot_cart(game: Game) -> bool:
    """Empty the loot cart (what defences won back) if its "Collect" label
    shows: tap the cart, then the Collect button under it. What doesn't
    fit in full storages stays in the cart. True if it was collected."""
    if not (game.has(T.LOOT_CART) and game.has(T.LOOT_CART_COLLECT)):
        return False
    game.refresh()
    label = game.find(T.LOOT_CART, threshold=COLLECTOR_THRESHOLD)
    if label is None:
        return False
    game.tap(label.x, label.y + round(CART_BELOW_LABEL * label.h))
    if not game.click_when_visible(T.LOOT_CART_COLLECT, timeout=CART_COLLECT_TIMEOUT):
        log.info("Loot cart tapped but its Collect button didn't show")
        return False
    game.wait(CART_SETTLE)
    log.info("Collected the loot cart")
    return True


# Where the Clan Castle's ground is, from its badge's centre, in badge
# heights: the badge floats over the castle, and a tap on it (or too low)
# picks a trap or hero by it. Tried in turn until Treasury shows.
CASTLE_LOOKS = 3
CASTLE_TAPS = ((0.2, 0.8), (1.0, 0.6), (0.2, 1.1), (-0.6, 0.8))  # (on a 20 px badge: 16 px below it)
# The castle's own label, the same in every clan: "Full!" (troops in it) or
# "Request". "Full!" also shows over full storages, so each is only a spot to
# try: Treasury showing under the selected building is the proof. The
# castle's middle is 3 label heights below the label (measured: TH16).
LABEL_TAPS = ((0, 3.0), (0.5, 3.4))
LABEL_LIKENESS = 0.55  # on the label's white letters (the sky or base behind them varies)
MAX_SPOTS = 8  # labels tried at most (each storage that's full shows "Full!" too)


def _white_letters(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return ((hsv[:, :, 2] > 190) & (hsv[:, :, 1] < 70)).astype(np.float32)


def castle_labels(screen: np.ndarray, library: TemplateLibrary) -> list[tuple[float, float, int]]:
    """Each "Full!" or "Request" label on ``screen`` (``buttons/castle_label``
    pictures), as (x, y, height) of its middle: "Request" first (only the
    castle shows it; "Full!" shows over full storages too), then best match
    first."""
    if not library.has(T.CASTLE_LABEL):
        return []
    letters = _white_letters(screen)
    found: list[tuple[int, float, float, float, int]] = []
    for name, picture in library.get(T.CASTLE_LABEL):
        h, w = picture.shape[:2]
        pattern = _white_letters(picture)
        if pattern.max() == 0 or letters.shape[0] < h or letters.shape[1] < w:
            continue
        rank = 0 if name.rsplit("/", 1)[-1].startswith("request") else 1
        scores = cv2.matchTemplate(letters, pattern, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(scores >= LABEL_LIKENESS)
        for x, y in zip(xs, ys):
            found.append((rank, -float(scores[y, x]), x + w / 2, y + h / 2, h))
    spots: list[tuple[float, float, int]] = []
    for _, _, x, y, h in sorted(found):
        if all(abs(x - sx) > 2 * h or abs(y - sy) > h for sx, sy, _ in spots):
            spots.append((x, y, h))
    return spots


def _castle_spots(game: Game) -> list[tuple[float, float, float, tuple]]:
    """Where to look for the Clan Castle: its label's spots, then its badge
    (the user's picture), as (x, y, unit, taps): taps in units from (x, y)."""
    library = game.vision.library
    for look in range(CASTLE_LOOKS):  # a troop or hero walking past can cover it a moment
        if look:
            game.wait(CASTLE_LOOK_GAP)
        screen = game.refresh()
        spots = [(x, y, h, LABEL_TAPS) for x, y, h in castle_labels(screen, library)[:MAX_SPOTS]]
        if library.has(T.CASTLE_BADGE):
            spots += [(b.x + b.w / 2, b.y + b.h / 2, b.h, CASTLE_TAPS)
                      for _, b in redact.matches(screen, library, T.CASTLE_BADGE)[:1]]
        if spots:
            return spots
    return []


def collect_treasury(game: Game) -> bool:
    """Empty the Clan Castle's treasury (Clan War and Star Bonus loot):
    find the castle by its "Full!"/"Request" label (or the user's picture
    of its badge), tap it (another spot if something by it is picked), then
    Treasury and Collect. The window is closed and nothing left selected,
    however it ends. True if Collect was tapped."""
    spots = _castle_spots(game)
    if not spots:
        log.info("Treasury: the Clan Castle wasn't found (no \"Full!\" or \"Request\" over it, no badge picture match)")
        return False
    try:
        opened = False
        for x, y, unit, taps in spots:
            for dx, dy in taps:
                game.tap(round(x + dx * unit), round(y + dy * unit))
                if game.click_when_visible(T.TREASURY, timeout=TREASURY_TIMEOUT):
                    opened = True
                    break
            if opened:
                break
        if not opened:
            log.info("Treasury: taps by the Clan Castle picked something else each time")
            return False
        if not game.wait_for(T.TREASURY_TITLE, timeout=TREASURY_OPEN):
            log.info("Treasury: its window didn't open")
            return False
        game.refresh()
        if not game.click(T.TREASURY_COLLECT):
            log.info("Treasury: no Collect button (nothing in it?)")
            return False
        # "Collect Resources? Are you sure you want to transfer all
        # resources from the Treasury to your storages?" Cancel / Okay.
        if not game.wait_for(T.TREASURY_CONFIRM, timeout=TREASURY_CONFIRM_TIMEOUT):
            log.info("Treasury: Collect was tapped but its \"Collect Resources?\" question didn't show; not collected")
            return False
        game.refresh()
        if not game.click(T.TREASURY_OKAY):
            log.info("Treasury: no Okay under \"Collect Resources?\"; not collected")
            return False
        game.wait(TREASURY_SETTLE)
        game.refresh()
        if game.find(T.TREASURY_CONFIRM):
            log.info("Treasury: Okay was tapped but the question stayed; not collected")
            return False
        log.info("Collected the Clan Castle treasury")
        return True
    finally:
        close_all_windows(game)
        deselect(game)
