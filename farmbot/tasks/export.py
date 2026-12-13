"""The game's village export: profile (the badge at the top left) →
Settings → More Settings → down to Data Export → "Copy". The game copies
the village (every building's level, as JSON) to the emulator's
clipboard, which the emulator passes on to Windows' own: read from there.
Whatever was on the PC's clipboard before is put back.

Taps nothing but those: the list scrolls with swipes over its left side,
where the settings' names are, never its buttons (Delete Account is at
its top), and "Copy" is only tapped in the Data Export row."""

from __future__ import annotations

import contextlib
import logging
import os
import tempfile
import time
from collections.abc import Callable, Iterator

from farmbot import townhall
from farmbot.game import Game, T
from farmbot.geometry import Rect
from farmbot.platform import default_clipboard
from farmbot.platform.base import Clipboard
from farmbot.tasks.village import close_all_windows

log = logging.getLogger(__name__)

PROFILE_AT = (68, 75)  # the player's level badge, top left
# A swipe up over the list's left half: the settings' names, no buttons.
LIST_SWIPE = (411, 684, 411, 274)
MAX_SWIPES = 10
COPY_WAIT = 8.0  # seconds for the copy to reach Windows' clipboard
FRESH = 300  # an export older than this (seconds) is an earlier one
LOCK_WAIT = 60.0  # another farm reading its export: wait for it

NEEDED = (T.SETTINGS_TAB, T.MORE_SETTINGS, T.DATA_EXPORT, T.EXPORT_COPY, T.CLOSE)

# Timings, in seconds (more above).
LOCK_POLL = 0.5  # between looks at another farm's lock
SETTINGS_TIMEOUT = 4  # for the settings' tab, then More Settings, to show
MORE_SETTINGS_WAIT = 2  # after More Settings, for its list
LIST_SWIPE_WAIT = 0.8  # after swiping the list
LIST_REST = 0.6  # the list coming to rest
COPY_POLL = 0.5  # between looks at the clipboard



@contextlib.contextmanager
def _one_at_a_time(path: str | None = None, wait: float = LOCK_WAIT) -> Iterator[bool]:
    """Farms playing side by side share the PC's clipboard: one export at a
    time. Yields False if another farm's took too long."""
    path = path or os.path.join(tempfile.gettempdir(), "cocfarm-clipboard.lock")
    end = time.monotonic() + wait
    fd = None
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(path) > 2 * wait:  # left by a farm that crashed
                    os.unlink(path)
                    continue
            except OSError as exc:  # (the other farm let go meanwhile, or still holds it)
                log.debug("Clipboard lock %s: couldn't check or clear it: %s", path, exc)
            if time.monotonic() >= end:
                break
            time.sleep(LOCK_POLL)
    try:
        yield fd is not None
    finally:
        if fd is not None:
            os.close(fd)
            with contextlib.suppress(OSError):
                os.unlink(path)


def copy_village(game: Game, clipboard: Clipboard | None = None, now: Callable[[], float] = time.time,
                 lock: str | None = None) -> str | None:
    """The village export (the game's JSON), or None if it couldn't be had.
    Leaves the village as it found it, with the windows closed."""
    if not all(game.has(n) for n in NEEDED):
        return None
    clipboard = clipboard or default_clipboard()
    if not clipboard.available():
        return None
    with _one_at_a_time(lock) as mine:
        if not mine:
            log.info("Village data: another farm is reading its own; next round")
            return None
        before = clipboard.text()
        text = None
        try:
            text = _copy(game, clipboard, now)
        finally:
            close_all_windows(game)
            if before is not None and clipboard.text() != before:
                clipboard.set_text(before)  # what was copied on the PC, back
        return text


def _copy(game: Game, clipboard: Clipboard, now: Callable[[], float]) -> str | None:
    tab = None
    for _ in range(2):  # (a popup may take the first tap)
        game.tap(*PROFILE_AT)
        tab = game.wait_for(T.SETTINGS_TAB, timeout=SETTINGS_TIMEOUT)
        if tab is not None:
            break
    if tab is None:
        log.info("Village data: the profile didn't open")
        return None
    game.tap_match(tab)
    more = game.wait_for(T.MORE_SETTINGS, timeout=SETTINGS_TIMEOUT)
    if more is None:
        log.info("Village data: no More Settings button in Settings")
        return None
    game.tap_match(more)
    game.wait(MORE_SETTINGS_WAIT)
    row = None
    for i in range(MAX_SWIPES + 1):
        game.refresh()
        row = game.find(T.DATA_EXPORT)
        if row is not None or i == MAX_SWIPES:
            break
        game.swipe(*LIST_SWIPE, 600)
        game.wait(LIST_SWIPE_WAIT)
    if row is None:
        log.info("Village data: no Data Export in More Settings")
        return None
    game.wait(LIST_REST)
    game.refresh()
    row = game.find(T.DATA_EXPORT) or row
    width = game.size[0] - row.x
    copy = game.find(T.EXPORT_COPY, region=Rect(row.x, max(row.y - row.h, 0), width, 2 * row.h))
    if copy is None:
        log.info("Village data: no Copy button in the Data Export row")
        return None
    asked = now()
    game.tap_match(copy)
    deadline = game.clock() + COPY_WAIT
    while True:
        game.wait(COPY_POLL, exact=True)
        text = clipboard.text()
        village = townhall.parse(text)
        if village is not None and (not village.timestamp or village.timestamp >= asked - FRESH):
            return text
        if game.clock() >= deadline:
            log.info("Village data: the copy didn't reach the PC's clipboard (the emulator's clipboard "
                     "sharing may be off)")
            return None
