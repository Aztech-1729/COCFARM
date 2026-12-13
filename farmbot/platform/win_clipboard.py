"""The Windows PC's clipboard, which the emulator passes the game's copies
on to (``farmbot/tasks/export.py`` reads the village export from it).

Its Windows APIs are only loaded when it's used (``ctypes.windll``), so
importing this module is safe anywhere; off Windows it's never available.
"""

from __future__ import annotations

import contextlib
import sys
import time
from collections.abc import Iterator

CLIPBOARD_RETRY = 0.05  # another program may have the clipboard open for a moment


class WindowsClipboard:
    """The PC's clipboard (text only)."""

    CF_UNICODETEXT = 13
    GMEM_MOVEABLE = 0x0002

    def available(self) -> bool:
        """On Windows only."""
        return sys.platform == "win32"

    def _api(self):
        import ctypes
        from ctypes import wintypes
        user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
        user32.OpenClipboard.argtypes = [wintypes.HWND]
        user32.GetClipboardData.restype = wintypes.HANDLE
        user32.GetClipboardData.argtypes = [wintypes.UINT]
        user32.SetClipboardData.restype = wintypes.HANDLE
        user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
        kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        return ctypes, user32, kernel32

    @contextlib.contextmanager
    def _open(self, user32) -> Iterator[bool]:
        for _ in range(20):  # another program may have it open for a moment
            if user32.OpenClipboard(None):
                try:
                    yield True
                finally:
                    user32.CloseClipboard()
                return
            time.sleep(CLIPBOARD_RETRY)
        yield False

    def text(self) -> str | None:
        """The clipboard's text (None: no text on it, or it stayed busy for about a second)."""
        if not self.available():
            return None
        ctypes, user32, kernel32 = self._api()
        with self._open(user32) as opened:
            if not opened or not user32.IsClipboardFormatAvailable(self.CF_UNICODETEXT):
                return None
            handle = user32.GetClipboardData(self.CF_UNICODETEXT)
            if not handle:
                return None
            pointer = kernel32.GlobalLock(handle)
            if not pointer:
                return None
            try:
                return ctypes.wstring_at(pointer)
            finally:
                kernel32.GlobalUnlock(handle)

    def set_text(self, text: str) -> bool:
        """Replaces what's on the clipboard with ``text``. False if it stayed busy or memory ran out."""
        if not self.available():
            return False
        ctypes, user32, kernel32 = self._api()
        data = ctypes.create_unicode_buffer(text)
        size = ctypes.sizeof(data)
        with self._open(user32) as opened:
            if not opened:
                return False
            user32.EmptyClipboard()
            handle = kernel32.GlobalAlloc(self.GMEM_MOVEABLE, size)
            pointer = kernel32.GlobalLock(handle) if handle else None
            if not pointer:
                return False
            ctypes.memmove(pointer, data, size)
            kernel32.GlobalUnlock(handle)
            return bool(user32.SetClipboardData(self.CF_UNICODETEXT, handle))
