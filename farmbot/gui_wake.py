"""One COCFARM open at a time for Close COCFARM between upgrades
(``farmbot/wakeup.py``): the open window listens on a local pipe, and a
COCFARM that Windows opens to start (``--start``) while one is open tells
that one to start, then closes. Kept apart from gui.py so that check runs
before the window's (slow) imports."""

from __future__ import annotations

import hashlib
from pathlib import Path


def wake_pipe() -> str:
    """The name the open COCFARM listens on (one per Windows user)."""
    return "cocfarm-" + hashlib.sha256(str(Path.home()).encode()).hexdigest()[:12]


def show_pipe(folder: Path) -> str:
    """The name the COCFARM open on the settings in ``folder`` listens on,
    to be brought up: opened again from the same folder, it shows instead
    of a second one (two would play the same farms). Another COCFARM
    folder has its own."""
    key = f"{Path.home()}|{Path(folder).resolve()}".lower()
    return "cocfarm-show-" + hashlib.sha256(key.encode()).hexdigest()[:12]


def hand_over_start(name: str | None = None) -> bool:
    """Opened to start while a COCFARM is open: that one is told to start
    instead. True if it was."""
    return _tell(name or wake_pipe(), b"start")


def bring_up_open(folder: Path, name: str | None = None) -> bool:
    """Opened while a COCFARM is open on the same settings (``folder``):
    that one is brought to the front instead. True if it was."""
    _let_others_to_front()
    return _tell(name or show_pipe(folder), b"show")


def _let_others_to_front() -> None:
    """Windows lets only the program just opened take the front: it hands
    that on, or the open COCFARM would only flash in the taskbar."""
    try:
        import ctypes

        ctypes.windll.user32.AllowSetForegroundWindow(-1)  # (ASFW_ANY)
    except (AttributeError, OSError):  # (not Windows)
        pass


def _tell(name: str, message: bytes) -> bool:
    try:
        from PySide6.QtNetwork import QLocalSocket
    except ImportError:  # (a build without Qt's networking: this one opens instead)
        return False

    sock = QLocalSocket()
    sock.connectToServer(name)
    if not sock.waitForConnected(1000):
        return False
    sock.write(message)
    sock.flush()
    sock.waitForBytesWritten(1000)
    sock.disconnectFromServer()
    return True
