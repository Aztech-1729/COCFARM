"""The platform layer: what the bot needs from the machine, behind one
interface (``farmbot/platform/base.py``), and the one door to a device.

The engine (``bot.py``, ``game.py``, ``tasks/``) talks to a ``Device`` and
never imports an emulator's or Windows' modules itself. Code that opens a
device asks ``open_device`` here, which hands over to the Windows app's
emulator support (``farmbot/bluestacks.py``, which picks BlueStacks,
LDPlayer, MuMu or a manual ADB address). The Android app makes its own
``AndroidDevice`` instead and never calls it.

The emulator and Windows back-ends stay where they are (``device.py``,
``window.py``, ``bluestacks.py``, ``ldplayer.py``, ``mumu.py``): the
Android app's build leaves those files out by name.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from collections.abc import Callable

from farmbot.platform.base import (Back, Clipboard, Device, DeviceError, Drag, GameNotInstalled, GaveUp, NoAnswer,
                                   Press, RefocusApp, Shell, StopFastTaps, TapMany, ZoomOut)

if TYPE_CHECKING:
    from farmbot.config import DeviceConfig

__all__ = ["Back", "Clipboard", "Device", "DeviceError", "Drag", "GameNotInstalled", "GaveUp", "NoAnswer", "Press",
           "RefocusApp", "Shell", "StopFastTaps", "TapMany", "ZoomOut", "default_clipboard", "open_device"]


def open_device(cfg: DeviceConfig, retry: bool = False) -> Device:
    """The configured emulator's device, connected (the emulator started if
    it isn't). With ``retry``, an emulator that doesn't answer is closed and
    started again (``bluestacks.open_device_retrying``)."""
    from farmbot import bluestacks  # Windows' emulators: only loaded when a device is opened

    opener: Callable[[DeviceConfig], Device] = (bluestacks.open_device_retrying if retry
                                                else bluestacks.open_device)
    return opener(cfg)


def default_clipboard() -> Clipboard:
    """The clipboard the village export is read from when none is given:
    the PC's."""
    from farmbot.platform.win_clipboard import WindowsClipboard

    return WindowsClipboard()
