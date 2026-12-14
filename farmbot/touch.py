"""Android's raw screen pictures and touch input, as bytes.

``decode_raw`` reads ``screencap``'s uncompressed output. The rest writes
taps, drags and pinches as Linux input events (``struct input_event``),
which ``AdbDevice`` (``farmbot/device.py``) pushes to the device and plays
straight into its touchscreen: much faster than ``input tap``.

Pure functions on bytes and numbers, moved unchanged from ``device.py``
(which imports them back, so ``from farmbot.device import TouchScreen``
still works).
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass

import cv2
import numpy as np

RAW_FORMATS = {1, 2}  # RGBA_8888, RGBX_8888


def decode_raw(data: bytes) -> np.ndarray | None:
    """Uncompressed ``screencap`` output → BGR image, or ``None``.

    The header is width, height and pixel format (and, on newer Android,
    a colour space), each a little-endian uint32, followed by 4 bytes per
    pixel. Skipping PNG compression on the device makes screenshots several
    times faster.
    """
    if len(data) < 12:
        return None
    w, h, fmt = struct.unpack_from("<III", data)
    pixels = w * h * 4
    header = len(data) - pixels
    if fmt not in RAW_FORMATS or not w or not h or header not in (12, 16):
        return None
    rgba = np.frombuffer(data, np.uint8, pixels, header).reshape(h, w, 4)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


@dataclass(frozen=True)
class TouchScreen:
    """The touchscreen's input device, for writing taps straight into it."""

    path: str  # e.g. /dev/input/event4
    max_x: int
    max_y: int
    event_size: int = 24  # struct input_event: 24 bytes on 64-bit Android, 16 on 32-bit
    # Multitouch protocol B (slots and tracking ids, code 002f), which many
    # emulators use; Android ignores protocol A events on such a device.
    slots: bool = False
    btn_touch: bool = False  # it reports BTN_TOUCH (key 014a) with each touch
    pressure: int = 0  # ABS_MT_PRESSURE's maximum (003a); 0: it has none
    # The display's rotation (1: 90 degrees, 3: 270) when the touchscreen's
    # axes are the device's natural portrait ones and the screen shows
    # landscape (MuMu): positions are turned to match. 0: as the screen.
    rotation: int = 0


def parse_touchscreen(getevent: str, event_size: int = 24) -> TouchScreen | None:
    """The first device in ``getevent -p`` output that reports multitouch
    positions (ABS_MT_POSITION_X/Y, codes 0035/0036) with their ranges."""
    path: str | None = None
    max_x = max_y = 0
    slots = btn_touch = False
    pressure = 0
    for line in getevent.splitlines():
        added = re.match(r"add device \d+: (\S+)", line)
        if added:
            if path and max_x and max_y:
                break
            found_path = added.group(1)
            # (Only a real input event node is ever written to: the path comes
            # from the device and lands in emulator shell commands.)
            path = found_path if re.fullmatch(r"/dev/input/event\d+", found_path) else None
            max_x = max_y = 0
            slots = btn_touch = False
            pressure = 0
            continue
        if not path:
            continue
        axis = re.search(r"\b(0035|0036)\s*:.*\bmax (\d+)", line)
        if axis:
            if axis.group(1) == "0035":
                max_x = int(axis.group(2))
            else:
                max_y = int(axis.group(2))
        if re.search(r"\b002f\s*:", line):
            slots = True
        if re.search(r"\b014a\b", line):
            btn_touch = True
        most = re.search(r"\b003a\s*:.*\bmax (\d+)", line)
        if most:
            pressure = int(most.group(1))
    return (TouchScreen(path, max_x, max_y, event_size, slots, btn_touch, pressure)
            if path and max_x and max_y else None)


def _packer(touch: TouchScreen):
    fmt = "<qqHHi" if touch.event_size == 24 else "<iiHHi"

    def event(kind: int, code: int, value: int) -> bytes:
        return struct.pack(fmt, 0, 0, kind, code, value)

    return event


def _scaled(x: float, y: float, size: tuple[int, int], touch: TouchScreen) -> tuple[int, int]:
    w, h = size
    x, y = min(max(x, 0), w - 1), min(max(y, 0), h - 1)
    if touch.rotation == 1:  # the screen's x runs down the touchscreen, its y right to left
        return round((h - 1 - y) * touch.max_x / max(h - 1, 1)), round(x * touch.max_y / max(w - 1, 1))
    if touch.rotation == 3:
        return round(y * touch.max_x / max(h - 1, 1)), round((w - 1 - x) * touch.max_y / max(w - 1, 1))
    return round(x * touch.max_x / max(w - 1, 1)), round(y * touch.max_y / max(h - 1, 1))


def _rotation(dumpsys: str) -> int:
    """The display's rotation (0-3) from ``dumpsys window displays``."""
    found = re.search(r"mCurrentRotation=(?:ROTATION_)?(\d+)", dumpsys)
    if not found:
        return 1
    value = int(found.group(1))
    return value // 90 if value >= 90 else value


def tap_events(touch: TouchScreen) -> int:
    """How many events :func:`touch_events` writes per tap."""
    return (11 + (2 if touch.pressure else 0) if touch.slots else 6) + (2 if touch.btn_touch else 0)


def _position(event, touch: TouchScreen, x: int, y: int) -> bytes:
    """A finger's position. On a slots (protocol B) touchscreen each value
    goes twice, one off first: the kernel drops a value equal to the slot's
    last one, and Android 14 forgets the slot's position when a new touch
    starts, so a repeated value (both pinch fingers level) would be lost."""
    if not touch.slots:
        return event(EV_ABS, ABS_MT_POSITION_X, x) + event(EV_ABS, ABS_MT_POSITION_Y, y)

    def nudged(v: int, most: int) -> int:
        return v + 1 if v < most else v - 1

    data = (event(EV_ABS, ABS_MT_POSITION_X, nudged(x, touch.max_x)) + event(EV_ABS, ABS_MT_POSITION_X, x)
            + event(EV_ABS, ABS_MT_POSITION_Y, nudged(y, touch.max_y)) + event(EV_ABS, ABS_MT_POSITION_Y, y))
    if touch.pressure:
        # Android 14 counts a finger with no pressure as hovering, not
        # touching: a pinch's second finger was ignored and it panned.
        data += event(EV_ABS, ABS_MT_PRESSURE, nudged(1, touch.pressure)) + event(EV_ABS, ABS_MT_PRESSURE, 1)
    return data


def _gaps(pause: float | list[float], count: int) -> list[float]:
    """The pause after each of ``count`` taps (the last one's isn't waited)."""
    gaps = [float(pause)] * count if isinstance(pause, (int, float)) else [float(g) for g in pause][:count]
    gaps += [gaps[-1] if gaps else 0.0] * (count - len(gaps))
    if gaps:
        gaps[-1] = 0.0
    return gaps


def touch_events(points: list[tuple[int, int]], size: tuple[int, int], touch: TouchScreen) -> bytes:
    """One finger down-and-up per point, as raw ``input_event`` structs in
    the device's multitouch protocol, one fixed-size block per tap."""
    event = _packer(touch)
    sync, mt_sync = event(EV_SYN, SYN_REPORT, 0), event(EV_SYN, SYN_MT_REPORT, 0)
    data = bytearray()
    for i, (x, y) in enumerate(points):
        tx, ty = _scaled(x, y, size, touch)
        down = up = b""
        if touch.btn_touch:
            down, up = event(EV_KEY, BTN_TOUCH, 1), event(EV_KEY, BTN_TOUCH, 0)
        if touch.slots:
            data += event(EV_ABS, ABS_MT_SLOT, 0) + event(EV_ABS, ABS_MT_TRACKING_ID, i % 60000 + 1)
            data += _position(event, touch, tx, ty)
            data += down + sync  # finger down
            data += event(EV_ABS, ABS_MT_SLOT, 0) + event(EV_ABS, ABS_MT_TRACKING_ID, -1)
            data += up + sync  # finger up
            data += sync  # keeps the block the same size as protocol A's
        else:
            data += event(EV_ABS, ABS_MT_POSITION_X, tx) + event(EV_ABS, ABS_MT_POSITION_Y, ty)
            data += down + mt_sync + sync  # finger down
            data += up + mt_sync + sync  # finger up: a report with no fingers
    return bytes(data)


def pinch_events(center: tuple[int, int], start: int, end: int, steps: int, size: tuple[int, int],
                 touch: TouchScreen) -> tuple[bytes, bytes]:
    """Two fingers level with ``center``, ``start`` px either side of it,
    moving to ``end`` px (closer together zooms out). Kept level so neither
    finger starts on a button (a finger on Next makes the game see a
    one-finger drag, which pans instead). Returns the frames, each one
    fixed-size block, and the release that lifts both fingers."""
    event = _packer(touch)
    w, h = size
    cx, cy = center
    frames = bytearray()
    for i in range(steps + 1):
        d = start + (end - start) * i / steps
        for finger, sign in enumerate((-1, 1)):
            tx, ty = _scaled(cx + sign * d, cy, size, touch)
            if touch.slots:
                # The tracking id is set on every frame so each block stands
                # alone; repeating it for a finger already down is harmless.
                frames += event(EV_ABS, ABS_MT_SLOT, finger) + event(EV_ABS, ABS_MT_TRACKING_ID, 60001 + finger)
            frames += _position(event, touch, tx, ty)
            if not touch.slots:
                frames += event(EV_SYN, SYN_MT_REPORT, 0)
        if touch.btn_touch:
            frames += event(EV_KEY, BTN_TOUCH, 1)
        frames += event(EV_SYN, SYN_REPORT, 0)
    if touch.slots:
        release = b"".join(event(EV_ABS, ABS_MT_SLOT, f) + event(EV_ABS, ABS_MT_TRACKING_ID, -1) for f in (0, 1))
    else:
        release = event(EV_SYN, SYN_MT_REPORT, 0)
    if touch.btn_touch:
        release += event(EV_KEY, BTN_TOUCH, 0)
    release += event(EV_SYN, SYN_REPORT, 0)
    return bytes(frames), release


def drag_events(points: list[tuple[int, int]], size: tuple[int, int], touch: TouchScreen) -> tuple[bytes, bytes]:
    """One finger through ``points``: a frame per point, each one fixed-size
    block (the first puts the finger down), and the release that lifts it."""
    event = _packer(touch)
    frames = bytearray()
    for x, y in points:
        tx, ty = _scaled(x, y, size, touch)
        if touch.slots:
            # The tracking id on every frame, so each block stands alone (as the pinch's).
            frames += event(EV_ABS, ABS_MT_SLOT, 0) + event(EV_ABS, ABS_MT_TRACKING_ID, 60010)
        frames += _position(event, touch, tx, ty)
        if not touch.slots:
            frames += event(EV_SYN, SYN_MT_REPORT, 0)
        if touch.btn_touch:
            frames += event(EV_KEY, BTN_TOUCH, 1)
        frames += event(EV_SYN, SYN_REPORT, 0)
    if touch.slots:
        release = event(EV_ABS, ABS_MT_SLOT, 0) + event(EV_ABS, ABS_MT_TRACKING_ID, -1)
    else:
        release = event(EV_SYN, SYN_MT_REPORT, 0)
    if touch.btn_touch:
        release += event(EV_KEY, BTN_TOUCH, 0)
    release += event(EV_SYN, SYN_REPORT, 0)
    return bytes(frames), release


EV_SYN, EV_KEY, EV_ABS = 0, 1, 3
SYN_REPORT, SYN_MT_REPORT = 0, 2
ABS_MT_SLOT, ABS_MT_TRACKING_ID, ABS_MT_PRESSURE = 0x2F, 0x39, 0x3A
ABS_MT_POSITION_X, ABS_MT_POSITION_Y = 0x35, 0x36
BTN_TOUCH = 0x14A


def slot_tap_events(
    points: list[tuple[int, int]],
    size: tuple[int, int],
    touch: TouchScreen,
    *,
    slot: int = 1,
    tracking_base: int = 61000,
) -> bytes:
    """Protocol-B finger taps on an explicit multitouch ``slot`` (default 1, independent of slot 0)."""
    event = _packer(touch)
    sync, mt_sync = event(EV_SYN, SYN_REPORT, 0), event(EV_SYN, SYN_MT_REPORT, 0)
    data = bytearray()
    for i, (x, y) in enumerate(points):
        tx, ty = _scaled(x, y, size, touch)
        down = event(EV_KEY, BTN_TOUCH, 1) if touch.btn_touch else b""
        up = event(EV_KEY, BTN_TOUCH, 0) if touch.btn_touch else b""
        if touch.slots:
            data += event(EV_ABS, ABS_MT_SLOT, slot) + event(EV_ABS, ABS_MT_TRACKING_ID, tracking_base + (i % 1000))
            data += _position(event, touch, tx, ty)
            data += down + sync
            data += event(EV_ABS, ABS_MT_SLOT, slot) + event(EV_ABS, ABS_MT_TRACKING_ID, -1)
            data += up + sync
        else:
            data += event(EV_ABS, ABS_MT_POSITION_X, tx) + event(EV_ABS, ABS_MT_POSITION_Y, ty)
            data += down + mt_sync + sync + up + mt_sync + sync
    return bytes(data)


def multitouch_hold_and_tap_events(
    drag_points: list[tuple[int, int]],
    tap_point: tuple[int, int],
    size: tuple[int, int],
    touch: TouchScreen,
) -> tuple[bytes, bytes]:
    """Keep slot 0 sweeping ``drag_points`` while slot 1 fires a concurrent tap mid-drag."""
    event = _packer(touch)
    frames = bytearray()
    tap_idx = max(0, len(drag_points) // 2)
    for i, (x, y) in enumerate(drag_points):
        tx, ty = _scaled(x, y, size, touch)
        if touch.slots:
            frames += event(EV_ABS, ABS_MT_SLOT, 0) + event(EV_ABS, ABS_MT_TRACKING_ID, 60010)
        frames += _position(event, touch, tx, ty)
        if not touch.slots:
            frames += event(EV_SYN, SYN_MT_REPORT, 0)
        if touch.btn_touch:
            frames += event(EV_KEY, BTN_TOUCH, 1)
        frames += event(EV_SYN, SYN_REPORT, 0)
        if touch.slots and i == tap_idx:
            sx, sy = _scaled(tap_point[0], tap_point[1], size, touch)
            frames += event(EV_ABS, ABS_MT_SLOT, 1) + event(EV_ABS, ABS_MT_TRACKING_ID, 61001)
            frames += _position(event, touch, sx, sy)
            frames += event(EV_SYN, SYN_REPORT, 0)
            frames += event(EV_ABS, ABS_MT_SLOT, 1) + event(EV_ABS, ABS_MT_TRACKING_ID, -1)
            frames += event(EV_SYN, SYN_REPORT, 0)
    if touch.slots:
        release = event(EV_ABS, ABS_MT_SLOT, 0) + event(EV_ABS, ABS_MT_TRACKING_ID, -1)
    else:
        release = event(EV_SYN, SYN_MT_REPORT, 0)
    if touch.btn_touch:
        release += event(EV_KEY, BTN_TOUCH, 0)
    release += event(EV_SYN, SYN_REPORT, 0)
    return bytes(frames), release
