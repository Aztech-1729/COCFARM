"""Android device access over the stock ``adb`` command-line tool.

Everything goes through plain, documented ADB/shell commands
(``screencap``, ``input tap``, ``input swipe``, ``am``), so any emulator
that exposes ADB (BlueStacks 5, LDPlayer, MEmu, Nox, a real phone) works.
"""

from __future__ import annotations

import contextlib
import logging
import ntpath
import os
import subprocess
import tempfile
import threading
import time
from dataclasses import replace
from collections.abc import Callable

import cv2
import numpy as np

# The Device interface and the device errors live in farmbot/platform/base.py;
# imported here too, so `from farmbot.device import DeviceError` keeps working.
from farmbot.platform.base import Device, DeviceError, GameNotInstalled, GaveUp, NoAnswer  # noqa: F401
# Screencap decoding and touch-event encoding live in farmbot/touch.py;
# imported here for AdbDevice, and so old imports from farmbot.device keep working.
from farmbot.touch import (ABS_MT_POSITION_X, ABS_MT_POSITION_Y, ABS_MT_PRESSURE,  # noqa: F401
                           ABS_MT_SLOT, ABS_MT_TRACKING_ID, BTN_TOUCH, EV_ABS, EV_KEY, EV_SYN,
                           RAW_FORMATS, SYN_MT_REPORT, SYN_REPORT, TouchScreen, _gaps, _packer,
                           _position, _rotation, _scaled, decode_raw, drag_events, parse_touchscreen,
                           pinch_events, tap_events, touch_events)
# The adb server's socket protocol lives in farmbot/adb_server.py; imported here for AdbDevice.
from farmbot.adb_server import (SERVER_TIMEOUT, SYNC_CHUNK, _NoServer, _read_exact,  # noqa: F401
                                _request, _server_call, _server_features, _server_push)

log = logging.getLogger(__name__)

Runner = Callable[[list[str]], bytes]

REFOCUS_AWAY = 1.5  # s the game is left in the background by refocus_app


# On Windows, stop each adb call from flashing a console window when farmbot
# runs without one (farmbot.exe, pythonw).
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Windows' own commands (netstat, tasklist, taskkill, PowerShell) print in the
# console's code page (cp850 on a French Windows), not in the cp1252 Python
# reads them with: "tat" ("État") stopped COCFARM there.
CONSOLE_TEXT = {"encoding": "oem" if os.name == "nt" else "utf-8", "errors": "replace"}


def _run(cmd: list[str]) -> bytes:
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=30, check=False, creationflags=NO_WINDOW)
    except FileNotFoundError as exc:
        raise DeviceError(f"adb not found: {cmd[0]!r}. Install Android platform-tools.") from exc
    except subprocess.TimeoutExpired as exc:
        raise DeviceError(f"adb timed out: {' '.join(cmd)}") from exc
    if result.returncode != 0:
        raise DeviceError(f"adb failed ({result.returncode}): {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


# COCFARM's own adb server, away from the usual 5037: every emulator ships
# its own adb, and an adb of another version finding the shared server
# restarts it, dropping every connection ("device 'emulator-5554' not
# found"). On its own port, no other adb ever talks to COCFARM's server.
SERVER_PORT = 15037
_announced: set[str] = set()  # the serials "Using device" was logged for
_ports: dict[str, int] = {}
_ports_lock = threading.Lock()


def switch_off_ad_apps(device: Device, packages: tuple[str, ...], emulator: str) -> None:
    """Switch off the emulator's own apps that put ads over the game (each
    emulator's store). Done on every connect: the emulator's updates and new
    instances bring them back, and Android saves the change a few seconds
    late, so one made just before the emulator closed is lost. Never stops
    the bot: an app it can't switch off is only logged."""
    try:
        off = set(device.shell("pm", "list", "packages", "-d").split())
    except DeviceError as exc:
        log.info("Couldn't list %s's switched-off apps: %s", emulator, exc, extra={"file_only": True})
        return
    for package in packages:
        if f"package:{package}" in off:
            continue
        try:
            out = device.shell("pm", "disable-user", "--user", "0", package)
        except DeviceError as exc:
            out = str(exc)
        if "disabled" in out:
            log.info("Switched off %s's %s, which puts ads over the game", emulator, package)
        else:
            log.info("Couldn't switch off %s's %s: %s", emulator, package, out.strip() or "no answer",
                     extra={"file_only": True})


def server_port_for(adb_path: str) -> int:
    """COCFARM's adb server for this adb: 15037 for the first, the next port
    for each other one (farms on two emulators run two adbs of their own
    versions, which mustn't share a server either)."""
    if not SERVER_PORT:  # the usual shared server
        return 0
    key = os.path.normcase(os.path.abspath(adb_path)) if os.path.dirname(adb_path) else adb_path.lower()
    if ntpath.splitdrive(adb_path)[0]:
        key = ntpath.normcase(ntpath.normpath(adb_path))
    with _ports_lock:
        if key not in _ports:
            _ports[key] = SERVER_PORT + len(_ports)
        return _ports[key]

TAPS_FILE = "/data/local/tmp/farmbot_taps"
PINCH_FILE = "/data/local/tmp/farmbot_pinch"
DROPPED = (
    "not found",
    "offline",
    "closed",
    "timed out",
    "connection refused",
    "actively refused",
    "cannot connect",
    "reset by peer",
    "broken pipe",
)  # adb errors when the link wedged or dropped (reconnect, retry)
DRAG_FILE = "/data/local/tmp/farmbot_drag"
RELEASE_FILE = "/data/local/tmp/farmbot_release"
PINCH_STEPS = 12
INPUT_TAPS_PER_SHELL = 40  # keeps the fallback command short enough for old adb
TOUCH_LOOK_AGAIN = 30.0  # s after a touchscreen look that failed (a DeviceError) before the next


class _UploadFailed(DeviceError):
    """The payload has not been executed, so fallback is safe."""


class AdbDevice:
    """A device reachable as ``serial`` (e.g. ``127.0.0.1:5555``)."""

    def __init__(self, serial: str, adb_path: str = "adb", runner: Runner = _run,
                 server_port: int | None = None):
        self.serial = serial
        self.adb_path = adb_path
        server_port = server_port_for(adb_path) if server_port is None else server_port  # 0: the usual shared one
        self._server = ["-P", str(server_port)] if server_port else []
        self._run = runner
        self._raw_screencap = True  # until the device sends something we can't decode
        self._touch: TouchScreen | bool | None = None  # None: not looked for yet; False: none usable
        self._touch_look_at = 0.0  # (monotonic) not before then: a look that failed waits TOUCH_LOOK_AGAIN
        # Tap bursts are written to the touchscreen. Switched off when they don't reach the game; pinches
        # and curved swipes still are (a battle left zoomed in refuses every tap, and needs its pinch).
        self._fast_taps = True
        self._dd = True  # dd works in the shell (Android 14's toybox has none: tail and head stand in)
        self._size: tuple[int, int] | None = None  # screen size, from the last screenshot
        # Shell commands and screenshots go straight to the adb server over
        # its socket: starting adb.exe for each costs ~0.5 s on Windows, more
        # than most commands take. Not with a runner standing in for adb (tests).
        self._port = server_port or 5037
        self._direct = runner is _run
        self._shell_v2: bool | None = None  # the device's adbd has shell v2 (exit codes); old Android hasn't
        self._stream = None  # optional low-latency H264StreamReader started during battles

    def _restart_adb_server(self) -> None:
        """Reset a wedged private ADB server before making a final reconnect."""
        import os
        import subprocess

        self.stop_stream()

        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        for verb in ("kill-server", "start-server"):
            try:
                subprocess.run(
                    [self.adb_path, *self._server, verb],
                    capture_output=True,
                    timeout=10,
                    creationflags=flags,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                pass
            time.sleep(0.5 if verb == "kill-server" else 1.0)

    def _adb(self, *args: str, retry: bool = True) -> bytes:
        command = [self.adb_path, *self._server, "-s", self.serial, *args]
        try:
            return self._call(command, args)
        except DeviceError as exc:
            # The connection dropped (the emulator restarting its network, or an
            # adb server started afresh still finding it): reconnect once and retry.
            # Not for taps and typing (retry=False): a tap whose reply was lost
            # may already have landed, and replaying the burst would cast
            # spells and donate units twice. Those fail the round instead.
            if not retry or not any(s in str(exc) for s in DROPPED):
                raise
            log.info("Lost the connection to %s; reconnecting", self.serial)
            time.sleep(1 if ":" in self.serial else 3)  # an emulator-NNNN serial is found again by itself
            try:
                self.connect(afresh=("offline" in str(exc) or "timed out" in str(exc)))
                return self._call(command, args)
            except DeviceError as exc2:
                if not any(s in str(exc2) for s in DROPPED):
                    raise
                log.warning("ADB still unresponsive (%s); restarting local ADB server", exc2)
                self._restart_adb_server()
                self.connect(afresh=True)
                return self._call(command, args)

    def _call(self, command: list[str], args: tuple[str, ...]) -> bytes:
        if self._direct and args and args[0] in ("shell", "exec-out"):
            try:
                return self._via_server(args)
            except _NoServer:  # adb.exe starts the server; the next call finds it
                log.debug("No adb server listening: %s through adb.exe", args[0])
        return self._run(command)

    def _via_server(self, args: tuple[str, ...]) -> bytes:
        """``adb shell``/``adb exec-out`` spoken straight to the adb server."""
        line = " ".join(args[1:])
        if args[0] == "exec-out":
            return _server_call(self._port, self.serial, "exec:" + line)
        if self._shell_v2 is None:
            self._shell_v2 = "shell_v2" in _server_features(self._port, self.serial)
            if not self._shell_v2:
                log.info("%s has no shell v2; using the plain shell", self.serial, extra={"file_only": True})
        if self._shell_v2:
            return _server_call(self._port, self.serial, "shell,v2,raw:" + line, v2=True)
        return _server_call(self._port, self.serial, "shell:" + line)

    def shell(self, *args: str, retry: bool = True) -> str:
        """``adb shell`` with ``args``: its output, as text."""
        reply = self._adb("shell", *args, retry=retry)
        if not retry and getattr(self, "_stream", None) is not None:
            self._stream.discard()  # taps, bursts, holds and swipes
        return reply.decode(errors="replace")

    def connect(self, afresh: bool = False) -> None:
        """``adb connect`` for TCP serials; a no-op for USB serials. With
        ``afresh``, the old connection is dropped first: one adb thinks is
        offline stays so ("already connected") until it's disconnected."""
        if afresh:
            self.stop_stream()
        if ":" in self.serial:
            if afresh:
                with contextlib.suppress(DeviceError):
                    self._run([self.adb_path, *self._server, "disconnect", self.serial])
            out = self._run([self.adb_path, *self._server, "connect", self.serial]).decode(errors="replace")
            if "connected" not in out:
                raise DeviceError(f"could not connect to {self.serial}: {out.strip()}")
        if self.serial not in _announced:  # not again on every try while an emulator starts
            _announced.add(self.serial)
            log.info("Using device %s", self.serial)

    def screenshot(self) -> np.ndarray:
        """The screen as a BGR image: live H264 stream when fresh, raw ``screencap``, else PNG."""
        if self._stream is not None:
            frame = self._stream.latest(wait=0.04)
            if frame is not None:
                self.frame_at = getattr(self._stream, "delivered_at", time.monotonic())
                self._size = (frame.shape[1], frame.shape[0])
                return frame
        # Charge the ADB round trip to the frame budget. A stalled stream
        # can recover during screencap, in which case prefer its newer frame.
        started = time.monotonic()
        image = self._screencap()
        self.frame_at = started
        if self._stream is not None:
            frame = self._stream.latest(wait=0.)
            if frame is not None and self._stream.delivered_at > started:
                image = frame
                self.frame_at = self._stream.delivered_at
        self._size = (image.shape[1], image.shape[0])
        return image

    def start_stream(self) -> bool:
        """Start background H.264 capture with PyAV or FFmpeg when available."""
        if not self._direct or os.environ.get("COCFARM_DISABLE_STREAM", "").strip() in ("1", "true", "yes"):
            return False
        if self._stream is not None:
            if self._stream.running:
                return True
            self.stop_stream()
        if not self._size:
            self.screenshot()
        if not self._size:
            return False
        from farmbot.stream_capture import H264StreamReader

        reader = H264StreamReader(self.adb_path, self._server, self.serial, self._size)
        if not reader.start():
            return False
        self._stream = reader
        return True

    def stop_stream(self) -> None:
        """Stop any running H.264 frame stream cleanly."""
        stream = getattr(self, "_stream", None)
        if stream is not None:
            try:
                stream.close()
            finally:
                self._stream = None

    def stream_stats(self) -> dict[str, object] | None:
        return self._stream.stats() if self._stream is not None else None

    def _screencap(self) -> np.ndarray:
        if self._raw_screencap:
            raw = self._adb("exec-out", "screencap")
            image = decode_raw(raw)
            if image is not None:
                return image
            if len(raw) < 12:
                time.sleep(0.3)
                image = decode_raw(self._adb("exec-out", "screencap"))
                if image is not None:
                    return image
            log.info("Raw screenshots not understood; using PNG")
            self._raw_screencap = False
        for attempt in range(2):
            png = self._adb("exec-out", "screencap", "-p")
            image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR) if png else None
            if image is not None:
                return image
            if attempt == 0:
                log.warning("Screencap returned empty/corrupt PNG; retrying once")
                time.sleep(0.3)
        raise DeviceError("screencap returned no decodable image")

    def tap_slot(self, x: int, y: int, *, slot: int = 1) -> None:
        """Fast protocol-B tap on an independent multitouch ``slot`` (falls back to ``tap``)."""
        touch = self._touchscreen() if self._fast_taps else None
        if touch and touch.slots and self._size:
            try:
                from farmbot.touch import slot_tap_events

                data = slot_tap_events([(int(x), int(y))], self._size, touch, slot=slot)
                self.push_bytes(data, TAPS_FILE)
            except DeviceError:
                pass
            else:
                self.shell(f"cat {TAPS_FILE} > {touch.path}", retry=False)
                return
        self.tap(x, y)

    def tap(self, x: int, y: int) -> None:
        """One tap, with ``input tap`` (never replayed after a dropped reply)."""
        self.shell("input", "tap", str(int(x)), str(int(y)), retry=False)

    def tap_once(self, x: int, y: int) -> None:
        """Send one payment tap without reconnecting and retrying it."""
        args = ("shell", "input", "tap", str(int(x)), str(int(y)))
        self._call([self.adb_path, *self._server, "-s", self.serial, *args], args)

    def press(self, x: int, y: int, hold_ms: int) -> None:
        """A tap held down ``hold_ms`` (a swipe that doesn't move: every
        Android has it, and the game takes it as a tap)."""
        x, y = str(int(x)), str(int(y))
        self.shell("input", "swipe", x, y, x, y, str(int(hold_ms)), retry=False)

    def drag(self, points: list[tuple[int, int]], duration_ms: int) -> bool:
        """One finger down on the first point, through the others, and up
        on the last, over about ``duration_ms`` (a swipe that needn't be
        straight). Written to the touchscreen; False where it can't be (the
        caller swipes plainly instead)."""
        touch = self._touchscreen()
        if not touch or len(points) < 2:
            return False
        if not self._size:
            self.screenshot()
        try:
            frames, release = drag_events(points, self._size, touch)
            block = len(frames) // len(points)
            self.push_bytes(frames, DRAG_FILE)
            self.push_bytes(release, RELEASE_FILE)
            # Writing a frame takes ~50 ms of its own: only a longer step needs a sleep.
            gap = duration_ms / 1000 / (len(points) - 1) - 0.05
            sleep = f"sleep {gap:.2f}; " if gap >= 0.02 else ""
            self.shell(f"i=0; while [ $i -lt {len(points)} ]; do "
                       f"{self._write_block(DRAG_FILE, touch.path, block)}; {sleep}i=$((i+1)); done; "
                       f"cat {RELEASE_FILE} > {touch.path}", retry=False)
        except DeviceError as exc:
            log.info("Writing a swipe to the touchscreen failed (%s); swiping plainly", exc)
            return False
        return True

    def _touchscreen(self) -> TouchScreen | None:
        if self._touch is None and time.monotonic() >= self._touch_look_at:
            try:
                abi = self.shell("getprop", "ro.product.cpu.abi")
                found = parse_touchscreen(self.shell("getevent", "-p"), 24 if "64" in abi else 16)
                if found:
                    self._dd = "no such tool" not in self.shell("echo | dd of=/dev/null 2>&1; true").lower()
                    if not self._size:
                        self.screenshot()
                    w, h = self._size
                    if (found.max_x > found.max_y) != (w > h) and found.max_x != found.max_y:
                        found = replace(found, rotation=_rotation(self.shell("dumpsys", "window", "displays")))
            except DeviceError as exc:
                # (the emulator still starting, one call dropped: looked for
                # again later, not taken as "none" for the rest of the session)
                log.info("Couldn't look for the touchscreen (%s); again in %ds", exc, TOUCH_LOOK_AGAIN,
                         extra={"file_only": True})
                self._touch_look_at = time.monotonic() + TOUCH_LOOK_AGAIN
                return None
            log.info("Touchscreen: %s%s", found, "" if self._dd else " (no dd: writing with tail and head)",
                     extra={"file_only": True})
            self._touch = found or False
        return self._touch or None

    def stop_fast_taps(self) -> bool:
        """Tap with ``input tap`` from now on, for when taps written to the
        touchscreen don't reach the game. False if it already did."""
        if not self._fast_taps or not self._touch:
            self._fast_taps = False
            return False
        log.warning("Taps written to the touchscreen (%s) are not reaching the game; using input tap",
                    self._touch.path)
        self._fast_taps = False
        return True

    def tap_many(self, points: list[tuple[int, int]], pause: float | list[float] = 0.0) -> None:
        """Tap every point quickly, ``pause`` seconds apart at most (a list:
        the pause after each tap, one per point, so a burst needn't keep
        one even beat).

        Taps are written straight into the touchscreen device (as
        ClashFarmer does): one file pushed and played back in one shell
        call, about 50 ms a tap, against 100-150 ms for each ``input tap``.
        Falls back to chained ``input tap`` commands.
        """
        points = [(int(x), int(y)) for x, y in points]
        if not points:
            return
        touch = self._touchscreen() if self._fast_taps else None
        if touch and self._size:
            try:
                self._write_taps(points, touch, pause)
                return
            except _UploadFailed as exc:
                # A dropped connection (30 Nov: once, in a battle's first wave) is passing: this burst
                # goes by input tap, the next is written again. Until then every later deploy of the
                # session went by input tap, three times slower.
                passing = any(s in str(exc) for s in DROPPED)
                log.info("Writing taps to the touchscreen failed (%s); using input tap%s", exc,
                         " for these taps" if passing else "")
                if not passing:
                    self._fast_taps = False
        gaps = _gaps(pause, len(points))
        for i in range(0, len(points), INPUT_TAPS_PER_SHELL):
            chunk = range(i, min(i + INPUT_TAPS_PER_SHELL, len(points)))
            self.shell("".join(f"input tap {points[j][0]} {points[j][1]}"
                               + (f"; sleep {gaps[j]:.2f}; " if gaps[j] >= 0.02 else "; ") for j in chunk).rstrip("; "),
                       retry=False)

    def zoom_out(self, times: int = 2) -> bool:
        """Pinch the view all the way out (the game remembers its zoom, and
        a zoomed-in battle hides the edges troops are dropped on). False if
        the touchscreen can't be written to."""
        touch = self._touchscreen()
        if not touch:
            return False
        if not self._size:
            self.screenshot()
        w, h = self._size
        # The fingers stop well apart: closing them on one spot reads as a tap
        # and selects whatever building is there.
        frames, release = pinch_events((w // 2, round(h * 0.45)), w // 3, w // 8, PINCH_STEPS, (w, h), touch)
        block = len(frames) // (PINCH_STEPS + 1)
        for name, data in ((PINCH_FILE, frames), (RELEASE_FILE, release)):
            self.push_bytes(data, name)
        play = (f"i=0; while [ $i -le {PINCH_STEPS} ]; do {self._write_block(PINCH_FILE, touch.path, block)}; "
                f"sleep 0.02; i=$((i+1)); done; "
                f"cat {RELEASE_FILE} > {touch.path}; sleep 0.3")
        self.shell("; ".join([play] * times))
        return True

    def _write_taps(self, points: list[tuple[int, int]], touch: TouchScreen, pause: float | list[float]) -> None:
        data = touch_events(points, self._size, touch)
        block = tap_events(touch) * touch.event_size
        try:
            self.push_bytes(data, TAPS_FILE)
        except DeviceError as exc:
            raise _UploadFailed(str(exc)) from exc
        if not isinstance(pause, (int, float)):
            # A pause of its own after each tap: the taps written one by one.
            # Starting dd takes ~50 ms already, so only longer pauses need a sleep.
            steps = []
            for i, gap in enumerate(_gaps(pause, len(points))):
                sleep = f"; sleep {gap - 0.05:.2f}" if gap - 0.05 >= 0.02 else ""
                steps.append(f"i={i}; {self._write_block(TAPS_FILE, touch.path, block)}{sleep}")
            self.shell("; ".join(steps), retry=False)
            return
        # Starting dd takes ~50 ms already, so only longer pauses need a sleep.
        sleep = f"sleep {pause - 0.05:.2f}; " if pause - 0.05 >= 0.02 else ""
        self.shell(f"i=0; while [ $i -lt {len(points)} ]; do "
                   f"{self._write_block(TAPS_FILE, touch.path, block)}; "
                   f"{sleep}i=$((i+1)); done", retry=False)

    def push_bytes(self, data: bytes, remote: str) -> None:
        """Put ``data`` in the file ``remote`` on the device: straight to the
        adb server when it's there (~30 ms), else with ``adb push``."""
        if self._direct:
            try:
                self._push_direct(data, remote)
                return
            except _NoServer:
                log.debug("No adb server listening: pushing %s with adb push", remote)
        with tempfile.NamedTemporaryFile(prefix="farmbot_push", delete=False) as fh:
            fh.write(data)
        try:
            self._adb("push", fh.name, remote)
        finally:
            os.unlink(fh.name)

    def _push_direct(self, data: bytes, remote: str) -> None:
        try:
            _server_push(self._port, self.serial, data, remote)
        except DeviceError as exc:
            if not any(s in str(exc) for s in DROPPED):
                raise
            log.info("Lost the connection to %s; reconnecting", self.serial)
            time.sleep(1 if ":" in self.serial else 3)
            try:
                self.connect(afresh=("offline" in str(exc) or "timed out" in str(exc)))
                _server_push(self._port, self.serial, data, remote)
            except DeviceError as exc2:
                if not any(s in str(exc2) for s in DROPPED):
                    raise
                log.warning("ADB push unresponsive (%s); restarting local ADB server", exc2)
                self._restart_adb_server()
                self.connect(afresh=True)
                _server_push(self._port, self.serial, data, remote)

    def _write_block(self, source: str, device: str, block: int) -> str:
        """Shell to copy block number ``$i`` of ``source`` into ``device``,
        in one write (the input device takes whole events only)."""
        if self._dd:
            return f"dd if={source} of={device} bs={block} skip=$i count=1 2>/dev/null"
        return f"tail -c +$((i*{block}+1)) {source} | head -c {block} > {device}"

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        """A straight swipe, with ``input swipe`` (never replayed)."""
        self.shell("input", "swipe", *(str(int(v)) for v in (x1, y1, x2, y2, duration_ms)), retry=False)

    def type_text(self, text: str) -> None:
        """Type into the focused field (``input text`` needs spaces as %s)."""
        safe = "".join(c for c in text if c.isalnum() or c in " .,!?-")
        self.shell("input", "text", safe.replace(" ", "%s"), retry=False)

    def start_app(self, package: str) -> None:
        """Opens ``package`` by its launcher activity. Raises :class:`GameNotInstalled` if
        it isn't installed."""
        # `am start` on the launcher activity: LDPlayer's Android has no
        # `monkey`. Android 6 and older can't resolve it, so fall back there.
        try:
            out = self.shell("cmd", "package", "resolve-activity", "--brief",
                             "-c", "android.intent.category.LAUNCHER", package)
        except DeviceError:
            out = ""
        activity = next((line.strip() for line in reversed(out.splitlines())
                         if line.strip().startswith(package + "/")), None)
        if activity:
            self.shell("am", "start", "-n", activity)
            return
        try:  # no launcher found: is the game there at all? (monkey only fails with a stack trace)
            # (pm list, as Setup's check: pm path exits 1 for a missing app on Android 10 and newer)
            installed = f"package:{package}" in self.shell("pm", "list", "packages", package).split()
        except DeviceError:
            installed = True  # can't tell: let monkey try
        if not installed:
            raise GameNotInstalled(package, self.serial)
        self.shell("monkey", "-p", package, "-c", "android.intent.category.LAUNCHER", "1")

    def stop_app(self, package: str) -> None:
        """``am force-stop`` on ``package``."""
        self.stop_stream()
        self.shell("am", "force-stop", package)

    def refocus_app(self, package: str) -> bool:
        """Put the game in the background (Android's home button) and bring
        it straight back, without closing it: the game drops whatever touch it
        thought was still held (after some battles it stops taking a second
        finger, and pinches only drag the map). A few seconds, against ~30 for
        reopening it."""
        self.shell("input", "keyevent", "3")
        time.sleep(REFOCUS_AWAY)
        self.start_app(package)
        return True

    def back(self) -> None:
        """Android's back button: closes the game's open window."""
        self.shell("input", "keyevent", "4")

    def foreground_package(self) -> str:
        """The focused app's package, from ``dumpsys window`` ("" if none shows)."""
        out = self.shell("dumpsys", "window")
        for line in out.splitlines():
            if "mCurrentFocus" in line or "mFocusedApp" in line:
                for token in line.replace("}", " ").split():
                    if "/" in token:
                        # (an app's own panel shows as "Panel:<package>/...": the game's Switch ID
                        # list is one; a package name has no colon)
                        return token.split("/")[0].rsplit(":", 1)[-1]
        return ""

    def screen_size(self) -> tuple[int, int]:
        """(width, height) in pixels, from ``wm size`` (the override, when one is set)."""
        out = self.shell("wm", "size")
        size = out.strip().rsplit(" ", 1)[-1]
        w, h = size.split("x")
        return int(w), int(h)
