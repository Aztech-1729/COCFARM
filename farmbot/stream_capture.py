"""Low-latency Android H.264 stream reader (`screenrecord` / `scrcpy` -> `ffmpeg` raw BGR).

Provides ~20-35 ms fresh frames during active attacks when ``ffmpeg`` and Android
``screenrecord --output-format=h264`` are available, falling back seamlessly to
standard ADB ``screencap`` whenever the stream is inactive or stale.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
import time

import numpy as np

log = logging.getLogger(__name__)

MAX_RECORD_SECONDS = 170  # stay safely below Android screenrecord's 180s cap


STARTUP_GRACE_S = 4.0  # auto-close stream if Android MediaCodec buffers >4s without live frames


def find_ffmpeg() -> str | None:
    """Locate local ``ffmpeg`` binary on PATH or standard Windows install paths."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in (
        r"C:\ProgramData\chocolatey\bin\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe",
    ):
        if os.path.isfile(candidate):
            return candidate
    return None


def find_scrcpy() -> str | None:
    """Locate local ``scrcpy`` binary if installed for true 30-60fps video capture."""
    found = shutil.which("scrcpy")
    if found:
        return found
    for candidate in (
        r"C:\ProgramData\chocolatey\bin\scrcpy.exe",
        os.path.join(os.path.expanduser("~"), "scoop", "shims", "scrcpy.exe"),
    ):
        if os.path.isfile(candidate):
            return candidate
    return None


class H264StreamReader:
    """Background daemon pipeline reading BGR frames from `adb screenrecord` -> `ffmpeg`."""

    def __init__(
        self,
        adb_path: str,
        server_args: list[str],
        serial: str,
        size: tuple[int, int],
        *,
        ffmpeg_path: str | None = None,
        bit_rate: int = 4_000_000,
    ) -> None:
        self.adb_path = adb_path
        self.server_args = list(server_args)
        self.serial = serial
        self.width, self.height = int(size[0]), int(size[1])
        self.ffmpeg_path = ffmpeg_path or find_ffmpeg()
        self.scrcpy_path = find_scrcpy()
        self.bit_rate = bit_rate

        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_at: float = 0.0
        self._frames_ok: int = 0
        self._started_at: float = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._procs: list[subprocess.Popen] = []

    @property
    def available(self) -> bool:
        return bool(self.ffmpeg_path and self.width > 0 and self.height > 0)

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive() and not self._stop.is_set())

    def start(self) -> bool:
        """Start background streaming thread if ``ffmpeg`` is present. Non-blocking."""
        if not self.available:
            return False
        if self.running:
            return True
        self._stop.clear()
        self._started_at = time.monotonic()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"h264-stream-{self.serial}",
            daemon=True,
        )
        self._thread.start()
        return True

    def latest(self, max_age: float = 0.25) -> np.ndarray | None:
        """Return latest BGR frame if captured within ``max_age`` seconds, else ``None``."""
        with self._lock:
            if self._frame is None:
                return None
            if time.monotonic() - self._frame_at > max_age:
                return None
            return self._frame.copy()

    def stats(self) -> dict[str, object]:
        with self._lock:
            elapsed = max(time.monotonic() - self._started_at, 1e-3) if self._started_at else 0.0
            fps = round(self._frames_ok / elapsed, 1) if elapsed and self._frames_ok else 0.0
            age_ms = round((time.monotonic() - self._frame_at) * 1000.0, 1) if self._frame_at else None
            return {
                "active": self.running,
                "frames": self._frames_ok,
                "fps": fps,
                "last_age_ms": age_ms,
                "resolution": [self.width, self.height],
            }

    def close(self) -> None:
        """Terminate child `adb` & `ffmpeg` processes cleanly."""
        self._stop.set()
        self._kill_procs()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def _kill_procs(self) -> None:
        with self._lock:
            procs = list(self._procs)
            self._procs.clear()
        for proc in procs:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
            except OSError:
                pass

    def _run_loop(self) -> None:
        frame_bytes = self.width * self.height * 3
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        while not self._stop.is_set():
            src_proc: subprocess.Popen | None = None
            ff_proc: subprocess.Popen | None = None
            try:
                if self.scrcpy_path:
                    src_cmd = [
                        str(self.scrcpy_path),
                        "--serial",
                        self.serial,
                        "--no-window",
                        "--no-audio",
                        "--video-bit-rate",
                        str(self.bit_rate),
                        "--record=-",
                        "--record-format=mkv",
                    ]
                    in_fmt = "matroska"
                else:
                    src_cmd = [
                        self.adb_path,
                        *self.server_args,
                        "-s",
                        self.serial,
                        "exec-out",
                        "screenrecord",
                        "--output-format=h264",
                        "--bit-rate",
                        str(self.bit_rate),
                        "--time-limit",
                        str(MAX_RECORD_SECONDS),
                        "-",
                    ]
                    in_fmt = "h264"

                src_proc = subprocess.Popen(
                    src_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    bufsize=0,
                    creationflags=flags,
                )
                ff_cmd = [
                    str(self.ffmpeg_path),
                    "-loglevel",
                    "error",
                    "-probesize",
                    "32768",
                    "-analyzeduration",
                    "100000",
                    "-fflags",
                    "nobuffer",
                    "-flags",
                    "low_delay",
                    "-f",
                    in_fmt,
                    "-i",
                    "pipe:0",
                    "-vf",
                    f"scale={self.width}:{self.height}",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "pipe:1",
                ]
                ff_proc = subprocess.Popen(
                    ff_cmd,
                    stdin=src_proc.stdout,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    bufsize=0,
                    creationflags=flags,
                )
                if src_proc.stdout is not None:
                    src_proc.stdout.close()
                with self._lock:
                    self._procs = [src_proc, ff_proc]

                stdout = ff_proc.stdout
                if stdout is None:
                    break
                # Wait briefly for first frame; if Android MediaCodec stalls (>4s), fall back to screencap cleanly.
                if self._frames_ok == 0:
                    deadline = time.monotonic() + STARTUP_GRACE_S

                    def _watchdog(stop_at: float = deadline) -> None:
                        while time.monotonic() < stop_at and not self._stop.is_set():
                            if self._frames_ok > 0:
                                return
                            time.sleep(0.2)
                        if self._frames_ok == 0 and not self._stop.is_set():
                            self._stop.set()
                            self._kill_procs()

                    threading.Thread(target=_watchdog, daemon=True).start()

                while not self._stop.is_set():
                    chunks = []
                    got = 0
                    while got < frame_bytes and not self._stop.is_set():
                        part = stdout.read(frame_bytes - got)
                        if not part:
                            break
                        chunks.append(part)
                        got += len(part)
                    if got != frame_bytes:
                        break
                    raw = b"".join(chunks) if len(chunks) > 1 else chunks[0]
                    arr = np.frombuffer(raw, np.uint8).reshape((self.height, self.width, 3)).copy()
                    with self._lock:
                        self._frame = arr
                        self._frame_at = time.monotonic()
                        self._frames_ok += 1
            except Exception as exc:
                log.debug("H264 stream cycle ended: %s", exc)
            finally:
                self._kill_procs()
            if self._frames_ok == 0:
                break
            if not self._stop.is_set():
                time.sleep(0.25)
