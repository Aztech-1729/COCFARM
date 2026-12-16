"""Latest-frame Android capture with scrcpy, screenrecord and screenshot fallback."""

from __future__ import annotations

import importlib.util
import logging
import os
import random
import re
import shutil
import socket
import subprocess
import threading
import time

import cv2
import numpy as np

from farmbot.imagefile import configure_opencv

configure_opencv()

log = logging.getLogger(__name__)

MAX_RECORD_SECONDS = 170  # stay safely below Android screenrecord's 180s cap
SCRCPY_MAX_FPS = 30
STARTUP_GRACE_S = 6.0
STALL_GRACE_S = 3.0
CHUNK_BYTES = 64 * 1024


def _has_pyav() -> bool:
    return importlib.util.find_spec("av") is not None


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
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "scrcpy", "scrcpy.exe"),
        r"C:\ProgramData\chocolatey\bin\scrcpy.exe",
        os.path.join(os.path.expanduser("~"), "scoop", "shims", "scrcpy.exe"),
    ):
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def _scrcpy_server_info(scrcpy_path: str | None) -> tuple[str, str] | None:
    """Return ``(server_jar_path, version)`` if ``scrcpy-server`` sits beside ``scrcpy``."""
    if not scrcpy_path:
        return None
    jar = os.path.join(os.path.dirname(scrcpy_path), "scrcpy-server")
    if not os.path.isfile(jar):
        return None
    ver = "5.1"
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        out = subprocess.check_output(
            [scrcpy_path, "--version"], stderr=subprocess.STDOUT, timeout=5, creationflags=flags
        )
        m = re.search(rb"scrcpy\s+([\d.]+)", out)
        if m:
            ver = m.group(1).decode("ascii", errors="ignore")
    except (OSError, subprocess.SubprocessError):
        pass
    return jar, ver


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class H264StreamReader:
    """Background daemon pipeline decoding live Android video frames into BGR NumPy arrays."""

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
        self._ready = threading.Condition(self._lock)
        self._frame: np.ndarray | None = None
        self._frame_at: float = 0.0
        self._frames_ok: int = 0
        self._delivered = 0
        self._stalls = 0
        self._started_at: float = 0.0
        self._backend: str = "inactive"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._procs: list[subprocess.Popen] = []

    @property
    def available(self) -> bool:
        # Never run scrcpy --version on the input thread.
        return bool((self.ffmpeg_path or _has_pyav()) and self.width > 0 and self.height > 0)

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive() and not self._stop.is_set())

    def start(self) -> bool:
        """Start background streaming if PyAV or FFmpeg is available."""
        if not self.available:
            return False
        if self._thread and self._thread.is_alive():
            if not self._stop.is_set():
                return True
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                return False
        self._stop.clear()
        with self._lock:
            self._frame = None
            self._frame_at = 0.0
            self._frames_ok = self._delivered = self._stalls = 0
            self._backend = "starting"
        self._started_at = time.monotonic()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"h264-stream-{self.serial}",
            daemon=True,
        )
        self._thread.start()
        return True

    def latest(self, max_age: float = 0.15, *, wait: float = 0.0) -> np.ndarray | None:
        """Deliver each decoded frame at most once. Never queue stale frames."""
        with self._ready:
            # A rapid second read can beat the next video frame. Give an
            # active stream one frame period before falling back to ADB.
            if (wait > 0 and self.running and self._delivered == self._frames_ok
                    and self._frame is not None and time.monotonic() - self._frame_at <= max_age):
                self._ready.wait(timeout=min(wait, max_age))
            if self._stop.is_set() or self._frame is None or self._delivered == self._frames_ok:
                return None
            if time.monotonic() - self._frame_at > max_age:
                return None
            frame = self._frame
            self._delivered = self._frames_ok
            self.delivered_at = self._frame_at
        return frame.copy()

    def discard(self) -> None:
        """A tap or a fresh screenshot supersedes the last decoded frame."""
        with self._lock:
            self._delivered = self._frames_ok

    def stats(self) -> dict[str, object]:
        with self._lock:
            elapsed = max(time.monotonic() - self._started_at, 1e-3) if self._started_at else 0.0
            fps = round(self._frames_ok / elapsed, 1) if elapsed and self._frames_ok else 0.0
            age_ms = round((time.monotonic() - self._frame_at) * 1000.0, 1) if self._frame_at else None
            return {
                "active": self.running,
                "backend": self._backend,
                "frames": self._frames_ok,
                "stalls": self._stalls,
                "fps": fps,
                "last_age_ms": age_ms,
                "resolution": [self.width, self.height],
            }

    def close(self) -> None:
        """Terminate child `adb` & `ffmpeg` processes cleanly."""
        self._stop.set()
        with self._ready:
            self._ready.notify_all()
        self._kill_procs()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def _kill_procs(self, expected=None) -> None:
        with self._lock:
            if expected is not None and tuple(self._procs) != expected:
                return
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

    def _start_watchdog(self) -> None:
        # Each process generation gets its own deadline, including restarts
        # after screenrecord's time limit. An old timer cannot kill a new pair.
        with self._lock:
            owners = tuple(self._procs)
            initial = self._frames_ok
        started = time.monotonic()

        def watch() -> None:
            while not self._stop.wait(0.2):
                with self._lock:
                    if tuple(self._procs) != owners:
                        return
                    first = self._frames_ok == initial
                    deadline = started + STARTUP_GRACE_S if first else self._frame_at + STALL_GRACE_S
                    if time.monotonic() < deadline:
                        continue
                    self._stalls += 1
                    self._frame = None
                log.warning("No fresh frames from %s. Using screenshots while capture recovers.", self._backend)
                self._kill_procs(expected=owners)
                return

        threading.Thread(target=watch, daemon=True).start()

    def _decode_chunks(self, read) -> None:
        """Parse arbitrary H.264 chunks. Decode references but only convert the newest picture."""
        import av

        codec = av.CodecContext.create("h264", "r")
        codec.thread_type = "NONE"
        while not self._stop.is_set():
            chunk = read()
            if not chunk:
                return
            newest = None
            for packet in codec.parse(chunk):
                for frame in codec.decode(packet):
                    newest = frame
            if newest is not None:
                self._store_frame(newest.to_ndarray(format="bgr24"))

    def _store_frame(self, arr: np.ndarray) -> None:
        if arr is None or arr.size == 0:
            return
        if arr.shape[1] != self.width or arr.shape[0] != self.height:
            arr = cv2.resize(arr, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        with self._ready:
            self._frame = arr
            self._frame_at = time.monotonic()
            self._frames_ok += 1
            first = self._frames_ok == 1
            self._ready.notify_all()
        if first:
            log.info("Battle capture active via %s (%dx%d)", self._backend, self.width, self.height)

    def _run_scrcpy_pyav(self, server_jar: str, scrcpy_ver: str, flags: int) -> None:
        adb_base = [self.adb_path, *self.server_args, "-s", self.serial]
        scid = f"{random.randint(0, 0x7FFFFFFF):08x}"
        remote = f"/data/local/tmp/cocfarm-{scid}.jar"
        fwd_port = _free_local_port()
        forwarded = False
        sock: socket.socket | None = None
        src_proc: subprocess.Popen | None = None
        try:
            subprocess.run(
                [*adb_base, "push", server_jar, remote],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
                creationflags=flags,
                check=True,
            )
            if self._stop.is_set():
                return
            subprocess.run(
                [*adb_base, "forward", "--no-rebind", f"tcp:{fwd_port}", f"localabstract:scrcpy_{scid}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                creationflags=flags,
                check=True,
            )
            forwarded = True
            if self._stop.is_set():
                return
            src_cmd = [
                *adb_base,
                "shell",
                (
                    f"CLASSPATH={remote} app_process / "
                    f"com.genymobile.scrcpy.Server {scrcpy_ver} "
                    f"scid={scid} tunnel_forward=true audio=false control=false "
                    f"video_codec=h264 raw_stream=true video_bit_rate={self.bit_rate} "
                    f"max_fps={SCRCPY_MAX_FPS} cleanup=false log_level=error"
                ),
            ]
            src_proc = subprocess.Popen(
                src_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags
            )
            with self._lock:
                self._procs = [src_proc]
                self._backend = "scrcpy+pyav"

            self._start_watchdog()
            connect_deadline = time.monotonic() + 4.5
            first = b""
            while time.monotonic() < connect_deadline and not self._stop.is_set():
                cand = None
                try:
                    cand = socket.create_connection(("127.0.0.1", fwd_port), timeout=0.5)
                    cand.settimeout(1.0)
                    # adb forward accepts immediately before scrcpy-server listens; wait for non-empty bytes.
                    data = cand.recv(CHUNK_BYTES)
                    if data:
                        sock, first = cand, data
                        break
                except OSError:
                    pass
                finally:
                    if cand is not None and cand is not sock:
                        cand.close()
                time.sleep(0.15)
            if sock is None:
                return

            def read():
                nonlocal first
                if first:
                    chunk, first = first, b""
                    return chunk
                while not self._stop.is_set() and src_proc.poll() is None:
                    try:
                        return sock.recv(CHUNK_BYTES)
                    except TimeoutError:
                        continue
                return b""

            self._decode_chunks(read)
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            self._kill_procs()
            cleanup = []
            if forwarded:
                cleanup.append(["forward", "--remove", f"tcp:{fwd_port}"])
            if sock is not None or self._frames_ok > 0:
                cleanup.append(["shell", "rm", "-f", remote])
            for args in cleanup:
                try:
                    subprocess.run([*adb_base, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   timeout=1.5, creationflags=flags, check=False)
                except (OSError, subprocess.SubprocessError):
                    log.debug("Stream cleanup failed", exc_info=True)

    def _run_ffmpeg_screenrecord(self, flags: int) -> None:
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
        src_proc = subprocess.Popen(
            src_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0, creationflags=flags
        )
        # Register ADB before launching the decoder so a failed spawn also
        # gets cleaned up by _run_loop.
        with self._lock:
            self._procs = [src_proc]
        if self._stop.is_set():
            return
        if not self.ffmpeg_path:
            self._backend = "screenrecord+pyav"
            self._start_watchdog()
            with src_proc.stdout as pipe:
                self._decode_chunks(lambda: pipe.read(CHUNK_BYTES))
            return
        ff_cmd = [
            str(self.ffmpeg_path),
            "-loglevel",
            "error",
            "-probesize",
            "32",
            "-analyzeduration",
            "0",
            "-threads",
            "1",
            "-flags",
            "low_delay",
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-vf",
            f"scale={self.width}:{self.height}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-vsync",
            "0",
            "-flush_packets",
            "1",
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
            self._backend = "screenrecord+ffmpeg"

        stdout = ff_proc.stdout
        if stdout is None:
            return
        self._start_watchdog()
        with stdout:
            while not self._stop.is_set():
                # Fill a frame in place. Pipe reads can split anywhere, even
                # inside a pixel. Discard a partial frame when a process exits.
                frame = np.empty((self.height, self.width, 3), dtype=np.uint8)
                remaining = memoryview(frame).cast("B")
                while remaining and not self._stop.is_set():
                    count = stdout.readinto(remaining[:CHUNK_BYTES])
                    if not count:
                        return
                    remaining = remaining[count:]
                if not remaining:
                    self._store_frame(frame)

    def _run_loop(self) -> None:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        server_info = _scrcpy_server_info(self.scrcpy_path) if _has_pyav() else None
        while not self._stop.is_set():
            with self._lock:
                initial = self._frames_ok
                self._frame = None
            try:
                if server_info is not None:
                    self._run_scrcpy_pyav(server_info[0], server_info[1], flags)
                elif self.ffmpeg_path or _has_pyav():
                    self._run_ffmpeg_screenrecord(flags)
                else:
                    break
            except Exception as exc:
                log.debug("H264 stream cycle ended: %s", exc)
            finally:
                with self._lock:
                    self._frame = None
                self._kill_procs()
            if server_info is not None and not self._stop.is_set():
                server_info = None
                continue
            if self._frames_ok == initial or self._stalls >= 3:
                if not self._stop.is_set():
                    log.info("Video capture unavailable. Continuing with ADB screenshots.")
                break
            self._stop.wait(0.25)
