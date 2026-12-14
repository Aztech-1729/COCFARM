"""Low-latency Android H.264 stream reader (`screenrecord` / `scrcpy` -> `ffmpeg` raw BGR).

Provides ~20-35 ms fresh frames during active attacks when ``ffmpeg`` and Android
``screenrecord --output-format=h264`` are available, falling back seamlessly to
standard ADB ``screencap`` whenever the stream is inactive or stale.
"""

from __future__ import annotations

import logging
import os
import random
import re
import shutil
import socket
import subprocess
import threading
import time

import numpy as np

log = logging.getLogger(__name__)

MAX_RECORD_SECONDS = 170  # stay safely below Android screenrecord's 180s cap
SCRCPY_MAX_FPS = 30
STARTUP_GRACE_S = 6.0  # auto-close stream if Android video stream stalls without live frames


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
        out = subprocess.check_output([scrcpy_path, "--version"], stderr=subprocess.STDOUT, timeout=5, creationflags=flags)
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
            sock: socket.socket | None = None
            fwd_port: int | None = None
            try:
                server_info = _scrcpy_server_info(self.scrcpy_path)
                if server_info is not None:
                    server_jar, scrcpy_ver = server_info
                    scid = f"{random.randint(0, 0x7FFFFFFF):08x}"
                    fwd_port = _free_local_port()
                    adb_base = [self.adb_path, *self.server_args, "-s", self.serial]
                    subprocess.run(
                        [*adb_base, "push", server_jar, "/data/local/tmp/scrcpy-server.jar"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=15,
                        creationflags=flags,
                        check=True,
                    )
                    subprocess.run(
                        [*adb_base, "forward", f"tcp:{fwd_port}", f"localabstract:scrcpy_{scid}"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=10,
                        creationflags=flags,
                        check=True,
                    )
                    src_cmd = [
                        *adb_base,
                        "shell",
                        (
                            f"CLASSPATH=/data/local/tmp/scrcpy-server.jar app_process / "
                            f"com.genymobile.scrcpy.Server {scrcpy_ver} "
                            f"scid={scid} tunnel_forward=true audio=false control=false "
                            f"video_codec=h264 raw_stream=true video_bit_rate={self.bit_rate} "
                            f"max_fps={SCRCPY_MAX_FPS} cleanup=false log_level=error"
                        ),
                    ]
                    src_proc = subprocess.Popen(
                        src_cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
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
                        "h264",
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
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        bufsize=0,
                        creationflags=flags,
                    )
                    with self._lock:
                        self._procs = [src_proc, ff_proc]

                    connect_deadline = time.monotonic() + 4.0
                    while time.monotonic() < connect_deadline and not self._stop.is_set():
                        try:
                            cand = socket.create_connection(("127.0.0.1", fwd_port), timeout=0.5)
                            cand.settimeout(2.0)
                            # Wait for first byte before deciding connected (adb forward accepts immediately)
                            first = cand.recv(65536)
                            if first:
                                sock = cand
                                if ff_proc.stdin is not None:
                                    ff_proc.stdin.write(first)
                                break
                            cand.close()
                        except OSError:
                            time.sleep(0.1)
                    if sock is None or ff_proc.stdin is None:
                        break

                    def _pump(s_obj: socket.socket = sock, pipe_in: object = ff_proc.stdin) -> None:
                        try:
                            while not self._stop.is_set():
                                try:
                                    chunk = s_obj.recv(65536)
                                except TimeoutError:
                                    continue
                                if not chunk:
                                    break
                                pipe_in.write(chunk)  # type: ignore[union-attr]
                        except OSError:
                            pass
                        finally:
                            try:
                                pipe_in.close()  # type: ignore[union-attr]
                            except OSError:
                                pass

                    threading.Thread(target=_pump, name=f"scrcpy-pump-{self.serial}", daemon=True).start()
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
                        "h264",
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
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
                self._kill_procs()
                if fwd_port is not None:
                    try:
                        subprocess.run(
                            [self.adb_path, *self.server_args, "-s", self.serial, "forward", "--remove", f"tcp:{fwd_port}"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=5,
                            creationflags=flags,
                            check=False,
                        )
                    except (OSError, subprocess.SubprocessError):
                        pass
            if self._frames_ok == 0:
                break
            if not self._stop.is_set():
                time.sleep(0.25)
