"""Finding, setting up and connecting to MuMu Player (MuMu 12 and later).

MuMu ships a command-line manager, ``MuMuManager.exe`` (in ``nx_main``, or
``shell`` on older versions), with JSON output. With it we list the
instances, read and change an instance's settings (screen, CPU cores and
memory), and launch or shut one down. A running instance reports its ADB
address; ADB is always on in MuMu.

    MuMuManager info -v all            ->  {"0": {"name": ..., "is_android_started": true, "adb_port": 16384, ...}}
    MuMuManager setting -v 0 -a        ->  {"resolution_width.custom": "860.000000", ...}
    MuMuManager control -v 0 launch    (shutdown, restart)
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from collections.abc import Callable

from farmbot import standard
from farmbot.config import DeviceConfig
from farmbot.device import CONSOLE_TEXT, NO_WINDOW, AdbDevice, DeviceError, NoAnswer, switch_off_ad_apps

log = logging.getLogger(__name__)

AD_PACKAGES = ("com.mumu.store",)  # MuMu's store, which shows other games' ads (with "Remove Ads") over the game
MANAGER_EXE = "MuMuManager.exe"
ADB_EXE = "adb.exe"
TOOL_DIRS = ("nx_main", "shell")  # where the manager and adb live (MuMu 12's newer and older layouts)
DEFAULT_ROOTS = (Path("C:/Program Files/Netease"), Path("D:/Program Files/Netease"), Path("C:/Netease"),
                 Path("D:/Netease"))
ADB_BASE_PORT, ADB_PORT_STEP = 16384, 32  # instance N: 127.0.0.1:16384 + 32 N (when it doesn't say)
STOP_WAIT = 30  # seconds for an instance to close; then its process is ended
# An instance whose virtual machine hangs while starting stays "starting_vm"
# for good (MuMu's own hang, the PC idle): given up on after this long and
# started afresh, not waited for until the launch timeout.
VM_STUCK = 90
# Android up (MuMu says so) but ADB never confirming it booted with an app
# in front, the same this long: given up on and started afresh (a second
# start then takes ~20 s, where waiting out the whole launch timeout took
# two minutes for nothing). A slow boot still starting isn't cut short.
NO_PROGRESS = 75
# Other emulators' virtual machine services, left running after the emulator
# is closed, that stop MuMu's starting (seen with LDPlayer 9's).
RIVAL_SERVICES = {"Ld9BoxSVC.exe": "LDPlayer"}


def _rival_hint(running: Callable[[], str] | None = None) -> str:
    """Why MuMu's virtual machine may hang: another emulator's service, or ''."""
    try:
        listing = running() if running else subprocess.run(
            ["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=10, check=False,
            **CONSOLE_TEXT, creationflags=NO_WINDOW).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    found = [f"{app} ({exe})" for exe, app in RIVAL_SERVICES.items() if exe.lower() in listing.lower()]
    if not found:
        return ""
    return (f". {', '.join(found)} is still running in the background and can stop it starting: "
            "end it in Task Manager (or restart the PC)")


def _taskkill(exe: str) -> bool:
    try:
        out = subprocess.run(["taskkill", "/IM", exe, "/F"], capture_output=True, text=True, timeout=15, check=False,
                             **CONSOLE_TEXT, creationflags=NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0


def _end_rivals(running=None, kill=_taskkill) -> bool:
    """End the other emulators' leftover services (RIVAL_SERVICES) when none
    of their instances runs or starts (LDPlayer's serves its instances: then
    it's left alone). ``running``: whether an LDPlayer instance runs, starts,
    or is a farm's (here or in another COCFARM). True if one was ended."""
    if running is None:
        def running() -> bool:
            from farmbot import claims, instances, ldplayer

            if instances.farm_playing("ldplayer") is not None or claims.played_elsewhere("ldplayer") is not None:
                return True  # (a farm starting it: not listed as running until Android is up)
            return any(i.running or i.pid > 0 or i.vm_pid > 0
                       for install in ldplayer.find_installs() for i in ldplayer.instances(install))
    try:
        if running():
            return False
    except DeviceError:
        return False
    ended = False
    for exe, app in RIVAL_SERVICES.items():
        if kill(exe):
            log.warning("Ended %s's leftover background service (%s): it stops MuMu starting", app, exe)
            ended = True
    return ended

Runner = Callable[[list[str]], str]


def _clean_env() -> dict[str, str]:
    """This process's environment without Qt's settings: MuMuManager is a Qt
    program too, and COCFARM's (say, QT_QPA_PLATFORM=offscreen) stop it starting."""
    return {k: v for k, v in os.environ.items() if not k.upper().startswith("QT_")}


def _run(cmd: list[str]) -> str:
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=120, check=False, creationflags=NO_WINDOW,
                                env=_clean_env())
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        raise DeviceError(f"MuMuManager failed: {exc}") from exc
    return result.stdout.decode("utf-8", errors="replace")


def _json(text: str) -> dict:
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise DeviceError(f"MuMuManager said something unexpected: {text.strip()[:200]}") from exc
    return data if isinstance(data, dict) else {}


@dataclass
class Instance:
    index: int
    name: str
    running: bool  # Android has started
    started: bool  # its window/process is up (Android may still be starting)
    adb_port: int | None = None
    state: str = ""  # MuMu's player_state: "starting_vm", "stopping", "start_finished"...
    pid: int | None = None  # its window's process

    @property
    def serial(self) -> str:
        return f"127.0.0.1:{self.adb_port or ADB_BASE_PORT + ADB_PORT_STEP * self.index}"


@dataclass
class Install:
    tools: Path  # the folder with MuMuManager.exe and adb.exe

    @property
    def name(self) -> str:
        return "MuMu Player"

    @property
    def manager(self) -> Path:
        return self.tools / MANAGER_EXE

    @property
    def adb(self) -> Path:
        return self.tools / ADB_EXE


def _tools(folder: Path) -> Path | None:
    for sub in TOOL_DIRS:
        if (folder / sub / MANAGER_EXE).is_file():
            return folder / sub
    return folder if (folder / MANAGER_EXE).is_file() else None


def _registry_dirs() -> list[Path]:
    """Install folders from the Windows "Apps" list."""
    if sys.platform != "win32":
        return []
    import winreg

    found = []
    for hive, key in ((winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
                      (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
                      (winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Uninstall")):
        try:
            root = winreg.OpenKey(hive, key)
        except OSError:
            continue
        with root:
            for i in range(winreg.QueryInfoKey(root)[0]):
                try:
                    with winreg.OpenKey(root, winreg.EnumKey(root, i)) as sub:
                        name = str(winreg.QueryValueEx(sub, "DisplayName")[0])
                        icon = str(winreg.QueryValueEx(sub, "DisplayIcon")[0])
                except OSError:
                    continue
                if "mumu" in name.lower():
                    found.append(Path(icon.strip('"').split(",")[0]).parent)
    return found


def find_install(extra: list[Path] | None = None) -> Install | None:
    """MuMu Player, if installed."""
    dirs = list(extra or []) + _registry_dirs()
    for root in DEFAULT_ROOTS:
        if root.is_dir():
            dirs += [d for d in root.iterdir() if d.is_dir() and "mumu" in d.name.lower()]
    for d in dirs:
        for folder in (d, d.parent):  # the icon can be in the tools folder itself
            tools = _tools(folder)
            if tools is not None:
                return Install(tools)
    return None


def parse_info(text: str) -> list[Instance]:
    """``info -v all``: one instance's fields, or {index: fields} for several."""
    data = _json(text)
    entries = [data] if "index" in data else [v for v in data.values() if isinstance(v, dict)]
    found = []
    for e in entries:
        try:
            port = e.get("adb_port")
            pid = e.get("pid")
            found.append(Instance(int(e["index"]), str(e.get("name", "")), bool(e.get("is_android_started")),
                                  bool(e.get("is_process_started")), int(port) if port else None,
                                  str(e.get("player_state", "")), int(pid) if pid else None))
        except (KeyError, ValueError):
            continue
    return sorted(found, key=lambda i: i.index)


def instances(install: Install, run: Runner = _run) -> list[Instance]:
    return parse_info(run([str(install.manager), "info", "-v", "all"]))


def read_settings(install: Install, index: int, run: Runner = _run) -> dict[str, str]:
    """The instance's settings as MuMuManager lists them (all strings)."""
    return {k: str(v) for k, v in _json(run([str(install.manager), "setting", "-v", str(index), "-a"])).items()}


def _gb(mb: int) -> float:
    return round(mb / 1024, 2)


# What farmbot.standard is in MuMuManager's keys. Numbers are compared as
# numbers ("860.000000" is 860), the rest as written.
WANTED: dict[str, str] = {
    "resolution_mode": "custom",
    "resolution_width.custom": str(standard.WIDTH),
    "resolution_height.custom": str(standard.HEIGHT),
    "resolution_dpi.custom": str(standard.DPI),
    "performance_mode": "custom",
    "performance_cpu.custom": str(standard.CPUS),
    "performance_mem.custom": f"{_gb(standard.MEMORY):g}",
    "max_frame_rate": str(standard.FPS),
    "dynamic_adjust_frame_rate": "false",
    "vertical_sync": "false",
    "phone_brand": standard.BRAND,
    "phone_model": standard.MODEL_NAME,
    "phone_miit": standard.MODEL,
}


def _same(have: str | None, want: str) -> bool:
    if have is None:
        return False
    try:
        return float(have) == float(want)
    except ValueError:
        return have.strip().lower() == want.lower()


def setup_needed(settings: dict[str, str]) -> dict[str, str]:
    """The settings that differ from farmbot.standard, as key -> wanted value
    (empty: nothing to change)."""
    return {k: v for k, v in WANTED.items() if not _same(settings.get(k), v)}


def set_up(install: Install, inst: Instance, changes: dict[str, str], run: Runner = _run,
           sleep: Callable[[float], None] = time.sleep) -> None:
    """Shut the instance down if needed, then write ``changes``. It is
    started again by :func:`open_device`.

    Written only once it has really closed (MuMu saves its own settings
    as it closes: a write before that can be lost, or left half written,
    and a DPI it can't read becomes 10, its least), then read back and
    written once more if any didn't take."""
    manager, index = str(install.manager), str(inst.index)
    if inst.started:
        log.info("Closing %s to change its settings", install.name)
        run([manager, "control", "-v", index, "shutdown"])
        sleep(1)
        current = next((i for i in instances(install, run) if i.index == inst.index), replace(inst, started=False))
        _wait_stopped(install, current, run, sleep)
    left = changes
    for _ in range(2):
        args = [manager, "setting", "-v", index]
        for key, value in left.items():
            args += ["-k", key, "-val", value]
        run(args)
        left = {k: v for k, v in setup_needed(read_settings(install, inst.index, run)).items() if k in changes}
        if not left:
            return
        log.info("%s didn't take %s; writing them again", install.name, ", ".join(f"{k}={v}" for k, v in left.items()))
        sleep(2)
    log.warning("%s kept %s instead of %s: the game may be drawn at a size COCFARM's pictures don't match. "
                "Set them in its settings (Display) by hand", install.name,
                ", ".join(f"{k}={read_settings(install, inst.index, run).get(k)}" for k in left),
                ", ".join(f"{k}={v}" for k, v in left.items()))


def open_device(cfg: DeviceConfig, run: Runner = _run, sleep: Callable[[float], None] = time.sleep,
                clock: Callable[[], float] = time.monotonic,
                find: Callable[[], Install | None] = find_install,
                make: Callable[[str, str], AdbDevice] = AdbDevice) -> AdbDevice:
    """Find MuMu, set the instance up the way the bot needs it (once), start
    it if allowed, and connect over MuMu's own ADB."""
    install = find()
    if install is None:
        raise DeviceError("MuMu Player was not found. Install MuMu Player, or pick another emulator in Advanced → Emulator.")
    found = instances(install, run)
    inst = next((i for i in found if i.index == cfg.mumu_index), None)
    if inst is None:
        raise DeviceError(f"{install.name} has no instance {cfg.mumu_index + 1} "
                          f"(have: {', '.join(str(i.index + 1) for i in found) or 'none'}).")
    changes = setup_needed(read_settings(install, inst.index, run))
    if changes:
        log.warning("Setting up %s: %s (restarts it)", install.name,
                    ", ".join(f"{k}={v}" for k, v in changes.items()))
        set_up(install, inst, changes, run, sleep)
        inst.running = inst.started = False
    if inst.started and inst.state == "stopping":
        # Still closing (a restart): it can't be launched until it's down.
        inst = _wait_stopped(install, inst, run, sleep)
    if not inst.started:
        if not cfg.launch_emulator:
            raise DeviceError(f"{install.name} is not running. Start it, or turn on 'Open the emulator automatically' in Advanced → Emulator.")
        log.info("Starting %s (instance %d)", install.name, inst.index + 1)
        run([str(install.manager), "control", "-v", str(inst.index), "launch"])
    deadline = clock() + cfg.launch_timeout
    last_error: Exception | None = None
    vm_since: float | None = None  # when it was first seen starting its virtual machine
    seen, seen_since = "", clock()  # what the start looked like last, and since when
    while True:
        now_seen, android_up = "not listed", False
        try:
            current = next((i for i in instances(install, run) if i.index == inst.index), inst)
            now_seen = f"MuMu says {current.state or 'nothing'}" + ("" if current.running else ", Android not up")
            if current.state != "starting_vm":
                vm_since = None
            elif vm_since is None:
                vm_since = clock()
            if vm_since is not None and clock() - vm_since >= VM_STUCK:
                hint = _rival_hint()
                if hint and _end_rivals():  # (it's started again: see open_device_retrying)
                    hint = ". LDPlayer's leftover background service was in the way: it's ended, so MuMu can start"
                raise NoAnswer(f"{install.name}'s virtual machine hung while starting "
                               f"(still starting after {VM_STUCK}s){hint}")
            if current.running:
                android_up = True
                device = make(current.serial, str(install.adb))
                device.connect()
                booted = device.shell("getprop", "sys.boot_completed").strip() == "1"
                front = device.foreground_package() if booted else ""
                if booted and front:
                    switch_off_ad_apps(device, AD_PACKAGES, install.name)
                    log.info("Connected to %s at %s", install.name, current.serial)
                    return device
                now_seen += ", Android still starting" if not booted else ", no app in front yet"
        except NoAnswer:
            raise
        except DeviceError as exc:
            last_error = exc
            now_seen += f", ADB: {str(exc)[:80]}"
        if now_seen != seen:
            log.info("%s starting: %s", install.name, now_seen, extra={"file_only": True})
            seen, seen_since = now_seen, clock()
        elif android_up and clock() - seen_since >= NO_PROGRESS and deadline - clock() > 3:
            raise NoAnswer(f"{install.name} made no progress starting for {NO_PROGRESS}s ({seen})")
        if clock() >= deadline:
            raise NoAnswer(f"{install.name} did not answer over ADB within {cfg.launch_timeout:.0f}s ({seen})"
                              + (f": {last_error}" if last_error else ""))
        sleep(3)


def quit_instance(cfg: DeviceConfig, run: Runner = _run, sleep: Callable[[float], None] = time.sleep) -> None:
    """Close the configured MuMu instance (it is started again by ``open_device``)."""
    install = find_install()
    if install is None:
        raise DeviceError("MuMu Player was not found")
    log.warning("Closing %s (instance %d) to start it again", install.name, cfg.mumu_index + 1)
    run([str(install.manager), "control", "-v", str(cfg.mumu_index), "shutdown"])
    inst = next((i for i in instances(install, run) if i.index == cfg.mumu_index), None)
    if inst is not None:
        _wait_stopped(install, inst, run, sleep)


def _wait_stopped(install: Install, inst: Instance, run: Runner = _run,
                  sleep: Callable[[float], None] = time.sleep) -> Instance:
    """Until the instance has closed. One still up after STOP_WAIT seconds
    (hung starting or stopping) has its process ended: a start while it's
    still up does nothing, and the bot would wait out the launch timeout."""
    for _ in range(STOP_WAIT):
        if not inst.started:
            return inst
        sleep(1)
        inst = next((i for i in instances(install, run) if i.index == inst.index), replace(inst, started=False))
    if inst.started and inst.pid:
        log.warning("%s (instance %d) didn't close; ending its process", install.name, inst.index + 1)
        subprocess.run(["taskkill", "/PID", str(inst.pid), "/T", "/F"], capture_output=True, check=False,
                       creationflags=NO_WINDOW)
        sleep(3)
    return replace(inst, started=False, running=False)
