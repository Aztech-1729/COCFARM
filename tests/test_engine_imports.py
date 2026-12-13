"""The engine (the farming loop, the tasks and what they detect) imports
nothing Windows-only and nothing of the window: the Android app ships it as
it is (its android/check_imports.py checks the same, on the phone's side).

Each engine module is imported in a fresh Python where Qt, Windows' own
modules and COCFARM's Windows-only modules can't be imported.
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# Not there on a phone: Qt, Windows' registry and sound, pywin32.
BLOCKED_THIRD_PARTY = ("PySide6", "shiboken6", "qfluentwidgets", "qframelesswindow", "winreg", "winsound",
                       "win32api", "win32con", "win32gui", "pywintypes")
# COCFARM's window and its Windows-only parts (the Android app leaves them out: bot-excludes.txt).
BLOCKED_OWN = ("gui", "gui_wake", "splash", "tour", "icons", "glyphs", "window", "bluestacks", "ldplayer", "mumu",
               "ports", "open_now", "installed", "whatsnew", "cli")

ENGINE = ["bot", "game", "screens", "vision", "text", "geometry", "redline", "deployzone", "lootspots", "armybar",
          "roles", "result", "starbonus", "bubbles", "basescore", "buildings", "plan", "config", "human", "timings",
          "friendly", "history", "accounts", "redact", "notify", "instances", "catalog", "townhall",
          # the platform layer's interface, the clipboard and ADB: importable without Windows' modules
          "platform", "platform.base", "platform.win_clipboard", "device", "touch", "adb_server",
          # Bot's parts (farmbot/botparts)
          *[f"botparts.{p.stem}" for p in sorted((ROOT / "farmbot" / "botparts").glob("*.py")) if p.stem != "__init__"],
          *[f"tasks.{p.stem}" for p in sorted((ROOT / "farmbot" / "tasks").glob("*.py")) if p.stem != "__init__"]]

PROBE = r"""
import importlib, importlib.abc, sys
blocked = set(sys.argv[2].split(",")) | {"farmbot." + m for m in sys.argv[3].split(",")}
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name in blocked or name.split(".")[0] in blocked:
            raise ImportError(f"{name} is Windows- or window-only")
        return None
sys.meta_path.insert(0, Block())
importlib.import_module("farmbot." + sys.argv[1])
"""


@pytest.mark.parametrize("module", ENGINE)
def test_engine_module_imports_without_windows_or_the_window(module):
    done = subprocess.run([sys.executable, "-c", PROBE, module, ",".join(BLOCKED_THIRD_PARTY), ",".join(BLOCKED_OWN)],
                          cwd=ROOT, capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
