"""When COCFARM can't start: a way out on its loading screen.

If starting fails before the window shows (an error, or this version's last
start never got that far: a crash Python can't catch, or a hang), the
loading card asks what to do instead of COCFARM just vanishing:

* **Go back** to the version before: the one the last update replaced, still
  kept in ``_update/old`` until the new one has started once (no download),
  or else the newest older release on GitHub.
* **Download again**: the newest release, also when that's this version
  (its files checked against the release, and any broken ones replaced).

* **Update** to a newer release, when one is out (likely the fix): first.
* **Restore settings**: the copy kept each time COCFARM's window showed (in
  ``settings-backup``: the main settings, each profile's and each other
  farm's), when the settings are what changed. The ones it replaces are kept
  in ``settings-broken``.

Either version is installed by the update's own installer, which opens COCFARM
again. A version that was gone back from isn't offered as an update again.
Straight after an update, the installer watches the new version start instead:
if it closes before its window shows, the installer puts the old one back by
itself, so the card isn't shown then (see farmbot/update.py).

This module uses nothing but the updater and (for the card) Qt, so it still
works when what broke is COCFARM's settings, window or image libraries. If Qt
itself can't load, it asks in a plain Windows message box instead.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from collections.abc import Callable

from farmbot import __version__, update

log = logging.getLogger(__name__)

DEFAULT_REPO = "Aztech-1729/COCFARM"  # (the settings' own default, bot.update_repo)
SETTINGS = Path("farmbot.toml")
TAG_RE = re.compile(r"v\d+\.\d+\.\d+")  # COCFARM's releases: never a build of main or another tag
LOG = "farmbot.log"
ROOT = Path(".")  # COCFARM's folder (it runs in it)
BACKUP = "settings-backup"  # the settings COCFARM last started with, the same paths inside
BROKEN = "settings-broken"  # the settings a restore replaced
# Every settings file: the main one, each profile's (farmbot/accounts.py), each other farm's (farmbot/instances.py).
KEPT = ("farmbot.toml", "profiles/*.toml", "instances/*/farmbot.toml")
WATCHED = "COCFARM_WATCHED"  # set by the installer: until when (Unix time) it watches this start

_up = False  # the window has shown
_asked = False  # the card has asked already (once is enough)
_watched = False  # the installer is watching this start: it puts the old version back if it fails


def begin(state_path: Path | None = None, current: str = __version__) -> bool:
    """At start (after handing over to a COCFARM already open): note that
    this version is starting. True if its last start never reached the window."""
    watched()
    state_path = state_path or update.STATE
    state = update._load(state_path)
    last = state.get("starting")
    stale = isinstance(last, dict) and last.get("version") == current
    state["starting"] = {"version": current, "at": round(time.time())}
    update._save(state_path, state)
    return stale


def watched() -> bool:
    """The installer is watching this start (see farmbot/update.py)."""
    global _watched
    if WATCHED in os.environ:  # (taken out, so nothing COCFARM starts has it)
        try:
            _watched = float(os.environ.pop(WATCHED)) > time.time()
        except ValueError:
            _watched = False
    return _watched


def started(state_path: Path | None = None, current: str = __version__, root: Path | None = None) -> None:
    """The window has shown: this start went fine (the installer watching it
    reads "started"), and the settings it started with are kept."""
    global _up
    _up = True
    state_path = state_path or update.STATE
    state = update._load(state_path)
    state.pop("starting", None)
    state["started"] = current
    update._save(state_path, state)
    try:
        keep_settings(root or ROOT)
    except OSError as exc:
        log.warning("Couldn't keep a copy of the settings: %s", exc)


def settings_files(root: Path) -> list[str]:
    """Every settings file there is, by its path in ``root``."""
    return sorted({p.relative_to(root).as_posix() for pattern in KEPT for p in root.glob(pattern) if p.is_file()})


def keep_settings(root: Path) -> None:
    """Copy every settings file into the backup (a file gone since: gone
    from it too), each written whole or not at all."""
    backup = root / BACKUP
    now = settings_files(root)
    for name in now:
        data, copy = (root / name).read_bytes(), backup / name
        if copy.is_file() and copy.read_bytes() == data:
            continue
        copy.parent.mkdir(parents=True, exist_ok=True)
        part = copy.with_name(copy.name + ".part")
        part.write_bytes(data)
        part.replace(copy)
    for name in set(settings_files(backup)) - set(now):
        (backup / name).unlink()


def _differ(root: Path) -> list[str]:
    """The kept settings files that differ from (or are missing in) the ones now."""
    backup = root / BACKUP
    return [name for name in settings_files(backup)
            if not (root / name).is_file() or (root / name).read_bytes() != (backup / name).read_bytes()]


def restorable(root: Path | None = None) -> str | None:
    """When the kept settings were saved ("13 Dec"), if they differ from
    the settings now."""
    root = root or ROOT
    try:
        changed = _differ(root)
        if not changed:
            return None
        newest = max((root / BACKUP / name).stat().st_mtime for name in settings_files(root / BACKUP))
        return time.strftime("%d %b", time.localtime(newest)).lstrip("0")
    except (OSError, ValueError):
        return None


def settings_broken(root: Path | None = None) -> bool:
    """A settings file isn't even TOML."""
    import tomllib

    root = root or ROOT
    for name in settings_files(root):
        try:
            tomllib.loads((root / name).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return True
    return False


def restore_settings(root: Path | None = None) -> list[str]:
    """Put the kept settings back (those that differ); the ones they replace
    go into ``settings-broken``. The files put back."""
    root = root or ROOT
    changed = _differ(root)
    broken = root / BROKEN
    shutil.rmtree(broken, ignore_errors=True)
    for name in changed:
        if (root / name).is_file():
            (broken / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, broken / name)
    for name in changed:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        part.write_bytes((root / BACKUP / name).read_bytes())
        part.replace(target)
    log.info("Recovery: put back the kept settings (%s); the ones they replaced are in %s",
             ", ".join(changed), broken)
    return changed


def relaunch() -> None:
    """Open COCFARM again (once this one has closed, it starts afresh)."""
    subprocess.Popen([sys.executable], cwd=Path(sys.executable).parent, close_fds=True)


def settled() -> bool:
    """Nothing left to ask: the window showed, or the card asked already."""
    return _up or _asked


def repository(settings: Path = SETTINGS) -> str:
    """Where updates come from: the settings' bot.update_repo, read on its
    own (the settings file may be what's broken); blank when updates are off."""
    try:
        import tomllib

        with open(settings, "rb") as file:
            value = tomllib.load(file).get("bot", {}).get("update_repo", DEFAULT_REPO)
    except Exception:  # (no settings yet, or unreadable: the default)
        return DEFAULT_REPO
    if value == "":
        return ""
    return value if isinstance(value, str) and update.REPO_RE.fullmatch(value) else DEFAULT_REPO


def kept(folder: Path | None = None, state_path: Path | None = None, current: str = __version__) -> str | None:
    """The version the last update replaced, if it's still whole in
    ``_update/old`` (kept until the new one has started once)."""
    folder = folder or update.WORK
    old = folder / "old"
    if not ((old / update.EXE).is_file() and (old / "_internal").is_dir()):
        return None
    installing = update._load(state_path or update.STATE).get("installing")
    version = installing.get("from") if isinstance(installing, dict) else None
    if not isinstance(version, str) or update.parse_version(version) == update.parse_version(current):
        return None
    return version


def releases(repo: str, get: Callable[[str, dict], update.Response] | None = None) -> list[update.Release]:
    """``repo``'s COCFARM releases (vX.Y.Z, not pre-releases), each with a
    checked zip on GitHub, newest first."""
    url = f"https://api.github.com/repos/{repo}/releases?per_page=30"
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    try:
        status, _, body = (get or update._get)(url, headers)
    except Exception as exc:  # offline, DNS, timeout...
        log.info("Recovery: couldn't list releases: %s", exc)
        raise update.UpdateError("Couldn't reach GitHub. Check your internet connection.") from exc
    if status != 200:
        raise update.UpdateError(f"GitHub didn't list COCFARM's releases (it answered {status}). Try again later.")
    found = []
    try:
        for data in json.loads(body):
            if data.get("draft") or data.get("prerelease") or not TAG_RE.fullmatch(str(data.get("tag_name") or "")):
                continue
            release = update._release(data, repo)
            if not (release.download and update.SHA256_RE.fullmatch(release.sha256 or "")):
                continue
            if not update._parts_trusted(release):  # (only the whole zip, then)
                release.files, release.files_size, release.files_sha256, release.parts = "", 0, "", {}
            found.append(release)
    except (ValueError, TypeError, AttributeError) as exc:
        raise update.UpdateError("GitHub's answer didn't make sense. Try again later.") from exc
    return sorted(found, key=lambda r: update.parse_version(r.version), reverse=True)


def older(found: list[update.Release], current: str = __version__) -> update.Release | None:
    return next((r for r in found if update.parse_version(r.version) < update.parse_version(current)), None)


def go_back(repo: str, progress: Callable[[int, int], None] | None = None, *, folder: Path | None = None,
            app: Path | None = None, state_path: Path | None = None, current: str = __version__,
            get=None, opener=None, launch=None) -> str:
    """Install the version before this one; returns it. The caller quits."""
    folder, state_path = folder or update.WORK, state_path or update.STATE
    version = kept(folder, state_path, current)
    if version:
        back = folder / "back"  # (the installer moves this version into old)
        shutil.rmtree(back, ignore_errors=True)
        (folder / "old").rename(back)
        staged = back
    else:
        if not repo:
            raise update.UpdateError("Update checks are off in the settings, so there's nowhere to get it from.")
        release = older(releases(repo, get), current)
        if release is None:
            raise update.UpdateError("GitHub has no older COCFARM to go back to.")
        version = release.version
        staged = update.stage(release, app, folder, progress=progress, opener=opener)
    before = update._load(state_path)
    _skip(state_path, current)
    try:
        update.install(staged, app, version, state_path, launch=launch)
    except Exception:
        update._save(state_path, before)  # (as it was, for another try)
        if staged == folder / "back":
            staged.rename(folder / "old")
        raise
    return version


def download_again(repo: str, progress: Callable[[int, int], None] | None = None, *, folder: Path | None = None,
                   app: Path | None = None, state_path: Path | None = None, current: str = __version__,
                   get=None, opener=None, launch=None) -> str:
    """Install the newest release, also when it's this version; returns it."""
    if not repo:
        raise update.UpdateError("Update checks are off in the settings, so there's nowhere to get it from.")
    found = releases(repo, get)
    if not found:
        raise update.UpdateError("GitHub has no COCFARM release to download.")
    release = found[0]
    staged = update.stage(release, app, folder, progress=progress, opener=opener)
    update.install(staged, app, release.version, state_path, launch=launch)
    return release.version


def _skip(state_path: Path, version: str) -> None:
    """Don't offer ``version`` as an update again (it didn't start here)."""
    state = update._load(state_path)
    state["skip"] = version
    update._save(state_path, state)


# What the card says and offers.
GO_BACK, AGAIN, START, RESTORE, CLOSE = "back", "again", "start", "restore", "close"


def choices(stale: bool, back: str | None, repo: str, newer: str | None = None,
            restore: str | None = None, broken: bool = False) -> list[tuple[str, tuple[str, str] | str]]:
    """(what, answer) for the card, the main one first: the kept settings
    (``restore``: from when) when the settings can't be read (``broken``),
    else a newer release (``newer``: likely the fix); each choice with a
    line saying what it does; Close just a word."""
    offered: list = []
    restoring = (RESTORE, (f"Restore settings from {restore}",
                           "Puts back the settings COCFARM last started with. Yours now are kept "
                           f"in {BROKEN}."))
    if restore and broken:
        offered.append(restoring)
    if newer and repo:
        offered.append((AGAIN, (f"Update to {newer}", "A newer COCFARM is out, which may fix this.")))
    if stale:
        offered.append((START, ("Start anyway", "Try once more, as it is.")))
    if back:
        offered.append((GO_BACK, (f"Go back to {back}", "The version you had before this update. Nothing to download.")))
    elif repo:
        offered.append((GO_BACK, ("Go back a version", "Downloads the version before this one from GitHub.")))
    if restore and not broken:
        offered.append(restoring)
    if repo and not newer:
        offered.append((AGAIN, ("Download again", "Gets COCFARM from GitHub again and replaces any broken files.")))
    return [*offered, (CLOSE, "Close")]


def newer(repo: str, current: str = __version__, get=None) -> str | None:
    """The newest release, if it's newer than this one (None offline too)."""
    if not repo:
        return None
    try:
        found = releases(repo, get)
    except update.UpdateError:
        return None
    if found and update.parse_version(found[0].version) > update.parse_version(current):
        return found[0].version
    return None


def offer(problem: str, stale: bool = False, *, installable: bool | None = None,
          ask: Callable[[str, list[str], str], int | None] | None = None,
          say: Callable[[str], None] | None = None, act: dict[str, Callable] | None = None,
          look: Callable[[str], str | None] | None = None,
          restore: Callable[[], None] | None = None, again: Callable[[], None] | None = None) -> int | None:
    """Ask what to do about ``problem`` on the loading card. None: start
    anyway (only offered when ``stale``); else the exit code to quit with."""
    global _asked
    if not (update.can_install() if installable is None else installable):
        return None if stale else 1  # (from source: the traceback says it all)
    if watched():  # (just updated: closing lets the installer put the old version back)
        log.warning("Recovery: %s Closing, for the installer to put the old version back.", problem)
        return 1
    _asked = True
    repo = repository()
    ask = ask or _ask
    say = say or _say
    act = act or {GO_BACK: go_back, AGAIN: download_again}
    detail = f"What happened is in {Path(LOG).resolve()}."
    say("Looking for a newer COCFARM…")
    fix = (look or newer)(repo)  # (a release since this one: likely the fix)
    while True:
        offered = choices(stale, kept(), repo, fix, restorable(), settings_broken())
        picked = ask(problem, [answer for _, answer in offered], detail)
        what = offered[picked][0] if picked is not None and 0 <= picked < len(offered) else CLOSE
        if what == START:
            return None
        if what == CLOSE:
            return 1
        if what == RESTORE:
            try:
                (restore or restore_settings)()
            except OSError as exc:
                log.warning("Recovery: restoring the settings failed: %s", exc)
                problem, detail = "That didn't work.", f"The settings couldn't be put back: {exc}"
                continue
            if stale:  # (not loaded yet: this start goes on with them)
                return None
            say("Settings put back. Opening COCFARM again…")
            (again or relaunch)()
            return 0
        say("Getting COCFARM ready…")

        def progress(done: int, total: int) -> None:
            if total:
                say(f"Downloading… {done / 2**20:.0f} of {total / 2**20:.0f} MB")

        try:
            version = act[what](repo, progress)
        except (update.UpdateError, OSError) as exc:
            log.warning("Recovery: %s failed: %s", what, exc)
            problem, detail = "That didn't work.", str(exc)
            continue
        log.info("Recovery: installing COCFARM %s; it opens again by itself", version)
        say(f"Installing COCFARM {version}… It opens again by itself.")
        return 0


def _say(text: str) -> None:
    try:
        from farmbot import splash

        splash.message(text)
    except Exception:  # (no Qt: nothing to show it on)
        pass


def _ask(text: str, buttons: list, detail: str) -> int | None:
    """On the loading card; in a Windows message box if Qt won't load."""
    try:
        from farmbot import splash

        splash.show()
        picked = splash.ask(text, buttons, detail)
        if picked is not None:
            return picked
    except Exception as exc:
        log.warning("Recovery: no loading card (%s): asking in a message box", exc)
    return _message_box(text, buttons, detail)


def _message_box(text: str, buttons: list, detail: str) -> int | None:
    """Windows' own box: Yes, No and Cancel stand for the first three choices
    besides Close (the box can't have buttons of its own)."""
    if sys.platform != "win32":
        return None
    import ctypes

    buttons = [b[0] if isinstance(b, tuple) else b for b in buttons]
    offered = [b for b in buttons if b != "Close"][:3]
    keys = ["Yes", "No", "Cancel"][:len(offered)]
    lines = [text, "", *(f"{key}: {words}" for key, words in zip(keys, offered))]
    if len(offered) < 3:
        lines.append("Cancel: Close" if len(offered) == 2 else "No: Close")
    style = (0x3 if len(offered) >= 2 else 0x4) | 0x30  # MB_YESNOCANCEL or MB_YESNO, with a warning icon
    answer = ctypes.windll.user32.MessageBoxW(None, "\n".join([*lines, "", detail]), "COCFARM", style | 0x10000)
    pressed = {6: 0, 7: 1, 2: 2}.get(answer)  # IDYES, IDNO, IDCANCEL
    if pressed is None or pressed >= len(offered):
        return buttons.index("Close") if "Close" in buttons else None
    return buttons.index(offered[pressed])
