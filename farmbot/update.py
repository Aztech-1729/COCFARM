"""Updating COCFARM from its GitHub releases, inside the app.

1. :func:`check` asks GitHub's API for the latest release. Without an
   account GitHub allows 60 API calls an hour per internet connection, so
   the answer is remembered in ``update.json`` for :data:`CHECK_EVERY`, and
   asked again with the last ETag: a "not modified" answer doesn't count
   against the limit. When GitHub says the limit is used up, no call is
   made until the time it gives.
2. :func:`stage` gets the new version ready in ``_update/new``. A release
   lists its files (``COCFARM-files.json``: path, size, SHA-256 and part of
   each) and ships them in parts (``COCFARM-part-*.zip``: the app, the
   pictures, OpenCV, Qt...), so only the parts holding files this COCFARM
   doesn't already have are downloaded, and the rest is copied from here:
   a few MB instead of the whole ~80 MB when only COCFARM itself changed.
   Every file is checked against the list, and the list and parts against
   the SHA-256 GitHub gives them. Without a list, or if anything is off, it
   falls back to :func:`download` and :func:`unpack`: the whole
   ``COCFARM-windows.zip`` (a plain file download, not an API call, so no
   limit), resumed after a dropped connection and checked the same way.
3. Either way ``_update/new`` holds the whole new COCFARM.
4. :func:`install` starts a small PowerShell script and the app quits. The
   script waits for COCFARM to close, swaps the new program files in (the
   old ones are put back if anything fails), and opens COCFARM again.

Your settings, attack log, screenshots and own button pictures are never
touched: the release zip doesn't contain them.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from contextlib import ExitStack
from urllib.parse import urlparse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from collections.abc import Callable

from farmbot import __version__

log = logging.getLogger(__name__)

TIMEOUT = 15
CHECK_EVERY = 3600  # seconds between calls to GitHub's API
MIN_GAP = 60  # "Check now" asks GitHub at most once a minute
ASSET = "COCFARM-windows.zip"
STATE = Path("update.json")
WORK = Path("_update")
EXE = "COCFARM.exe"
CHUNK = 1 << 20
# Never moved or replaced by an update, whatever a release contains.
KEEP = {"farmbot.toml", "attacks.csv", "screens", "logs", "farmbot.log", "update.json", "onboarding.json",
        "_update", "templates", "settings-backup", "settings-broken"}
REPO_RE = re.compile(r"[\w.-]+/[\w.-]+")  # "owner/name": interpolated into api.github.com URLs
SHA256_RE = re.compile(r"[0-9a-f]{64}")  # a release's checksum, or the download is not trusted
WATCH = 120  # seconds a new version has to show its window before the installer stops watching it
MAX_DOWNLOAD = 512 << 20  # bytes: a release zip is ~80 MB; more than this is not the update
FILES = "COCFARM-files.json"  # the release's list of its files
MAX_LIST = 4 << 20  # bytes: the list is ~100 KB
PART = "COCFARM-part-{}.zip"
PART_RE = re.compile(r"COCFARM-part-([a-z0-9][a-z0-9.-]*)\.zip")
# The libraries big enough to be parts of their own; the rest of _internal is
# the "runtime" part. They change only when the build's libraries do.
LIBRARIES = {"cv2", "PySide6", "numpy", "numpy.libs"}
OWN = {"farmbot", "locales"}  # COCFARM's own folders in _internal: they change with COCFARM


def _github_url(url: str) -> bool:
    """True if ``url`` is an https address on GitHub (release assets download
    from githubusercontent): the only places an update may come from."""
    try:
        parsed = urlparse(url or "")
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    return parsed.scheme == "https" and (host == "github.com" or host.endswith(".githubusercontent.com"))


class UpdateError(Exception):
    """An update couldn't be downloaded or installed (message in plain words)."""


@dataclass
class Release:
    version: str
    url: str  # the release page
    download: str = ""  # the zip (empty: this release has no COCFARM-windows.zip)
    size: int = 0
    sha256: str = ""
    files: str = ""  # its list of files (empty: only the whole zip can be downloaded)
    files_size: int = 0
    files_sha256: str = ""
    parts: dict = field(default_factory=dict)  # "app" -> {"download", "size", "sha256"}


@dataclass
class Check:
    release: Release | None  # newer than this copy, or None
    note: str  # what to tell the user


Response = tuple[int, dict[str, str], bytes]


def _get(url: str, headers: dict[str, str]) -> Response:
    """GET ``url``: (status, headers, body). HTTP errors are answers too."""
    request = urllib.request.Request(url, headers={"User-Agent": "COCFARM", **headers})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:  # nosec B310
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers or {}), b""


def parse_version(text: str) -> tuple[int, ...]:
    """"v1.2.3" -> (1, 2, 3); "v1.2.3-14" (a build of main) -> (1, 2, 3)."""
    numbers = re.findall(r"\d+", text)
    return tuple(int(n) for n in numbers[:3])


def can_install() -> bool:
    """Only the built COCFARM.exe can replace itself; from source, use git."""
    return bool(getattr(sys, "frozen", False)) and sys.platform == "win32"


def _load(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(path: Path, state: dict) -> None:
    try:
        path.write_text(json.dumps(state, indent=1), encoding="utf-8")
    except OSError as exc:
        log.debug("Couldn't save %s: %s", path, exc)


def _release(data: dict, repo: str) -> Release:
    tag = str(data.get("tag_name") or "")
    numbers = parse_version(tag)  # "v0.5.0-10" (a build of main) is COCFARM 0.5.0
    page = str(data.get("html_url") or "")
    release = Release(".".join(map(str, numbers)) if len(numbers) == 3 else tag.lstrip("v"),
                      page if _github_url(page) else f"https://github.com/{repo}/releases")
    for asset in data.get("assets") or []:
        name = asset.get("name")
        download = str(asset.get("browser_download_url") or "")
        download = download if _github_url(download) else ""  # (not GitHub: not trusted)
        size = int(asset.get("size") or 0)
        digest = str(asset.get("digest") or "")
        sha = digest.split(":", 1)[1].lower() if digest.startswith("sha256:") else ""
        sha = sha if SHA256_RE.fullmatch(sha) else ""
        if name == ASSET:
            release.download, release.size, release.sha256 = download, size, sha
        elif name == FILES and download and sha:
            release.files, release.files_size, release.files_sha256 = download, size, sha
        elif isinstance(name, str) and PART_RE.fullmatch(name) and download and sha:
            release.parts[PART_RE.fullmatch(name).group(1)] = {"download": download, "size": size, "sha256": sha}
    return release


def _parts_trusted(release: Release) -> bool:
    """The release's list and parts all on GitHub with a SHA-256 (or none)."""
    if not release.files:
        return True
    if not (_github_url(release.files) and SHA256_RE.fullmatch(release.files_sha256 or "")
            and isinstance(release.parts, dict)):
        return False
    return all(isinstance(part, dict) and _github_url(part.get("download", ""))
               and SHA256_RE.fullmatch(str(part.get("sha256", ""))) and isinstance(part.get("size"), int)
               for part in release.parts.values())


def _header(headers: dict[str, str], name: str) -> str:
    return next((v for k, v in headers.items() if k.lower() == name.lower()), "")


def _wait_until(headers: dict[str, str], now: float) -> float:
    """When GitHub says to try again, after a 403/429."""
    retry = _header(headers, "Retry-After")
    if retry.isdigit():
        return now + int(retry)
    if _header(headers, "X-RateLimit-Remaining") == "0" and _header(headers, "X-RateLimit-Reset").isdigit():
        return float(_header(headers, "X-RateLimit-Reset")) + 5
    return now + 3600  # a secondary limit with no time given: GitHub asks for at least a minute; wait an hour


def _at(when: float) -> str:
    return time.strftime("%H:%M", time.localtime(when))


def check(repo: str, current: str = __version__, *, force: bool = False, state_path: Path | None = None,
          now: Callable[[], float] = time.time, get: Callable[[str, dict], Response] | None = None) -> Check:
    """Is a newer release of ``repo`` ("owner/name") out than ``current``?

    Asks GitHub at most every :data:`CHECK_EVERY` seconds (``force``: at most
    every :data:`MIN_GAP`), never while it says the limit is used up, and
    never fails: offline or any other trouble just leaves the last answer.
    """
    if not repo:
        return Check(None, "Update checks are off.")
    if not REPO_RE.fullmatch(repo):
        return Check(None, 'Update checks are off: the repository in settings must look like "owner/name".')
    state_path = state_path or STATE
    state = _load(state_path)
    if state.get("repo") != repo:
        state = {"repo": repo}
    t = now()
    gap = MIN_GAP if force else CHECK_EVERY
    if t < state.get("wait_until", 0):
        note = f"GitHub asked COCFARM to wait: it checks again after {_at(state['wait_until'])}."
    elif t - state.get("checked", 0) < gap and "checked" in state:
        note = ""
    else:
        url = f"https://api.github.com/repos/{repo}/releases/latest"
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if state.get("etag") and state.get("latest"):
            headers["If-None-Match"] = state["etag"]
        note = ""
        try:
            status, answer, body = (get or _get)(url, headers)
        except Exception as exc:  # offline, DNS, timeout...
            log.debug("Update check failed: %s", exc)
            return _answer(state, current, "Couldn't reach GitHub. Check your internet connection.")
        if status == 200:
            try:
                state["latest"] = asdict(_release(json.loads(body), repo))
            except (ValueError, TypeError, AttributeError) as exc:
                log.debug("Odd answer from GitHub: %s", exc)
            state["etag"] = _header(answer, "ETag")
            state["checked"] = t
        elif status == 304:  # nothing new, and free
            state["checked"] = t
        elif status in (403, 429):
            state["wait_until"] = _wait_until(answer, t)
            note = f"GitHub asked COCFARM to wait: it checks again after {_at(state['wait_until'])}."
            log.info("GitHub rate limit: next update check after %s", _at(state["wait_until"]))
        elif status == 404:  # no releases yet (or the repository is private)
            state.pop("latest", None)
            state["checked"] = t
        else:
            log.debug("Update check: GitHub answered %s", status)
            note = "GitHub didn't answer properly. Try again later."
        _save(state_path, state)
    return _answer(state, current, note)


def _answer(state: dict, current: str, note: str) -> Check:
    latest = state.get("latest")
    try:
        release = Release(**latest) if isinstance(latest, dict) else None
    except TypeError:  # (a state file written by something else)
        release = None
    if release and ((release.download and not _github_url(release.download))
                    or (release.sha256 and not SHA256_RE.fullmatch(release.sha256))):
        # The remembered answer was tampered with, or written before these
        # checks: fail closed rather than offer an untrusted download.
        log.warning("Update ignoring a remembered release whose download isn't trusted")
        return Check(None, note or f"You have the newest COCFARM ({current}).")
    if release and not _parts_trusted(release):  # the same for its parts: only the whole zip then
        log.warning("Update ignoring a remembered release's parts: they aren't trusted")
        release.files, release.files_size, release.files_sha256, release.parts = "", 0, "", {}
    if release and release.version == state.get("skip"):  # gone back from (farmbot/recovery.py)
        return Check(None, note or f"COCFARM {release.version} didn't start on this PC, so it isn't offered. "
                               "The next version will be.")
    if release and parse_version(release.version) > parse_version(current):
        return Check(release, note or f"COCFARM {release.version} is out.")
    return Check(None, note or f"You have the newest COCFARM ({current}).")


def download(release: Release, folder: Path | None = None, progress: Callable[[int, int], None] | None = None,
             cancel: threading.Event | None = None, opener: Callable[[str, dict], object] | None = None) -> Path:
    """Download the release's zip into ``folder`` and check it. A part
    download left from last time is resumed rather than started over."""
    if not release.download:
        raise UpdateError("This release has no COCFARM-windows.zip to download.")
    if not _github_url(release.download):
        raise UpdateError("That update's download isn't from GitHub, so it won't be used.")
    if not SHA256_RE.fullmatch(release.sha256 or ""):
        raise UpdateError("That update lists no checksum to check the download against, so it won't be used.")
    folder = folder or WORK
    folder.mkdir(exist_ok=True)
    zip_path = folder / f"COCFARM-{release.version}.zip"
    if zip_path.exists() and _matches(zip_path, release.size, release.sha256):
        return zip_path
    if release.size and shutil.disk_usage(folder).free < release.size * 4:
        raise UpdateError(f"Not enough free disk space: the update needs about {release.size * 4 // 2**20} MB.")
    return _download(release.download, release.size, release.sha256, zip_path, progress, cancel, opener)


def _download(url: str, size: int, sha256: str, path: Path, progress, cancel, opener, limit: int = MAX_DOWNLOAD
              ) -> Path:
    """``url`` saved as ``path`` once its SHA-256 (and size) match, resumed
    after a dropped connection."""
    if path.exists() and _matches(path, size, sha256):
        return path
    part = path.with_suffix(".part")
    for attempt in range(4):
        try:
            _fetch(url, size, part, progress, cancel, opener or _open, limit)
            break
        except (OSError, urllib.error.URLError) as exc:  # a dropped connection: carry on from where it stopped
            if attempt == 3 or (cancel and cancel.is_set()):
                raise UpdateError(f"The download kept failing ({exc}). Try again later.") from exc
            log.info("Update download interrupted (%s): resuming", exc)
            time.sleep(2 * (attempt + 1))
    if cancel and cancel.is_set():
        raise UpdateError("Download cancelled.")
    if not _matches(part, size, sha256):
        part.unlink(missing_ok=True)
        raise UpdateError("The download was damaged (its checksum doesn't match). Try again.")
    part.replace(path)
    return path


def _open(url: str, headers: dict[str, str]):
    request = urllib.request.Request(url, headers={"User-Agent": "COCFARM", "Accept": "application/octet-stream",
                                                   **headers})
    return urllib.request.urlopen(request, timeout=TIMEOUT)  # nosec B310


def _fetch(url: str, size: int, part: Path, progress, cancel, open_, limit: int = MAX_DOWNLOAD) -> None:
    have = part.stat().st_size if part.exists() else 0
    if size and have >= size:
        have = 0
        part.unlink()
    headers = {"Range": f"bytes={have}-"} if have else {}
    with open_(url, headers) as response:
        final = getattr(response, "geturl", lambda: url)()
        if not _github_url(final):  # (a redirect off GitHub: not the update any more)
            raise UpdateError("That update's download left GitHub, so it won't be used.")
        if have and getattr(response, "status", 200) != 206:  # the server sent the whole file again
            have = 0
        total = size or have + int(_header(dict(response.headers), "Content-Length") or 0)
        limit = size or limit  # (more than the release says: not this download)
        with part.open("ab" if have else "wb") as out:
            done = have
            while not (cancel and cancel.is_set()):
                chunk = response.read(CHUNK)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if done > limit:
                    raise UpdateError("The download is bigger than the release says it is; stopping there.")
                if progress:
                    progress(done, total)


def _matches(path: Path, size: int, sha256: str) -> bool:
    """Fail closed: only a listed 64-hex SHA-256 (and the listed size, when
    there is one) can say a download is the release's."""
    if not SHA256_RE.fullmatch(sha256 or ""):
        return False
    if size and path.stat().st_size != size:
        return False
    return _sha256(path) == sha256


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def part_of(path: str) -> str:
    """The release part a file of COCFARM (``path`` from its folder, with
    "/") ships in: files that change together go together."""
    names = path.split("/")
    if names[0] == "templates" and len(names) > 1:
        return "templates"
    if names[0] != "_internal" or len(names) == 1 or (len(names) > 2 and names[1] in OWN):
        return "app"
    # Remade by every build even when nothing in them changed (Python's own modules, packed;
    # pip's record of a package): with the app, so they don't pull a whole library part along.
    if names[1] == "base_library.zip" or names[1].endswith(".dist-info"):
        return "app"
    if len(names) > 2 and names[1] in LIBRARIES:
        return names[1].lower()
    return "runtime"


def write_parts(app: Path, dist: Path) -> Path:
    """For the build: ``app``'s files in parts (COCFARM-part-*.zip) and their
    list (COCFARM-files.json), in ``dist``. Returns the list."""
    files: list[list] = []
    parts: dict[str, list[tuple[Path, str]]] = {}
    for path in sorted(app.rglob("*")):
        if path.is_file():
            name = path.relative_to(app).as_posix()
            files.append([name, path.stat().st_size, _sha256(path), part_of(name)])
            parts.setdefault(part_of(name), []).append((path, name))
    for part, members in parts.items():
        with zipfile.ZipFile(dist / PART.format(part), "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for path, name in members:
                archive.write(path, name)
    listing = dist / FILES
    listing.write_text(json.dumps({"version": __version__, "files": files}, indent=0), encoding="utf-8")
    return listing


def stage(release: Release, app: Path | None = None, folder: Path | None = None,
          progress: Callable[[int, int], None] | None = None, cancel: threading.Event | None = None,
          opener: Callable[[str, dict], object] | None = None) -> Path:
    """The new version, whole, in ``folder/new``: only its changed parts
    downloaded when the release lists its files, else (or if that goes
    wrong) the whole zip. Returns its COCFARM folder, for :func:`install`."""
    folder = folder or WORK
    if release.files and release.parts:
        try:
            return _stage_changes(release, app or Path(sys.executable).parent, folder, progress, cancel, opener)
        except (UpdateError, OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            if cancel and cancel.is_set():
                raise UpdateError("Download cancelled.") from exc
            log.info("Update: getting only the changed files didn't work (%s); downloading the whole update", exc)
    return unpack(download(release, folder, progress, cancel, opener), folder)


def _stage_changes(release: Release, app: Path, folder: Path, progress, cancel, opener) -> Path:
    if not _parts_trusted(release):
        raise UpdateError("The release's file list isn't trusted.")
    (folder / "parts").mkdir(parents=True, exist_ok=True)
    listing = _download(release.files, release.files_size, release.files_sha256,
                        folder / "parts" / f"COCFARM-files-{release.files_sha256[:16]}.json", None, cancel,
                        opener, MAX_LIST)
    files = _read_listing(listing, release)
    changed = {entry for entry in files if not _same(app / entry[0], entry[1], entry[2])}
    needed = sorted({entry[3] for entry in changed})
    total = sum(release.parts[name]["size"] for name in needed)
    if total > MAX_DOWNLOAD:
        raise UpdateError("The parts add up to more than an update can be.")
    room = total + sum(entry[1] for entry in files)
    if shutil.disk_usage(folder).free < room * 2:
        raise UpdateError(f"Not enough free disk space: the update needs about {room * 2 // 2**20} MB.")
    zips: dict[str, Path] = {}
    done = 0
    for name in needed:
        part = release.parts[name]
        report = (lambda d, t, base=done: progress(base + d, total)) if progress else None
        zips[name] = _download(part["download"], part["size"], part["sha256"],
                               folder / "parts" / f"COCFARM-part-{name}-{part['sha256'][:16]}.zip",
                               report, cancel, opener)
        done += part["size"]
    target = folder / "new"
    shutil.rmtree(target, ignore_errors=True)
    staged = target / "COCFARM"
    with ExitStack() as stack:
        archives = {name: stack.enter_context(zipfile.ZipFile(path)) for name, path in zips.items()}
        for entry in files:
            path, size, sha256, name = entry
            out = staged / path
            out.parent.mkdir(parents=True, exist_ok=True)
            if entry in changed:
                with archives[name].open(path) as src, out.open("wb") as dst:
                    _copy_at_most(src, dst, size)
            else:
                shutil.copy2(app / path, out)
            if not (out.stat().st_size == size and _sha256(out) == sha256):
                raise UpdateError(f"{path} in the download isn't the release's.")
    return staged


def _same(path: Path, size: int, sha256: str) -> bool:
    """This COCFARM already has the release's file."""
    try:
        return path.is_file() and path.stat().st_size == size and _sha256(path) == sha256
    except OSError:
        return False


def _copy_at_most(src, dst, size: int) -> None:
    written = 0
    for chunk in iter(lambda: src.read(CHUNK), b""):
        written += len(chunk)
        if written > size:
            raise UpdateError("A file in the download is bigger than the release says.")
        dst.write(chunk)


def _safe_path(path: str) -> bool:
    """A path inside COCFARM's folder: relative, "/"-separated, no "..", no drive."""
    if not path or "\\" in path or ":" in path or path.startswith("/"):
        return False
    return all(name not in ("", ".", "..") for name in path.split("/"))


def _read_listing(listing: Path, release: Release) -> list[tuple[str, int, str, str]]:
    try:
        data = json.loads(listing.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UpdateError("The release's file list can't be read.") from exc
    entries = data.get("files") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise UpdateError("The release's file list has no files.")
    files, seen = [], set()
    for entry in entries:
        ok = isinstance(entry, list) and len(entry) == 4
        if ok:
            path, size, sha256, name = entry
            ok = (isinstance(path, str) and _safe_path(path) and path.lower() not in seen
                  and isinstance(size, int) and not isinstance(size, bool) and 0 <= size <= MAX_DOWNLOAD
                  and isinstance(sha256, str) and bool(SHA256_RE.fullmatch(sha256))
                  and isinstance(name, str) and name in release.parts)
        if not ok:
            raise UpdateError(f"The release's file list has an unexpected entry ({str(entry)[:80]}).")
        seen.add(path.lower())
        files.append((path, size, sha256, name))
    if EXE.lower() not in seen:
        raise UpdateError("The release's file list has no COCFARM.exe.")
    return files


def unpack(zip_path: Path, folder: Path | None = None) -> Path:
    """Extract the zip into ``folder/new`` and return its COCFARM folder."""
    target = (folder or WORK) / "new"
    shutil.rmtree(target, ignore_errors=True)
    try:
        with zipfile.ZipFile(zip_path) as archive:
            names = archive.namelist()
            for name in names:
                parts = Path(name).parts
                if not parts or parts[0] != "COCFARM" or ".." in parts or Path(name).is_absolute() or ":" in name:
                    raise UpdateError(f"The download has an unexpected file in it ({name}).")
            if "COCFARM/COCFARM.exe" not in names:
                raise UpdateError("The download doesn't contain COCFARM.exe.")
            archive.extractall(target)
    except zipfile.BadZipFile as exc:
        zip_path.unlink(missing_ok=True)
        raise UpdateError("The download isn't a valid zip. Try again.") from exc
    return target / "COCFARM"


INSTALLER = r"""
param([int]$ParentId, [string]$App, [string]$New, [int]$Tries = 20, [string]$Version = "", [int]$Watch = 0)
# Written by COCFARM to install an update; deleted by the next update.
$ErrorActionPreference = "Stop"
$work = Join-Path $App "_update"
$old = Join-Path $work "old"
$log = Join-Path $work "install.log"
$keep = @(@KEEP@)
function Say($text) { Add-Content -Path $log -Value "$(Get-Date -Format s)  $text" }
function Retry([scriptblock]$step) {
    # Windows or an antivirus can hold a file for a moment after COCFARM closes.
    for ($i = 1; ; $i++) { try { & $step; return } catch { if ($i -ge $Tries) { throw }; Start-Sleep -Milliseconds 500 } }
}
Say "Installing the update from $New"
try { Wait-Process -Id $ParentId -Timeout 120 -ErrorAction Stop } catch {}
Start-Sleep -Milliseconds 500
if (Test-Path $old) { Remove-Item $old -Recurse -Force }
New-Item -ItemType Directory $old | Out-Null
$moved = @(); $placed = @()
function Undo {
    foreach ($name in $placed) { $path = Join-Path $App $name; Retry { if (Test-Path $path) { Remove-Item $path -Recurse -Force } } }
    foreach ($name in $moved) { Retry { Move-Item (Join-Path $old $name) (Join-Path $App $name) -Force } }
}
$swapped = $false
try {
    foreach ($item in Get-ChildItem $New -Force) {
        if ($keep -contains $item.Name) { continue }
        $target = Join-Path $App $item.Name
        if (Test-Path $target) { Retry { Move-Item $target $old }; $moved += $item.Name }
        Retry { Move-Item $item.FullName $target }; $placed += $item.Name
    }
    # Shipped pictures are refreshed; pictures you added stay.
    $pictures = Join-Path $New "templates"
    if (Test-Path $pictures) { Copy-Item (Join-Path $pictures "*") (Join-Path $App "templates") -Recurse -Force }
    Say "Updated"
    $swapped = $true
} catch {
    Say "Failed: $_. Putting the old version back."
    try { Undo } catch { Say "Couldn't put everything back: $_" }
}
$exe = Join-Path $App "@EXE@"
if (-not ($swapped -and $Watch -gt 0 -and $Version)) { Start-Process $exe -WorkingDirectory $App; exit }
# The new version has $Watch seconds to show its window (it notes "started" in update.json then).
# If it closes before that, it can't start here: the old version is put back and opened instead.
$state = Join-Path $App "update.json"
function Started { try { (Get-Content $state -Raw -Encoding UTF8 | ConvertFrom-Json).started -eq $Version } catch { $false } }
$env:COCFARM_WATCHED = [string]([DateTimeOffset]::UtcNow.ToUnixTimeSeconds() + $Watch)  # (it leaves this to us)
try {
    $process = Start-Process $exe -WorkingDirectory $App -PassThru
    $null = $process.Handle  # (or its exit code isn't kept)
    $until = (Get-Date).AddSeconds($Watch)
    while (-not $process.HasExited -and -not (Started) -and (Get-Date) -lt $until) { Start-Sleep -Milliseconds 500 }
    # (Exit code 0: it closed on purpose, such as handing over to a COCFARM already open.)
    if (-not $process.HasExited -or (Started) -or $process.ExitCode -eq 0) { Say "COCFARM $Version started"; exit }
    Say "COCFARM $Version closed before its window showed (exit code $($process.ExitCode)). Putting the old version back."
} catch {
    Say "COCFARM $Version couldn't be opened: $_. Putting the old version back."
}
Remove-Item Env:COCFARM_WATCHED -ErrorAction SilentlyContinue
try {
    Undo
    # Not offered again, and the old version says what happened.
    $saved = if (Test-Path $state) { Get-Content $state -Raw -Encoding UTF8 | ConvertFrom-Json } else { New-Object psobject }
    $saved | Add-Member -Force -NotePropertyName skip -NotePropertyValue $Version
    $saved | Add-Member -Force -NotePropertyName rolled_back -NotePropertyValue $Version
    [IO.File]::WriteAllText($state, ($saved | ConvertTo-Json -Depth 20))  # (UTF-8 without a BOM)
    Say "Back on the old version"
} catch { Say "Couldn't put the old version back: $_" }
Start-Process $exe -WorkingDirectory $App
"""


def install(staged: Path, app: Path | None = None, version: str = "", state_path: Path | None = None,
            launch: Callable[[list[str]], object] | None = None, watch: int = WATCH) -> None:
    """Start the installer for the unpacked ``staged`` folder. The caller
    must quit COCFARM straight after, so its files can be replaced.
    ``watch``: seconds the new version has to show its window, or closing
    before that puts this version back (0: not watched)."""
    app = (app or Path(sys.executable).parent).resolve()
    script = app / "_update" / "install.ps1"  # next to the program, wherever COCFARM was started from
    script.parent.mkdir(exist_ok=True)
    keep = ", ".join(f'"{name}"' for name in sorted(KEEP))
    script.write_text(INSTALLER.replace("@KEEP@", keep).replace("@EXE@", EXE), encoding="utf-8-sig")
    state_path = state_path or STATE
    state = _load(state_path)
    state["installing"] = {"from": __version__, "to": version}
    _save(state_path, state)
    command = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden",
               "-File", str(script), "-ParentId", str(os.getpid()), "-App", str(app), "-New", str(staged.resolve()),
               "-Version", version, "-Watch", str(watch if version else 0)]
    if launch:
        launch(command)
        return
    # A hidden console (PowerShell quits at once without one), in its own group so it outlives COCFARM;
    # out of COCFARM's job too when Windows allows, or closing COCFARM could end it.
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    try:
        subprocess.Popen(command, cwd=str(app), close_fds=True,
                         creationflags=flags | getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0))
    except OSError:
        subprocess.Popen(command, cwd=str(app), creationflags=flags, close_fds=True)


def restart_command(pid: int | None = None, argv: list[str] | None = None, cwd: str | None = None) -> list[str]:
    """A hidden PowerShell that waits for this COCFARM to close, then opens it
    again as it was started (the same program, folder and arguments). It
    must wait: a COCFARM opened while one is open hands over to it and quits."""
    argv = list(sys.argv if argv is None else argv)
    if getattr(sys, "frozen", False) or not argv or not argv[0].lower().endswith(".py"):
        program, args = sys.executable, argv[1:]  # COCFARM.exe
    else:
        program, args = sys.executable, argv  # python <script> ...
        quiet = Path(program).with_name("pythonw.exe")  # (python.exe would open a console window beside it)
        if Path(program).name.lower() == "python.exe" and quiet.exists():
            program = str(quiet)

    def quoted(text: str) -> str:
        return "'" + text.replace("'", "''") + "'"

    script = (f"Wait-Process -Id {pid or os.getpid()} -ErrorAction SilentlyContinue; "
              f"Start-Process -FilePath {quoted(program)} -WorkingDirectory {quoted(cwd or os.getcwd())}"
              + (f" -ArgumentList {quoted(subprocess.list2cmdline(args))}" if args else ""))
    return ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden",
            "-Command", script]


def restart(launch: Callable[[list[str]], object] | None = None) -> None:
    """Open COCFARM again once it closes. The caller must quit straight after."""
    command = restart_command()
    if launch:
        launch(command)
        return
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    try:
        subprocess.Popen(command, close_fds=True,
                         creationflags=flags | getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0))
    except OSError:
        subprocess.Popen(command, close_fds=True, creationflags=flags)


def finished_install(state_path: Path | None = None, folder: Path | None = None,
                     current: str = __version__) -> str | None:
    """After an update: what to tell the user (once), and tidy up."""
    state_path, folder = state_path or STATE, folder or WORK
    state = _load(state_path)
    installing = state.pop("installing", None)
    rolled_back = state.pop("rolled_back", None)
    if not installing:
        return None
    _save(state_path, state)
    for leftover in ("new", "old", "parts"):
        shutil.rmtree(folder / leftover, ignore_errors=True)
    for zip_path in folder.glob("COCFARM-*.zip"):
        zip_path.unlink(missing_ok=True)
    if rolled_back:
        return (f"COCFARM {rolled_back} couldn't start on this PC, so COCFARM {current} was put back. "
                f"{rolled_back} won't be offered again; the next version will be.")
    if installing.get("to") and parse_version(current) >= parse_version(installing["to"]):
        return f"Updated to COCFARM {current}."
    return f"The update didn't install, so you still have COCFARM {current}. Details: {folder / 'install.log'}"
