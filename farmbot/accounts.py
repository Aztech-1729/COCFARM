"""Settings per Clash of Clans account, picked by the player name.

The village shows the player's name at the top left (the same spot in both
villages). A profile keeps a picture of it, the white letters cut out of the
scenery behind them, and accounts are told apart by that picture. A new
account's profile is named after it: Windows' own OCR reads the name once
(``ocr.ps1``). Each profile is ``profiles/<name>.toml`` (a whole settings
file) plus ``<name>.png`` next to the main settings file. What belongs to
the PC rather than the account (the emulator, the screen regions,
notifications, the window's look) stays in the main file.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
from dataclasses import fields
from difflib import SequenceMatcher
from pathlib import Path
from collections.abc import Callable

import cv2
import numpy as np

from farmbot import imagefile
from farmbot.config import Config, load_config, save_config

log = logging.getLogger(__name__)

BASE_HEIGHT = 672  # names are compared at this screen height (the HUD scales with it)
NAME_AREA = (92, 38, 220, 26)  # x, y, w, h at BASE_HEIGHT: just right of the level badge
WHITE_SAT, WHITE_VAL = 60, 200  # the letters: near white
LEAST_PIXELS = 25  # fewer letter pixels than this: no name in view (a window over it)
MOST_FILL = 0.7  # letters leave gaps; a solid block is something else
START_SLACK = 12  # the name starts at the left of the area
ICON_START_SLACK = 24  # allow a leading colored emoji/symbol before the white letters
ICON_SAT, ICON_VAL, ICON_MIN_PIXELS = 100, 180, 10  # saturated bright pixels marking a leading emoji
WORD_GAP = 9  # wider gaps end the name (scenery further right)
SAME = 0.85  # this alike: the same name (one letter apart in a short name is about 0.7-0.9)
DIFFERENT = 0.7  # less alike than this: another name (in between: not sure)
# Names one letter apart ("Ivan 1.0", "Ivan 2.0") are over 0.85 alike as a
# whole: they're told apart letter by letter, in windows this share of the
# name's height wide (about a narrow letter). The same name's worst window
# stays over 0.8; one letter changed puts it under 0.55.
LETTER_WIDTH = 0.4
LETTERS_SAME = 0.72  # each window at least this alike: maybe the same name
LETTERS_DIFFERENT = 0.62  # a window less alike than this: another name

OCR_SCRIPT = Path(__file__).parent / "ocr.ps1"
OCR_ZOOM = 4  # the letters are about 12 px tall: Windows reads them better bigger
PICTURE_ZOOM = 3  # (the name as it shows: read best a little less big)
NAME_ROOM = 12  # px either side of the name in its picture
OCR_TIMEOUT = 30.0

# Kept in the main settings file, shared by every profile.
SHARED_SECTIONS = ("device", "regions", "notify", "profiles", "ai", "web")  # (this PC's: every account's)
SHARED_BOT = ("theme", "language", "templates", "threshold", "update_repo", "check_updates")


def name_mask(screen: np.ndarray) -> np.ndarray | None:
    """The player name's letters as a 0/255 mask trimmed to them, or None
    when no name shows there."""
    found = _name(screen)
    return found[0] if found else None


def name_picture(screen: np.ndarray) -> np.ndarray | None:
    """The player name as it shows (grey, a little room around it): what
    the name is read from. The mask loses thick letters' insides (a W or
    an H reads as something else); this doesn't."""
    found = _name(screen)
    return found[1] if found else None


def _name(screen: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    scale = screen.shape[0] / BASE_HEIGHT
    x, y, w, h = (round(v * scale) for v in NAME_AREA)
    area = screen[y:y + h, x:x + w]
    if area.size == 0:
        return None
    if scale != 1:
        area = cv2.resize(area, (NAME_AREA[2], NAME_AREA[3]), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(area, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 1] < WHITE_SAT) & (hsv[..., 2] > WHITE_VAL)).astype(np.uint8) * 255
    columns = np.flatnonzero(mask.any(axis=0))
    if not len(columns) or columns[0] > ICON_START_SLACK:
        return None
    end = columns[0]
    for col in columns[1:]:
        if col - end > WORD_GAP:
            break
        end = col
    left, right = columns[0], end + 1
    mask = mask[:, left:right]
    rows = np.flatnonzero(mask.any(axis=1))
    if rows[0] == 0 or rows[-1] == mask.shape[0] - 1:
        return None  # running off the area: a window or a white wall, not one line of letters
    if left > START_SLACK:
        # Allow a leading colored emoji/symbol (e.g. lightning bolts) inside the letter band.
        prefix = hsv[rows[0]:rows[-1] + 1, :left]
        if np.count_nonzero((prefix[..., 1] > ICON_SAT) & (prefix[..., 2] > ICON_VAL)) < ICON_MIN_PIXELS:
            return None
    mask = mask[rows[0]:rows[-1] + 1]
    if not LEAST_PIXELS <= np.count_nonzero(mask) <= MOST_FILL * mask.size:
        return None
    grey = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)[:, max(left - NAME_ROOM, 0):right + NAME_ROOM]
    return mask, grey


def likeness(a: np.ndarray, b: np.ndarray) -> float:
    """0-1: how alike two name masks are: the letters' overlap (shared over
    either's), at the best of a pixel's shift either way; and no more than
    their least alike letter allows (see ``LETTER_WIDTH``): a letter
    plainly another puts it under DIFFERENT, one unsure under SAME."""
    whole, letters = _compare(a, b)
    if letters < LETTERS_DIFFERENT:
        return min(whole, DIFFERENT * letters / LETTERS_DIFFERENT)
    if letters < LETTERS_SAME:
        return min(whole, (SAME + DIFFERENT) / 2)
    return whole


def _compare(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """How alike two name masks are as a whole, and in their least alike
    window of a letter's width (both 0-1)."""
    if abs(a.shape[1] - b.shape[1]) > max(3, 0.08 * max(a.shape[1], b.shape[1])):
        return 0.0, 0.0
    if abs(a.shape[0] - b.shape[0]) > 2:
        return 0.0, 0.0
    # Softened edges: a letter's outline a pixel wider (another screen
    # size's resampling) costs little.
    h, w = max(a.shape[0], b.shape[0]) + 2, max(a.shape[1], b.shape[1]) + 2
    fixed = np.zeros((h, w), np.float32)
    fixed[1:1 + a.shape[0], 1:1 + a.shape[1]] = a > 0
    fixed = cv2.GaussianBlur(fixed, (3, 3), 0)
    best, aligned = -1.0, fixed
    for dy in range(3):
        for dx in range(3):
            moved = np.zeros((h, w), np.float32)
            moved[dy:dy + b.shape[0], dx:dx + b.shape[1]] = b > 0
            moved = cv2.GaussianBlur(moved, (3, 3), 0)
            whole = float(np.minimum(fixed, moved).sum() / max(1e-6, np.maximum(fixed, moved).sum()))
            if whole > best:
                best, aligned = whole, moved
    width = max(5, round(LETTER_WIDTH * h))
    worst = 1.0
    for x in range(0, w - width + 1, max(1, width // 3)):
        union = np.maximum(fixed[:, x:x + width], aligned[:, x:x + width]).sum()
        if union < 0.15 * width * h:
            continue  # (a gap between words)
        worst = min(worst, float(np.minimum(fixed[:, x:x + width], aligned[:, x:x + width]).sum() / union))
    return best, worst


def namer_for(picture: np.ndarray | None) -> Callable[[np.ndarray], str]:
    """Reads a name: from ``picture`` (:func:`name_picture`), else (or if
    that reads nothing) from the mask it's given."""
    def read(mask: np.ndarray) -> str:
        return (read_name(picture) if picture is not None else "") or read_name(mask)
    return read


def _safe(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name).strip().rstrip(".")


def read_name(mask: np.ndarray) -> str:
    """The player name in ``mask`` (or, better, its :func:`name_picture`),
    read by Windows' OCR ("" if it can't: unusual letters, or not Windows
    10 or later)."""
    if len(np.unique(mask)) > 2:  # the name as it shows
        picture = cv2.resize(mask, None, fx=PICTURE_ZOOM, fy=PICTURE_ZOOM, interpolation=cv2.INTER_CUBIC)
        picture = cv2.copyMakeBorder(picture, 30, 30, 30, 30, cv2.BORDER_REPLICATE)
    else:
        picture = 255 - cv2.resize(mask, None, fx=OCR_ZOOM, fy=OCR_ZOOM, interpolation=cv2.INTER_CUBIC)
        picture = cv2.copyMakeBorder(picture, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)  # dark letters on white
    out = _ocr(picture)
    if out is None:
        return ""
    name = " ".join(out.split())
    log.info("Player name read as %r", name)
    return name


def _ocr(picture: np.ndarray, lines: bool = False) -> str | None:
    """What Windows' OCR reads in ``picture`` (``ocr.ps1``), or None if it
    couldn't run."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "text.png"
        imagefile.write(str(path), picture)
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
                 str(OCR_SCRIPT), str(path), *(["-Lines"] if lines else [])],
                capture_output=True, timeout=OCR_TIMEOUT, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired) as exc:
            log.info("Couldn't read the text: %s", exc)
            return None
    return out.stdout.decode("utf-8", "replace") if out.returncode == 0 else None


def parse_lines(out: str, zoom: float = 1.0) -> list[tuple[int, int, int, int, str]]:
    """``ocr.ps1 -Lines``'s output: each line's (x, y, w, h, text), divided
    by ``zoom`` (the picture was read that much bigger)."""
    found = []
    for row in out.splitlines():
        box, _, text = row.partition("\t")
        numbers = box.split()
        if len(numbers) != 4 or not text.strip():
            continue
        try:
            x, y, w, h = (round(int(n) / zoom) for n in numbers)
        except ValueError:
            continue
        found.append((x, y, w, h, text.strip()))
    return found


def read_lines(picture: np.ndarray, zoom: float = 1.0) -> list[tuple[int, int, int, int, str]]:
    """The lines of text Windows' OCR reads in ``picture`` (read ``zoom``
    times bigger: small letters read better), each (x, y, w, h, text) in
    ``picture``'s pixels. [] if it read none or can't (before Windows 10)."""
    if zoom != 1:
        picture = cv2.resize(picture, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    out = _ocr(picture, lines=True)
    return parse_lines(out, zoom) if out else []


class Profiles:
    """The profiles kept in ``folder``."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)

    @classmethod
    def beside(cls, config_path: str | Path) -> Profiles:
        """The profiles folder for the settings file ``config_path`` (shared by
        every farm's window)."""
        folder = Path(config_path).resolve().parent
        if folder.parent.name == "instances":  # another window's (farmbot/instances.py): they're shared
            folder = folder.parent.parent
        return cls(folder / "profiles")

    def names(self) -> list[str]:
        """Every profile's name, sorted without regard to case."""
        if not self.folder.is_dir():
            return []
        return sorted((p.stem for p in self.folder.glob("*.toml")), key=str.lower)

    def path(self, name: str) -> Path:
        """The profile's settings file."""
        return self.folder / f"{name}.toml"

    def picture_path(self, name: str) -> Path:
        """The profile's picture (what tells its account apart on screen)."""
        return self.folder / f"{name}.png"

    def village_path(self, name: str) -> Path:
        """The account's village export (``farmbot/townhall.py``)."""
        return self.folder / f"{name}.village.json"

    def army_path(self, name: str) -> Path:
        """The account's kept army and army space (``farmbot/armydata.py``)."""
        return self.folder / f"{name}.army.json"

    def mask(self, name: str) -> np.ndarray | None:
        """The profile's picture as a grey image, or None if it has none."""
        path = self.picture_path(name)
        if not path.is_file():
            return None
        picture = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
        return picture if picture is not None and picture.size else None

    def match(self, mask: np.ndarray) -> tuple[str | None, float]:
        """The profile whose name picture is most like ``mask``, and how alike."""
        best, score = None, 0.0
        for name in self.names():
            known = self.mask(name)
            if known is None:
                continue
            s = likeness(mask, known)
            if s > score:
                best, score = name, s
        return best, score

    def new_name(self, wanted: str = "") -> str:
        """``wanted`` (or Account 1, 2…), numbered if a profile has it already."""
        taken = {n.lower() for n in self.names()}
        wanted = _safe(wanted)
        if wanted and wanted.lower() not in taken:
            return wanted
        base = wanted or "Account"
        n = 2 if wanted else 1
        while f"{base} {n}".lower() in taken:
            n += 1
        return f"{base} {n}"

    def create(self, name: str, config: Config, mask: np.ndarray | None = None) -> str:
        """Makes a profile from ``config`` (and ``mask``, its picture). Returns its
        name: ``name`` made safe, or a new one."""
        name = _safe(name) or self.new_name()
        self.folder.mkdir(parents=True, exist_ok=True)
        save_config(config, self.path(name))
        if mask is not None:
            self.set_picture(name, mask)
        log.info("Made profile %s", name)
        return name

    def set_picture(self, name: str, mask: np.ndarray) -> None:
        """Saves ``mask`` as the profile's picture."""
        ok, data = cv2.imencode(".png", mask)
        if ok:
            self.picture_path(name).write_bytes(data.tobytes())

    def load(self, name: str, shared: Config) -> Config:
        """Profile ``name``'s settings, with the PC's own from ``shared``."""
        config = load_config(self.path(name))
        share(shared, config)
        return config

    def save(self, name: str, config: Config) -> None:
        """Saves ``config`` as the profile's settings."""
        self.folder.mkdir(parents=True, exist_ok=True)
        save_config(config, self.path(name))

    def copied(self, source: str, target: str, shared: Config) -> tuple[Config, Config]:
        """Profile ``target``'s settings as they are, and as a copy of
        ``source``'s would make them (nothing saved). What's only true of
        ``target``'s account (its storage sizes) stays."""
        settings = self.load(source, shared)
        before = self.load(target, shared)
        after = copy.deepcopy(before)
        take(settings, after)
        after.storage = copy.deepcopy(before.storage)
        return before, after

    def copy(self, source: str, target: str, shared: Config) -> None:
        """Give profile ``target`` the settings of ``source`` (see :meth:`copied`)."""
        self.save(target, self.copied(source, target, shared)[1])
        log.info("Copied profile %s's settings to %s", source, target)

    @property
    def supercell_ids(self) -> SupercellIds:
        """Which profile each Supercell ID of the game's Switch ID list loads."""
        return SupercellIds(self.folder / SUPERCELL_IDS)

    def rename(self, old: str, new: str) -> str:
        """Renames the profile, with its picture, village export and army. Returns the
        new name; raises ValueError if it's empty or taken."""
        new = _safe(new)
        if not new or new.lower() in {n.lower() for n in self.names() if n != old}:
            raise ValueError(f"there's already a profile called {new}" if new else "give it a name")
        moved: list[tuple[Path, Path]] = []
        try:
            for path, renamed in ((self.path(old), self.path(new)), (self.picture_path(old), self.picture_path(new)),
                                  (self.village_path(old), self.village_path(new)),
                                  (self.army_path(old), self.army_path(new))):
                if path.exists():
                    path.rename(renamed)
                    moved.append((renamed, path))
            self.supercell_ids.rename(old, new)
        except OSError:
            for renamed, orig in reversed(moved):  # (put back what moved: no split profile)
                try:
                    renamed.rename(orig)
                except OSError:
                    pass
            raise
        return new

    def delete(self, name: str) -> None:
        """Deletes the profile, its picture, village export and army."""
        for path in (self.path(name), self.picture_path(name), self.village_path(name),
                     self.army_path(name)):
            path.unlink(missing_ok=True)
        self.supercell_ids.rename(name, None)


SUPERCELL_IDS = "supercell_ids.json"
_ids_lock = threading.Lock()  # (every farm's bot runs in this program, sharing the file)


class SupercellIds:
    """Which profile each Supercell ID loads: the first line of its card in
    the game's Switch ID list (plain letters), learned when the bot switches
    to that card and sees which account came. The card's account name under
    it may be emoji, which OCR reads badly, so this is what tells the cards
    apart from one run to the next. Kept in the profiles folder, not shown."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> dict[str, str]:
        try:
            links = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {str(k): str(v) for k, v in links.items()} if isinstance(links, dict) else {}

    def get(self, key: str) -> str | None:
        return self.load().get(key) if key else None

    def link(self, key: str, profile: str) -> None:
        """The card ``key`` loads ``profile`` (and no other Supercell ID does)."""
        if not key or not profile:
            return
        with _ids_lock:
            links = self.load()
            if links.get(key) == profile and list(links.values()).count(profile) == 1:
                return
            links = {k: v for k, v in links.items() if v != profile}
            links[key] = profile
            self._save(links)

    def rename(self, old: str, new: str | None) -> None:
        """Profile ``old`` is now ``new`` (None: deleted)."""
        with _ids_lock:
            links = self.load()
            if old not in links.values():
                return
            self._save({k: new if v == old else v for k, v in links.items() if v != old or new})

    def _save(self, links: dict[str, str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(links, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        os.replace(temp, self.path)


def share(source: Config, target: Config) -> None:
    """Copy the PC's own settings (not the account's) from ``source``."""
    for section in SHARED_SECTIONS:
        setattr(target, section, getattr(source, section))
    for key in SHARED_BOT:
        setattr(target.bot, key, getattr(source.bot, key))


def take(source: Config, target: Config) -> None:
    """Put the account's settings of ``source`` into ``target`` in place
    (the bot and the window hold on to ``target``)."""
    kept = {key: getattr(target.bot, key) for key in SHARED_BOT}
    for f in fields(Config):
        if f.name not in SHARED_SECTIONS:
            setattr(target, f.name, copy.deepcopy(getattr(source, f.name)))
    for key, value in kept.items():
        setattr(target.bot, key, value)


def for_account(profiles: Profiles, config: Config, mask: np.ndarray,
                namer: Callable[[np.ndarray], str] = read_name) -> tuple[str | None, bool]:
    """The profile for the account whose name is ``mask``: a known one, or a
    new one named after the account, made from the starred profile's
    settings (``profiles.default``), else from ``config``. The first
    profile keeps its storage sizes (the settings were this account's);
    later ones read their own. (None, False) when it's too close to call.
    Returns (name, made)."""
    name, score = profiles.match(mask)
    if score >= SAME:
        return name, False
    if score >= DIFFERENT:
        log.info("Account name looks a little like %s (%.2f): not switching", name, score)
        return None, False
    read = namer(mask)
    active = config.profiles.active
    if active and read and profiles.path(active).is_file():
        # A similar OCR reading is insufficient evidence to reuse a profile.
        # Preserve Unicode and ask for a fresh frame when the mask disagrees.
        a_norm, r_norm = ("".join(c for c in text.casefold() if c.isalnum()) for text in (active, read))
        if not r_norm or SequenceMatcher(None, r_norm, a_norm).ratio() >= 0.70:
            log.info("Ambiguous profile reading, waiting for another frame")
            return None, False
    starred = config.profiles.default
    if starred and profiles.path(starred).is_file():
        fresh = profiles.load(starred, config)
    else:
        fresh = copy.deepcopy(config)
    fresh.profiles = copy.deepcopy(config.profiles)
    fresh.profiles.active = ""
    new = profiles.new_name(read)
    if not profiles.names():
        return profiles.create(new, fresh, mask), True
    fresh.storage.gold = fresh.storage.elixir = fresh.storage.dark = 0
    fresh.storage.builder_gold = fresh.storage.builder_elixir = 0
    fresh.storage.read_on = fresh.storage.builder_read_on = ""
    fresh.storage.read = fresh.storage.builder_read = True
    return profiles.create(new, fresh, mask), True


FALLBACK_NAME = re.compile(r"Account \d+")  # a profile named while the account's name couldn't be read


def read_later(profiles: Profiles, name: str, mask: np.ndarray,
               namer: Callable[[np.ndarray], str] = read_name) -> str | None:
    """Profile ``name`` is still "Account 1" (or 2...): the account's name
    couldn't be read when it was made. Read it again now; the name read,
    if it's one no other profile has, else None."""
    if not FALLBACK_NAME.fullmatch(name):
        return None
    read = _safe(namer(mask))
    if not read or FALLBACK_NAME.fullmatch(read):
        return None
    if read.lower() in {n.lower() for n in profiles.names() if n != name}:
        log.info("Player name read as %s, but another profile has that name: keeping %s", read, name)
        return None
    return read


def load_active(path: str | Path) -> Config:
    """The settings in use: the main file's, or its active profile's."""
    config = load_config(path)
    name = config.profiles.active
    profiles = Profiles.beside(path)
    if name and profiles.path(name).is_file():
        return profiles.load(name, config)
    config.profiles.active = ""
    return config


def save_active(config: Config, path: str | Path) -> None:
    """Save ``config``: the PC's settings to the main file, and the rest to
    the active profile (or, with none, all of it to the main file)."""
    name = config.profiles.active
    if not name:
        save_config(config, path)
        return
    Profiles.beside(path).save(name, config)
    main = load_config(path)
    share(config, main)
    save_config(main, path)
