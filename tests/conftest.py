"""Synthetic screens, a simulated battle and a scripted fake device, so
tests need no emulator. Real screenshots live in ``tests/fixtures``."""

from __future__ import annotations

import functools
from pathlib import Path

import random

import cv2
import numpy as np
import pytest

from farmbot import text
from farmbot.game import Game
from farmbot.geometry import Rect
from farmbot.vision import TemplateLibrary, Vision

@pytest.fixture(autouse=True)
def _army_on(monkeypatch):
    """The army feature (farmbot.army.ENABLED) is off until the next release; its tests
    run with it on. A test of the switched-off release sets it back off itself."""
    from farmbot import army

    monkeypatch.setattr(army, "ENABLED", True)


@pytest.fixture(autouse=True)
def _own_claims(tmp_path, monkeypatch):
    """Claims (farmbot.claims) go in the test's own folder, never the PC's."""
    from farmbot import claims

    monkeypatch.setattr(claims, "FOLDER", tmp_path / "claims")


@pytest.fixture(autouse=True)
def _own_base_screens(tmp_path, monkeypatch):
    """War and ranked bases kept for building pictures go in the test's own folder, never screens/."""
    from farmbot.tasks import attack

    monkeypatch.setattr(attack, "BASE_SCREENS", tmp_path / "bases")


@pytest.fixture(autouse=True)
def _own_star_log(tmp_path, monkeypatch):
    """The star battles' log (farmbot/starlog.py) goes in the test's own folder, never beside attacks.csv."""
    from farmbot import starlog

    monkeypatch.setattr(starlog, "path", lambda cfg: tmp_path / starlog.NAME)


@pytest.fixture(autouse=True)
def _own_learner_and_autotrain(tmp_path, monkeypatch):
    """Isolate BattleLearner, hard/positive example captures, and autotrain state from live data."""
    from farmbot import autotrain, learner

    resolve = learner.learner_path
    monkeypatch.setattr(learner, "learner_path", lambda cfg: resolve(cfg) if getattr(cfg, "home", None) else tmp_path / learner.LEARNER_FILE)
    monkeypatch.setattr(learner, "HARD_EXAMPLES_DIR", tmp_path / "hard_examples")
    monkeypatch.setattr(autotrain, "POSITIVE_EXAMPLES_DIR", tmp_path / "positive_examples")
    monkeypatch.setattr(autotrain, "STATE_FILE", tmp_path / "autotrain_state.json")


@pytest.fixture(autouse=True)
def _no_ocr_on_unknown_screens(monkeypatch):
    """Unknown screens' words aren't read (Windows' OCR) unless a test says what they are."""
    from farmbot import wordbuttons

    monkeypatch.setattr(wordbuttons, "read", lambda image: [])


@pytest.fixture(autouse=True)
def _no_ending_services(monkeypatch):
    """Tests never end a program on the PC (MuMu's hang ends LDPlayer's leftover service)."""
    from farmbot import mumu

    monkeypatch.setattr(mumu, "_end_rivals", lambda: False)


@pytest.fixture(autouse=True)
def _no_open_instance_looks(monkeypatch):
    """Tests never ask the PC's emulators which instances are open (the Farms page does, every few seconds)."""
    from farmbot import open_now

    monkeypatch.setattr(open_now, "open_choices", list)


@pytest.fixture(autouse=True)
def _no_closing_windows(monkeypatch):
    """Tests never close a window on the PC (LDPlayer's ad windows)."""
    from farmbot import ldplayer

    monkeypatch.setattr(ldplayer, "_ad_windows", list)
    monkeypatch.setattr(ldplayer, "_close_window", lambda hwnd: None)
    monkeypatch.setattr(ldplayer, "start_ad_watch", lambda installs: None)


_GUI_FILES = {"test_gui.py", "test_onboarding.py", "test_splash_reveal.py"}
_GUI_WORDS = ("FarmbotWindow", "create_app", "QApplication")


def pytest_collection_modifyitems(config, items):
    """Window tests get the "gui" mark: they are most of the run's time, so
    ``pytest -m "not gui"`` gives a quick check without them."""
    import inspect

    for item in items:
        function = getattr(item, "function", None)
        if function is None:
            continue
        if Path(str(item.fspath)).name in _GUI_FILES or "app" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.gui)
            continue
        try:
            source = inspect.getsource(function)
        except (OSError, TypeError):
            continue
        if any(word in source for word in _GUI_WORDS):
            item.add_marker(pytest.mark.gui)


# Tests run in parallel (pytest-xdist, one process per core): OpenCV's own
# threads would only make the processes fight over the same cores.
cv2.setNumThreads(1)

SCREEN_W, SCREEN_H = 2000, 920
GLYPH_W, GLYPH_H = 22, 30
FIXTURES = Path(__file__).parent / "fixtures"
REPO_TEMPLATES = Path(__file__).parent.parent / "templates"


def fixture(name: str) -> np.ndarray:
    """A real game screenshot. They aren't published (they show other
    players), so tests that need one are skipped where it's missing."""
    path = FIXTURES / name
    if not path.is_file():
        pytest.skip(f"screenshot {name} not available")
    return _decoded(path).copy()  # a copy: tests draw on them


@functools.lru_cache(maxsize=32)  # bounded: 16 test processes each keep their own
def _decoded(path: Path) -> np.ndarray:
    """Each screenshot decoded once per test process (a webp takes ~20 ms;
    some tests load one per simulated frame)."""
    image = cv2.imread(str(path))
    assert image is not None, path.name
    return image


def glyph(char: str) -> np.ndarray:
    img = np.zeros((GLYPH_H, GLYPH_W, 3), np.uint8)
    cv2.putText(img, char, (2, GLYPH_H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def patch(seed: int, w: int = 60, h: int = 40) -> np.ndarray:
    """A distinctive random-noise 'button' that only matches itself."""
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


BUTTONS = {
    "buttons/battle": 1,
    "buttons/find_match": 2,
    "buttons/attack": 3,
    "buttons/next": 4,
    "buttons/return_home": 5,
    "buttons/end_battle": 6,
    "buttons/okay": 7,
    "builder/battle": 8,
    "builder/builder_boat": 9,
    "icons/gem": 10,  # a gem: windows showing one are never paid
    "collectors/gravestone": 11,
    "buttons/unable_to_attack": 12,
    "buttons/remove_ads": 13,
    "buttons/close_chat": 14,
}


def blank_screen() -> np.ndarray:
    return np.full((SCREEN_H, SCREEN_W, 3), 40, np.uint8)


def paste(screen: np.ndarray, image: np.ndarray, x: int, y: int) -> None:
    """Paste with the top-left corner at (x, y)."""
    h, w = image.shape[:2]
    screen[y:y + h, x:x + w] = image


DIGIT_STEP, GROUP_SPACE = 17, 10  # like the game: "1 234 567"


def draw_number(screen: np.ndarray, value: int, x: int, y: int) -> None:
    text = f"{value:,}".replace(",", " ")
    for char in text:
        if char == " ":
            x += GROUP_SPACE
            continue
        area = screen[y:y + GLYPH_H, x:x + GLYPH_W]
        np.maximum(area, glyph(char)[:area.shape[0], :area.shape[1]], out=area)
        x += DIGIT_STEP


# "Max:" in a tapped resource bar's box: small, and too dark to pass for digits.
# Its noise in 4 px blocks, like a word's strokes: found wherever the box puts it
# (single-pixel noise is lost at the half-size first look when it sits on odd pixels).
MAX_LABEL = cv2.resize(patch(99, 10, 5) // 2, (40, 20), interpolation=cv2.INTER_NEAREST).astype(np.uint8)


def draw_button(screen: np.ndarray, name: str, x: int, y: int) -> None:
    paste(screen, patch(BUTTONS[name]), x, y)


# Where the default [regions] expect the loot numbers (top-left corners).
LOOT_AT = {"gold": (200, 94), "elixir": (200, 136), "dark": (200, 177)}


def draw_loot(screen: np.ndarray, gold: int, elixir: int, dark: int = 0) -> None:
    draw_number(screen, gold, *LOOT_AT["gold"])
    draw_number(screen, elixir, *LOOT_AT["elixir"])
    if dark:
        draw_number(screen, dark, *LOOT_AT["dark"])


# ---------------------------------------------------------------- battle
CARD_W, CARD_TOP, CARD_BOTTOM = 94, 765, 870
COLOURS = {"troop": (230, 150, 40), "single": (230, 150, 40), "spell": (200, 60, 150)}  # BGR


class SimulatedBattle:
    """A troop bar whose cards empty as the bot deploys from them."""

    def __init__(self, cards: list[tuple[str, int]], field: Rect = Rect(0, 60, SCREEN_W, 650)):
        self.cards = [{"kind": k, "count": n, "left": 400 + i * 104} for i, (k, n) in enumerate(cards)]
        self.selected: int | None = None
        self.deployed: list[tuple[str, tuple[int, int]]] = []
        self.field = field

    def tap(self, x: int, y: int) -> None:
        for i, card in enumerate(self.cards):
            if card["left"] <= x <= card["left"] + CARD_W and CARD_TOP <= y <= CARD_BOTTOM:
                self.selected = i
                return
        if self.selected is not None and self.field.contains((x, y)):
            card = self.cards[self.selected]
            if card["count"] > 0:
                card["count"] -= 1
                self.deployed.append((card["kind"], (x, y)))

    def draw(self, screen: np.ndarray) -> None:
        for card in self.cards:
            left, right = card["left"], card["left"] + CARD_W
            colour = COLOURS[card["kind"]] if card["count"] > 0 else (128, 128, 128)
            cv2.rectangle(screen, (left, CARD_TOP), (right, CARD_BOTTOM), colour, -1)
            cv2.rectangle(screen, (left, CARD_TOP), (right, CARD_BOTTOM), (10, 10, 10), 3)
            # The level badge every real card has: a white number on dark, bottom left.
            cv2.rectangle(screen, (left + 8, CARD_BOTTOM - 28), (left + 34, CARD_BOTTOM - 6), (30, 30, 30), -1)
            cv2.putText(screen, "5", (left + 13, CARD_BOTTOM - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            if card["kind"] != "single":
                # "xN" count corner, plus a varying mark so the card changes as it empties.
                cv2.rectangle(screen, (left + 55, CARD_TOP + 4), (right - 8, CARD_TOP + 18), (255, 255, 255), -1)
                cv2.putText(screen, str(card["count"]), (left + 20, CARD_TOP + 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch, tmp_path):
    """Tests never reach GitHub (the window checks for updates when it opens)."""
    import farmbot.update

    def offline(*args):
        raise OSError("no network in tests")

    monkeypatch.setattr(farmbot.update, "_get", offline)
    monkeypatch.setattr(farmbot.update, "_open", offline)
    monkeypatch.setattr(farmbot.update, "STATE", tmp_path / "update.json")
    monkeypatch.setattr(farmbot.update, "WORK", tmp_path / "_update")
    import farmbot.recovery

    monkeypatch.setattr(farmbot.recovery, "ROOT", tmp_path)  # (the window keeps a copy of the settings)
    # Nor this PC's real ports (an emulator open here would be "closed").
    import farmbot.ports

    monkeypatch.setattr(farmbot.ports, "owner", lambda port: None)
    # adb commands in tests read without COCFARM's own server port (tested on its own).
    import farmbot.device

    monkeypatch.setattr(farmbot.device, "SERVER_PORT", 0)


@pytest.fixture
def template_root(tmp_path: Path) -> Path:
    for name, seed in BUTTONS.items():
        out = tmp_path / f"{name}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), patch(seed))
    (tmp_path / "icons").mkdir(exist_ok=True)
    cv2.imwrite(str(tmp_path / "icons" / "storage_max.png"), MAX_LABEL)
    # Learn the synthetic digits the same way users learn the game's.
    sample = blank_screen()
    draw_number(sample, 1234567890, 10, 10)
    text.learn(sample, Rect(0, 0, 300, 50), "1234567890", tmp_path / "fonts/loot")
    return tmp_path


@pytest.fixture
def vision(template_root: Path) -> Vision:
    return Vision(TemplateLibrary(template_root), default_threshold=0.9)


@pytest.fixture
def real_vision() -> Vision:
    return Vision(TemplateLibrary(REPO_TEMPLATES), default_threshold=0.85)


class FakeDevice:
    """Serves screens from a callable and records every input."""

    def __init__(self, screens, on_tap=None):
        self.screens = screens
        self.on_tap = on_tap
        self.taps: list[tuple[int, int]] = []
        self.started: list[str] = []
        self.stopped: list[str] = []
        self.package = "com.supercell.clashofclans"

    def screenshot(self) -> np.ndarray:
        return self.screens(self)

    def tap(self, x: int, y: int) -> None:
        self.taps.append((x, y))
        if self.on_tap:
            self.on_tap(x, y)

    def swipe(self, *args) -> None:
        pass

    def start_app(self, package: str) -> None:
        self.started.append(package)
        self.package = package  # in front once started

    def stop_app(self, package: str) -> None:
        self.stopped.append(package)

    def foreground_package(self) -> str:
        return self.package


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def make_game(vision: Vision):
    # Synthetic buttons are drawn at the pictures' own size: the UI scale is
    # known (1), not worked out again and again on screens without an anchor
    # (each try is ~28 full-screen matches). ui_scale=0 works it out as the bot does.
    def make(screens, on_tap=None, ui_scale: float = 1.0) -> tuple[Game, FakeDevice]:
        device = FakeDevice(screens, on_tap)
        clock = FakeClock()
        game = Game(device, vision, sleep=clock.sleep, clock=clock, ui_scale=ui_scale)
        game.rng = random.Random(0)  # the same human-like draws every run
        return game, device
    return make
