"""What every detector says about every saved screenshot, recorded once and
compared after each refactor step (REFACTOR_NOTES.md, Phase 2).

The screenshots in ``tests/fixtures`` aren't published, and neither is the
recording: it is written next to them, as ``tests/fixtures/_baseline.json``.

Record (before a refactor step, or after a deliberate behaviour change):

    python tests/detection_baseline.py --record

Compare (``tests/test_detection_baseline.py``, opt in, a few minutes):

    set COCFARM_BASELINE=1
    python -m pytest tests/test_detection_baseline.py -n 6

Each detector's answer is kept as plain JSON (ints, rounded floats, lists),
and an exception it raises is kept as its type name, so a change in either
shows up.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIXTURES = HERE / "fixtures"
BASELINE = FIXTURES / "_baseline.json"
TEMPLATES = ROOT / "templates"
EXTENSIONS = (".webp", ".png", ".jpg", ".jpeg")
SKIPPED_TEMPLATE_FOLDERS = ("fonts/", "donate")  # glyphs and donate cards: not screen pictures, and slow

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def plain(value):
    """``value`` as JSON-safe data: numpy scalars to Python, floats rounded,
    dataclasses and tuples to lists or dicts."""
    import dataclasses
    import enum

    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, enum.Enum):
        return value.name
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), 5)
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return repr(value)


def screenshots() -> list[str]:
    if not FIXTURES.is_dir():
        return []
    return sorted(p.relative_to(FIXTURES).as_posix() for p in FIXTURES.rglob("*") if p.suffix.lower() in EXTENSIONS)


_shared: dict = {}


def _vision():
    if "vision" not in _shared:
        from farmbot.vision import TemplateLibrary, Vision

        _shared["vision"] = Vision(TemplateLibrary(TEMPLATES), default_threshold=0.85)
    return _shared["vision"]


def template_names() -> list[str]:
    if "names" not in _shared:
        from farmbot.game import T

        library = _vision().library
        names = {v for k, v in vars(T).items() if k.isupper() and isinstance(v, str)}
        _shared["names"] = sorted(n for n in names if library.has(n) and not n.startswith(SKIPPED_TEMPLATE_FOLDERS))
    return _shared["names"]


class _Still:
    """A device that only ever shows one screenshot and takes no input."""

    package = "com.supercell.clashofclans"

    def __init__(self, image: np.ndarray):
        self.image = image

    def screenshot(self) -> np.ndarray:
        return self.image.copy()

    def tap(self, x: int, y: int) -> None:
        raise AssertionError("a detector tapped")

    def swipe(self, *args) -> None:
        raise AssertionError("a detector swiped")

    def start_app(self, package: str) -> None:
        pass

    def stop_app(self, package: str) -> None:
        pass

    def foreground_package(self) -> str:
        return self.package


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _game(image: np.ndarray):
    import random

    from farmbot.game import Game

    clock = _Clock()
    game = Game(_Still(image), _vision(), sleep=clock.sleep, clock=clock, ui_scale=1.0)
    game.rng = random.Random(0)
    return game


def _quiet() -> None:
    """No Windows OCR, as in the tests (tests/conftest.py)."""
    from farmbot import wordbuttons

    wordbuttons.read = lambda image: []


def _try(fn):
    try:
        return plain(fn())
    except Exception as exc:
        return {"raised": type(exc).__name__}


def detect(name: str) -> dict:
    """Every detector's answer for one screenshot."""
    from farmbot import armybar, bubbles, deployzone, imagefile, redline, result, screens, starbonus
    from farmbot.config import Config
    from farmbot.tasks import attack, search

    _quiet()
    image = imagefile.read(FIXTURES / name)
    cfg = Config()
    vision = _vision()
    out: dict = {"shape": list(image.shape)}

    out["templates"] = {}
    for template in template_names():
        found = _try(lambda: vision.find(image, template))
        if found is not None:
            out["templates"][template] = found

    out["screen"] = _try(lambda: screens.identify(_game(image)))
    out["loot"] = _try(lambda: search.read_loot(_game(image), cfg.regions))
    out["own_resources"] = _try(lambda: search.own_resources(_game(image), cfg.regions))
    out["star_bonus"] = _try(lambda: starbonus.read(_game(image)))

    out["redline"] = _try(lambda: redline.detect(image, cfg.redline))
    out["deployzone"] = _try(lambda: deployzone.detect(image, cfg.zone))
    out["deployzone_busy"] = _try(lambda: deployzone.detect_busy(image, cfg.zone))
    out["bubbles"] = _try(lambda: bubbles.find(image))

    def cards():
        found = armybar.find_cards(image, cfg.bar)
        return [{"card": c, "spent": armybar.is_spent(image, c, cfg.bar),
                 "hero_health": armybar.hero_health(image, c)} for c in found]
    out["cards"] = _try(cards)

    out["result_anchor"] = _try(lambda: result.anchor(image))
    out["result_stars"] = _try(lambda: result.stars(image))
    out["result"] = _try(lambda: result.read(image, attack.damage_font(_game(image))))

    # Builder Base and Raid Weekend: the detectors step 3 (shared logic) touches.
    from farmbot.tasks import builder, capital

    bb = cfg.builder
    out["bb_full_tags"] = _try(lambda: builder.full_tags(image))
    out["bb_bubbles"] = _try(lambda: builder.bubbles(_game(image), ("gold", "elixir"), image))
    out["bb_clock_ready"] = _try(lambda: builder.clock_ready(_game(image)))
    out["bb_cards"] = _try(lambda: [builder.card_state(image, builder.slot_x(i, bb), bb)
                                    for i in range(bb.max_troop_cards + 1)])
    out["bb_hero_health"] = _try(lambda: builder.hero_health(image, bb))
    out["bb_hero_charges"] = _try(lambda: builder.hero_charges(image, bb))
    out["bb_current_hero"] = _try(lambda: builder.current_hero(_game(image), image, bb))
    out["bb_base_centre"] = _try(lambda: builder.base_centre(image))
    out["bb_corner"] = _try(lambda: builder.pick_corner(image, bb))
    out["raid_card_xs"] = _try(lambda: capital.card_xs(image))
    out["raid_enemy_bars"] = _try(lambda: capital.enemy_bars(image))
    out["raid_health_bars"] = _try(lambda: capital.health_bars(image))
    out["raid_drop_points"] = _try(lambda: capital.drop_points(image))
    out["raid_deploy_area"] = _try(lambda: capital.deploy_area(image)[1])
    out["raid_lightning"] = _try(lambda: capital.lightning_spots(image, 3))
    return out


def main(argv: list[str]) -> int:
    if "--record" not in argv:
        print(__doc__)
        return 2
    if not screenshots():
        print(f"no screenshots in {FIXTURES}")
        return 1
    import cv2 as _cv2

    _cv2.setNumThreads(1)
    from concurrent.futures import ProcessPoolExecutor

    names = screenshots()
    with ProcessPoolExecutor() as pool:
        data = dict(zip(names, pool.map(detect, names)))
    BASELINE.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
    print(f"recorded {len(data)} screenshots to {BASELINE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
