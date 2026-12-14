"""A loot reading more than any base holds is scenery read as digits, not
taken (1 Dec: dark read 55,555,555,555; every read in battle then looked
like 99% taken, and the battle was ended 23 s in)."""

from farmbot.config import Config
from farmbot.tasks import search
from farmbot.text import YELLOW


class _Reader:
    """A game whose white reading of each row is ``white`` and yellow one ``yellow``."""

    def __init__(self, white: dict, yellow: dict):
        self.white, self.yellow, self.row = white, yellow, None

    def region(self, rect):
        self.row = rect
        return rect

    def read_number(self, region, font, style=None):
        return (self.yellow if style is YELLOW else self.white).get(region.y)


def _game(white, yellow):
    regions = Config().regions
    rows = {}
    for key, y in (("loot_gold", 92), ("loot_elixir", 134), ("loot_dark", 175)):
        setattr(regions, key, [63, y, 150, 34])
        rows[key] = y
    return _Reader({rows[k]: v for k, v in white.items()}, {rows[k]: v for k, v in yellow.items()}), regions


def test_an_impossible_dark_reading_is_not_taken():
    game, regions = _game({"loot_gold": 308_963, "loot_elixir": 682_681},
                          {"loot_dark": 55_555_555_555})
    assert search.read_loot(game, regions) == search.Loot(308_963, 682_681, 0)


def test_a_real_reading_wins_over_an_impossible_longer_one():
    game, regions = _game({"loot_gold": 308_963, "loot_elixir": 682_681, "loot_dark": 3_228},
                          {"loot_dark": 55_555_555_555})
    assert search.read_loot(game, regions).dark == 3_228


def test_big_boosted_loot_still_reads():
    game, regions = _game({}, {"loot_gold": 5_400_000, "loot_elixir": 5_100_000, "loot_dark": 120_000})
    assert search.read_loot(game, regions) == search.Loot(5_400_000, 5_100_000, 120_000)


def test_rapidocr_reads_what_the_font_could_not():
    # Only when the fallback is installed (the "rapid" extra); live it read a
    # base's elixir (183,845) the loot font gave up on, scenery joining the
    # digits (13 Dec 2026).
    import pytest
    from types import SimpleNamespace

    pytest.importorskip("rapidocr_onnxruntime")

    from farmbot.geometry import Rect

    from conftest import blank_screen, draw_number

    screen = blank_screen()
    draw_number(screen, 183845, 50, 50)
    screen[40:90, 260:300] = (255, 255, 255)  # scenery joining the region, as live
    game = SimpleNamespace(screen=screen, refresh=lambda: screen)
    assert search._rapid_number(game, Rect(40, 40, 300, 50), 30_000_000, "loot_elixir") == 183845
