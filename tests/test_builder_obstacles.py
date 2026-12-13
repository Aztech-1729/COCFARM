"""Removing the builder base's obstacles (tasks/builder_obstacles)."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from farmbot.game import Game, Stopped
from farmbot.tasks import builder, builder_obstacles as bo
from farmbot.tasks.search import Loot
from farmbot.vision import Match


def _game():
    game = Game(None, SimpleNamespace(scales={}))
    game.rng = None
    game.scale = 1.0
    game.uses = lambda _: False
    game.screen = np.zeros((920, 1177, 3), dtype=np.uint8)
    game.refresh = lambda: game.screen
    game.check_in_front = Mock()
    game.has = lambda _: True
    game.wait = Mock()
    return game


def _pic(name, x, y, score, w=30, h=36):
    return Match(f"{bo.MAP}/{name}", x, y, score, w, h)


def test_obstacles_are_found_on_the_base_only_and_once(monkeypatch):
    game = _game()
    found = [
        _pic("small_tree", 445, 190, .90),
        _pic("tree", 450, 195, .80),  # the same pine, another picture: one
        _pic("big_tree", 483, 160, .69),  # under the cutoff
        _pic("small_root-a", 600, 300, .72),  # a Small Root's picture needs .75
        _pic("small_root-c", 650, 320, .80),
        _pic("grove-a", 30, 289, .95),  # scenery: off the base
        _pic("stump", 1070, 455, .95),  # behind the Shop button
    ]
    monkeypatch.setattr(game, "find_all", lambda name, threshold=None, region=None: found)
    assert [(m.x, m.y) for m in bo.on_map(game, bo.FIRST_BASE)] == [(445, 190), (650, 320)]


def test_a_dragged_view_moves_the_outline_with_it(monkeypatch):
    game = _game()
    root = _pic("root-a", 600, 500, .9)
    monkeypatch.setattr(game, "find_all", lambda name, threshold=None, region=None: [root])
    assert bo.on_map(game, bo.SECOND_BASE)  # inside the second base
    assert not bo.on_map(game, bo.SECOND_BASE, (400, 0))  # the base dragged away right: no longer under it


PANEL = {"remove": Match(bo.REMOVE, 527, 779, .99, 40, 16), "elixir": Match(bo.ICONS["elixir"], 527, 745, .99, 24, 26),
         "gold": Match(bo.ICONS["gold"], 527, 745, .99, 24, 26)}


class Base:
    """A fake builder base: obstacles at given spots, each with a panel
    (name, currency, price); its bank debited when Remove is tapped."""

    def __init__(self, monkeypatch, obstacles, bank=Loot(1_000_000, 1_000_000, 0), debit=None):
        self.game = game = _game()
        self.obstacles = dict(obstacles)  # (x, y) -> (name, currency, price)
        self.bank = bank
        self.debit = debit  # what Remove takes (None: the quoted price)
        self.selected = None
        self.events = []
        self.now = 0.0
        game.clock = lambda: self.now
        game.deselect = lambda always=False: self.events.append("deselect") or self._drop()
        monkeypatch.setattr(builder, "in_builder_base", lambda game, refresh=True: True)
        monkeypatch.setattr(bo, "view_shift", lambda a, b: (0, 0))
        monkeypatch.setattr(bo, "_name", lambda game: self.obstacles[self.selected][0] if self.selected else None)
        game.find_all = self.find_all
        game.tap_match = lambda m: self.tap(m.x, m.y)
        game.tap_once = self.tap_once
        game.read_number = lambda rect, font, style=None: self.obstacles[self.selected][2] if self.selected else None
        real_wait = game.wait

        def wait(seconds, exact=False):
            self.now += seconds
            return real_wait(seconds)

        game.wait = wait

    def _drop(self):
        self.selected = None

    def find_all(self, name, threshold=None, region=None):
        if name == bo.MAP:
            return [_pic("root-a", x, y, .9) for (x, y) in self.obstacles]
        if self.selected is None:
            return []
        if name == bo.REMOVE:
            return [PANEL["remove"]]
        currency = self.obstacles[self.selected][1]
        return [PANEL[currency]] if name == bo.ICONS[currency] else []

    def tap(self, x, y):
        self.events.append(("tap", x, y))
        self.selected = None if self.selected == (x, y) else (x, y)

    def tap_once(self, x, y):
        assert (x, y) == (PANEL["remove"].x, PANEL["remove"].y) and self.selected
        name, currency, price = self.obstacles.pop(self.selected)
        self.events.append(("remove", name))
        taken = price if self.debit is None else self.debit
        self.bank = Loot(**{**vars(self.bank), currency: getattr(self.bank, currency) - taken})
        self.selected = None

    def read_bank(self):
        return self.bank


def test_obstacles_are_removed_one_after_another_and_each_debit_checked(monkeypatch):
    base = Base(monkeypatch, {(600, 300): ("Root", "elixir", 30_000), (700, 400): ("Large Pond", "gold", 60_000)})
    removed = bo._clear(base.game, bo.SECOND_BASE, base.read_bank, {}, lambda: None, lambda: (0, 0))
    assert removed == 2
    assert [e for e in base.events if e[0] == "remove"] == [("remove", "Root"), ("remove", "Large Pond")]
    assert base.bank == Loot(1_000_000 - 60_000, 1_000_000 - 30_000, 0)


@pytest.mark.parametrize("name,currency,price", [("Root", "elixir", 31_000), ("Root", "gold", 1), (None, "elixir", 31_000)])
def test_an_unknown_price_or_name_is_left(monkeypatch, name, currency, price):
    base = Base(monkeypatch, {(600, 300): (name, currency, price)})
    assert bo._clear(base.game, bo.SECOND_BASE, base.read_bank, {}, lambda: None, lambda: (0, 0)) == 0
    assert base.events == [("tap", 600, 300), ("tap", 600, 300)]  # selected, then dropped
    assert base.bank == Loot(1_000_000, 1_000_000, 0)


def test_what_is_kept_is_not_spent(monkeypatch):
    base = Base(monkeypatch, {(600, 300): ("Large Root", "elixir", 80_000)}, bank=Loot(500_000, 100_000, 0))
    assert bo._clear(base.game, bo.SECOND_BASE, base.read_bank, {"elixir": 50_000}, lambda: None, lambda: (0, 0)) == 0
    assert base.bank.elixir == 100_000


def test_one_under_the_panel_is_dropped_without_tapping_the_panel(monkeypatch):
    base = Base(monkeypatch, {(520, 700): ("Small Root", "elixir", 17_000)})  # (a price not known: left)
    assert bo._clear(base.game, bo.SECOND_BASE, base.read_bank, {}, lambda: None, lambda: (0, 0)) == 0
    assert base.events == [("tap", 520, 700), "deselect"]


def test_a_wrong_debit_stops_the_run(monkeypatch):
    base = Base(monkeypatch, {(600, 300): ("Root", "elixir", 30_000)}, debit=3_000)
    with pytest.raises(Stopped):
        bo._clear(base.game, bo.SECOND_BASE, base.read_bank, {}, lambda: None, lambda: (0, 0))


def test_a_moved_view_is_put_back_and_the_removing_goes_on(monkeypatch):
    base = Base(monkeypatch, {(600, 300): ("Root", "elixir", 30_000)})
    shifts = iter([(40, 0)])
    monkeypatch.setattr(bo, "view_shift", lambda a, b: next(shifts, (0, 0)))  # moved once, then still
    views = []
    assert bo._clear(base.game, bo.SECOND_BASE, base.read_bank, {}, lambda: None,
                     lambda: views.append(1) or (0, 0)) == 1
    assert len(views) == 2  # looked, then put back once


def test_a_view_that_keeps_moving_is_given_up(monkeypatch):
    base = Base(monkeypatch, {(600, 300): ("Root", "elixir", 30_000)})
    monkeypatch.setattr(bo, "view_shift", lambda a, b: (40, 0))
    views = []
    assert bo._clear(base.game, bo.SECOND_BASE, base.read_bank, {}, lambda: None,
                     lambda: views.append(1) or (0, 0)) == 0
    assert len(views) == 1 + bo.MOVES
    assert ("remove", "Root") not in base.events


def test_a_misread_name_does_not_keep_a_known_price_from_being_paid(monkeypatch):
    base = Base(monkeypatch, {(600, 300): (None, "elixir", 30_000)})
    assert bo._clear(base.game, bo.SECOND_BASE, base.read_bank, {}, lambda: None, lambda: (0, 0)) == 1


def test_spots_tapped_and_left_are_not_tapped_again(monkeypatch):
    base = Base(monkeypatch, {(600, 300): ("Root", "elixir", 31_000), (700, 400): ("Root", "elixir", 30_000)})
    assert bo._clear(base.game, bo.SECOND_BASE, base.read_bank, {}, lambda: None, lambda: (0, 0)) == 1
    taps = [e for e in base.events if e[0] == "tap"]
    assert taps.count(("tap", 600, 300)) == 2  # selected and dropped once, never again


def _bb_bot(monkeypatch, removed=2):
    from collections import Counter
    from datetime import datetime

    from farmbot.bot import Bot
    from farmbot.config import Config

    cfg = Config()
    cfg.builder.remove_obstacles = True
    cfg.storage.builder_gold = cfg.storage.builder_elixir = 1_000_000
    bot = Bot.__new__(Bot)
    bot.config = cfg
    bot._now = lambda: datetime(2026, 12, 1, 12)
    bot._extra_paused, bot._extra_fails = {}, Counter()
    bot._left_selected = False
    bot.game = SimpleNamespace(device=SimpleNamespace(tap_once=Mock()), has=lambda _: True, zoom_out=Mock())
    bot.status, bot.checkpoint, bot.read_resources = Mock(), Mock(), Mock()
    bot._bb_collect = Mock()
    run = Mock(return_value=removed)
    monkeypatch.setattr(bo, "remove_obstacles", run)
    return bot, run


def test_the_builder_base_removes_once_a_day_keeping_the_walls_reserves_then_collects(monkeypatch):
    bot, run = _bb_bot(monkeypatch)
    bot._bb_obstacles_guarded(bot.config.builder)
    keep = run.call_args.args[2]
    assert keep == {"gold": 200_000, "elixir": 200_000}  # (the walls' 20% of each storage)
    bot._bb_collect.assert_called_once()  # (what removing took long over: the collectors filled meanwhile)
    assert not bot._obstacles_due("builder") and bot._obstacles_due("home")


def test_nothing_removed_nothing_collected_again(monkeypatch):
    bot, _ = _bb_bot(monkeypatch, removed=0)
    bot._bb_obstacles_guarded(bot.config.builder)
    bot._bb_collect.assert_not_called()


def test_storage_sizes_not_known_nothing_is_spent(monkeypatch):
    bot, run = _bb_bot(monkeypatch)
    bot.config.storage.builder_gold = 0
    bot._bb_obstacles_guarded(bot.config.builder)
    run.assert_not_called()


def test_a_failure_leaves_the_round_going_and_waits_for_tomorrow(monkeypatch):
    from farmbot import screens

    bot, run = _bb_bot(monkeypatch)
    run.side_effect = RuntimeError("lost")
    bot._extra_failed = Mock()
    monkeypatch.setattr(screens, "settle", lambda game: screens.Screen.BUILDER)
    bot._bb_obstacles_guarded(bot.config.builder)  # (no raise)
    bot._extra_failed.assert_called_once()
    assert not bot._obstacles_due("builder")


def test_a_stop_still_stops(monkeypatch):
    bot, run = _bb_bot(monkeypatch)
    run.side_effect = Stopped("debit not verified")
    with pytest.raises(Stopped):
        bot._bb_obstacles_guarded(bot.config.builder)
