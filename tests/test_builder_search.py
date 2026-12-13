"""The builder base's opponent search: a slow one is cancelled and started again."""

import pytest

from farmbot.game import T
from farmbot.tasks import builder


class _Game:
    def __init__(self, cancel_shows=True):
        self.taps = []
        self.cancel_shows = cancel_shows

    def refresh(self):
        pass

    def wait(self, s, exact=False):
        pass

    def find(self, name, **kw):
        return None

    def click(self, name, **kw):
        self.taps.append(name)
        return name != T.BB_SEARCH_CANCEL or self.cancel_shows

    def wait_for(self, name, timeout, **kw):
        return True


def test_a_slow_search_is_cancelled_and_started_again(monkeypatch):
    found = iter([False, True])
    searches = []
    monkeypatch.setattr(builder, "_find_now", lambda g: searches.append(1))
    monkeypatch.setattr(builder, "_opponent_found", lambda g, s=None: next(found))
    game = _Game()
    builder.start_battle(game)
    assert len(searches) == 2 and game.taps == [T.BB_SEARCH_CANCEL]


def test_it_gives_up_after_a_few_searches(monkeypatch):
    searches = []
    monkeypatch.setattr(builder, "_find_now", lambda g: searches.append(1))
    monkeypatch.setattr(builder, "_opponent_found", lambda g, s=None: False)
    game = _Game()
    with pytest.raises(builder.BuilderError, match="no opponent found"):
        builder.start_battle(game)
    assert len(searches) == builder.SEARCHES and game.taps.count(T.BB_SEARCH_CANCEL) == builder.SEARCHES - 1


def test_no_cancel_button_and_no_battle_no_second_search(monkeypatch):
    searches = []
    monkeypatch.setattr(builder, "_find_now", lambda g: searches.append(1))
    monkeypatch.setattr(builder, "_opponent_found", lambda g, s=None: False)
    with pytest.raises(builder.BuilderError):
        builder.start_battle(_Game(cancel_shows=False))
    assert len(searches) == 1


def test_an_opponent_found_as_time_runs_out_is_waited_for(monkeypatch):
    """Past the search (its base loading) there's no Cancel: it's waited for."""
    found = iter([False, True])
    searches = []
    monkeypatch.setattr(builder, "_find_now", lambda g: searches.append(1))
    monkeypatch.setattr(builder, "_opponent_found", lambda g, s=None: next(found))
    builder.start_battle(_Game(cancel_shows=False))
    assert len(searches) == 1


class _Cooldown:
    """The Start Attack window on a cooldown for ``looks`` looks."""

    def __init__(self, looks):
        self.looks = looks
        self.now = 0.0
        self.taps = []

    def clock(self):
        return self.now

    def wait(self, s, exact=False):
        self.now += s

    def refresh(self):
        self.looks -= 1

    def find(self, name, **kw):
        if name == T.BB_ATTACK_COOLDOWN:
            return self.looks > 0
        return name == T.BB_FIND_NOW and self.looks <= 0

    def click(self, name, **kw):
        if self.find(name):
            self.taps.append(name)
            return True
        return False


def test_an_attack_cooldown_is_waited_out_then_find_now_tapped(monkeypatch):
    from farmbot.tasks import village
    monkeypatch.setattr(village, "clear_popups", lambda g: None)
    game = _Cooldown(looks=5)
    builder._find_now(game)
    assert game.taps == [T.BB_FIND_NOW] and game.now >= 3 * builder.COOLDOWN_LOOK


def test_a_cooldown_that_never_ends_gives_up(monkeypatch):
    game = _Cooldown(looks=10_000)
    with pytest.raises(builder.BuilderError, match="cooldown"):
        builder._find_now(game)
    assert game.now <= builder.COOLDOWN_MAX + builder.COOLDOWN_LOOK
