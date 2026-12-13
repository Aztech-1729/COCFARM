"""Extras (collecting, the clan, the Clan Capital, upgrades, the builder
base in mode "auto") failing never stop a farm: after a few rounds they're
left alone a while, and the farm goes on attacking."""

from datetime import datetime, timedelta

import pytest

from farmbot import bot as botmod, screens
from farmbot.device import DeviceError

from conftest import fixture
from test_login import _bot


@pytest.fixture
def farm(real_vision, monkeypatch):
    bot, game, device, sent = _bot(real_vision, fixture("home.webp"))
    now = [datetime(2026, 11, 8, 12, 0)]
    bot._now = lambda: now[0]
    monkeypatch.setattr(screens, "settle", lambda game, steps=None: screens.Screen.HOME)
    return bot, now


def _upgrades():
    raise RuntimeError("the Build menu didn't open")


def test_a_failing_extra_doesnt_fail_the_round(farm, caplog):
    bot, _ = farm
    with caplog.at_level("WARNING"):
        bot._extra(_upgrades)  # no exception: the round goes on
    assert "failed (RuntimeError: the Build menu didn't open (at bot.py:" in caplog.text
    assert "); the farm goes on [" in caplog.text
    assert not bot._extra_off("_upgrades")


def test_an_extra_failing_twice_is_left_alone_for_two_hours(farm, caplog):
    bot, now = farm
    calls = []

    def _upgrades():
        calls.append(1)
        raise RuntimeError("the Build menu didn't open")

    with caplog.at_level("WARNING"):
        bot._extra(_upgrades)
        bot._extra(_upgrades)
        bot._extra(_upgrades)
    assert len(calls) == 2
    assert "Leaving upgrades alone for 2 hours" in caplog.text
    now[0] += timedelta(hours=2, minutes=1)
    bot._extra(_upgrades)
    assert len(calls) == 3


def test_a_success_resets_the_count(farm):
    bot, _ = farm
    fail = [True]

    def _collect():
        if fail[0]:
            raise RuntimeError("no collector")

    bot._extra(_collect)
    fail[0] = False
    bot._extra(_collect)
    fail[0] = True
    bot._extra(_collect)
    assert not bot._extra_off("_collect")


@pytest.mark.parametrize("problem", [DeviceError("adb failed"), screens.NotLoggedIn(), botmod.SameAccount("x")])
def test_the_game_or_emulator_going_still_fails_the_round(farm, problem):
    bot, _ = farm

    def _collect():
        raise problem

    with pytest.raises(type(problem)):
        bot._extra(_collect)


def test_an_extra_that_cant_get_back_home_fails_the_round(farm, monkeypatch):
    bot, _ = farm
    monkeypatch.setattr(screens, "settle", lambda game, steps=None: screens.Screen.BUILDER)
    with pytest.raises(RuntimeError):
        bot._extra(_upgrades)


def test_auto_mode_farms_home_while_the_builder_base_is_left_alone(farm):
    bot, now = farm
    bot.config.bot.mode, bot.auto_village = "auto", "builder"
    bot.village = None
    bot.locked = dict
    assert bot.playing() == "builder"
    bot._extra_failed("builder", RuntimeError("boat"))
    assert bot.playing() == "builder"
    bot._extra_failed("builder", RuntimeError("boat"))
    assert bot.playing() == "home"
    now[0] += timedelta(hours=3)
    assert bot.playing() == "builder"
