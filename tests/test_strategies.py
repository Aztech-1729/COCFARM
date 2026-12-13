"""Built-in attack strategies: a farming and a war one for each group of
Town Hall levels, setting only the attack settings their army needs, and
war battles fought with the war one when ``war.strategy`` is "auto"."""

import os
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from farmbot import bot as botmodule, setups, strategies
from farmbot.bot import Bot
from farmbot.config import AttackConfig, Config
from farmbot.form import form_values


@pytest.mark.parametrize("strategy", strategies.STRATEGIES, ids=lambda s: s.name)
def test_each_strategy_is_valid_and_sets_only_its_own_settings(strategy):
    mine = AttackConfig(troop_speed=3, sides=["nw", "ne"], battle_timeout=150.0, star_lure_wait=4.0)
    cfg = Config()
    cfg.attack = strategies.applied(mine, strategy)
    cfg.validate()
    for name, value in vars(cfg.attack).items():
        assert value == (strategy.settings[name] if name in strategy.settings else getattr(mine, name)), name
    assert mine == AttackConfig(troop_speed=3, sides=["nw", "ne"], battle_timeout=150.0, star_lure_wait=4.0)
    assert strategy.army and strategy.how and len(strategy.name) <= setups.MAX_NAME


def test_every_town_hall_with_an_army_has_a_farming_and_a_war_strategy():
    for level in range(3, 20):
        farm, war = strategies.for_level(level, strategies.FARM), strategies.for_level(level, strategies.WAR)
        assert farm.kind == strategies.FARM and war.kind == strategies.WAR and level in farm.levels
    assert strategies.for_level(2, strategies.FARM) is None and strategies.for_level(None, strategies.WAR) is None
    assert len({s.name for s in strategies.STRATEGIES}) == len(strategies.STRATEGIES)


def test_farming_is_barch_round_the_base_at_every_town_hall():
    for level in range(3, 20):
        farm = strategies.for_level(level, strategies.FARM)
        assert farm.army.startswith("Barbarians and Archers"), farm.name
        assert farm.settings["placement"] == "spread" and farm.settings["waves"] == 2
        assert ("Barch Squad" in farm.army) is (level >= 8 or farm.levels.stop > 8), farm.name


def test_every_strategy_plays_its_troops_and_spells_by_role():
    assert all(s.settings.get("unit_roles") is True for s in strategies.STRATEGIES)
    assert AttackConfig().unit_roles is False  # (the Attack tab's own: off until turned on)


def test_the_list_puts_your_town_halls_strategies_first():
    first = strategies.ordered(11)[:2]
    assert {s.kind for s in first} == {strategies.FARM, strategies.WAR} and all(11 in s.levels for s in first)
    assert strategies.ordered(None) == list(strategies.STRATEGIES)


def test_no_strategy_aims_a_spell_the_bot_cant_aim():
    # Static "Lightning on ..." callouts are never written unless aimed dynamically.
    for s in strategies.STRATEGIES:
        assert "Lightning on" not in s.army, s.name


def test_a_saved_setup_cant_take_a_built_in_name(tmp_path):
    name = strategies.STRATEGIES[0].name
    with pytest.raises(ValueError, match="built-in"):
        setups.save(tmp_path / "attack_setups.json", f"  {name} ", AttackConfig())
    assert setups.load_all(tmp_path / "attack_setups.json") == {}


def test_war_strategy_must_be_known():
    cfg = Config()
    cfg.war.strategy = "dragons"
    with pytest.raises(ValueError, match="war.strategy"):
        cfg.validate()
    assert form_values(Config())["war.strategy"] == "off"


def _war_bot(strategy, town_hall):
    cfg = Config()
    cfg.war.enabled, cfg.war.strategy = True, strategy
    cfg.attack.hero_walk, cfg.attack.star_focus = "off", "spread"
    bot = Bot.__new__(Bot)
    bot.config = cfg
    bot.village = SimpleNamespace(town_hall=town_hall) if town_hall else None
    bot._war_after, bot._now = None, lambda: datetime(2026, 11, 29, 20)
    bot.session = {"war": 0}
    bot.game = SimpleNamespace(ledger=Mock(), zoom_out=Mock())
    bot.checkpoint = bot.status = lambda *a: None
    return bot


def test_war_battles_are_fought_with_the_war_strategy_for_the_town_hall(monkeypatch):
    bot = _war_bot("auto", 16)
    fought = []
    monkeypatch.setattr(botmodule.war, "attacks", lambda game, cfg: fought.append(cfg) or 1)
    bot.war_attacks()
    used = fought[0].attack
    assert (used.hero_walk, used.star_focus, used.placement, used.recall_walk, used.tactical_funnel) == (
        "queen", "corner", "tactical", True, True,
    )
    # Farming keeps the Attack tab's settings.
    assert bot.config.attack.hero_walk == "off" and bot.config.attack.star_focus == "spread"


@pytest.mark.parametrize("strategy, town_hall", [("off", 16), ("auto", None), ("auto", 2)],
                         ids=["off", "level-unread", "no-strategy-for-it"])
def test_otherwise_war_battles_use_the_attack_tab(monkeypatch, strategy, town_hall):
    bot = _war_bot(strategy, town_hall)
    fought = []
    monkeypatch.setattr(botmodule.war, "attacks", lambda game, cfg: fought.append(cfg) or 0)
    bot.war_attacks()
    assert fought[0] is bot.config


def test_the_window_loads_a_built_in_strategy(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("qfluentwidgets")
    from farmbot import instances
    from farmbot.gui import FarmbotWindow, create_app

    app = create_app()
    instances_emulators, instances_choices = instances.emulators, instances.choices
    instances.emulators, instances.choices = (list), (lambda cfg=None: [])
    FarmbotWindow.LAZY_PAGES, lazy = False, FarmbotWindow.LAZY_PAGES
    try:
        window = FarmbotWindow(str(tmp_path / "farmbot.toml"))
        names = [window.setup_name.itemText(i) for i in range(window.setup_name.count())]
        assert all(s.name in names for s in strategies.STRATEGIES)
        window.bindings["attack.troop_speed"].set(2)
        dragons = strategies.named("TH7-9 War: Mass Dragons")
        window.setup_name.setText(dragons.name)
        from farmbot import gui

        review, gui.ReviewDialog.exec = gui.ReviewDialog.exec, lambda self: True
        try:
            window._load_setup()
        finally:
            gui.ReviewDialog.exec = review
        assert window._autosave()
        attack = window.config.attack
        assert attack.troop_speed == 2  # (not the strategy's: left as it was)
        assert attack.star_focus == "side" and attack.star_spell_delay == 8.0  # (not on the window: set all the same)
        assert attack.spells == "auto" and attack.hero_walk == "off"
        assert setups.load_all(window._setups_file()) == {}  # (built in: never written to the file)
        window.close()
        window.deleteLater()
        app.processEvents()
    finally:
        instances.emulators, instances.choices = instances_emulators, instances_choices
        FarmbotWindow.LAZY_PAGES = lazy
