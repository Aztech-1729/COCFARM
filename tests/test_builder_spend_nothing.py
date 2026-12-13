"""The builder base with its upgrades and walls off spends nothing, even with
full storages (a test run once paid for 5 builder base walls that way)."""

import json
import random
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from farmbot import screens, townhall
from farmbot.bot import Bot
from farmbot.config import Config
from farmbot.tasks import builder, upgrade
from farmbot.tasks.search import Loot


class AtAttack(Exception):
    pass


@pytest.mark.parametrize("upgrades, walls", [(False, False), (True, False), (False, True)])
def test_only_what_is_switched_on_is_paid_for(tmp_path, upgrades, walls):
    path = tmp_path / "village.json"
    townhall.save(path, json.dumps({"buildings": [{"data": townhall.TOWN_HALL, "lvl": 8}],
                                    "buildings2": [{"data": 1000034, "lvl": 3}]}),
                  datetime.now().date().isoformat())
    cfg = Config()
    cfg.bot.mode = "builder"
    cfg.human.enabled = False
    cfg.builder.collect_resources = cfg.builder.collect_cart = cfg.builder.clock_tower = False
    cfg.builder.upgrade, cfg.builder.walls = upgrades, walls
    cfg.storage.set("builder", {"gold": 1_000_000, "elixir": 1_000_000})
    game = SimpleNamespace(rng=random.Random(0), ledger=Mock(), uses=lambda name: False,
                           clock=lambda: 0, zoom_out=Mock(), refresh=Mock())
    bot = Bot(game, cfg, village_path=lambda name: path, notifier=Mock())
    bot.read_storage_max = Mock()
    bot.read_resources = Mock(return_value=Loot(1_000_000, 1_000_000, 0))  # both full
    bot._centred = Mock()
    start = screens.Screen.BUILDER
    with patch("farmbot.bot.screens.settle", return_value=start), \
         patch("farmbot.bot.screens.identify", return_value=start), \
         patch.object(builder, "go_to_builder_base"), \
         patch.object(builder, "back_to_first_base"), \
         patch("farmbot.bot.village.clear_popups"), \
         patch("farmbot.bot.export.copy_village"), \
         patch.object(upgrade, "upgrade_builder_base", return_value=0) as paid_upgrades, \
         patch.object(builder, "upgrade_walls", return_value=0) as paid_walls, \
         patch.object(builder, "attack", side_effect=AtAttack), pytest.raises(AtAttack):
        bot.builder_cycle()
    assert paid_upgrades.called is upgrades
    assert paid_walls.called is walls
