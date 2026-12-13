"""builder.toward_bob: the builder base's upgrades go to what B.O.B still needs first."""

import pytest

from farmbot import bob
from farmbot.config import Config
from farmbot.tasks import upgrade
from farmbot.tasks.search import Loot

PICKS = bob.Picks(("B.O.B Control", "Roaster", "Star Laboratory"), ("Night Witch",), heroes=True)


class _Game:
    def has(self, name):
        return True


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def in_order(game, kinds, spend, first, heroes, budget, builders, read, lst, left=None, only=None,
                 research=None, **kw):
        seen.append({"kinds": list(kinds), "only": only, "research": research, "builders": builders})
        if left is not None:
            left["builders"] = builders - (1 if only else 0)  # (the B.O.B pass takes a builder)
            left["research"] = 0
        return 1 if only else 0

    for name, value in {"_in_order": in_order, "forget_filters": lambda g: None, "free_builders": lambda g: 2,
                        "free_lab": lambda g: 1, "_open_list": lambda g: True, "open_tab": lambda *a: None,
                        "tab_free": lambda *a: 1, "close_all_windows": lambda g: None, "_leave": lambda g: None,
                        "_list_open": lambda *a: False}.items():
        monkeypatch.setattr(upgrade, name, value)
    return seen


def _run(cfg, toward):
    return upgrade.upgrade_builder_base(_Game(), cfg.builder, lambda *a: Loot(5_000_000, 5_000_000, 0),
                                        {"gold", "elixir"}, total=2, toward=toward)


def test_bob_picks_go_first_then_the_usual(calls):
    cfg = Config()
    cfg.builder.upgrade, cfg.builder.upgrade_heroes, cfg.builder.upgrade_builders = True, False, 2
    assert _run(cfg, PICKS) == 1
    first, then = calls
    assert first["kinds"][0] == "hero"  # (heroes first, even with them off: B.O.B wants 45 levels)
    assert first["only"] == PICKS.buildings and first["research"] == PICKS.research
    assert "hero" not in then["kinds"] and then["only"] is None and then["builders"] == 1


def test_without_picks_nothing_changes(calls):
    cfg = Config()
    cfg.builder.upgrade, cfg.builder.upgrade_heroes = True, False
    _run(cfg, None)
    assert len(calls) == 1 and calls[0]["only"] is None and "hero" not in calls[0]["kinds"]


def test_off_or_unlocked_gives_no_picks():
    from farmbot.townhall import Village

    assert bob.picks(Village(town_hall=14, bob_level=5)) is None
    assert Config().builder.toward_bob is True  # on by default


def test_the_star_laboratory_takes_the_research_picked(monkeypatch):
    from farmbot.tasks import build_list

    filters, looked = [], []
    monkeypatch.setattr(upgrade, "open_tab", lambda *a: None)
    monkeypatch.setattr(upgrade, "tab_free", lambda *a: 1)
    monkeypatch.setattr(upgrade, "set_filter", lambda game, button, kind, sort, lst: filters.append(button) or True)
    monkeypatch.setattr(upgrade, "_none_picked_lately", lambda *a: False)
    monkeypatch.setattr(upgrade, "_none_picked", lambda *a: None)
    monkeypatch.setattr(upgrade, "picked_rows", lambda game, budget, lst, picks, **kw: looked.append(picks) or [])
    started = upgrade._research(_Game(), ["elixir"], {"elixir": 2_000_000}, lambda *a: None, build_list.BUILDER,
                                ("Night Witch",))
    assert started == 0 and looked == [("Night Witch",)]  # (looked for by name, not the dearest)
    assert filters == [None]  # (its filter only sorts)


def test_the_last_builder_taken_for_bob_is_reported(calls):
    cfg = Config()
    cfg.builder.upgrade, cfg.builder.upgrade_builders = True, 1
    report = {}
    upgrade.upgrade_builder_base(_Game(), cfg.builder, lambda *a: Loot(5_000_000, 5_000_000, 0), {"gold", "elixir"},
                                 total=2, toward=PICKS, report=report)
    assert calls[0]["builders"] == 1 and report["builders_left"] == 0  # (none left once B.O.B's took it)
