"""A hero whose ability comes back in battle (the user, 12 Dec: a new King
equipment lets him use it 3 times; his card greys after a use and lights up
again once the next is ready) is tapped again each time it lights up."""

import pytest

from farmbot import armybar
from farmbot.config import Config
from farmbot.tasks import attack

from conftest import fixture


def _bar():
    bar = Config().bar
    bar.band, bar.card_width, bar.edge_contrast = [0, -130, 0, 110], 90, 15  # (MuMu's, as set for Ava)
    return bar


def _champion(screen):
    return next(c for c in armybar.find_cards(screen, _bar()) if c.kind == "single" and 540 <= c.left <= 560)


@pytest.mark.parametrize("name, state", [
    ("walk_champion_fox_alive_bob.webp", "ready"),  # lit, her bar on it
    ("walk_champion_red_bob.webp", "ready"),  # lit, hurt
    ("walk_champion_ability_grey_bob.webp", "used"),  # grey from her ability, her bar on it
    ("walk_champion_fallen_bob.webp", "down"),  # grey, no bar
])
def test_a_placed_hero_s_card_tells_its_ability_ready_used_or_down(name, state):
    card = _champion(fixture("walk_champion_fox_alive_bob.webp"))
    assert armybar.ability_state(fixture(name), card, _bar()) == state


def test_the_hero_is_known_again_by_its_picture_at_any_health_and_no_other_card_is():
    alive = fixture("walk_champion_fox_alive_bob.webp")
    hero = _champion(alive)
    art = armybar.card_art(alive, hero)
    for name in ("walk_champion_red_bob.webp", "walk_champion_yellow_bob.webp", "walk_champion_lowred_bob.webp"):
        assert armybar.card_is(fixture(name), hero, art), name
    others = [c for c in armybar.find_cards(alive, _bar()) if c.left != hero.left]
    assert others and not any(armybar.card_is(alive, c, art) for c in others)


class _Battle:
    """A game whose clock moves on its own, recording taps."""

    def __init__(self):
        self.now, self.taps, self.screen, self.bar_page = 0.0, [], object(), 0

    def clock(self):
        return self.now

    def tap(self, x, y):
        self.taps.append((x, y))


def _watched(monkeypatch, states, page=0, same=True):
    game, cfg = _Battle(), Config()
    hero = armybar.Card(500, 590, 800, 900, "single", 100.0)
    looks = iter(states)
    monkeypatch.setattr(attack.armybar, "ability_state", lambda screen, card, bar: next(looks))
    monkeypatch.setattr(attack.armybar, "card_is", lambda screen, card, art, *a: same)
    game.recharging = []
    attack.watch_ability(game, hero, art=object(), page=page)
    return game, cfg, hero


def _look(game, cfg, n, step=1.0):
    for _ in range(n):
        game.now += step
        attack.ability_again(game, cfg)


def test_a_card_that_greys_and_lights_up_again_is_tapped_again_up_to_three_uses(monkeypatch):
    states = ["ready", "used", "used", "ready", "used", "used", "ready", "ready", "ready"]
    game, cfg, hero = _watched(monkeypatch, states)
    _look(game, cfg, len(states))
    assert game.taps == [hero.center, hero.center]  # the 2nd and 3rd uses; none after the 3rd
    assert game.recharging == []


def test_its_grey_need_not_be_seen(monkeypatch):
    # BOB, 12 Dec: the King's card greyed and lit again between two looks 13 s apart; his third use
    # (the Blizzard Axe's counter at 1) went untaken while the bot waited to see it grey.
    # (After the first use only: once grey, it has an ability that comes back.)
    game, cfg, hero = _watched(monkeypatch, ["used", "ready", "ready"])
    _look(game, cfg, 3, step=13.0)
    assert game.taps == [hero.center, hero.center]


def test_a_card_never_seen_grey_is_not_tapped_again(monkeypatch):
    # (a card that doesn't grey: no ability that took, nothing to come back)
    game, cfg, _ = _watched(monkeypatch, ["ready"] * 6)
    _look(game, cfg, 6, step=5.0)
    assert game.taps == []


def test_an_ordinary_hero_whose_card_stays_grey_is_never_tapped_again(monkeypatch):
    game, cfg, _ = _watched(monkeypatch, ["used"] * 8)
    _look(game, cfg, 8)
    assert game.taps == []


def test_a_fallen_hero_is_no_longer_watched(monkeypatch):
    game, cfg, _ = _watched(monkeypatch, ["used", "down"])
    _look(game, cfg, 2)
    assert game.taps == [] and game.recharging == []


def test_on_another_page_of_the_bar_or_another_picture_there_is_no_tap(monkeypatch):
    game, cfg, _ = _watched(monkeypatch, ["used", "ready", "ready"], page=1)
    _look(game, cfg, 3)
    assert game.taps == []
    game, cfg, _ = _watched(monkeypatch, ["used", "ready", "ready"], same=False)
    _look(game, cfg, 3)
    assert game.taps == []  # (another card under it now: a siege machine's second tap lets its troops out)


def test_with_hero_abilities_off_nothing_is_tapped_again(monkeypatch):
    game, cfg, _ = _watched(monkeypatch, ["used", "ready", "ready"])
    cfg.attack.hero_abilities = False
    _look(game, cfg, 3)
    assert game.taps == []


def test_a_card_lit_just_after_its_tap_waits_a_moment(monkeypatch):
    # (just tapped, lit again at once: a flicker, not the next use yet)
    game, cfg, hero = _watched(monkeypatch, ["used", "ready", "ready"])
    _look(game, cfg, 1, step=0.1)
    _look(game, cfg, 1, step=0.1)
    assert game.taps == []
    _look(game, cfg, 1, step=attack.AGAIN_GAP)
    assert game.taps == [hero.center]
