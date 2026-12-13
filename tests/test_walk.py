"""Hero walks: the Queen or the Royal Champion goes in alone first, hidden by
Invisibility Spells when hurt, and the army follows her in from her side."""

import itertools
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from farmbot import armybar
from farmbot.config import Config, load_config, save_config
from farmbot.tasks import attack, walk

from conftest import REPO_TEMPLATES, fixture
from test_plan import ALL, one_side, run, side_of


def _bar():
    bar = Config().bar
    bar.band, bar.card_width, bar.edge_contrast = [0, -130, 0, 110], 90, 15  # (MuMu's, as set for Ava)
    return bar


def _picture(name):
    return cv2.imread(str(REPO_TEMPLATES / "cards" / f"{name}.png"))


@pytest.mark.parametrize("screen, hero, other", [
    ("scout_bar_quake.webp", "royal_champion", "archer_queen"),  # Ava: King, Minion Prince, Champion
    ("bar_queen_bob.webp", "archer_queen", "royal_champion"),  # Max: Warden, Queen, King, Dragon Duke
])
def test_the_walking_hero_is_told_by_her_face(screen, hero, other):
    screen = fixture(screen)
    cards = armybar.find_cards(screen, _bar())
    hers = [c for c in cards if armybar.card_is(screen, c, _picture(hero))]
    assert len(hers) == 1 and hers[0].kind == "single"
    assert not any(armybar.card_is(screen, c, _picture(other)) for c in cards)  # not her: none of these


def test_she_is_found_on_the_field_by_the_bar_over_her_head():
    # Max, 18 Nov: she went down at (418, 124) and fought by a building at about (458, 178).
    # The base's lights (orange) and glowing scenery (a bluer green) are left out.
    before = fixture("walk_champion_before_bob.webp")
    green, red = fixture("walk_champion_green_bob.webp"), fixture("walk_champion_red_bob.webp")
    spot = walk.find(green, before, (418, 124), 0.57)
    assert spot is not None and abs(spot[0] - 459) <= 6 and abs(spot[1] - 178) <= 6
    assert walk.find(red, before, spot, 0.32, walk.FIELD_STEP) == pytest.approx(spot, abs=6)  # red: the same
    assert walk.find(before, before, (418, 124), 0.57) is None  # not on the field yet: nothing


def test_unseen_since_her_spell_the_next_waits_to_see_her(monkeypatch):
    # Issue #30: spells went on where she'd last been seen, long before; she was 130-340 px on.
    game, cfg = _Hurt(), Config()
    hero = type("C", (), {"center": (300, 850)})()
    spell = type("C", (), {"center": (700, 850)})()
    seen = iter([(150, 320), None, None])
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: 0.5)
    monkeypatch.setattr(walk, "find", lambda *a: next(seen, None))
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(100, 300), invisibility=[spell])
    walk._watch(game, cfg, done, {id(spell): 2}, "Royal Champion")
    spots = [game.taps[i + 1] for i, t in enumerate(game.taps) if t == spell.center]
    assert spots == [(150, 320)]  # where she was seen; none on that spot once it's old


def test_the_walk_settings_round_trip(tmp_path):
    cfg = Config()
    assert cfg.attack.hero_walk == "off"  # nothing changes unless asked for
    cfg.attack.hero_walk, cfg.attack.walk_time, cfg.attack.walk_invisibility_health = "queen", 30.0, 0.5
    cfg.attack.walk_spear_early = False
    save_config(cfg, tmp_path / "f.toml")
    back = load_config(tmp_path / "f.toml").attack
    assert (back.hero_walk, back.walk_time, back.walk_invisibility_health) == ("queen", 30.0, 0.5)
    assert back.walk_spear_early is False
    for bad in ('hero_walk = "king"', "walk_time = 1", "walk_invisibility_health = 0"):
        (tmp_path / "bad.toml").write_text(f"[attack]\n{bad}\n")
        with pytest.raises(ValueError, match=bad.split(" ")[0]):
            load_config(tmp_path / "bad.toml")


# -- in a battle ---------------------------------------------------------------
@pytest.fixture(autouse=True)
def _results_elsewhere(monkeypatch, tmp_path):
    monkeypatch.setattr(attack, "RESULT_SCREENS", tmp_path / "results")


def _champion_walk(monkeypatch, health):
    """The simulated bar's hero card is the Champion and its spells Invisibility; her health by the clock."""
    def like(game, cards, name):
        kinds = {walk.PICTURES["champion"]: "single", attack.T.INVISIBILITY_SPELL_CARD: "spell"}
        return [c for c in cards if c.kind == kinds.get(name)]

    monkeypatch.setattr(walk, "_pictures", lambda game, name: [None])
    monkeypatch.setattr(walk, "_like", like)
    clock = {}
    real = armybar.hero_health

    def hurt(screen, card):
        if card.kind != "single" or "began" not in clock:
            return real(screen, card)
        return health(clock["game"].clock() - clock["began"])

    monkeypatch.setattr(walk.armybar, "hero_health", hurt)
    monkeypatch.setattr(walk, "_down", lambda *a: False)  # (the simulated card greys once placed)
    monkeypatch.setattr(walk, "find", lambda screen, before, near, *a: near)  # (seen where she was: no spell unseen)
    placed = attack.place_singles

    def place(game, cards, *a, **k):
        out = placed(game, cards, *a, **k)
        if out and "began" not in clock:
            clock["game"], clock["began"] = game, game.clock()
        return out

    monkeypatch.setattr(attack, "place_singles", place)


def _walk_run(make_game, monkeypatch, health, cards=None):
    _champion_walk(monkeypatch, health)
    times = []
    original = Config.__init__

    def walking(self, *a, **k):
        original(self, *a, **k)
        self.attack.hero_walk, self.attack.walk_time = "champion", 12.0
        self.attack.hero_abilities = False

    monkeypatch.setattr(Config, "__init__", walking)
    battle, times, line = run(make_game, cards or [("troop", 8), ("troop", 12), ("single", 1), ("spell", 2)],
                              for_stars=False, spells="bat")
    return battle, times, line


def test_the_champion_walks_first_and_the_army_follows_her_from_her_side(make_game, monkeypatch):
    battle, times, line = _walk_run(make_game, monkeypatch, lambda t: 1.0 if t < 4 else 0.5)
    kinds = [k for k, _ in battle.deployed]
    assert kinds[0] == "single"  # she goes first, alone
    hero = battle.deployed[0][1]
    troops = [p for k, p in battle.deployed if k == "troop"]
    assert len(troops) == 20 and one_side(troops, line) == side_of(hero)  # the army follows her in
    first_troop = min(t for k, t in times if k == "troop")
    hero_at = min(t for k, t in times if k == "single")
    assert first_troop - hero_at >= 11.0  # after her walk (timed from tapping her card, just before)
    spells = [i for i, k in enumerate(kinds) if k == "spell"]
    assert len(spells) == 2 and max(spells) < kinds.index("troop")  # both Invisibility Spells on the walk
    spots = [p for k, p in battle.deployed if k == "spell"]
    assert spots[0] != spots[1] and all(side_of(p) == side_of(hero) for p in spots)  # following her in


def test_an_unhurt_walker_keeps_her_invisibility(make_game, monkeypatch):
    battle, _, _ = _walk_run(make_game, monkeypatch, lambda t: 1.0)
    kinds = [k for k, _ in battle.deployed]
    assert kinds[0] == "single"
    assert kinds.count("spell") == 0  # Invisibility only ever on her; not cast with the other spells either


def test_no_walk_without_her_card(make_game, monkeypatch):
    monkeypatch.setattr(walk, "_pictures", lambda game, name: [None])
    monkeypatch.setattr(walk, "_like", lambda game, cards, name: [])  # her picture matches no card
    original = Config.__init__

    def walking(self, *a, **k):
        original(self, *a, **k)
        self.attack.hero_walk = "queen"

    monkeypatch.setattr(Config, "__init__", walking)
    battle, _, line = run(make_game, [("troop", 8), ("troop", 12), ("single", 1)], for_stars=False)
    troops = [p for k, p in battle.deployed if k == "troop"]
    assert [k for k, _ in battle.deployed].index("single") > 0  # the troops first, as usual
    assert {side_of(p) for p in troops} == set(ALL)


class _Hurt:
    """A game whose clock moves with its waits, recording taps."""

    def __init__(self):
        self.now, self.taps = 0.0, []

    def clock(self):
        return self.now

    def wait(self, s, **k):
        self.now += s

    def refresh(self):
        return None

    def tap(self, x, y, jitter=0):
        self.taps.append((x, y))


def test_one_invisibility_at_a_time_then_her_ability_when_none_are_left(monkeypatch):
    game, cfg = _Hurt(), Config()
    cfg.attack.walk_time = 30.0
    hero = type("C", (), {"center": (300, 850)})()
    spell = type("C", (), {"center": (700, 850)})()
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: 0.3)  # hurt the whole time
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    monkeypatch.setattr(walk, "find", lambda *a: (100, 300))  # (seen where she stands: unseen, no spell goes)
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(100, 300), invisibility=[spell])
    walk._watch(game, cfg, done, {id(spell): 3}, "Royal Champion")
    assert done.cast == 3  # every one, but each after the last wore off
    card_taps = [i for i, t in enumerate(game.taps) if t == spell.center]
    assert len(card_taps) == 3 and done.fired  # and then her ability
    assert game.taps[-1] == hero.center


def test_nearly_down_though_hidden_her_ability_goes_even_with_spells_left(monkeypatch):
    # Max, 18 Nov: 59% -> Invisibility -> 34% -> Invisibility -> gone, her ability unused.
    game, cfg = _Hurt(), Config()
    hero = type("C", (), {"center": (300, 850)})()
    spell = type("C", (), {"center": (700, 850)})()
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: 0.2)
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    monkeypatch.setattr(walk, "find", lambda *a: (100, 300))  # (seen where she stands: unseen, no spell goes)
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(100, 300), invisibility=[spell])
    walk._watch(game, cfg, done, {id(spell): 3}, "Royal Champion")
    assert done.fired and game.taps.index(hero.center) < 4  # straight after the first spell, not after all three


def test_her_bar_gone_from_a_card_still_in_colour_is_her_hidden_not_down(monkeypatch):
    # Max, 18 Nov: invisible (the Spirit Fox, or a spell), her card shows no bar; taken for her
    # going down, her ability went at once and the army went in 7 s into her walk.
    game, cfg = _Hurt(), Config()
    hero = type("C", (), {"center": (300, 850)})()
    reads = iter([1.0, 0.8, 0.7])
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: next(reads, None))
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(100, 300))
    walk._watch(game, cfg, done, {}, "Archer Queen")
    assert not done.fired and game.taps == []  # her ability kept
    assert game.now >= cfg.attack.walk_time  # and her walk goes on


# Max, 18 Nov: the bar is green, orange about half way down, red when low;
# her card greys once she's down. (860 x 672 screens, MuMu's bar.)
def _queen(name):
    screen = fixture(name)
    queen = next(c for c in armybar.find_cards(screen, _bar()) if c.kind == "single" and 380 <= c.left <= 400)
    return screen, queen


def test_a_hurt_heros_orange_and_red_bars_are_read_too():
    screen, queen = _queen("walk_queen_green_bob.webp")
    assert armybar.hero_health(screen, queen) == pytest.approx(0.64, abs=0.06)
    screen, queen = _queen("walk_queen_orange_bob.webp")
    assert armybar.hero_health(screen, queen) == pytest.approx(0.44, abs=0.06)  # read as no bar before
    screen, queen = _queen("walk_queen_down_bob.webp")
    assert armybar.hero_health(screen, queen) == pytest.approx(0.30, abs=0.06)  # red


def test_a_low_heros_red_outline_is_not_read_as_a_full_bar():
    # Max, 18 Nov: low, the bar's outline flashes red its whole length; a Champion at about
    # a third read as 100% and fell with no spell and no ability. (The bot's own 1177 x 920 frame.)
    screen = fixture("walk_champion_red_bob.webp")
    champion = next(c for c in armybar.find_cards(screen, _bar()) if c.kind == "single" and 540 <= c.left <= 550)
    assert armybar.hero_health(screen, champion) == pytest.approx(0.32, abs=0.06)


def test_the_orange_next_button_over_a_card_is_no_health_bar():
    screen = fixture("scout_bar_quake.webp")  # Next sits over the bar's right end while scouting
    assert all(armybar.hero_health(screen, c) is None for c in armybar.find_cards(screen, _bar()))


def test_her_greyed_card_ends_the_walk(monkeypatch):
    alive, queen = _queen("walk_queen_green_bob.webp")
    down = fixture("walk_queen_down_bob.webp")
    screens = iter([alive, down])
    game, cfg = _Hurt(), Config()
    cfg.bar = _bar()
    game.refresh = lambda: next(screens)
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    done = walk.Walk(queen, "nw", (100, 300), 0.0)
    walk._watch(game, cfg, done, {}, "Archer Queen")
    assert game.now < cfg.attack.walk_time and not done.fired  # down: the army goes in at once


def test_the_champion_and_her_invisibility_spells_on_bobs_bar():
    screen = fixture("bar_champion_invisibility_bob.webp")  # Max: Champion, Bats x6, Invisibility x5 and x3 (castle)
    cards = armybar.find_cards(screen, _bar())
    champion = [c for c in cards if armybar.card_is(screen, c, _picture("royal_champion"))]
    hidden = [c for c in cards if armybar.card_is(screen, c, _picture("invisibility_spell"))]
    bats = [c for c in cards if armybar.card_is(screen, c, _picture("bat_spell"))]
    assert len(champion) == 1 and champion[0].kind == "single"  # Ava's picture of her, on another account
    assert len(hidden) == 2 and all(c.kind == "spell" for c in hidden)  # her own and the castle's
    assert len(bats) == 1 and bats[0] not in hidden


def test_a_bar_passing_yellow_on_its_way_to_orange_is_read():
    # Max, 18 Nov: at about half her bar was yellow (between green and orange), read as no bar:
    # her ability went 6 s in, with the grass behind the bar taken for it once yellow counted.
    screen = fixture("walk_champion_yellow_bob.webp")
    champion = next(c for c in armybar.find_cards(screen, _bar()) if c.kind == "single" and 540 <= c.left <= 550)
    assert armybar.hero_health(screen, champion) == pytest.approx(0.56, abs=0.06)


def test_cards_not_yet_out_show_no_health_bar():
    # Max, 18 Nov: the King's and Dragon Duke's card art read as hurt bars (35%, 24%) before
    # anyone went in; a bar has a dark outline above and below, card art hasn't.
    screen = fixture("walk_cards_unplaced_bob.webp")
    assert all(armybar.hero_health(screen, c) is None for c in armybar.find_cards(screen, _bar()))


def test_her_ability_goes_just_before_her_last_invisibility_wears_off(monkeypatch):
    # Max, 18 Nov: held at 33% under her last spell, she fell as it wore off, ability unused.
    game, cfg = _Hurt(), Config()
    hero = type("C", (), {"center": (300, 850)})()
    spell = type("C", (), {"center": (700, 850)})()
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: 0.33)
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    monkeypatch.setattr(walk, "find", lambda *a: (100, 300))  # (seen where she stands: unseen, no spell goes)
    tapped = {}
    game.tap = lambda x, y, jitter=0: tapped.setdefault((x, y), game.now)
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(100, 300), invisibility=[spell])
    walk._watch(game, cfg, done, {id(spell): 1}, "Royal Champion")
    cast = tapped[spell.center]
    assert done.fired and cast + walk.INVISIBLE_FOR - 1.5 <= tapped[hero.center] < cast + walk.INVISIBLE_FOR


@pytest.mark.parametrize("name, health", [("walk_champion_lowred_bob.webp", 0.26),
                                          ("walk_champion_sliver_bob.webp", 0.09)])
def test_a_low_bar_in_its_red_glowing_outline_is_read(name, health):
    # Max, 18 Nov: low, her bar's outline glows red (dark red at first): both read as no bar, so she
    # was taken for hidden and neither her last spell nor her ability went on her.
    screen = fixture(name)
    champion = next(c for c in armybar.find_cards(screen, _bar()) if c.kind == "single" and 540 <= c.left <= 550)
    assert armybar.hero_health(screen, champion) == pytest.approx(health, abs=0.05)


def test_bright_grass_behind_her_card_is_not_her_bar():
    # Max, 18 Nov: on a lime-green base the grass showing through above the cards, a bright strip to
    # the far side, read 100% all walk while her bar under it fell to 31%: no spell went at all.
    screen = fixture("walk_champion_lime_bob.webp")
    champion = next(c for c in armybar.find_cards(screen, _bar()) if c.kind == "single" and 540 <= c.left <= 550)
    assert armybar.hero_health(screen, champion) == pytest.approx(0.31, abs=0.05)


def test_her_full_card_bar_is_not_taken_for_scenery_by_her_equipment_icons():
    # Max, 18 Nov: her full bar runs to the far side of the looked-at width; taken for grass, flecks of
    # her equipment icons over the card read 22%, and the walk ended at once with no spell.
    screen = fixture("walk_champion_icons_bob.webp")
    champion = next(c for c in armybar.find_cards(screen, _bar()) if c.kind == "single" and 540 <= c.left <= 560)
    assert armybar.hero_health(screen, champion) == pytest.approx(1.0, abs=0.03)


def test_sunny_grass_behind_cards_not_yet_out_is_no_bar():
    # Max, 18 Nov: a deep block of lime grass behind the Champion's and King's cards read as full
    # bars: she was taken for out already and no walk went.
    screen = fixture("walk_champion_sunny_bob.webp")
    assert [armybar.hero_health(screen, c) for c in armybar.find_cards(screen, _bar()) if c.kind == "single"] == [None] * 4


def test_a_strip_of_grass_high_over_her_card_is_not_her_bar():
    # Max, 18 Nov: a strip of lime grass 25 px over her card, not crossing into the next card's,
    # read 100% while she fell: no spell went.
    screen = fixture("walk_champion_strip_bob.webp")
    champion = next(c for c in armybar.find_cards(screen, _bar()) if c.kind == "single" and 540 <= c.left <= 560)
    assert armybar.hero_health(screen, champion) == pytest.approx(0.53, abs=0.05)


def test_once_she_is_hurt_her_spells_keep_her_hidden_one_after_another(monkeypatch):
    # The user, 18 Nov: an Invisibility Spell each time the last wears off, not only when she's low.
    game, cfg = _Hurt(), Config()
    cfg.attack.walk_time = 20.0
    hero = type("C", (), {"center": (300, 850)})()
    spell = type("C", (), {"center": (700, 850)})()
    health = itertools.chain([1.0] * 5, itertools.repeat(0.85))
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: next(health))
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    monkeypatch.setattr(walk, "find", lambda *a: (100, 300))  # (seen where she stands: unseen, no spell goes)
    tapped = []
    game.tap = lambda x, y, jitter=0: tapped.append(((x, y), game.now))
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(100, 300), invisibility=[spell])
    walk._watch(game, cfg, done, {id(spell): 3}, "Royal Champion")
    casts = [t for p, t in tapped if p == spell.center]
    assert len(casts) == 3 and casts[0] >= 5 * walk.LOOK_EVERY  # not before she's hurt...
    assert all(walk.INVISIBLE_FOR <= b - a <= walk.INVISIBLE_FOR + walk.LOOK_EVERY + 0.2
               for a, b in zip(casts, casts[1:]))  # ...then each as the last wears off


def test_a_spell_that_missed_her_is_followed_by_another_at_once(monkeypatch):
    game, cfg = _Hurt(), Config()
    cfg.attack.walk_time = 20.0
    hero = type("C", (), {"center": (300, 850)})()
    spell = type("C", (), {"center": (700, 850)})()
    # (Still dropping after the first, a tenth a second.)
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: max(0.3, 0.8 - 0.1 * game.now))
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    monkeypatch.setattr(walk, "find", lambda *a: (100, 300))  # (seen where she stands: unseen, no spell goes)
    tapped = []
    game.tap = lambda x, y, jitter=0: tapped.append(((x, y), game.now))
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(100, 300), invisibility=[spell])
    walk._watch(game, cfg, done, {id(spell): 2}, "Royal Champion")
    casts = [t for p, t in tapped if p == spell.center]
    assert len(casts) == 2 and casts[1] - casts[0] < walk.INVISIBLE_FOR - 0.5  # not waiting it out


def test_while_the_spirit_fox_hides_her_no_spell_goes(monkeypatch):
    game, cfg = _Hurt(), Config()
    cfg.attack.walk_time = 20.0
    hero = type("C", (), {"center": (300, 850)})()
    spell = type("C", (), {"center": (700, 850)})()
    health = itertools.chain([0.8] + [None] * 10, itertools.repeat(0.7))  # the fox hides her (her card shows no bar)
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: next(health))
    monkeypatch.setattr(walk.armybar, "is_spent", lambda *a: False)
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    monkeypatch.setattr(walk, "find", lambda *a: (100, 300))  # (seen where she stands: unseen, no spell goes)
    tapped = []
    game.tap = lambda x, y, jitter=0: tapped.append(((x, y), game.now))
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(100, 300), invisibility=[spell])
    walk._watch(game, cfg, done, {id(spell): 2}, "Royal Champion")
    casts = [t for p, t in tapped if p == spell.center]
    assert casts[0] < walk.LOOK_EVERY  # hurt: the first at once...
    assert casts[1] >= 11 * walk.LOOK_EVERY  # ...the next not while the fox has her, but as she shows


def test_on_grass_her_bar_is_known_by_its_level_badge():
    # Max, 18 Nov: on a grassy base, flecks of grass of her bar's green were taken for her bar and a
    # spell went on bare grass; her bar has her level on a purple badge just left of it.
    assert walk.find(fixture("walk_champion_grass_bob.webp"), None, (341, 556), 0.72,
                     walk.FIELD_STEP) == pytest.approx((375, 563), abs=6)
    assert walk.find(fixture("walk_champion_grass_hurt_bob.webp"), None, (375, 563), 0.47,
                     walk.FIELD_STEP) is None  # (hidden by a spell: only grass there)


def test_a_lamp_by_a_purple_roof_is_not_her_bar():
    # Max, 18 Nov: at 53% (her bar orange) a lit lamp beside a purple roof, of her bar's colour and
    # with "a badge", drew two spells onto a wall well away from her; her bar is a thin strip.
    assert walk.find(fixture("walk_champion_lamp_bob.webp"), None, (754, 279), 0.53, walk.FIELD_REACH, 19) is None


def test_on_a_dim_base_her_dimmer_bar_is_still_seen():
    # Max, 18 Nov: on a dark, teal-tinted base her bar and badge are duller; she went unseen and
    # every spell went on where she went down.
    assert walk.find(fixture("walk_champion_dim_bob.webp"), None, (300, 454), 0.66,
                     walk.FIELD_STEP, 52) == pytest.approx((310, 451), abs=6)


@pytest.mark.parametrize("name, health, hue, there, near", [
    ("walk_champion_lime_grass_bob.webp", 1.0, 48, (696, 204), (791, 192)),
    ("walk_champion_lime_grass2_bob.webp", 0.85, 50, (697, 207), (791, 192)),
    # (Strong lime grass just over it ran into it: a blotch too tall for a bar; the spell went where
    # she went in, 140 px off.)
    ("walk_champion_lime_over_bob.webp", 1.0, 48, (450, 251), (327, 181)),
])
def test_her_bar_on_lime_grass_of_its_colour_is_still_seen(name, health, hue, there, near):
    # Max, 18 Nov: over and under her bar, lime grass of its hue (paler); and a dark speck of
    # her over it. Unseen, the spell went on where she'd gone down, 120 px off.
    assert walk.find(fixture(name), None, near, health, walk.FIELD_REACH, hue) == pytest.approx(there, abs=6)


def test_her_yellow_bar_is_seen_though_greener_than_her_card():
    # Max, 18 Nov: at 53% her bar over her head was hue 31 by her card's 19: she went unseen and
    # the spell waited; none went and she fell.
    assert walk.find(fixture("walk_champion_yellow_far_bob.webp"), None, (318, 427), 0.53,
                     walk.FIELD_REACH, 19) == pytest.approx((366, 423), abs=6)


def test_her_bar_with_a_soft_top_row_is_seen():
    # Max, 18 Nov: zoomed in, her bar's 4 solid rows had a soft row over them, 24-67% of its colour.
    assert walk.find(fixture("walk_champion_soft_bob.webp"), None, (427, 258), 0.86,
                     walk.FIELD_REACH, 50) == pytest.approx((449, 244), abs=6)


def test_the_red_edge_of_a_flier_by_a_building_bar_is_not_her_bar():
    # Max, 18 Nov: a red flier's edge against a building's bar (its icon taken for her badge)
    # thins out over rows; her bar is a block of solid rows that ends sharply.
    assert walk.find(fixture("walk_champion_flier_bob.webp"), None, (754, 279), 0.45, walk.FIELD_REACH, 12) is None


def test_unseen_since_she_went_down_she_is_looked_for_further_as_she_walks(monkeypatch):
    # Max, 18 Nov: first hurt 270 px in from where she went down, past a fixed reach: never found.
    game, cfg = _Hurt(), Config()
    cfg.attack.walk_time = 9.0
    hero = type("C", (), {"center": (300, 850)})()
    health = iter([1.0] * 100)
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: next(health))
    monkeypatch.setattr(walk.armybar, "hero_bar", lambda screen, card: (1.0, 50))
    monkeypatch.setattr(walk, "_down", lambda *a: False)
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    reaches = []
    monkeypatch.setattr(walk, "find", lambda screen, before, near, h, reach, hue: reaches.append((game.now, reach)))
    walk._watch(game, cfg, walk.Walk(hero, "nw", (100, 300), 0.0, seen=(100, 300)), {}, "Royal Champion")
    assert reaches[0][1] <= walk.FIELD_STEP + walk.FIELD_WALK  # just down: near where she went in...
    assert next(r for t, r in reaches if t >= 8) >= 300  # ...seconds on, much further


@pytest.mark.parametrize("name, health, hue", [("walk_champion_greenlate_bob.webp", 0.56, 45),
                                               ("walk_champion_shortred_bob.webp", 0.31, 179)])
def test_her_bar_is_seen_green_over_a_yellow_card_short_and_red_and_over_old_lights(name, health, hue):
    # Max, 18 Nov: at 56% the bar over her head was still green while her card's had turned yellow;
    # at 31% it was 6 px long; and an orange building's lights had been just there before she went in.
    # Unseen, two spells went where she'd been 9 s before.
    assert walk.find(fixture(name), fixture("walk_champion_before2_bob.webp"), (348, 419), health,
                     walk.FIELD_REACH, hue) == pytest.approx((412, 445), abs=6)


def test_a_hit_before_the_spell_holds_her_is_not_a_miss(monkeypatch):
    # Max, 18 Nov: 78% at the cast, 63% as it took hold, then held there: no second spell for it.
    game, cfg = _Hurt(), Config()
    cfg.attack.walk_time = 3.5
    hero = type("C", (), {"center": (300, 850)})()
    spell = type("C", (), {"center": (700, 850)})()
    health = iter([0.78, 0.7, 0.63] + [0.63] * 100)
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: next(health))
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    monkeypatch.setattr(walk, "find", lambda *a: (100, 300))  # (seen where she stands: unseen, no spell goes)
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(100, 300), invisibility=[spell])
    walk._watch(game, cfg, done, {id(spell): 3}, "Royal Champion")
    assert done.cast == 1


def test_the_spirit_fox_turns_come_and_go_from_when_she_goes_down():
    assert walk.fox_gap(4.0, 2.0) == (False, 0.0)  # hidden by the fox at first...
    assert walk.fox_gap(4.0, 5.0) == (True, 5.0)  # ...then showing for its 6 s cooldown...
    assert walk.fox_gap(4.0, 11.0)[0] is False  # ...and hidden again
    assert walk.fox_gap(3.0, 8.5) == (True, 0.5)


def test_with_her_fox_spells_cover_each_gap_between_its_turns_and_never_its_turns(monkeypatch):
    game, cfg = _Hurt(), Config()
    cfg.attack.walk_time, cfg.attack.walk_fox = 30.0, "10"  # 4 s turns, 6 s apart: gaps 4-10, 14-20, 24-30
    hero = type("C", (), {"center": (300, 850)})()
    spell = type("C", (), {"center": (700, 850)})()
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: 0.8)
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    # (Seen in each gap's first 4.3 s: not standing just before the fox's turn, so nothing goes early.)
    monkeypatch.setattr(walk, "find", lambda *a: (100, 300) if 4 <= game.now % 10 < 8.3 else None)
    tapped = []
    game.tap = lambda x, y, jitter=0: tapped.append(((x, y), game.now))
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(100, 300), invisibility=[spell])
    walk._watch(game, cfg, done, {id(spell): 9}, "Royal Champion")
    casts = [t for p, t in tapped if p == spell.center]
    assert len(casts) == 6  # two a gap: as it opens, and as the first wears off...
    for cast, at in zip(casts, (4, 8, 14, 18, 24, 28)):
        assert at <= cast <= at + 2 * walk.LOOK_EVERY + 0.2  # ...none in the fox's turns


def test_with_her_standing_a_spell_goes_early_to_take_hold_as_the_fox_lets_her_go(monkeypatch):
    # Max, 18 Nov: a spell takes about 1.3 s to fall and take hold; cast as she showed again,
    # she lost 49% -> 30% meanwhile. Standing (fighting), it goes that much early on where she stands.
    game, cfg = _Hurt(), Config()
    cfg.attack.walk_time, cfg.attack.walk_fox = 12.0, "10"  # her fox's turns: 0-4, 10-14
    hero = type("C", (), {"center": (300, 850)})()
    spell = type("C", (), {"center": (700, 850)})()
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: 0.8)
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    monkeypatch.setattr(walk, "find", lambda *a: (400, 300) if game.now < 1.0 else None)  # then hidden
    tapped = []
    game.tap = lambda x, y, jitter=0: tapped.append(((x, y), game.now))
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(398, 302), found=True, invisibility=[spell])
    walk._watch(game, cfg, done, {id(spell): 1}, "Royal Champion")
    cast = next(t for p, t in tapped if p == spell.center)
    assert 4 - walk.SPELL_LAND <= cast < 4  # before the fox lets her go...
    assert tapped[tapped.index((spell.center, cast)) + 1][0] == (400, 300)  # ...where she stood


def test_a_spell_goes_early_only_on_her_standing_just_before_the_fox_took_her(monkeypatch):
    # Max, 18 Nov: standing when last seen, 9 s and a spell before: one went there early, and missed.
    done = walk.Walk(None, "nw", (100, 300), 0.0, seen=(400, 300), found=True, still=True, seen_at=1.0)
    assert not walk._spell_time(4.0, 13.5, done)  # (the fox's 2nd turn: 10-14)
    done.seen_at = 9.5
    assert walk._spell_time(4.0, 13.5, done)


def test_walking_she_is_looked_for_as_the_fox_lets_her_go_before_a_spell(monkeypatch):
    game, cfg = _Hurt(), Config()
    cfg.attack.walk_time, cfg.attack.walk_fox = 6.0, "10"
    hero = type("C", (), {"center": (300, 850)})()
    spell = type("C", (), {"center": (700, 850)})()
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: 0.8)
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    monkeypatch.setattr(walk, "find", lambda *a: (round(400 + 40 * game.now), 300)
                        if game.now < 1.0 or game.now >= 4.3 else None)  # (hidden by the fox meanwhile)
    tapped = []
    game.tap = lambda x, y, jitter=0: tapped.append(((x, y), game.now))
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(380, 300), found=True, invisibility=[spell])
    walk._watch(game, cfg, done, {id(spell): 1}, "Royal Champion")
    cast = next(t for p, t in tapped if p == spell.center)
    assert cast >= 4.3  # (walking on: not early, not where she was, but once she's seen again)
    assert tapped[tapped.index((spell.center, cast)) + 1][0][0] >= 400 + 40 * 4.3  # on her, or ahead


def test_as_the_fox_gap_closes_a_spell_goes_without_waiting_to_see_her(monkeypatch):
    # Max, 18 Nov: hit to 51% 1.2 s before the fox's turn, last seen 1.6 s before: the spell
    # waited to see her again, then the gap was too short for it; none went and she fell.
    game, cfg = _Hurt(), Config()
    cfg.attack.walk_time, cfg.attack.walk_fox = 9.6, "10"
    hero = type("C", (), {"center": (300, 850)})()
    spell = type("C", (), {"center": (700, 850)})()
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: 1.0 if game.now < 8.7 else 0.51)
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    monkeypatch.setattr(walk, "find", lambda *a: None)
    tapped = []
    game.tap = lambda x, y, jitter=0: tapped.append(((x, y), game.now))
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(318, 427), found=True, seen_at=7.2,
                     invisibility=[spell], track=[(6.4, (318, 427)), (7.2, (318, 427))])  # (standing)
    walk._watch(game, cfg, done, {id(spell): 4}, "Royal Champion")
    assert [t for p, t in tapped if p == spell.center] == [pytest.approx(8.8)]
    assert tapped[-1][0] == (318, 427)  # where she was last seen, standing (issue #30: by her heading)


def test_a_spell_goes_a_little_ahead_of_her_as_she_walks_and_on_her_standing():
    done = walk.Walk(None, "nw", (100, 300), 0.0, seen=(140, 300), found=True, seen_at=2.0)
    done.track = [(1.0, (100, 300)), (2.0, (140, 300))]  # 40 px a second, rightwards
    x, y = walk._ahead(done, 2.0, None)
    assert y == 300 and 150 < x <= 140 + walk.LEAD_MOST * walk.SPELL_RADIUS[0]  # ahead, she still inside it
    done.track = [(1.0, (140, 302)), (2.0, (140, 300))]
    assert walk._ahead(done, 2.0, None) == pytest.approx((140, 299), abs=4)  # standing: on her


def test_walked_out_of_a_spell_s_circle_she_gets_another_at_once(monkeypatch):
    # Max, 18 Nov: 50 px on from where a spell went she was hit, the next not yet due.
    game, cfg = _Hurt(), Config()
    cfg.attack.walk_time = 3.5
    hero = type("C", (), {"center": (300, 850)})()
    spell = type("C", (), {"center": (700, 850)})()
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: 0.7)
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    monkeypatch.setattr(walk, "find", lambda *a: (400, 300) if game.now < 2.0 else (400, 360))
    tapped = []
    game.tap = lambda x, y, jitter=0: tapped.append(((x, y), game.now))
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(400, 300), found=True, invisibility=[spell])
    walk._watch(game, cfg, done, {id(spell): 3}, "Royal Champion")
    casts = [t for p, t in tapped if p == spell.center]
    assert len(casts) == 2 and casts[1] - casts[0] < walk.INVISIBLE_FOR  # not waiting it out
    assert tapped[-1][0][1] >= 360  # on her where she walked to


def test_losing_health_she_gets_a_spell_whatever_the_fox_s_clock_says(monkeypatch):
    # Max, 18 Nov: hit from 92% to 76% in what the fox's clock had for the end of its gap and its
    # turn; the spell waited for it, and went at 75%.
    game, cfg = _Hurt(), Config()
    cfg.attack.walk_time, cfg.attack.walk_fox = 12.0, "10"
    hero = type("C", (), {"center": (300, 850)})()
    spell = type("C", (), {"center": (700, 850)})()
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: 1.0 if game.now < 9.5 else 0.92 - 0.1 * (game.now - 9.5))
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    monkeypatch.setattr(walk, "find", lambda *a: (400, 300))
    tapped = []
    game.tap = lambda x, y, jitter=0: tapped.append(((x, y), game.now))
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(400, 300), found=True, invisibility=[spell])
    walk._watch(game, cfg, done, {id(spell): 1}, "Royal Champion")
    casts = [t for p, t in tapped if p == spell.center]
    # (Hit a moment before the fox's turn, it waits for the turn; still hit in it, the clock's wrong:
    # a spell at once.)
    assert casts and casts[0] < 11.2  # the fox's clock: its gap all but over at 9.5, its turn from 10


def test_a_spell_waits_a_moment_to_see_her_again(monkeypatch):
    # Max, 18 Nov: spells went where she'd been seen a while ago, and she'd walked on.
    game, cfg = _Hurt(), Config()
    cfg.attack.walk_time = 5.0
    hero = type("C", (), {"center": (300, 850)})()
    spell = type("C", (), {"center": (700, 850)})()
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: 0.8)
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    sightings = iter([None, None, (150, 320)])
    monkeypatch.setattr(walk, "find", lambda *a: next(sightings, None))
    tapped = []
    game.tap = lambda x, y, jitter=0: tapped.append((x, y))
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(140, 300), found=True, seen_at=-2.0,
                     invisibility=[spell])
    walk._watch(game, cfg, done, {id(spell): 1}, "Royal Champion")
    assert tapped[tapped.index(spell.center) + 1] == (150, 320)  # where she was seen again


def test_low_a_spell_goes_at_once_without_waiting_to_see_her(monkeypatch):
    game, cfg = _Hurt(), Config()
    cfg.attack.walk_time = 2.0
    hero = type("C", (), {"center": (300, 850)})()
    spell = type("C", (), {"center": (700, 850)})()
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: 0.26)
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    monkeypatch.setattr(walk, "find", lambda *a: None)
    tapped = []
    game.tap = lambda x, y, jitter=0: tapped.append(((x, y), game.now))
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(140, 300), found=True, seen_at=-1.0,
                     invisibility=[spell], track=[(-2.0, (120, 300)), (-1.0, (140, 300))])
    walk._watch(game, cfg, done, {id(spell): 1}, "Royal Champion")
    assert [t for p, t in tapped if p == spell.center] == [0.0]  # by her heading, at once
    # (Seen 4 s before, her heading's too old to go by: none, low or not; issue #30.)
    game, tapped[:] = _Hurt(), []
    game.tap = lambda x, y, jitter=0: tapped.append(((x, y), game.now))
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(140, 300), found=True, seen_at=-4.0,
                     invisibility=[spell], track=[(-5.0, (120, 300)), (-4.0, (140, 300))])
    walk._watch(game, cfg, done, {id(spell): 1}, "Royal Champion")
    assert not [t for p, t in tapped if p == spell.center]


def _champion(screen):
    return next(c for c in armybar.find_cards(screen, _bar()) if c.kind == "single" and 540 <= c.left <= 560)


def test_her_fox_s_picture_on_her_card_greys_out_as_it_falls():
    # The user, 18 Nov: the pet's picture on her card is greyed out once it's down.
    alive = fixture("walk_champion_fox_alive_bob.webp")
    down = fixture("walk_champion_fox_down_bob.webp")
    assert armybar.pet_colour(alive, _champion(alive)) > 0.5
    assert armybar.pet_colour(down, _champion(down)) < 0.05


def test_once_her_fox_s_picture_stays_grey_its_turns_are_over(monkeypatch):
    colours = iter([0.6, 0.6, 0.0, 0.6, 0.0, 0.0])
    monkeypatch.setattr(walk.armybar, "pet_colour", lambda screen, card: next(colours))
    hero = type("C", (), {"center": (300, 850), "left": 250})()
    done = walk.Walk(hero, "nw", (100, 300), 0.0)
    for down in [False, False, False, False, False, True]:  # (one grey look alone isn't it)
        walk._pet(object(), done, "Royal Champion")
        assert done.fox_down == down


def test_the_rocket_spear_shows_over_her_card_once_she_is_down():
    spear = cv2.imread(str(REPO_TEMPLATES / "cards" / "rocket_spear.png"))
    placed, before = fixture("walk_champion_fox_alive_bob.webp"), fixture("walk_champion_before_bob.webp")
    cards = [c for c in armybar.find_cards(placed, _bar()) if c.kind == "single"]
    assert [armybar.shows_equipment(placed, c, spear) for c in cards] == [c.left == _champion(placed).left for c in cards]
    assert not armybar.shows_equipment(before, _champion(before), spear)


@pytest.mark.parametrize("spear, early", [(True, True), (False, True), (True, False)])
def test_with_the_rocket_spear_her_ability_goes_at_once_far_from_the_defences(monkeypatch, spear, early):
    # The user, 19 Nov: the Rocket Spear's ability throws at far defences: use it early, at the edge. Without
    # it, her ability waits for her last stand.
    game, cfg = _Hurt(), Config()
    cfg.attack.walk_time, cfg.attack.hero_walk, cfg.attack.walk_spear_early = 6.0, "champion", early
    hero = type("C", (), {"center": (300, 850), "top": 790})()
    monkeypatch.setattr(walk, "_pictures", lambda game, name: ["spear"] if name == walk.T.ROCKET_SPEAR else [])
    monkeypatch.setattr(walk.armybar, "hero_bar", lambda screen, card: None)
    monkeypatch.setattr(walk.armybar, "shows_equipment", lambda screen, card, picture: spear)
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: 1.0 if game.now < 3.0 else 0.9)
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    monkeypatch.setattr(walk, "find", lambda *a: (400, 300))
    tapped = []
    game.tap = lambda x, y, jitter=0: tapped.append(((x, y), game.now))
    game.refresh = lambda: np.zeros((920, 1177, 3), np.uint8)
    monkeypatch.setattr(walk, "_down", lambda *a: False)
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(400, 300), found=True)
    walk._watch(game, cfg, done, {}, "Royal Champion")
    ability = [t for p, t in tapped if p == hero.center]
    assert (ability and ability[0] < 0.5) if spear and early else not ability


def test_shots_flying_as_the_fox_s_turn_begins_send_no_spell_into_it(monkeypatch):
    # Max, 18 Nov: 82% -> 76% as the fox's turn began, a spell went into the turn: lost.
    game, cfg = _Hurt(), Config()
    cfg.attack.walk_time, cfg.attack.walk_fox, cfg.attack.walk_invisibility_health = 14.5, "10", 0.95
    hero = type("C", (), {"center": (300, 850)})()
    spell = type("C", (), {"center": (700, 850)})()
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: 1.0 if game.now < 9.9 else 0.8)
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    monkeypatch.setattr(walk, "find", lambda *a: (400, 300))
    tapped = []
    game.tap = lambda x, y, jitter=0: tapped.append(((x, y), game.now))
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(400, 300), found=True, invisibility=[spell])
    walk._watch(game, cfg, done, {id(spell): 2}, "Royal Champion")
    casts = [t for p, t in tapped if p == spell.center]
    assert casts and 14.0 - walk.SPELL_LAND - 0.3 <= casts[0] < 14.0  # to land as the turn (10-14) ends


@pytest.mark.parametrize("name, fired, down", [
    ("walk_champion_ability_grey_bob.webp", True, False),  # grey from her ability, her bar on it: she walks on
    ("walk_champion_fallen_bob.webp", True, True),  # grey, no bar: she's down
    ("walk_champion_fallen_bob.webp", False, True),
])
def test_her_card_greyed_by_her_ability_is_not_her_down(name, fired, down):
    # Max, 18 Nov: her ability greyed her card at 100%; the walk took her for fallen, the army went in.
    hero = _champion(fixture("walk_champion_fox_alive_bob.webp"))
    assert walk._down(fixture(name), hero, Config(), fired) == down



def test_her_fox_s_picture_still_shows_on_her_card_greyed_by_her_ability():
    # Max, 18 Nov: grey from her ability, the fox's picture kept its colour till the fox fell.
    alive = fixture("walk_champion_fox_alive_bob.webp")
    grey = fixture("walk_champion_grey_fox_bob.webp")
    assert armybar.is_spent(grey, _champion(alive), Config().bar)
    assert armybar.pet_colour(grey, _champion(alive)) > 0.5


def test_a_spell_s_cover_outlasts_another_cast_after_it():
    # Max, 18 Nov: cast, walked out, cast again; hidden by the first, the fox's clock was set by it.
    done = walk.Walk(None, "nw", (100, 300), 0.0, casts=[10.0, 12.0])
    assert not walk._covered(done, 10.5)
    assert all(walk._covered(done, t) for t in (11.2, 12.5, 15.0))  # the first's, as the second goes
    assert walk._covered(done, 12.0 + walk.SPELL_LAND + walk.INVISIBLE_FOR - 0.1)
    assert not walk._covered(done, 12.0 + walk.SPELL_LAND + walk.INVISIBLE_FOR)


def test_a_pale_sighting_off_from_her_counts_only_once_seen_again():
    # Max, 18 Nov: a wall's lit edge 76 px off, taken for her (pale) while she stood still.
    done = walk.Walk(None, "nw", (100, 300), 0.0, seen=(605, 470), found=True)
    far = walk.Sighting((569, 538), True)
    assert walk._confirmed(done, far, 10.0, 1.0) is None
    assert walk._confirmed(done, walk.Sighting((570, 536), True), 10.4, 1.0) is not None  # there again
    done.maybe = None
    assert walk._confirmed(done, walk.Sighting((610, 475), True), 11.0, 1.0) is not None  # near her: at once
    assert walk._confirmed(done, walk.Sighting((569, 538), False), 11.4, 1.0) is not None  # seen solid


@pytest.mark.parametrize("hue, spells", [(5, 1), (60, 3)])
def test_a_red_bar_seen_under_her_spell_with_her_health_holding_sends_no_other(monkeypatch, hue, spells):
    # Max, 19 Nov: at 33-38% and holding, her red bar seen under the spell (hidden or not, a red one's not
    # told apart) sent three spells back to back. A green one seen there is: it missed her.
    game, cfg = _Hurt(), Config()
    cfg.attack.walk_time = 4.0
    hero = type("C", (), {"center": (300, 850)})()
    spell = type("C", (), {"center": (700, 850)})()
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: 0.35)
    monkeypatch.setattr(walk.armybar, "is_spent", lambda *a: False)
    monkeypatch.setattr(walk, "sight", lambda *a: walk.Sighting((400, 300), False, 150.0, hue))
    monkeypatch.setattr(walk, "hidden", lambda *a: False)
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    tapped = []
    game.tap = lambda x, y, jitter=0: tapped.append(((x, y), game.now))
    done = walk.Walk(hero, "nw", (100, 300), 0.0, seen=(400, 300), found=True, invisibility=[spell])
    walk._watch(game, cfg, done, {id(spell): 5}, "Royal Champion")
    assert len([t for p, t in tapped if p == spell.center]) == spells


def test_heroes_are_told_apart_by_their_card_pictures_lit_and_fallen(real_vision):
    # Max, 12 Dec: a fallen hero's grey card isn't found as a card at all (and with Max's bar settings a
    # placed Dragon Duke's reads as a troop's): where each is gets read while they're lit, and the same pictures (in grey)
    # still tell the grey cards apart.
    lit = fixture("revive_heroes_lit_bob.webp")
    game = SimpleNamespace(vision=real_vision)
    named = attack.name_heroes(lit, armybar.find_cards(lit, _bar()), attack.hero_pictures(game))
    assert {h: c.left for h, c in named.items()} == {"warden": 442, "champion": 545, "king": 641, "duke": 739}
    pictures = attack.hero_pictures(game)
    # (The Duke in the first: alive, grey from his ability, his empty bar blinking off: light, not dark.)
    for name, down in (("revive_king_down_bob.webp", {"champion", "king"}),
                       ("revive_king_back_bob.webp", {"champion", "duke"}),
                       ("revive_refused_bob.webp", {"champion", "king"})):
        screen = fixture(name)
        assert {h for h, c in named.items() if armybar.hero_down(screen, c, _bar())} == down, name
        for hero, card in named.items():
            others = max(attack.hero_likeness(screen, card, p) for h, p in pictures.items() if h != hero)
            assert attack.hero_likeness(screen, card, pictures[hero]) - others >= attack.HERO_MARGIN, (name, hero)


@pytest.mark.parametrize("name, selected", [
    ("revive_selected_bob.webp", True),  # tapped with the King down: raised, in a white frame
    ("revive_king_down_bob.webp", False),  # not tapped yet
    ("revive_refused_bob.webp", False),  # tapped with no one down (the Duke alive, misread): not selected
])
def test_a_selected_revive_card_shows_its_white_frame(name, selected):
    revive = armybar.Card(950, 1039, 790, 900, "spell", 150.0)  # (as found on that bar)
    assert armybar.is_selected(fixture(name), revive) == selected


@pytest.mark.parametrize("name, revived", [
    ("walk_champion_fox_alive_bob.webp", False),  # on the field, her bar on her card
    ("walk_champion_ability_grey_bob.webp", False),  # grey from her ability, her bar still on it
    ("walk_champion_fallen_bob.webp", True),  # grey, no bar: down
])
@pytest.mark.parametrize("picked", [[], ["champion"], ["king", "duke"]])
def test_a_revive_brings_back_a_fallen_hero_by_her_card(monkeypatch, real_vision, name, revived, picked):
    # Max, 12 Dec (live): the Revive's card, then the fallen hero's card on the bar brings her back.
    # Her card is told by its picture while she's lit, and again grey once she's down.
    from farmbot import roles
    alive = fixture("walk_champion_fox_alive_bob.webp")
    hero = _champion(alive)
    revive = armybar.Card(900, 990, 790, 900, "spell", 150.0)
    taps = []
    monkeypatch.setattr(attack, "cast_at", lambda *a: pytest.fail("a Revive is never cast onto the field"))
    monkeypatch.setattr(attack, "_wait", lambda *a, **k: None)
    monkeypatch.setattr(armybar, "is_selected", lambda screen, card: True)
    cfg = Config()
    cfg.bar = _bar()
    cfg.attack.revive_heroes = picked
    game = SimpleNamespace(clock=lambda: 10.0, screen=alive, vision=real_vision, bar_page=0, hero_cards={},
                           tap=lambda x, y, **k: taps.append((x, y)), refresh=lambda: alive)
    game.later_spells = [attack.LaterSpell(revive, roles.REVIVE, float("inf"), None, 1, heroes=[hero])]
    attack.cast_due(game, cfg)  # (lit: where her card is, read)
    assert set(game.hero_cards[0]) >= {"champion"}
    game.screen = fixture(name)
    attack.cast_due(game, cfg)
    wanted = revived and (not picked or "champion" in picked)
    assert (taps == [revive.center, game.hero_cards[0]["champion"].center]) == wanted
    assert (game.later_spells == []) == wanted  # (her card lit again after it: the one Revive spent)


def test_rocket_spear_waits_for_defense_range_when_tactical_scan_present(monkeypatch):
    from farmbot.tactical_vision import DefenseScan, Detection

    game, cfg = _Hurt(), Config()
    cfg.attack.walk_time = 6.0
    cfg.attack.hero_walk = "champion"
    hero = type("C", (), {"center": (300, 850), "top": 790})()
    monkeypatch.setattr(walk, "_pictures", lambda game, name: ["spear"] if name == walk.T.ROCKET_SPEAR else [])
    monkeypatch.setattr(walk.armybar, "hero_bar", lambda screen, card: None)
    monkeypatch.setattr(walk.armybar, "shows_equipment", lambda screen, card, picture: True)
    monkeypatch.setattr(walk.armybar, "hero_health", lambda screen, card: 1.0)
    monkeypatch.setattr(attack, "pick_reward", lambda game: False)
    monkeypatch.setattr(walk, "_down", lambda *a: False)
    game.refresh = lambda: np.zeros((672, 860, 3), np.uint8)

    # First steps: Hero walks from (120, 300) toward defense at (520, 300); only enters range (<=250px) after t>=1.0
    def moving_sight(*_a):
        x = 120 if game.now < 1.0 else 320
        return walk.Sighting((x, 300), False, 150.0, 60)

    monkeypatch.setattr(walk, "sight", moving_sight)
    taps = []
    game.tap = lambda x, y, jitter=0: taps.append(((x, y), game.now))
    game.tactical_scan = DefenseScan(
        detections=(Detection("inferno", 0.94, (505, 285, 535, 315), (520, 300)),),
        elapsed_ms=10.0,
        model_name="coc_defenses",
        image_size=(860, 672),
    )
    done = walk.Walk(hero, "nw", (120, 300), 0.0, seen=(120, 300), found=True, spear_level=18)
    walk._watch(game, cfg, done, {}, "Royal Champion")
    spear_taps = [t for p, t in taps if p == hero.center]
    assert len(spear_taps) == 1
    assert spear_taps[0] >= 1.0  # held fire at 0s (400px out), fired cleanly once within range (<=250px)

