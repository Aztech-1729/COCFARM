"""Troops and spells by role: each card told apart by its picture, troops
going in tanks first and Wall Breakers in groups, a Jump on the way in,
Rage with the troops, and a Freeze, Heal or Poison a while later."""

import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from farmbot import armybar, plan, redline, roles
from farmbot.armybar import Card
from farmbot.config import Config
from farmbot.tasks import attack

from test_plan import CountingBattle, facing, one_side
from conftest import draw_button
from test_redline import CX, CY, base_screen, diamond_distance


# -- telling cards apart -------------------------------------------------------
def _card(left: int, kind: str = "troop") -> Card:
    return Card(left, left + 90, 700, 810, kind, 120.0)


def _bar(patterns: list[np.ndarray], kinds: list[str]) -> tuple[np.ndarray, list[Card]]:
    """A screen whose cards show ``patterns`` where a card's picture is."""
    screen = np.zeros((920, 1177, 3), np.uint8)
    cards = [_card(100 + i * 100, kind) for i, kind in enumerate(kinds)]
    for card, pattern in zip(cards, patterns):
        art = armybar.card_art(screen, card)
        art[:] = cv2.resize(pattern, (art.shape[1], art.shape[0]), interpolation=cv2.INTER_NEAREST)
    return screen, cards


def _pattern(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 255, (8, 8, 3), dtype=np.uint8)


def test_each_card_is_the_unit_its_picture_matches_best():
    screen, cards = _bar([_pattern(1), _pattern(2), _pattern(3)], ["troop", "spell", "single"])
    known = {"giant": [armybar.card_art(screen, cards[0])], "rage_spell": [armybar.card_art(screen, cards[1])],
             "archer": [armybar.card_art(screen, cards[2])]}
    found = roles.identify(screen, cards, known)
    assert found == {cards[0]: "giant", cards[1]: "rage_spell"}  # (a hero card is never a troop or spell)
    assert roles.label(cards[0], found) == "troop giant" and roles.label(cards[2], found) == "single"


def test_a_card_two_pictures_match_about_as_well_is_left_unknown():
    # (The Heal and the Jump bottle look alike: the best has to be clearly the best.)
    screen, cards = _bar([_pattern(1)], ["spell"])
    picture = armybar.card_art(screen, cards[0])
    near = picture.copy()
    half = len(near) // 2
    near[:half] = 255 - near[:half]  # half of it the same
    assert roles.identify(screen, cards, {"healing_spell": [picture], "jump_spell": [picture]}) == {}
    assert roles.identify(screen, cards, {"healing_spell": [picture], "jump_spell": [near]}) == {
        cards[0]: "healing_spell"}
    assert roles.identify(screen, cards, {"healing_spell": [near]}) == {}  # (not alike enough: unknown)


def test_the_lightning_card_is_told_apart_whichever_way_its_bolts_are():
    """The Lightning card's bolts move: live (7 Dec), one frame matched the first picture at only
    0.77 and the card was played the old way. Its second look (lightning_spell/) names it."""
    from conftest import fixture
    from farmbot.vision import TemplateLibrary
    from test_plan import _bar_860
    screen = fixture("lightning_other_frame_bar.png")
    known = roles.pictures(TemplateLibrary("templates"))
    spells = [c for c in armybar.find_cards(screen, _bar_860()) if c.kind == "spell"]
    found = roles.identify(screen, spells, known)
    assert [found.get(c) for c in spells] == ["earthquake_spell", "healing_spell", "ice_block_spell",
                                              "lightning_spell", "freeze_spell"]
    first = known["lightning_spell"][0]  # (the one look alone: not told apart)
    assert roles.identify(screen, spells, {**known, "lightning_spell": [first]}).get(spells[3]) is None


def test_a_spell_card_not_told_apart_logs_its_closest_pictures(caplog):
    """Live (6 and 7 Dec): a Lightning card came out "spell x1", played the old way, with nothing to
    say why; the closest pictures and their scores tell next time."""
    screen, cards = _bar([_pattern(1)], ["spell"])
    picture = armybar.card_art(screen, cards[0])
    near = picture.copy()
    near[:len(near) // 2] = 255 - near[:len(near) // 2]
    with caplog.at_level("INFO", logger="farmbot.roles"):
        assert roles.identify(screen, cards, {"lightning_spell": [near], "ice_block_spell": [near[::-1]]}) == {}
    line = next(r.getMessage() for r in caplog.records if "isn't told apart" in r.getMessage())
    assert f"x={cards[0].left}" in line and "lightning_spell" in line and "ice_block_spell" in line
    caplog.clear()
    with caplog.at_level("INFO", logger="farmbot.roles"):
        roles.identify(screen, cards, {"lightning_spell": [picture]})  # told apart: nothing to say
    assert not any("isn't told apart" in r.getMessage() for r in caplog.records)


def test_another_look_of_a_unit_counts_too():
    screen, cards = _bar([_pattern(5)], ["troop"])
    other, _ = _bar([_pattern(6)], ["troop"])
    looks = [armybar.card_art(other, cards[0]), armybar.card_art(screen, cards[0])]
    assert roles.identify(screen, cards, {"barbarian": looks}) == {cards[0]: "barbarian"}


def test_the_shipped_pictures_are_found_by_name(tmp_path):
    from farmbot.vision import TemplateLibrary

    from farmbot.catalog import PICTURES
    from farmbot.game import T

    assert roles.UNIT_DIR == T.UNIT_CARDS and any(p.name == T.UNIT_CARDS and p.folder for p in PICTURES)
    library = TemplateLibrary("templates")
    known = roles.pictures(library)
    assert {"barbarian", "archer", "barch_squad", "giant", "wall_breaker", "rage_spell", "healing_spell",
            "jump_spell", "freeze_spell", "poison_spell", "haste_spell", "bat_spell"} <= set(known)
    assert set(known) - set(roles.OLDER) <= set(roles.TROOP_ROLES) | set(roles.SPELL_ROLES)  # each has a role
    (tmp_path / "cards" / "units" / "giant").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "cards" / "units" / "giant" / "old.png"), _pattern(1))
    assert list(roles.pictures(TemplateLibrary(tmp_path))) == ["giant"]  # (a folder of looks)
    assert roles.pictures(TemplateLibrary(tmp_path / "none")) == {}


def test_troops_go_tanks_first_then_up_close_then_wall_breakers_then_ranged():
    archer, breaker, giant, unknown, barch = (_card(i * 100) for i in range(5))
    found = {archer: "archer", breaker: "wall_breaker", giant: "giant", barch: "barch_squad"}
    assert roles.troop_order([archer, breaker, giant, unknown, barch], found) == [giant, unknown, barch, breaker,
                                                                                  archer]
    assert roles.troop_order([archer, unknown], {}) == [archer, unknown]  # (none told apart: as the bar has them)


def test_wall_breakers_go_a_group_to_a_spot():
    assert list(roles.grouped(iter([(1, 1), (2, 2)]))) == [(1, 1)] * 3 + [(2, 2)] * 3


# -- in a battle ---------------------------------------------------------------
def screen_with(sim):
    shown = base_screen()
    sim.draw(shown)
    return shown


@pytest.fixture(autouse=True)
def _results_elsewhere(monkeypatch, tmp_path):
    monkeypatch.setattr(attack, "RESULT_SCREENS", tmp_path / "results")


def battle(make_game, monkeypatch, cards, names, for_stars=False, on=True, spells="all", asked=None, kept=(), smart=False):
    """A battle with ``cards`` ((kind, count) each), the bar's troop and
    spell cards being ``names`` (None: no picture matches it)."""
    sim = CountingBattle(cards)
    line = redline.detect(screen_with(CountingBattle(cards)), Config().redline)
    drops = []  # (card index, point, time)
    holder = {}

    def tap(x, y):
        before = len(sim.deployed)
        sim.tap(x, y)
        if len(sim.deployed) > before:
            drops.append((sim.selected, sim.deployed[-1][1], holder["game"].clock()))

    def identify(screen, bar, known):
        units = sorted((c for c in bar if c.kind in ("troop", "spell")), key=lambda c: c.left)
        if asked is not None:
            asked.extend(c.kind for c in units)
        kinds = {c.kind for c in units}  # (the names of the kinds asked about, in the bar's order)
        return {c: n for c, n in zip(units, [n for (k, _), n in zip(cards, names) if k in kinds]) if n}

    def screen(device):
        # The battle is over (its result showing) once the whole bar is out.
        shown = screen_with(sim)
        if all(c["count"] == 0 for i, c in enumerate(sim.cards) if i not in kept):  # (kept: left in the bar)
            draw_button(shown, "buttons/return_home", 1400, 300)
        return shown

    def count(game, card, cfg):  # (the simulated bar draws no count the bot can read)
        return next((c["count"] for c in sim.cards if abs(c["left"] - card.left) < 20 and c["count"]), None)

    monkeypatch.setattr(roles, "pictures", lambda library: {"giant": [np.zeros((4, 4, 3), np.uint8)]})
    monkeypatch.setattr(roles, "identify", identify)
    monkeypatch.setattr(attack, "read_count", count)
    game, _ = make_game(screen, on_tap=tap)
    holder["game"] = game
    cfg = Config()
    cfg.attack.spells, cfg.attack.unit_roles, cfg.attack.waves = spells, on, 1
    cfg.attack.smart_spells = smart  # Timed placement tests have no battlefield HP bars.
    cfg.human.enabled = False
    attack.attack(game, cfg, for_stars=for_stars)
    return drops, line


ARMY = [("troop", 8), ("troop", 6), ("troop", 4), ("spell", 2), ("spell", 1), ("spell", 1)]
NAMES = ["archer", "wall_breaker", "giant", "rage_spell", "healing_spell", "poison_spell"]


def _first(drops, index):
    return next(i for i, (card, _, _) in enumerate(drops) if card == index)


def test_farming_by_role(make_game, monkeypatch):
    drops, line = battle(make_game, monkeypatch, ARMY, NAMES)
    assert _first(drops, 2) < _first(drops, 1) < _first(drops, 0)  # Giants, Wall Breakers, Archers
    breakers = [p for card, p, _ in drops if card == 1]
    assert len(breakers) == 6 and all(math.dist(a, b) < 10 for a, b in zip(breakers[0::3], breakers[1::3]))
    assert all(math.dist(a, b) < 10 for a, b in zip(breakers[0::3], breakers[2::3]))  # three to a spot
    last_troop = max(t for card, _, t in drops if card in (0, 1, 2))
    rages = [(p, t) for card, p, t in drops if card == 3]
    assert len(rages) == 2 and all(t - last_troop < 3 for _, t in rages)  # with the troops...
    assert len({facing(p, line) for p, _ in rages}) == 2 and all(diamond_distance(p) < 0.8 for p, _ in rages)
    # ...round the base's outer part, where they are. The Heal and Poison a while after.
    (heal_at, heal_t), = [(p, t) for card, p, t in drops if card == 4]
    (poison_at, poison_t), = [(p, t) for card, p, t in drops if card == 5]
    rage_t = min(t for _, t in rages)
    assert heal_t - rage_t == pytest.approx(roles.LATER[roles.HEAL], abs=2.5)
    assert poison_t - rage_t == pytest.approx(roles.LATER[roles.POISON], abs=2.5)
    assert math.dist(poison_at, (CX, CY)) < math.dist(heal_at, (CX, CY))  # the Poison on the middle


def test_off_or_with_no_card_told_apart_the_bar_plays_as_before(make_game, monkeypatch):
    def plays(names, on):
        drops, _ = battle(make_game, monkeypatch, ARMY, names, on=on)
        return [card for card, _, _ in drops]

    before = plays(NAMES, on=False)
    assert before[:8] == [0] * 8 and before.index(1) < before.index(2)  # bar order, spells after the troops
    assert plays([None] * 6, on=True) == before


def test_auto_spells_play_each_spell_its_way_and_leave_the_troops_be(make_game, monkeypatch):
    asked = []
    drops, _ = battle(make_game, monkeypatch, ARMY, NAMES, on=False, spells="auto", asked=asked)
    assert asked and set(asked) == {"spell"}  # only the spell cards looked at
    order = [card for card, _, _ in drops]
    assert order[:8] == [0] * 8 and order.index(1) < order.index(2)  # the troops in the bar's order
    rage_t = min(t for card, _, t in drops if card == 3)
    (heal_t,) = [t for card, _, t in drops if card == 4]
    (poison_t,) = [t for card, _, t in drops if card == 5]
    assert heal_t - rage_t == pytest.approx(roles.LATER[roles.HEAL], abs=2.5)  # the spells by what they are
    assert poison_t - rage_t == pytest.approx(roles.LATER[roles.POISON], abs=2.5)


def test_auto_casts_every_spell_but_invisibility(monkeypatch):
    cards = [_card(100, "spell"), _card(200, "spell"), _card(300, "spell")]
    monkeypatch.setattr(attack, "_cards_like", lambda game, spells, name: [cards[2]]
                        if name == attack.T.INVISIBILITY_SPELL_CARD else [])
    cfg = Config()
    cfg.attack.spells = "auto"
    assert attack.spells_to_cast(SimpleNamespace(), cards, cfg) == cards[:2]
    cfg.attack.spells = "bat"
    assert attack.spells_to_cast(SimpleNamespace(vision=SimpleNamespace(library=SimpleNamespace(
        has=lambda name: True))), cards, cfg) == []


def test_a_star_battle_jumps_the_walls_in_its_way_first(make_game, monkeypatch):
    cards = [("troop", 10), ("spell", 1), ("spell", 2)]
    drops, line = battle(make_game, monkeypatch, cards, ["archer", "jump_spell", "freeze_spell"], for_stars=True)
    order = [card for card, _, _ in drops]
    assert order[0] == 1  # the Jump before anyone goes in
    side = one_side([p for card, p, _ in drops if card == 0], line)
    jump = drops[0][1]
    assert side and facing(jump, line) == side and diamond_distance(jump) < 0.85
    freezes = [(p, t) for card, p, t in drops if card == 2]
    last_troop = max(t for card, _, t in drops if card == 0)
    assert len(freezes) == 2 and all(facing(p, line) == side for p, _ in freezes)  # further in on the push
    assert all(t - last_troop >= Config().attack.star_spell_delay + roles.LATER[roles.FREEZE] - 1 for _, t in freezes)


def test_a_heal_goes_as_soon_as_a_hero_is_hurt(monkeypatch):
    hero, heal = _card(100, "single"), _card(300, "spell")
    cast = []
    monkeypatch.setattr(attack, "cast_at", lambda game, card, *a: cast.append(card))
    health = {"now": 0.9}
    monkeypatch.setattr(armybar, "hero_health", lambda screen, card: health["now"])
    game = SimpleNamespace(clock=lambda: 10.0, screen=np.zeros((4, 4, 3), np.uint8))
    game.later_spells = [attack.LaterSpell(heal, roles.HEAL, 18.0, None, 1, heroes=[hero])]
    attack.cast_due(game, Config())
    assert cast == []  # healthy, and not its time yet
    health["now"] = 0.5
    attack.cast_due(game, Config())
    assert cast == [heal] and game.later_spells == []



def test_every_spell_with_a_picture_has_a_way_to_go():
    named = {name for name in roles.names(__import__("farmbot.vision", fromlist=["TemplateLibrary"])
                                          .TemplateLibrary("templates")) if name.endswith("_spell")}
    left_to_the_spot = {"bat_spell", "earthquake_spell", "totem_spell", "invisibility_spell"}  # (their own code)
    assert named - left_to_the_spot <= set(roles.SPELL_ROLES)
    assert {"lightning_spell", "clone_spell", "skeleton_spell", "overgrowth_spell", "ice_block_spell",
            "revive_spell", "recall_spell", "angry_spell", "heroic_spell"} <= named


def test_the_new_spells_go_their_ways(make_game, monkeypatch):
    cards = [("troop", 10), ("spell", 2), ("spell", 1), ("spell", 1), ("spell", 1)]
    names = ["archer", "clone_spell", "lightning_spell", "recall_spell", "skeleton_spell"]
    drops, _ = battle(make_game, monkeypatch, cards, names, on=False, spells="auto", kept=(3,))
    order = [card for card, _, _ in drops]
    assert 3 not in order  # the Recall stays in the bar
    clone_t = min(t for card, _, t in drops if card == 1)
    skeleton_t = min(t for card, _, t in drops if card == 4)
    (zap_t,) = [t for card, _, t in drops if card == 2]
    assert abs(skeleton_t - clone_t) < 3  # both with the troops
    assert zap_t - clone_t == pytest.approx(roles.LATER[roles.ZAP], abs=2.5)  # the Lightning a while later


def test_a_star_battle_clones_its_troops_and_sends_skeletons_ahead(make_game, monkeypatch):
    cards = [("troop", 10), ("spell", 1), ("spell", 1)]
    drops, line = battle(make_game, monkeypatch, cards, ["archer", "clone_spell", "skeleton_spell"],
                         for_stars=True, spells="auto")
    side = one_side([p for card, p, _ in drops if card == 0], line)
    (clone,) = [p for card, p, _ in drops if card == 1]
    (skeleton,) = [p for card, p, _ in drops if card == 2]
    assert side and facing(clone, line) == side and facing(skeleton, line) == side
    assert diamond_distance(skeleton) < diamond_distance(clone)  # the Skeletons further in, ahead of the troops


def test_a_star_battle_spaces_a_heal_cards_spells_along_the_push(make_game, monkeypatch):
    cards = [("troop", 10), ("spell", 3)]
    drops, line = battle(make_game, monkeypatch, cards, ["archer", "healing_spell"], for_stars=True, spells="auto")
    side = one_side([p for card, p, _ in drops if card == 0], line)
    heals = [(p, t) for card, p, t in drops if card == 1]
    assert len(heals) == 3 and all(facing(p, line) == side for p, _ in heals)
    times = [t for _, t in heals]
    assert all(b - a >= attack.HEAL_GAP - 1 for a, b in zip(times, times[1:]))  # one at a time
    depths = [diamond_distance(p) for p, _ in heals]
    assert depths[0] > depths[1] > depths[2]  # each further in, following the troops


def test_a_hurt_hero_brings_the_next_heal_sooner_but_not_all_of_them(monkeypatch):
    hero, heal = _card(100, "single"), _card(300, "spell")
    cast = []
    monkeypatch.setattr(attack, "cast_one", lambda game, card, spot, cfg: cast.append((spot, clock["now"])))
    monkeypatch.setattr(armybar, "hero_health", lambda screen, card: 0.4)  # hurt the whole time
    clock = {"now": 10.0}
    game = SimpleNamespace(clock=lambda: clock["now"], screen=np.zeros((4, 4, 3), np.uint8))
    game.later_spells = [attack.LaterSpell(heal, roles.HEAL, due, spot, 1, heroes=[hero], one=True)
                         for due, spot in attack.heal_plan(3, 18.0, {"ne": [(1000, 200)]}, (600, 400), ["ne"], 0.5)]
    for now in (10.0, 11.0, 12.0):
        clock["now"] = now
        attack.cast_due(game, Config())
    assert [t for _, t in cast] == [10.0]  # the first straight away; the next waits for it to run out
    clock["now"] = 10.0 + attack.HEAL_GAP
    attack.cast_due(game, Config())
    assert len(cast) == 2 and len(game.later_spells) == 1


def test_heal_plan_goes_further_in_one_at_a_time():
    edges = {"ne": [(1000, 200), (1100, 260)], "sw": [(300, 600)]}
    steps = attack.heal_plan(3, 20.0, edges, (600, 400), ["ne"], 0.5)
    assert [t for t, _ in steps] == [20.0, 20.0 + attack.HEAL_GAP, 20.0 + 2 * attack.HEAL_GAP]
    spots = [p for _, p in steps]
    assert spots[0] == plan.push_spot(edges, (600, 400), ["ne"], 0.5)
    assert math.dist(spots[2], (600, 400)) < math.dist(spots[1], (600, 400)) < math.dist(spots[0], (600, 400))
    assert len(attack.heal_plan(None, 20.0, edges, (600, 400), ["ne"], 0.5)) == 1


def test_a_heroic_waits_for_a_hurt_hero(monkeypatch):
    hero, heroic = _card(100, "single"), _card(300, "spell")
    cast = []
    monkeypatch.setattr(attack, "cast_at", lambda game, card, *a: cast.append(card))
    health = {"now": 0.9}
    monkeypatch.setattr(armybar, "hero_health", lambda screen, card: health["now"])
    game = SimpleNamespace(clock=lambda: 10.0, screen=np.zeros((4, 4, 3), np.uint8))
    game.later_spells = [attack.LaterSpell(heroic, roles.HEROIC, 22.0, None, 1, heroes=[hero])]
    attack.cast_due(game, Config())
    assert cast == []  # healthy, and not its time yet
    health["now"] = 0.5
    attack.cast_due(game, Config())
    assert cast == [heroic] and roles.spell_role(heroic, {heroic: "heroic_spell"}) == roles.HEROIC


def test_a_lightning_with_an_air_army_goes_on_the_nearest_air_defense():
    edges = {"ne": [(1000, 200), (1100, 260)], "sw": [(300, 600), (400, 660)]}
    near, far = (950, 300), (450, 520)
    air = attack.BaseRead("air", air_defenses=[far, near])
    assert attack.nearest_air_defense(air, edges, ["ne"]) == near
    assert attack.nearest_air_defense(air, edges, ["sw"]) == far
    assert attack.nearest_air_defense(attack.BaseRead("ground", air_defenses=[near]), edges, ["ne"]) is None
    assert attack.nearest_air_defense(attack.BaseRead("air"), edges, ["ne"]) is None  # none found: the castle


def test_a_lightning_goes_on_the_clan_castle():
    castle = (500, 300)
    assert attack.role_spot(roles.ZAP, None, {}, {}, (600, 400), [], castle, Config()) == castle


def test_an_ice_block_never_follows_a_hurt_hero(monkeypatch):
    """An Ice Block freezes whatever it lands on, the army's own troops too: a
    hurt hero doesn't bring it (it would land where the hero is fighting)."""
    hero, ice = _card(100, "single"), _card(300, "spell")
    cast = []
    monkeypatch.setattr(attack, "cast_at", lambda game, card, *a: cast.append(card))
    health = {"now": 0.9}
    monkeypatch.setattr(armybar, "hero_health", lambda screen, card: health["now"])
    game = SimpleNamespace(clock=lambda: 10.0, screen=np.zeros((4, 4, 3), np.uint8))
    game.later_spells = [attack.LaterSpell(ice, roles.ICE, 18.0, (900, 300), 1, heroes=[hero])]
    attack.cast_due(game, Config())
    health["now"] = 0.3
    attack.cast_due(game, Config())
    assert cast == []  # hurt: still no Ice Block before its time


def test_a_freeze_and_an_ice_block_go_on_the_base_ahead_of_the_troops_never_on_them():
    troop_edges = {"ne": [(1000, 200), (1100, 260)], "sw": [(300, 600)]}
    center = (600, 400)
    cfg = Config()
    push = plan.push_spot(troop_edges, center, ["ne"], cfg.attack.star_spell_depth)  # where the troops are
    for role in (roles.FREEZE, roles.ICE):
        at = attack.role_spot(role, ["ne"], troop_edges, troop_edges, center, ["ne"], None, cfg)
        ahead = plan.push_spot(troop_edges, center, ["ne"], cfg.attack.star_spell_depth + roles.AHEAD)  # Skeletons
        assert math.dist(at, center) < math.dist(ahead, center) < math.dist(push, center)
        # Farming (troops all round the outside): the middle, not round the rim with them
        assert attack.role_spot(role, None, troop_edges, troop_edges, center, [], None, cfg) == center
    assert roles.ICE not in roles.HURT and roles.ICE not in roles.WATCH_HEROES


def test_an_ice_block_follows_the_freeze_once_it_has_run_out_further_in(monkeypatch):
    """Live (7 Dec, 3 battles): the Freeze and the Ice Block landed on the same spot 3 s apart, one
    stretch frozen twice over. The Ice Block now freezes the next stretch, once the Freeze has run out."""
    freeze, ice = _card(300, "spell"), _card(400, "spell")
    cast = []
    monkeypatch.setattr(attack, "cast_at", lambda game, card, *a: cast.append((card, clock["now"])))
    clock = {"now": 13.0}
    game = SimpleNamespace(clock=lambda: clock["now"], screen=None)
    game.later_spells = [attack.LaterSpell(freeze, roles.FREEZE, 13.0, (700, 300), 1),
                         attack.LaterSpell(ice, roles.ICE, 16.0, (650, 340), 1)]
    for now in (13.0, 16.0, 17.0):
        clock["now"] = now
        attack.cast_due(game, Config())
    assert cast == [(freeze, 13.0)]  # the Ice Block's time came while the Freeze still held
    clock["now"] = 13.0 + roles.FROZEN_GAP
    attack.cast_due(game, Config())
    assert cast == [(freeze, 13.0), (ice, 13.0 + roles.FROZEN_GAP)]
    troop_edges = {"ne": [(1000, 200), (1100, 260)], "sw": [(300, 600)]}
    center, cfg = (600, 400), Config()
    at = {role: attack.role_spot(role, ["ne"], troop_edges, troop_edges, center, ["ne"], None, cfg)
          for role in (roles.FREEZE, roles.ICE)}
    assert math.dist(at[roles.ICE], center) < math.dist(at[roles.FREEZE], center)  # the next stretch in


def _revive_battle(monkeypatch, heroes: dict[str, Card], count: int | None = 2):
    """A battle whose bar holds ``heroes`` (told by name) and a Revive card;
    ``down`` says who has fallen, and a tap on a fallen hero's card after the
    Revive's brings them back."""
    revive = _card(1000, "spell")
    down, taps = set(), []
    by_card = {id(c): h for h, c in heroes.items()}
    monkeypatch.setattr(attack, "hero_pictures", lambda game: {h: [] for h in heroes})
    monkeypatch.setattr(attack, "name_heroes", lambda screen, cards, pictures: dict(heroes))
    monkeypatch.setattr(attack, "hero_likeness", lambda screen, card, pictures: 1.0)
    monkeypatch.setattr(armybar, "find_cards", lambda screen, bar: [])
    monkeypatch.setattr(armybar, "hero_down", lambda screen, card, bar: by_card.get(id(card)) in down)
    monkeypatch.setattr(armybar, "is_spent", lambda screen, card, bar: False)
    monkeypatch.setattr(attack, "_wait", lambda *a, **k: None)
    monkeypatch.setattr(attack, "cast_at", lambda *a: pytest.fail("a Revive is never cast onto the field"))

    selected = {"on": False}  # (the game selects a Revive only while someone is down)
    monkeypatch.setattr(armybar, "is_selected", lambda screen, card: card is revive and selected["on"])

    def tap(x, y, **k):
        taps.append((x, y))
        if (x, y) == revive.center:
            selected["on"] = bool(down)
        elif selected["on"]:
            selected["on"] = False
            down.discard(next((h for h, c in heroes.items() if c.center == (x, y)), None))

    clock = {"now": 10.0}
    game = SimpleNamespace(clock=lambda: clock["now"], screen=np.zeros((4, 4, 3), np.uint8), tap=tap,
                           refresh=lambda: game.screen, bar_page=0, hero_cards={})
    game.later_spells = [attack.LaterSpell(revive, roles.REVIVE, math.inf, None, count, heroes=list(heroes.values()))]
    return game, revive, down, taps, clock


def test_a_revive_waits_for_a_hero_to_fall_however_long_it_takes(monkeypatch):
    king = _card(100, "single")
    game, revive, down, taps, clock = _revive_battle(monkeypatch, {"king": king})
    for now in (10.0, 60.0, 170.0):  # (no more 45 s fallback onto the field: it brought no one back, 12 Dec)
        clock["now"] = now
        attack.cast_due(game, Config())
    assert taps == [] and len(game.later_spells) == 1


def test_a_revive_taps_its_card_then_the_fallen_hero_s(monkeypatch):
    king, duke = _card(100, "single"), _card(200, "troop")  # (a placed Duke's card reads as a troop's)
    game, revive, down, taps, clock = _revive_battle(monkeypatch, {"king": king, "duke": duke})
    down.add("duke")
    attack.cast_due(game, Config())
    assert taps == [revive.center, duke.center] and not down
    assert game.later_spells[0].count == 1  # one left for the next fall
    down.add("king")
    attack.cast_due(game, Config())
    assert taps[2:] == [revive.center, king.center] and game.later_spells == []  # the card's spent


def test_a_revive_is_only_for_the_heroes_picked(monkeypatch):
    king, duke = _card(100, "single"), _card(200, "single")
    game, revive, down, taps, clock = _revive_battle(monkeypatch, {"king": king, "duke": duke})
    cfg = Config()
    cfg.attack.revive_heroes = ["duke"]
    down.add("king")
    attack.cast_due(game, cfg)
    assert taps == []  # the King isn't picked: he stays down
    down.add("duke")
    attack.cast_due(game, cfg)
    assert taps == [revive.center, duke.center] and down == {"king"}


def test_a_revive_the_game_won_t_select_taps_no_hero(monkeypatch):
    # 12 Dec: an alive Duke, his card grey from his ability and his bar nearly empty, read as down; the
    # game didn't select the Revive, and a tap on his card only said "You have used the ability already!".
    duke = _card(200, "single")
    game, revive, down, taps, clock = _revive_battle(monkeypatch, {"duke": duke})
    monkeypatch.setattr(armybar, "hero_down", lambda screen, card, bar: True)  # (misread)
    attack.cast_due(game, Config())
    assert taps == [revive.center] and len(game.later_spells) == 1 and game.later_spells[0].tries == 0
    attack.cast_due(game, Config())
    assert taps == [revive.center]  # not again straight away
    clock["now"] += attack.REVIVE_AGAIN
    attack.cast_due(game, Config())
    assert taps == [revive.center] * 2


def test_a_revive_that_brings_no_one_back_is_given_up_on(monkeypatch):
    king = _card(100, "single")
    game, revive, down, taps, clock = _revive_battle(monkeypatch, {"king": king}, count=None)
    monkeypatch.setattr(armybar, "is_selected", lambda screen, card: True)
    game.tap = lambda x, y, **k: taps.append((x, y))  # (selected, but the hero's tap brings no one back)
    down.add("king")
    for _ in range(attack.REVIVE_TRIES + 2):
        attack.cast_due(game, Config())
    assert len(taps) == 2 * attack.REVIVE_TRIES and game.later_spells == []


def test_the_revive_card_is_kept_whatever_spells_are_cast(monkeypatch):
    bats, revive, other = _card(100, "spell"), _card(200, "spell"), _card(300, "spell")
    like = {attack.T.BAT_SPELL_CARD: [bats], attack.REVIVE_CARD: [revive]}
    monkeypatch.setattr(attack, "_cards_like", lambda game, spells, name: [c for c in like.get(name, []) if c in spells])
    cfg = Config()
    cfg.attack.spells = "bat"
    assert attack.spells_to_cast(None, [bats, revive, other], cfg) == [bats, revive]


def test_a_later_spell_on_a_bar_that_scrolls_is_found_again_when_due(monkeypatch):
    old, new = _card(300, "spell"), _card(700, "spell")
    cast, asked = [], []
    monkeypatch.setattr(attack, "cast_at", lambda game, card, *a: cast.append(card))

    def refind(game, cfg, spell, scroll=True):
        asked.append(scroll)
        return new if scroll else None

    monkeypatch.setattr(attack, "refind_card", refind)
    game = SimpleNamespace(clock=lambda: 20.0, screen=None, abilities_waiting=True)
    game.later_spells = [attack.LaterSpell(old, roles.ZAP, 18.0, None, 1, name="lightning_spell")]
    attack.cast_due(game, Config())
    assert cast == [] and len(game.later_spells) == 1  # abilities to come: the bar isn't scrolled yet
    game.abilities_waiting = False
    attack.cast_due(game, Config())
    assert cast == [new] and asked == [False, True] and game.later_spells == []


def test_a_spell_on_two_screenfuls_of_the_bar_waits_once():
    # (a spell is one card: where the screenfuls overlap, it shows on both)
    game = SimpleNamespace(later_spells=[attack.LaterSpell(_card(700, "spell"), roles.ZAP, 30.0, None, 1,
                                                           name="lightning_spell")])
    assert attack.waits_already(game, "lightning_spell")
    assert not attack.waits_already(game, "ice_block_spell")
    assert not attack.waits_already(SimpleNamespace(later_spells=[]), "lightning_spell")


def test_a_later_spell_seen_further_on_is_looked_for_that_way_first(monkeypatch):
    # The bar went back a screenful for the heroes' abilities; the Heal was seen on the last one:
    # one swipe on finds it, not one back toward the start first.
    spell_card = _card(500, "spell")
    pages = {"at": 0, "swipes": []}
    monkeypatch.setattr(armybar, "find_cards", lambda screen, bar: [spell_card] if pages["at"] == 1 else [])
    monkeypatch.setattr(roles, "identify", lambda screen, cards, known: {spell_card: "healing_spell"})

    def scroll(game, cfg, forward=True):
        pages["swipes"].append(forward)
        to = pages["at"] + (1 if forward else -1)
        if not 0 <= to <= 1:
            return False
        pages["at"] = to
        game.bar_page = to
        return True

    monkeypatch.setattr(attack, "scroll_bar", scroll)
    monkeypatch.setattr(attack, "_placed_on_show", lambda game, cfg: [])
    later = attack.LaterSpell(_card(900, "spell"), roles.HEAL, 0.0, None, 1, name="healing_spell", page=1)
    game = SimpleNamespace(refresh=lambda: None, unit_pictures={"healing_spell": []}, later_spells=[later],
                           bar_page=0)
    assert attack.refind_card(game, Config(), later) is spell_card
    assert pages["swipes"] == [True]


def test_a_later_spell_whose_card_is_still_selected_is_found_where_it_was(monkeypatch):
    # BOB, 7 Dec: one Heal of two cast, its card stays selected (a white frame, raised): the bar's
    # cards are found by their frames, so it wasn't one, and the second Heal was never cast.
    heal = _card(955, "spell")
    swipes = []
    monkeypatch.setattr(armybar, "find_cards", lambda screen, bar: [])  # (the selected card isn't found)
    monkeypatch.setattr(roles, "identify", lambda screen, cards, known:
                        {c: "healing_spell" for c in cards if c is heal})
    monkeypatch.setattr(attack, "scroll_bar", lambda game, cfg, forward=True: swipes.append(forward) or False)
    later = attack.LaterSpell(heal, roles.HEAL, 0.0, (500, 300), 1, name="healing_spell", one=True, page=1)
    game = SimpleNamespace(refresh=lambda: None, unit_pictures={"healing_spell": []}, later_spells=[later],
                           bar_page=1)
    assert attack.refind_card(game, Config(), later) is heal
    assert swipes == []
    game.bar_page = 0  # (the bar moved since: what's there now is another card)
    assert attack.refind_card(game, Config(), later, scroll=False) is None


def test_refind_card_scrolls_back_and_finds_the_heroes_again(monkeypatch):
    spell_card, hero = _card(500, "spell"), _card(200, "single")
    pages = {"at": 1}  # the bar ends on its second screen; the Lightning is on the first
    monkeypatch.setattr(armybar, "find_cards", lambda screen, bar: [spell_card])
    monkeypatch.setattr(roles, "identify", lambda screen, cards, known:
                        {spell_card: "lightning_spell" if pages["at"] == 0 else "ice_block_spell"})

    def scroll(game, cfg, forward=True):
        to = pages["at"] + (1 if forward else -1)
        if not 0 <= to <= 1:
            return False
        pages["at"] = to
        return True

    monkeypatch.setattr(attack, "scroll_bar", scroll)
    monkeypatch.setattr(attack, "_placed_on_show", lambda game, cfg: [hero])
    later = attack.LaterSpell(_card(900, "spell"), roles.ZAP, 0.0, None, 1, name="lightning_spell")
    game = SimpleNamespace(refresh=lambda: None, unit_pictures={"lightning_spell": []}, later_spells=[later])
    assert attack.refind_card(game, Config(), later, scroll=False) is None  # not on show, not scrolled
    assert attack.refind_card(game, Config(), later) is spell_card and pages["at"] == 0
    assert later.heroes == [hero]


def test_smart_battle_keeps_spells_without_live_targets(make_game, monkeypatch):
    cards = [("troop", 6), ("spell", 3), ("spell", 1), ("spell", 2), ("spell", 1)]
    names = ["dragon", "rage_spell", "haste_spell", "freeze_spell", "healing_spell"]
    drops, _ = battle(make_game, monkeypatch, cards, names, spells="auto", kept=(1, 2, 3, 4), smart=True)
    assert drops and all(index == 0 for index, _, _ in drops)
