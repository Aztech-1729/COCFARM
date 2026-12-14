"""Small, deterministic frame sequences. Never require an emulator or model download."""
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from farmbot import armybar, live_spells, tactical_plan, tactical_vision
from farmbot.config import Config
from farmbot.tasks import attack


def frame(*packs, red=False):
    image = np.zeros((672, 860, 3), np.uint8)
    for x, y, count, hurt in packs:
        for i in range(count):
            dy = y + i * 12
            image[dy:dy+4, x:x+16] = (0, 155, 255) if i < hurt else (0, 255, 0)
    if red:
        image[230:234, 340:356] = (0, 0, 255)
    return image


def observe(battle, img, t):
    battle.observe(img, attack._troop_search_mask(img), t)


def test_split_army_tracks_independent_movement_and_expires_coverage():
    battle = live_spells.Battle({}, None, frame())
    battle.entries = [((200, 200), "dragon"), ((600, 320), "balloon")]
    for i in range(3):
        observe(battle, frame((200+i, 200, 4, 0), (600-i*5, 320, 3, 0)), i * .15)
    rage = battle.choose("rage", 1, 860)
    haste = battle.choose("haste", 1, 860)
    assert 210 < rage[0][0] < 230
    assert 560 < haste[0][0] < 598
    battle.reserve("rage", *rage[:2], 1)
    assert battle.choose("rage", 5, 860) is None
    assert battle.choose("haste", 5, 860) == haste
    assert battle.choose("rage", 14, 860) == rage
    observe(battle, frame(), .6)
    assert battle.choose("rage", 15, 860) is None


def test_scout_clutter_hud_singletons_and_duplicate_frames():
    img = frame((330, 240, 3, 0), (180, 300, 2, 2), (600, 540, 2, 0))
    battle = live_spells.Battle({}, None, img)
    for i in range(3):
        observe(battle, img, i * .2)
    assert not battle.packs
    img = frame((230, 220, 2, 0), (610, 300, 1, 0))
    for _ in range(3):
        observe(battle, img, .8)
    assert len(battle.packs) == 1 and battle.choose("rage", 1, 860) is None
    observe(battle, img, 1.8)
    assert battle.packs[0].seen == 1


def test_damage_and_poison_require_persistent_observations():
    battle = live_spells.Battle({}, None, frame())
    for i in range(3):
        observe(battle, frame((290, 230, 4, 0)), i * .15)
    assert battle.choose("heal", 1, 860) is None
    assert battle.choose("haste", 1, 860) is None
    for i in range(3):
        observe(battle, frame((290, 230, 4, 2), red=True), .5 + i * .15)
        assert bool(battle.choose("heal", 1, 860)) == (i >= 1)
        assert bool(battle.choose("poison", 1, 860)) == (i >= 2)


def test_freeze_needs_a_current_defense_not_a_line_or_scout_point():
    battle = live_spells.Battle({}, None, frame())
    for i in range(3):
        observe(battle, frame((250, 220, 3, 0)), .1*i)
    beam = [{"kind": "beam", "spot": (270, 250)}]
    assert tactical_plan.tactical_freeze_threat_near_troops(
        None, (250, 220), None, {}, None, hazards=beam) is None
    assert battle.choose("freeze", 1, 860) is None
    det = tactical_vision.Detection("inferno", .95, (310, 220, 350, 260), (330, 240))
    scan = tactical_vision.DefenseScan((det,), 10., "test", (860, 672))
    target = battle.choose("freeze", 1, 860, scan)
    assert target[0] == det.center
    battle.reserve("freeze", *target[:2], 1)
    assert not battle.choose("ice", 3, 860, scan)


@pytest.mark.parametrize("event", ["empty", "stale", "lost", "victory", "unselected", "spent", "unchanged"])
def test_card_selection_rechecks_and_verifies(event, monkeypatch):
    card = armybar.Card(100, 176, 560, 658, "spell", 160.)
    taps = []
    img = frame((300, 250, 3, 0))
    stamp = time.monotonic()
    battle = live_spells.Battle({}, None, frame())
    game = SimpleNamespace(clock=lambda: 1., live_battle=battle, later_spells=[], screen=img,
                           bar_shift=(), wait=lambda *a, **kw: None, unit_pictures={},
                           tap=lambda x, y, **kw: taps.append((x, y)))
    attack._queue_live(game, card, "rage_spell", 1)
    game.clock = lambda: 10.
    game.frame_at = stamp - (1 if event == "stale" else 0)
    if event == "empty":
        game.screen = frame()
    for t in (stamp-.4, stamp-.2):
        observe(battle, img, t)

    def refresh():
        game.screen = frame() if event == "lost" else img
        game.frame_at = time.monotonic()
        return game.screen

    game.refresh = refresh
    monkeypatch.setattr(attack, "_result_visible", lambda g: bool(taps) and event == "victory")
    monkeypatch.setattr(attack, "read_count", lambda *a: 1)
    monkeypatch.setattr(attack.roles, "identify", lambda *a: {card: "rage_spell"})
    monkeypatch.setattr(armybar, "is_selected", lambda *a: event != "unselected")
    monkeypatch.setattr(armybar, "is_spent", lambda *a: event == "spent" and len(taps) == 2)
    attack.cast_due(game, Config())
    assert len(taps) == {"empty": 0, "stale": 0, "lost": 1, "victory": 1, "unselected": 1}.get(event, 2)
    assert bool(game.later_spells) == (event != "spent")
    if event == "unchanged":
        attack.cast_due(game, Config())
        assert len(taps) == 2


def test_overlay_preserves_source(tmp_path):
    img = frame((320, 220, 3, 0))
    original = img.copy()
    battle = live_spells.Battle({}, None, frame(), debug=str(tmp_path / "overlay.jpg"))
    observe(battle, img, .1)
    battle.write_overlay(img, None, None, "held")
    assert cv2.imread(battle.debug).shape == img.shape
    assert np.array_equal(img, original)


def test_amber_only_track_requires_consistent_movement():
    battle = live_spells.Battle({}, None, frame())
    for i in range(3):
        observe(battle, frame((200, 240, 3, 3)), i * .15)
    assert battle.choose("heal", 1, 860) is None
    for i in range(3):
        observe(battle, frame((450+i*4, 240, 3, 3)), .6 + i * .15)
    assert battle.choose("heal", 1, 860)[0][0] > 450


def test_invisibility_leaves_nearby_target_visible():
    from farmbot.tasks import walk

    hero = (300, 240)
    img = frame()
    target = (336, 240)
    scan = SimpleNamespace(detections=[SimpleNamespace(center=target)])
    aim = walk._avoid_hiding_defenses(hero, hero, img, scan)
    assert walk._outside(target, aim, img)
    assert not walk._outside(hero, aim, img)


def test_reward_haste_is_queued_and_sweep_cannot_dump_it(monkeypatch):
    card = armybar.Card(100, 176, 560, 658, "spell", 160.)
    img = frame()
    battle = live_spells.Battle({}, None, img)
    game = SimpleNamespace(clock=lambda: 5., live_battle=battle, later_spells=[], screen=img,
                           bar_shift=(), unit_pictures={}, reward_points=iter([(2, 3)]),
                           reward_picked=True, reward_cards=[(100, "spell", 0)], refresh=lambda: img,
                           spell_spot=(700, 350))
    monkeypatch.setattr(attack, "_result_visible", lambda g: False)
    monkeypatch.setattr(attack, "read_count", lambda *a: 1)
    monkeypatch.setattr(attack.roles, "identify", lambda *a: {card: "haste_spell"})
    monkeypatch.setattr(armybar, "find_cards", lambda *a: [card])
    monkeypatch.setattr(armybar, "is_spent", lambda *a: False)
    monkeypatch.setattr(armybar, "card_is_active", lambda *a: True)
    assert not attack.place_reward_troops(game, Config())
    assert game.later_spells[0].live_key == "haste"
    game.screen = img
    game.later_spells.clear()
    assert not attack.sweep_unspent_cards(game, Config(), force=True)
