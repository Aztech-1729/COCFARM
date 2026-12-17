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


@pytest.mark.parametrize("event", ["empty", "stale", "lost", "victory", "unselected", "spent", "unchanged",
                                   "swapped", "delayed", "already_selected", "duplicate_frame"])
def test_card_selection_rechecks_and_verifies(event, monkeypatch):
    card = armybar.Card(100, 176, 560, 658, "spell", 160.)
    taps = []
    img = frame((300, 250, 3, 0))
    # A no-op sleep can put several simulated frames on one Windows clock tick.
    # Advance capture time by the requested waits, except for a frozen stream.
    stamp = 100.
    capture = [stamp]
    monkeypatch.setattr(attack.time, "monotonic", lambda: capture[0])

    def wait(seconds, **kwargs):
        capture[0] += seconds

    battle = live_spells.Battle({}, None, frame())
    game = SimpleNamespace(clock=lambda: 1., live_battle=battle, later_spells=[], screen=img,
                           bar_shift=(), wait=wait, unit_pictures={},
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
        if event != "duplicate_frame" or len(taps) < 2:
            game.frame_at = time.monotonic()
        return game.screen

    game.refresh = refresh
    monkeypatch.setattr(attack, "_result_visible", lambda g: bool(taps) and event == "victory")
    counts = iter([1, 1, 0])
    monkeypatch.setattr(attack, "read_count", lambda *a: next(counts) if event == "delayed" else 1)
    monkeypatch.setattr(attack, "_active_field", lambda g: True)
    monkeypatch.setattr(attack.roles, "identify", lambda *a: {card: "haste_spell" if taps and event == "swapped" else "rage_spell"})
    monkeypatch.setattr(armybar, "is_selected", lambda *a: event == "already_selected" or
                        (bool(taps) and event != "unselected"))
    monkeypatch.setattr(armybar, "is_spent", lambda *a: event == "spent" and len(taps) == 2)
    attack.cast_due(game, Config())
    assert len(taps) == {"empty": 0, "stale": 0, "lost": 1, "victory": 1, "unselected": 1,
                         "swapped": 1, "already_selected": 1}.get(event, 2)
    assert bool(game.later_spells) == (event not in ("spent", "delayed"))
    if event == "already_selected":
        assert taps[0][1] < 400
    if event in ("duplicate_frame", "delayed"):
        assert battle.effects
    if event == "unchanged":
        assert not battle.effects and game.later_spells[0].due == 11.5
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


@pytest.mark.parametrize("late", [False, True])
def test_reward_haste_is_queued_and_sweep_cannot_dump_it(monkeypatch, late):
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
    if late:
        # The immediate placement pass already ran when follow_bar timed out.
        game.reward_cards = []
        game.reward_pending = ([(card, True)], 15.)
        assert not attack.place_reward_troops(game, Config())
        monkeypatch.setattr(attack, "_raw_bar", lambda *a: [(card, False)])
        attack.check_late_reward(game, Config())
        assert not game.reward_pending and not game.reward_cards
    else:
        assert not attack.place_reward_troops(game, Config())
    assert game.later_spells[0].live_key == "haste"
    game.screen = img
    game.later_spells.clear()
    assert not attack.sweep_unspent_cards(game, Config(), force=True)


def test_small_base_freeze_still_covers_the_chosen_defense():
    def defense(label, x):
        return tactical_vision.Detection(label, .9, (x-10, 220, x+10, 240), (x, 230))

    edges = {"north": [(280, 200), (400, 120), (520, 200)]}
    threats = (defense("inferno", 300), defense("ad", 375), defense("clancastle", 310))
    scan = tactical_vision.DefenseScan(threats, 2, "test", (860, 672))
    aim, label = tactical_plan.tactical_freeze_threat_near_troops(scan, (295, 230), None, edges, (400, 280))
    assert label in ("inferno", "ad")
    assert aim == scan.of(label)[0].center


def test_runtime_error_holds_freeze_without_ending_battle(tmp_path, monkeypatch):
    def fail(*args):
        raise RuntimeError("provider lost")

    model = tmp_path / "provider.onnx"
    model.touch()
    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="input")], run=fail)
    monkeypatch.setattr(tactical_vision, "_get_session", lambda _: session)
    screen = np.random.default_rng(0).integers(0, 255, (672, 860, 3), dtype=np.uint8)
    assert tactical_vision.scan_base(screen, model_path=model) is None


def test_haste_avoids_larger_rage_area():
    battle = live_spells.Battle({}, None, frame())
    for i in range(3):
        observe(battle, frame((300+i*4, 240, 3, 0)), i*.15)
    haste = battle.choose("haste", 1, 860)
    x, y = haste[0]
    battle.reserve("rage", (x - 75, y), 70, 1)
    assert battle.choose("haste", 2, 860) is None
    assert battle.choose("haste", 14, 860) == haste


def _no_bars(i, x=580):
    """Animated fight with no green, amber, or red health bars."""
    image = frame()
    for j in range(3):
        cv2.circle(image, (x+j*19-i*5, 210+i*10+j*5), 12, (230, 120, 55), -1)
    return image


def test_blinking_structure_on_an_entry_lane_cannot_trigger_spells():
    battle = live_spells.Battle({}, (435, 340), frame(), entries=[((640, 165), "dragon")])
    for i in range(8):
        img = frame()
        cv2.circle(img, (570, 240), 20, (210 if i % 2 else 82, 112, 65), -1)
        observe(battle, img, i * .3)
    assert battle.packs and not any(p.friendly for p in battle.packs)
    assert battle.choose("rage", 2.1, 860) is None


def test_motion_requires_a_deployment_lane_and_rejects_camera_and_static_frames():
    battle = live_spells.Battle({}, (435, 340), frame(), entries=[((640, 165), "dragon")])
    for i in range(6):
        observe(battle, _no_bars(i, 230), i*.3)
    assert not battle.packs
    for i in range(6):
        observe(battle, _no_bars(i), 2+i*.3)
    assert battle.choose("rage", 4, 860)
    # A full-screen change is never evidence of a new group.
    observe(battle, np.full_like(frame(), 255), 4.1)
    assert not battle.packs
    for i in range(6):
        observe(battle, _no_bars(2), 5+i*.3)
    assert not battle.packs


@pytest.mark.parametrize(("key", "lost"), [("rage", False), ("haste", False), ("heal", False),
                                           ("freeze", False), ("freeze", True)])
def test_motion_without_hp_bars_can_cast_and_confirm_one_charge(monkeypatch, key, lost):
    """Reproduce the 93-219ms frames in the LDPlayer logs, with the card bar visible."""
    battle = live_spells.Battle({}, (435, 340), frame(), entries=[((640, 165), "balloon")])
    card = armybar.Card(100, 176, 560, 658, "spell", 160.)
    img = _no_bars(5)
    taps = []
    clock = [10.]
    monkeypatch.setattr(attack.time, "monotonic", lambda: clock[0])
    for i in range(5):
        observe(battle, _no_bars(i), 8.1+i*.34)
    assert battle.packs and all(not p.bars for p in battle.packs)
    game = SimpleNamespace(clock=lambda: clock[0], live_battle=battle, screen=img, frame_at=9.781,
                           later_spells=[], bar_shift=(), unit_pictures={}, tap=lambda x, y, **kw: taps.append((x, y)))
    name = next(n for n, k in live_spells.KEYS.items() if k == key)
    attack._queue_live(game, card, name, 1)
    game.later_spells[0].due = 9.
    scan = tactical_vision.DefenseScan(tuple(
        tactical_vision.Detection("inferno", .95, (x-15, 270, x+15, 300), (x, 285)) for x in (490, 645)
    ), 25, "mock", (860, 672))

    def refresh():
        clock[0] += .18
        game.frame_at = clock[0] - .125
        game.screen = _no_bars(5+len(taps))
        if len(taps) == 1:
            cv2.rectangle(game.screen, (100, 560), (176, 658), (255, 255, 255), 4)
        return game.screen

    game.refresh = refresh
    game.wait = lambda seconds, **kw: clock.__setitem__(0, clock[0]+seconds)
    monkeypatch.setattr(tactical_vision, "scan_base", lambda *a: None if lost and taps else scan)
    monkeypatch.setattr(attack, "_result_visible", lambda g: False)
    monkeypatch.setattr(attack, "read_count", lambda *a: 1)
    monkeypatch.setattr(attack.roles, "identify", lambda *a: {card: name})
    monkeypatch.setattr(armybar, "is_spent", lambda *a: len(taps) == 2)
    attack.cast_due(game, Config())
    if lost:
        assert taps == [card.center] and game.later_spells
        return
    assert len(taps) == 2 and taps[0] == card.center
    assert not game.later_spells
    if key == "freeze":
        assert taps[1] in scan.points("inferno")
    else:
        assert 500 < taps[1][0] < 600 and 240 < taps[1][1] < 320


def test_one_obscured_frame_can_reconnect_but_cannot_cast():
    battle = live_spells.Battle({}, None, frame())
    for t in (0., .15):
        observe(battle, frame((340, 260, 3, 0)), t)
    observe(battle, frame(), .30)
    assert not battle.packs and not battle.choose("rage", .30, 860)
    observe(battle, frame((343, 260, 3, 0)), .45)
    assert battle.choose("rage", .45, 860)
    observe(battle, frame(), .60)
    observe(battle, frame((343, 260, 3, 0)), 1.3)
    assert not battle.choose("rage", 1.3, 860)


def test_bar_flicker_does_not_restart_motion_track():
    battle = live_spells.Battle({}, (435, 340), frame(), entries=[((640, 165), "dragon")])
    for i in range(4):
        img = _no_bars(i)
        if i == 2:
            img |= frame((576, 220, 2, 0))
        observe(battle, img, i*.2)
    assert battle.choose("rage", .6, 860)
    assert not battle.choose("heal", .6, 860)


def test_portrait_corrects_swapped_headers_without_changing_heroes():
    troop = armybar.Card(20, 96, 560, 658, "spell", 130.)
    spell = armybar.Card(120, 196, 560, 658, "troop", 130.)
    hero = armybar.Card(220, 296, 560, 658, "single", 130.)
    cards, names = attack._correct_card_kinds([troop, spell, hero], {troop: "dragon", spell: "rage_spell"})
    assert [c.kind for c in cards] == ["troop", "spell", "single"]
    assert names == {cards[0]: "dragon", cards[1]: "rage_spell"}


@pytest.mark.parametrize("event", ["refused", "false_grey", "reward", "result", "spent", "popup", "leftover"])
def test_troop_retry_requires_the_same_active_slot(monkeypatch, event):
    img = frame()
    card = armybar.Card(100, 176, 560, 658, "troop", 150.)
    img[560:658, 100:176] = (150, 30, 200)
    img[600:620, 125:145] = (255, 255, 255)
    portrait = armybar.card_art(img, card).copy()
    if event == "reward":
        img[560:658, 100:176] = (0, 220, 30)
    if event == "spent":
        img[560:658, 100:176] = 110
    game = SimpleNamespace(refresh=lambda: img, has=lambda _: True, find=lambda _: event == "popup",
                           bar_shift=(), rewards_seen=int(event == "reward"),
                           live_battle=True, unfinished_pages=set(), bar_page=0)
    monkeypatch.setattr(attack, "_result_visible", lambda g: event == "result")
    monkeypatch.setattr(attack, "read_count", lambda *a: 2)
    calls = []

    def deploy(*args, count):
        calls.append(count)
        return event != "leftover"

    monkeypatch.setattr(attack, "deploy_card", deploy)
    unfinished = [] if event == "false_grey" else [card]
    attack._retry_troops(game, Config(), [card], unfinished, {card: portrait}, None, None)
    assert calls == ([2] if event in ("refused", "false_grey", "leftover") else [])
    assert game.unfinished_pages == ({0} if event == "leftover" else set())


def test_grey_card_rediscovered_after_reward_is_still_spent():
    card = armybar.Card(100, 176, 560, 658, "troop", 0.)
    assert armybar.is_spent(frame(), card, Config().bar)


def test_ice_card_count_skips_the_pale_border_before_the_x(monkeypatch):
    # Mask sizes and scores measured from an 860x672 event card.
    card = armybar.Card(18, 108, 790, 900, "troop", 79.)
    pieces = [np.ones(shape, np.uint8) for shape in [(20, 49), (14, 12), (17, 11), (17, 12)]]
    scores = {20: ("0", -.96), 14: ("7", .57), 17: ("2", .94)}
    font = SimpleNamespace(classify=lambda mask: scores[mask.shape[0]])
    game = SimpleNamespace(_current=frame, vision=SimpleNamespace(font=lambda name: font))
    monkeypatch.setattr(attack.text, "segment", lambda *args: pieces)
    assert attack.read_count(game, card, Config()) == 22


@pytest.mark.parametrize(("width", "expected"), [(1, 4), (2, 4), (5, 41), (6, 41)])
def test_selected_border_is_not_an_extra_one(monkeypatch, width, expected):
    card = armybar.Card(1043, 1132, 790, 900, "spell", 100.)
    # The compressed selection frame produced a 17x1 strip scoring .70 as "1".
    pieces = [np.ones(shape, np.uint8) for shape in [(11, 13), (14, 15), (17, width)]]
    scores = {11: ("0", .40), 14: ("4", .86), 17: ("1", .70)}
    font = SimpleNamespace(classify=lambda mask: scores[mask.shape[0]])
    game = SimpleNamespace(_current=frame, vision=SimpleNamespace(font=lambda name: font))
    monkeypatch.setattr(attack.text, "segment", lambda *args: pieces)
    assert attack.read_count(game, card, Config()) == expected


@pytest.mark.parametrize("event", ["normal", "shifted", "refused", "popup", "result", "stale", "wrong_card", "slow",
                                   "bad_header", "lost_count", "duplicate"])
def test_late_physical_troop_after_both_sweeps(make_game, monkeypatch, event):
    import itertools

    from conftest import SimulatedBattle, blank_screen, draw_button

    battle = SimulatedBattle([("troop", 22)])
    battle.cards[0]["left"] = 18
    selection_frames = []

    def screens(device):
        # Fake waits advance only the game clock. Give each simulated capture
        # its own timestamp even when Windows runs two in one clock tick.
        game.clock.sleep(.03)
        duplicate = event == "duplicate" and battle.selected is not None and not selection_frames
        if event != "stale" and not duplicate:
            device.frame_at = game.clock()
        img = blank_screen()
        battle.draw(img)
        draw_button(img, "buttons/end_battle", 100, 700)
        if battle.selected is not None and battle.cards[0]["count"]:
            selection_frames.append(battle.cards[0]["count"])
            if event == "slow" and len(selection_frames) == 1:
                return img
            cv2.rectangle(img, (18, 765), (112, 870), (255, 255, 255), 5)
            if event == "result":
                draw_button(img, "buttons/return_home", 900, 300)
        return img

    game, device = make_game(screens, on_tap=battle.tap)
    monkeypatch.setattr(attack.time, "monotonic", game.clock)
    cfg = Config()
    cfg.human.enabled = False
    game.reward_points = itertools.cycle([(350, 400)])
    game.verified_drops = [(510, 405)] if event == "refused" else []
    game.unspent_sweep_tries = 2
    game.next_bar_check, game.bar_retries = 0., {}
    game.bar_top = 750
    shift = game.bar_shift = ((10, 99),) if event == "shifted" else ()
    game.later_spells, game.unit_pictures = [], {}
    monkeypatch.setattr(attack, "read_count", lambda *args: battle.cards[0]["count"])
    if event == "lost_count":
        monkeypatch.setattr(attack, "read_count", lambda *args: 22 if battle.selected is None else None)
    if event == "bad_header":
        find = armybar.find_cards
        monkeypatch.setattr(armybar, "find_cards", lambda *args: [
            attack.replace(c, kind="spell") for c in find(*args)])
        monkeypatch.setattr(attack.roles, "identify", lambda img, cards, known: {cards[0]: "dragon"})
    if event == "wrong_card":
        monkeypatch.setattr(attack.roles, "identify", lambda img, cards, known: {cards[0]: "rage_spell"})
    if event == "popup":
        monkeypatch.setattr(game, "has", lambda name: name == attack.T.PICK_REWARD)
        monkeypatch.setattr(game, "find", lambda name: True)
    if event == "refused":
        device.on_tap = lambda x, y: battle.tap(x, y) if y >= 765 else None
    if event == "stale":
        device.frame_at = time.monotonic() - 1
    progress = []
    for _ in range(6):
        game.refresh()
        progress.append(attack._recover_bar(game, cfg))
        game.wait(1.5, exact=True)
        if event == "result":
            break
    if event in ("normal", "shifted", "bad_header", "slow", "duplicate"):
        if event in ("slow", "duplicate"):
            assert progress[0] and sum(y >= 765 for _, y in device.taps) == 1
            assert selection_frames[:2] == [22, 22]
        assert len(battle.deployed) == 22
        assert sum(progress) == 4
        assert game.bar_shift == shift
        assert device.taps[0][0] < 115
        assert game.verified_drops == [(350, 400)]
    else:
        assert not any(progress)
        assert not battle.deployed
        if event == "refused":
            # Two six-unit bursts and a single probe, then back off.
            assert sum(y < 765 for _, y in device.taps) == 13
            # A temporary refusal cannot blacklist the stack for the battle.
            game.wait(6., exact=True)
            device.on_tap = battle.tap
            game.refresh()
            assert attack._recover_bar(game, cfg)
            assert len(battle.deployed) == 1
            assert abs(device.taps[-1][0] - 510) <= 1
        if event in ("stale", "popup", "wrong_card"):
            assert not device.taps


@pytest.mark.parametrize("fresh_tower", [True, False, "excluded", "paired", "hidden"])
def test_slow_freeze_scan_gets_one_new_frame_and_rechecks_tower(monkeypatch, fresh_tower):
    img = frame((300, 250, 3, 0))
    battle = live_spells.Battle({}, None, frame())
    for t in (9.6, 9.8):
        observe(battle, img, t)
    card = armybar.Card(100, 176, 560, 658, "spell", 160.)
    clock, taps, scans = [10.], [], []
    monkeypatch.setattr(attack.time, "monotonic", lambda: clock[0])
    game = SimpleNamespace(clock=lambda: clock[0], live_battle=battle, screen=img, frame_at=10.,
                           later_spells=[], bar_shift=(), unit_pictures={},
                           tap=lambda x, y, **kw: taps.append((x, y)),
                           wait=lambda delay, **kw: clock.__setitem__(0, clock[0]+delay))

    def refresh():
        clock[0] += .04
        game.frame_at = clock[0]
        return img

    def scan(*args):
        scans.append(game.frame_at)
        if len(scans) == 2:
            clock[0] += .34
        if len(scans) == 3 and not fresh_tower:
            return None
        y = 240 if fresh_tower == "excluded" else 280
        det = tactical_vision.Detection("inferno", .95, (310, y-20, 350, y+20), (330, y))
        pair = tactical_vision.Detection("ad", .85, (352, y-20, 392, y+20), (372, y))
        detections = (det, pair) if fresh_tower == "paired" else (det,)
        return tactical_vision.DefenseScan(detections, 10., "test", (860, 672))

    game.refresh = refresh
    attack._queue_live(game, card, "freeze_spell", 1)
    game.later_spells[0].due = 9.
    monkeypatch.setattr(tactical_vision, "scan_base", scan)
    monkeypatch.setattr(attack, "_result_visible", lambda game: False)
    monkeypatch.setattr(attack, "read_count", lambda *a: 1)
    monkeypatch.setattr(attack.roles, "identify", lambda *a: {card: "freeze_spell"})
    if fresh_tower == "hidden":
        rage = attack.replace(card, left=200, right=276)
        attack._queue_live(game, rage, "rage_spell", 1)
        game.later_spells[-1].due = 9.
        monkeypatch.setattr(attack, "_live_slot", lambda g, c, s: (rage if s.live_key == "rage" else None, False))
        monkeypatch.setattr(attack.roles, "identify", lambda *a: {rage: "rage_spell"})
    monkeypatch.setattr(armybar, "is_selected", lambda *a: bool(taps))
    monkeypatch.setattr(armybar, "is_spent", lambda *a: len(taps) == 2)
    attack.cast_due(game, Config())
    if fresh_tower == "hidden":
        assert len(taps) == 2 and taps[0] == rage.center
        assert [s.live_key for s in game.later_spells] == ["freeze"]
        return
    if fresh_tower == "excluded":  # under the loot HUD, even if the model returns it
        assert not taps and len(scans) == 1
        return
    assert len(scans) == 3 and scans[-1] > scans[-2]
    target = (351, 280) if fresh_tower == "paired" else (330, 280)
    assert taps == ([card.center, target] if fresh_tower else [card.center])


def test_revisit_page_after_hero_wait_and_refind_spells(monkeypatch):
    card = armybar.Card(760, 836, 560, 658, "spell", 130.)
    spell = attack.LaterSpell(card, "push", 0., None, 2, live_key="rage", page=1)
    game = SimpleNamespace(can_scroll_live=True, reward_pending=None, reward_cards=[], abilities_waiting=True,
                           unfinished_pages={0}, bar_page=1, bar_shift=((10, 99),), bar_retries={2: (2, 1, 5.)},
                           later_spells=[spell], next_bar_check=11.)
    monkeypatch.setattr(attack, "_unshifted_bar", lambda *a: ([], frame()))
    swipes = []

    def swipe(g, cfg, forward, live):
        assert live and not g.bar_shift
        swipes.append(forward)
        g.bar_page += 1 if forward else -1
        return True

    monkeypatch.setattr(attack, "scroll_bar", swipe)
    assert not attack._revisit_troops(game, Config())
    game.abilities_waiting = False
    assert attack._revisit_troops(game, Config())
    assert not game.bar_shift and not game.bar_retries and not game.next_bar_check
    assert spell.name == "rage_spell" and spell.page == 1
    assert not attack._revisit_troops(game, Config())
    assert not game.unfinished_pages and swipes == [False]


@pytest.mark.parametrize("event", ["shift", "busy", "popup", "troops", "no_move", "page"])
def test_spell_reveal_is_bounded_and_preserves_active_bar(monkeypatch, event):
    img = frame()
    shift = ((50, 100),) if event != "page" else ()
    card = armybar.Card(760, 836, 560, 658, "spell", 130.)
    spell = attack.LaterSpell(card, "push", 0., None, 2, live_key="rage",
                              name="rage_spell" if event == "page" else None)
    game = SimpleNamespace(can_scroll_live=True, reward_pending=event == "popup", reward_cards=[],
                           abilities_waiting=event == "busy", bar_retries={1: (5, 0, 0.)}, later_spells=[spell],
                           bar_top=550, bar_shift=shift, size=(860, 672), bar_page=1, _rescale=lambda: img,
                           bar_x=lambda x, y: x + (100 if shift else 0))
    shown = attack.replace(card, left=80, right=156, kind="troop" if event == "troops" else "spell")
    monkeypatch.setattr(attack, "_unshifted_bar", lambda *args: ([] if event == "shift" else [(shown, False)], img))
    monkeypatch.setattr(armybar, "card_is_active", lambda *args: True)
    swipes = []

    def swipe(g, cfg, forward, live):
        assert not g.bar_shift and live
        swipes.append(forward)
        return event != "no_move"

    monkeypatch.setattr(attack, "scroll_bar", swipe)
    attack._reveal_live_spell(game, Config(), spell)
    assert swipes == ([event != "page"] if event in ("shift", "no_move", "page") else [])
    if event in ("shift", "page"):
        assert not game.bar_shift and not game.bar_retries
    else:
        assert game.bar_shift == shift and game.bar_retries


def test_result_while_waiting_for_reward_preserves_result_coordinates(make_game):
    from conftest import blank_screen, draw_button

    def result(device):
        img = blank_screen()
        draw_button(img, "buttons/return_home", 900, 300)
        return img

    game, device = make_game(result)
    game.raw = blank_screen()
    game.bar_top, game.bar_shift = 750, ((10, 99),)
    game._rescale()
    game.reward_picked, game.reward_cards = True, [(18, "troop", 1)]
    game.reward_points = iter([(350, 400)])
    assert not attack.place_reward_troops(game, Config())
    assert not device.taps and not game.bar_shift and game.bar_top is None


def test_clipped_spell_retargets_only_after_fresh_frame(monkeypatch):
    clock, taps, swipes = [10.], [], []
    monkeypatch.setattr(attack.time, "monotonic", lambda: clock[0])
    battle = live_spells.Battle({}, None, frame())
    img = frame((400, 290, 3, 0))
    old = armybar.Card(760, 836, 560, 658, "spell", 130.)
    shown = attack.replace(old, left=500, right=576)
    game = SimpleNamespace(screen=img, raw=img, clock=lambda: clock[0], frame_at=10.,
                           can_scroll_live=True, reward_pending=None, reward_cards=[], bar_retries={},
                           bar_shift=((30, 100),), bar_top=550, bar_page=0, size=(860, 672),
                           _rescale=lambda: img, unit_pictures={}, later_spells=[], live_battle=battle,
                           tap=lambda x, y, **kw: taps.append((x, y)),
                           wait=lambda t, **kw: clock.__setitem__(0, clock[0]+t))
    game.bar_x = lambda x, y: x + (100 if game.bar_shift else 0)

    def refresh():
        game.frame_at = clock[0]
        return game.screen

    def swipe(g, cfg, forward, live):
        swipes.append(forward)
        g.bar_page += 1
        return True

    game.refresh = refresh
    monkeypatch.setattr(attack, "scroll_bar", swipe)
    monkeypatch.setattr(attack, "_result_visible", lambda *a: False)
    monkeypatch.setattr(attack, "read_count", lambda *a: 1)
    monkeypatch.setattr(armybar, "find_cards", lambda *a: [shown] if swipes else [])
    monkeypatch.setattr(armybar, "is_spent", lambda *a: len(taps) == 2)
    monkeypatch.setattr(armybar, "is_selected", lambda *a: bool(taps))
    monkeypatch.setattr(attack.roles, "identify", lambda *a: {shown: "rage_spell"})
    attack._queue_live(game, old, "rage_spell", 1)
    game.later_spells[0].due = 9.
    for t in (9.6, 9.8):
        observe(battle, img, t)
    attack.cast_due(game, Config())
    assert swipes == [True] and not taps and game.later_spells
    clock[0] += .55
    refresh()
    attack.cast_due(game, Config())
    assert len(taps) == 2 and taps[0] == shown.center
    assert not game.later_spells and swipes == [True]


def test_live_bar_restores_supported_stacks_once_and_honours_settings(monkeypatch):
    cfg = Config()
    cards = [armybar.Card(x, x + 90, 790, 900, "spell", 120.) for x in (750, 850, 950, 1050)]
    cards[1] = attack.replace(cards[1], kind="troop")  # misread Freeze header
    names = dict(zip(cards, ("rage_spell", "freeze_spell", "haste_spell", "recall_spell")))
    counts = dict(zip(cards, (3, 3, 2, 1)))
    game = SimpleNamespace(screen=np.zeros((920, 1177, 3), np.uint8), clock=lambda: 10.,
                           live_battle=live_spells.Battle({}, None, None), monitor_spells=True,
                           unit_pictures={}, later_spells=[], bar_page=1)
    monkeypatch.setattr(armybar, "card_is_active", lambda *a: True)
    monkeypatch.setattr(attack.roles, "identify", lambda *a: names)
    monkeypatch.setattr(attack, "read_count", lambda g, card, c: counts[card])
    cfg.attack.spells = "bat"
    attack._sync_live_spells(game, cfg, cards)
    assert not game.later_spells
    cfg.attack.spells = "auto"
    attack._sync_live_spells(game, cfg, cards)
    attack._sync_live_spells(game, cfg, cards)
    assert [(s.live_key, s.count) for s in game.later_spells] == [("rage", 3), ("freeze", 3), ("haste", 2)]
    assert all(s.page == 1 and s.name and s.card.kind == "spell" for s in game.later_spells)


def test_revalidate_original_group_even_if_another_overtakes_it():
    battle = live_spells.Battle({}, None, frame())
    for i in range(3):
        observe(battle, frame((270, 290, 3, 0), (600, 300, 2, 0)), i * .15)
    target = battle.choose("rage", 1, 860)
    assert target[0][0] < 300
    observe(battle, frame((272, 290, 2, 0), (600, 300, 4, 0)), .5)
    assert battle.choose("rage", 1, 860)[0][0] > 500
    checked = battle.choose("rage", 1, 860, near=(target[0], target[1]*.6))
    assert checked and checked[0][0] < 300
    assert battle.choose("rage", 1, 860, exclude=[[500, 200, 180, 200]]) == checked
    observe(battle, frame((600, 300, 4, 0)), .7)
    assert not battle.choose("rage", 1, 860, near=(target[0], target[1]*.6))


def test_small_verified_drop_tracks_bend_without_inventing_static_targets():
    entry = (180, 335)
    battle = live_spells.Battle({}, (430, 335), frame(), entries=[(entry, "troop")])
    battle.confirm_drop([entry, (181, 336)], 0., 860)
    for i in range(4):
        observe(battle, frame(), .1*i)
    assert not battle.choose("rage", .4, 860)
    for i in range(6):
        img = frame()
        # A pair taking a side path away from the straight deployment lane.
        for x in (182, 202):
            cv2.circle(img, (x+i*6, 294-i*7), 8, (230, 120, 55), -1)
        observe(battle, img, .5+i*.19)
    assert battle.packs and battle.packs[0].point[1] < 285
    assert battle.choose("rage", 1.5, 860)
    assert battle.choose("haste", 1.5, 860)
    observe(battle, img, 4.)
    assert not battle.landings and not battle.choose("rage", 4., 860)


def test_keep_following_during_cooldown_without_selecting_a_card(monkeypatch):
    battle = live_spells.Battle({}, (435, 340), frame(), entries=[((640, 165), "dragon")])
    for i in range(4):
        observe(battle, _no_bars(i), 1+i*.4)
    game = SimpleNamespace(clock=lambda: 2.6, live_battle=battle, screen=_no_bars(4), frame_at=2.6)
    monkeypatch.setattr(attack.time, "monotonic", game.clock)
    attack._cast_live(game, Config(), [SimpleNamespace(due=9.)])
    assert battle.stamp == 2.6 and battle.packs[0].seen == 4
    game.frame_at = 2.7
    attack._cast_live(game, Config(), [SimpleNamespace(due=9.)])
    assert battle.stamp == 2.6


@pytest.mark.parametrize("event", ["ready", "popup", "result", "empty"])
def test_between_deployments_only_casts_on_a_clear_battle(monkeypatch, event):
    calls = []
    game = SimpleNamespace(later_spells=[] if event == "empty" else [SimpleNamespace(live_key="rage")],
                           refresh=lambda: calls.append("refresh"))
    monkeypatch.setattr(attack, "_result_visible", lambda g: event == "result")
    monkeypatch.setattr(attack, "took_reward", lambda g, c: event == "popup")
    monkeypatch.setattr(attack, "_cast_live", lambda *a: calls.append("cast"))
    assert attack._between_deployments(game, Config()) == (event == "result")
    assert calls == {"ready": ["refresh", "cast"], "empty": []}.get(event, ["refresh"])


@pytest.mark.parametrize("margin", ["clipped", "complete", "empty", "reward"])
def test_unknown_clipped_spell_gets_one_look_after_troops(monkeypatch, margin):
    cfg = Config()
    cfg.attack.spells = "auto"
    img = np.zeros((920, 1177, 3), np.uint8)
    right = 1170 if margin == "complete" else 1132
    card = armybar.Card(right-90, right, 790, 900, "spell", 120.)
    if margin != "empty":
        img[790:812, -31:] = (210, 45, 105)
    game = SimpleNamespace(screen=img, can_scroll_live=True, live_battle=True, monitor_spells=True,
                           later_spells=[], unit_pictures={}, bar_shift=(), bar_page=0, bar_retries={},
                           reward_pending=margin == "reward", reward_cards=[])
    monkeypatch.setattr(attack.roles, "identify", lambda *a: {})
    troop = attack.replace(card, left=16, right=106, kind="troop")
    visible = [(troop, False)]
    monkeypatch.setattr(armybar, "card_is_active", lambda *a: True)
    monkeypatch.setattr(attack, "_unshifted_bar", lambda *a: (visible, img))
    swipes = []
    monkeypatch.setattr(attack, "scroll_bar", lambda g, cfg, forward, live: swipes.append((forward, live)) or True)
    attack._sync_live_spells(game, cfg, [troop, card])
    assert not attack._check_bar_end(game, cfg)
    visible.clear()
    for _ in range(3):
        attack._sync_live_spells(game, cfg, [card])
        attack._check_bar_end(game, cfg)
    assert swipes == ([(True, True)] if margin == "clipped" else [])
    assert not game.later_spells


@pytest.mark.parametrize("event", ["selected", "missed", "result", "stale"])
def test_no_edge_taps_until_switch_from_spell_is_confirmed(monkeypatch, event):
    battle = live_spells.Battle({}, None, frame(), spell_selected=True)
    troop = armybar.Card(90, 170, 555, 655, "troop", 140.)
    img = frame()
    taps, bursts = [], []
    game = SimpleNamespace(screen=img, _current=lambda: img, frame_at=10., live_battle=battle,
                           has=lambda name: False, tap=lambda *point: taps.append(point),
                           tap_many=lambda points, **kw: bursts.append(points), deployment_names={},
                           wait=lambda *a, **kw: None)

    def refresh():
        if event != "stale":
            game.frame_at += .1
        return img

    game.refresh = refresh
    monkeypatch.setattr(attack, "_result_visible", lambda g: event == "result")
    monkeypatch.setattr(attack, "_active_field", lambda g: True)
    monkeypatch.setattr(attack, "_wait", lambda *a: None)
    monkeypatch.setattr(attack, "_burst", lambda *a: 0.)
    monkeypatch.setattr(armybar, "is_selected", lambda *a: event != "missed")
    monkeypatch.setattr(armybar, "is_spent", lambda *a: False)
    points = [(350, 310), (412, 295)]
    attack.deploy_taps(game, troop, iter(points), 2, Config())
    assert taps == ([] if event == "result" else [troop.center])
    assert bursts == ([points] if event == "selected" else [])
    assert battle.spell_selected == (event != "selected")


@pytest.mark.parametrize("spell_active", [False, True])
def test_stale_spell_flag_clears_only_when_no_spell_is_selected_on_bar(monkeypatch, spell_active):
    battle = live_spells.Battle({}, None, frame(), spell_selected=True)
    troop = armybar.Card(90, 170, 555, 655, "troop", 140.)
    spell = armybar.Card(260, 340, 555, 655, "spell", 140.)
    img = frame()
    taps = []
    game = SimpleNamespace(screen=img, _current=lambda: img, frame_at=10., live_battle=battle,
                           has=lambda name: False, tap=lambda *pt: taps.append(pt),
                           wait=lambda *a, **kw: None)

    def refresh():
        game.frame_at += .1
        return img

    game.refresh = refresh
    monkeypatch.setattr(attack, "_result_visible", lambda g: False)
    monkeypatch.setattr(attack, "_active_field", lambda g: True)
    monkeypatch.setattr(attack, "_wait", lambda *a: None)
    monkeypatch.setattr(armybar, "find_cards", lambda *a: [troop, spell])
    monkeypatch.setattr(armybar, "is_selected", lambda _s, c: c is spell and spell_active)
    monkeypatch.setattr(armybar, "is_spent", lambda *a: False)

    ok = attack._select_deployment(game, troop, Config())
    assert ok is (not spell_active)
    assert battle.spell_selected is spell_active
    assert taps == [troop.center]
