"""Combat V2 regressions with a simulated clock, physical card positions and tap feedback."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from conftest import SimulatedBattle, blank_screen, draw_button
from farmbot import armybar, combat, live_spells, vision52
from farmbot.config import Config
from farmbot.tactical_vision import DefenseScan, Detection
from farmbot.tasks import attack


def building(label, x, y=330):
    return Detection(label, .9, (x-12, y-12, x+12, y+12), (x, y))


def scan(*objects, level=11):
    return DefenseScan(tuple(objects), 10., "test", (860, 672), townhall_level=level)


def test_unarmed_hall_cannot_trigger_freeze_heal_or_warden():
    hall, ad = building("townhall", 430), building("ad", 475)
    battle = live_spells.Battle({}, None, None, stamp=5.)
    pack = live_spells.Pack((435, 315), [], 0, seen=5, friendly=True, motion=True)
    battle.packs = [pack]
    assert not battle.choose("freeze", 5., 860, scan(hall))
    assert battle.choose("freeze", 5., 860, scan(hall, level=12))
    assert battle.choose("freeze", 5., 860, scan(hall, ad))[0] == ad.center
    assert not battle.choose("heal", 5., 860, scan(hall, ad))
    pack.motion, pack.injured, pack.bars = False, 2, [(440, 315)] * 3
    field = combat.Battlefield(scan(hall, ad))
    field.update(scan(hall, ad), 5.)
    assert not field.pressure(battle, 5.1)


def test_newly_resolved_level_removes_impossible_threats(monkeypatch):
    hall = Detection("townhall", .95, (90, 80, 140, 130), (115, 105), source_id=38)
    model = SimpleNamespace(provider="mock", detect=lambda *_: [hall, building("monolith", 330)],
                            levels=lambda _, items: items)
    monkeypatch.setattr(vision52, "_get", lambda: model)
    monkeypatch.setattr(vision52, "_filter", lambda items, scout: items)
    monkeypatch.setattr(vision52, "scenery_reason", lambda *_: None)
    resolved = attack.replace(hall, level=11)
    monkeypatch.setattr(vision52, "_read_unknown_hall", lambda *args: ((resolved, args[-1][1]), 11))
    read = vision52._scan(np.zeros((672, 860, 3), np.uint8), [], True, None, None, False)
    assert read.townhall_level == 11 and read.town_halls == [hall.center]
    assert not read.of("monolith") and "monolith_level_anomaly" in read.raw_anomalies


def test_funnel_needs_two_comparable_views():
    field = combat.Battlefield(scan(*(building("collector", x) for x in range(100, 700, 100))))
    partial = scan(*field.scout.detections[2:])
    field.update(scan(building("ad", 800)), 1.)
    field.update(partial, 1.2)
    field.update(partial, 1.2)
    assert field.misses[(100, 330)] == 1
    field.update(partial, 5.)
    assert field.misses[(100, 330)] == 1
    field.update(partial, 5.3)
    assert field.misses[(100, 330)] == 2


def test_uniform_color_cannot_identify_a_spell():
    card = armybar.Card(10, 100, 10, 120, "spell", 100.)
    im = np.full((150, 150, 3), (190, 30, 110), np.uint8)
    assert attack._safe_card_art(im, card) is None


@pytest.mark.parametrize("accepted", [0, 1, 2])
def test_first_wave_count_and_landing_evidence(make_game, monkeypatch, accepted):
    army = SimulatedBattle([("troop", 6)])
    def tap(x, y):
        if len(army.deployed) < accepted:
            army.tap(x, y)
    def frame(_):
        img = blank_screen()
        army.draw(img)
        return img

    game, _ = make_game(frame, on_tap=tap)
    game.combat_v2 = True
    game.live_battle = live_spells.Battle({}, None, None)
    game.verified_drops = []
    cfg = Config()
    card, = armybar.find_cards(game.refresh(), cfg.bar)
    game.deployment_names = {card: "dragon"}
    monkeypatch.setattr(attack, "read_count", lambda *_: army.cards[0]["count"])
    points = [(650, 365), (676, 375)]
    assert attack.deploy_taps(game, card, iter(points), 2, cfg) == accepted
    assert bool(game.live_battle.entries) == bool(accepted)
    assert game.verified_drops == (points if accepted == 2 else [])
    assert bool(game.live_battle.landings) == (accepted == 2)


@pytest.mark.parametrize("event", ["duplicate", "changed", "fresh"])
def test_charge_feedback_requires_new_frame_and_same_spell(monkeypatch, event):
    game = SimpleNamespace(frame_at=1. if event == "duplicate" else 1.1, screen=blank_screen())
    monkeypatch.setattr(attack.time, "monotonic", lambda: 1.1)
    monkeypatch.setattr(armybar, "is_spent", lambda *_: False)
    monkeypatch.setattr(attack, "_matches_live_spell", lambda *_: event != "changed")
    monkeypatch.setattr(attack, "read_count", lambda *_: 2)
    assert attack._cast_feedback(game, Config(), None, None, 1.) == (
        False, 2 if event == "fresh" else None)


@pytest.mark.parametrize("kind", ["rage_spell", "freeze_spell"])
@pytest.mark.parametrize(("waves", "stack", "batch"), [(1, 22, 3), (2, 48, 3), (1, 112, 112)])
def test_max_stars_spell_during_large_stack_then_resume(make_game, monkeypatch, kind, waves, stack, batch):
    army = SimulatedBattle([("troop", stack), ("spell", 1)])
    def screen(_):
        image = blank_screen()
        draw_button(image, "buttons/end_battle", 100, 700)
        if army.deployed:
            for y in (330, 346, 362):
                image[y:y+4, 960:994] = (0, 255, 0)
        army.draw(image)
        if army.selected is not None:
            x = army.cards[army.selected]["left"]
            cv2.rectangle(image, (x, 765), (x+94, 870), (255, 255, 255), 5)
        return image

    game, _ = make_game(screen, on_tap=army.tap)
    cfg = Config()
    cfg.attack.objective = "max_stars"
    cfg.attack.waves = waves
    cfg.attack.taps_per_batch = batch
    cfg.attack.tactical_funnel = False
    cfg.human.enabled = False
    monkeypatch.setattr(attack.time, "monotonic", game.clock)
    live = DefenseScan((building("inferno", 1020, 360),), 15., "test", (2000, 920))
    monkeypatch.setattr(attack.tactical_vision, "scan_base", lambda *a, **kw: live)
    monkeypatch.setattr(attack.roles, "pictures", lambda lib: {kind: []})
    monkeypatch.setattr(attack.roles, "identify", lambda img, cards, known: {
        c: kind if c.left > 480 else "dragon" for c in cards})
    monkeypatch.setattr(attack, "read_count", lambda g, c, cfg: army.cards[int(c.left > 480)]["count"] or None)
    monkeypatch.setattr(attack, "finish_battle", lambda *args: None)
    attack.attack(game, cfg)
    kinds = [k for k, _ in army.deployed]
    assert kinds.count("spell") == 1 and kinds.count("troop") == stack
    assert 0 < kinds.index("spell") < stack // waves
    x, y = army.deployed[kinds.index("spell")][1]
    assert abs(x - (977 if kind == "rage_spell" else 1020)) <= 2
    assert abs(y - (348 if kind == "rage_spell" else 360)) <= 2
    assert not game.later_spells


def test_partial_split_cannot_seed_two_lanes():
    card = armybar.Card(20, 114, 760, 870, "troop", 120.)
    game = SimpleNamespace(screen=blank_screen(), deployment_names={},
                           live_battle=live_spells.Battle({}, None, None))
    attack._remember_entry(game, card, [(300, 365), (1500, 365)], 1)
    assert not game.live_battle.entries


def test_clipped_spell_beyond_spent_cards_waits_for_stack(make_game, monkeypatch):
    army = SimulatedBattle([("troop", 22)])
    def screen(_):
        image = blank_screen()
        army.draw(image)
        image[760:782, -31:] = (210, 45, 105)
        return image

    cfg = Config()
    cfg.attack.spells = "auto"
    game, _ = make_game(screen)
    game.combat_v2 = game.monitor_spells = game.can_scroll_live = True
    game.live_battle = live_spells.Battle({}, None, None)
    game.later_spells, game.reward_cards, game.recharging = [], [], []
    game.reward_pending, game.reward_needs_sweep = None, False
    game.unfinished_pages, game.bar_retries, game.unit_pictures = set(), {}, {}
    game.bar_page = 0
    monkeypatch.setattr(attack.roles, "identify", lambda *a: {})
    swipes = []
    monkeypatch.setattr(attack, "scroll_bar", lambda g, cfg, forward, live: swipes.append(forward) or True)
    cards = armybar.find_cards(game.refresh(), cfg.bar)
    attack._sync_live_spells(game, cfg, cards)
    assert game.check_bar_end and not attack._check_bar_end(game, cfg)
    army.cards[0]["count"] = 0
    game.refresh()
    attack._sync_live_spells(game, cfg, [])
    assert attack._check_bar_end(game, cfg)
    attack._sync_live_spells(game, cfg, [])
    assert not attack._check_bar_end(game, cfg)
    assert swipes == [True] and not game.later_spells


def test_no_speedup_while_partial_stack_visible_without_retry(make_game, monkeypatch):
    army = SimulatedBattle([("troop", 2)])
    def screen(_):
        image = blank_screen()
        army.draw(image)
        image[190:210, 190:210] = (0, 255, 0)
        return image

    cfg = Config()
    cfg.attack.speed_up = True
    game, _ = make_game(screen)
    game.combat_v2 = True
    game.later_spells, game.reward_cards, game.recharging = [], [], []
    game.reward_pending, game.reward_needs_sweep, game.check_bar_end = None, False, False
    game.unfinished_pages, game.bar_retries = set(), {}
    monkeypatch.setattr(game, "has", lambda t: t == attack.T.SPEED)
    monkeypatch.setattr(game, "find", lambda t: SimpleNamespace(x=200, y=200, w=20, h=20))
    game.refresh()
    assert not attack.speed_up(game, cfg)
    army.cards[0]["count"] = 0
    game.refresh()
    assert attack.speed_up(game, cfg)


@pytest.mark.parametrize("quake_index", [1, 2])
def test_zap_quake_either_order_only_casts_once(make_game, monkeypatch, quake_index):
    army = SimulatedBattle([("troop", 2), ("spell", 1), ("spell", 1)])
    def screen(_):
        image = blank_screen()
        draw_button(image, "buttons/end_battle", 100, 700)
        army.draw(image)
        return image

    game, _ = make_game(screen, on_tap=army.tap)
    cfg = Config()
    cfg.attack.objective = "max_stars"
    cfg.attack.waves = 1
    cfg.attack.tactical_funnel = False
    cfg.attack.spells = "auto"
    cfg.human.enabled = False
    def index(c):
        return round((c.left - 400) / 104)
    names = {0: "dragon", quake_index: "earthquake_spell", 3 - quake_index: "lightning_spell"}
    monkeypatch.setattr(attack.time, "monotonic", game.clock)
    live = DefenseScan((building("ad", 1020), building("inferno", 1050)), 15., "test", (2000, 920))
    monkeypatch.setattr(attack.tactical_vision, "scan_base", lambda *a, **kw: live)
    monkeypatch.setattr(attack.roles, "pictures", lambda lib: {"dragon": []})
    monkeypatch.setattr(attack.roles, "identify", lambda img, cards, known: {c: names[index(c)] for c in cards})
    monkeypatch.setattr(attack, "quake_cards", lambda g, cards: [c for c in cards if index(c) == quake_index])
    monkeypatch.setattr(attack, "read_count", lambda g, c, cfg: army.cards[index(c)]["count"] or None)
    monkeypatch.setattr(attack, "finish_battle", lambda *args: None)
    monkeypatch.setattr(attack.tactical_plan, "tactical_zap_quake_plan",
                        lambda *a, **kw: ([(1035, 330)], [(1020, 330)]))
    casts = []
    original = attack.cast_quakes
    def track(g, card, *args):
        casts.append(index(card))
        original(g, card, *args)
    monkeypatch.setattr(attack, "cast_quakes", track)
    attack.attack(game, cfg)
    assert casts == [quake_index]
    spells = [pt for kind, pt in army.deployed if kind == "spell"]
    assert len(spells) == 2
    assert abs(spells[0][0] - 1035) <= 3 and abs(spells[1][0] - 1020) <= 4


def test_second_page_jump_cast_and_live_heal_timer(make_game, monkeypatch):
    pages = [SimulatedBattle([("troop", 2)]), SimulatedBattle([("spell", 1), ("spell", 1)])]
    names = [["dragon"], ["jump_spell", "healing_spell"]]
    def screen(_):
        image = blank_screen()
        draw_button(image, "buttons/end_battle", 100, 700)
        pages[game.bar_page].draw(image)
        return image

    def swipe(g, cfg, forward=True, **kw):
        dest = g.bar_page + (1 if forward else -1)
        if 0 <= dest < len(pages):
            g.bar_page = dest
            return True
        return False

    game, _ = make_game(screen, on_tap=lambda x, y: pages[game.bar_page].tap(x, y))
    game.bar_page = 0
    cfg = Config()
    cfg.attack.objective = "max_stars"
    cfg.attack.spells = "auto"
    cfg.attack.tactical_funnel = False
    cfg.attack.star_spell_delay = 0
    cfg.human.enabled = False
    monkeypatch.setattr(attack.time, "monotonic", game.clock)
    monkeypatch.setattr(attack, "bar_fits", lambda *a: False)
    monkeypatch.setattr(attack, "scroll_bar", swipe)
    monkeypatch.setattr(attack, "quakes_ready", lambda *a: False)
    monkeypatch.setattr(attack.plan, "focus_sides", lambda *a: ["nw"])
    monkeypatch.setattr(attack.tactical_vision, "scan_base", lambda *a, **kw: None)
    monkeypatch.setattr(attack.roles, "pictures", lambda lib: {"dragon": []})
    monkeypatch.setattr(attack.roles, "identify", lambda img, cards, known: {
        c: names[game.bar_page][round((c.left - 400) / 104)] for c in cards})
    monkeypatch.setattr(attack, "read_count", lambda g, c, cfg:
                        pages[g.bar_page].cards[round((c.left - 400) / 104)]["count"] or None)
    monkeypatch.setattr(attack, "finish_battle", lambda *args: None)
    attack.attack(game, cfg)
    assert len(pages[0].deployed) == 2
    assert [c["count"] for c in pages[1].cards] == [0, 1]
    heal, = game.later_spells
    assert (heal.live_key, heal.page) == ("heal", 1)
    assert heal.due <= game.clock() + 3.


def test_stalled_stream_never_repeats_troop_burst(make_game, monkeypatch):
    army = SimulatedBattle([("troop", 22)])
    def screen(_):
        image = blank_screen()
        army.draw(image)
        return image
    game, _ = make_game(screen, on_tap=army.tap)
    cfg = Config()
    cfg.attack.taps_per_batch = 3
    cfg.human.enabled = False
    game.combat_v2 = True
    game.device.frame_at = game.clock()
    monkeypatch.setattr(attack.time, "monotonic", game.clock)
    monkeypatch.setattr(attack, "read_count", lambda *a: 22)
    card, = armybar.find_cards(game.refresh(), cfg.bar)
    points = iter([(600, 350)] * 22)
    assert attack.deploy_card(game, card, points, cfg) is False
    assert len(army.deployed) == 3
    assert not attack._select_deployment(game, card, cfg)
    assert len(army.deployed) == 3


def test_bar_crop_preserves_screen_coordinates():
    army = SimulatedBattle([("troop", 5), ("spell", 3)])
    image = blank_screen()
    army.draw(image)
    cfg = Config()
    original = armybar.find_cards(image, cfg.bar)
    cfg.bar.band = [350, 760, 380, 110]
    assert len(original) == 2
    assert armybar.find_cards(image, cfg.bar) == original


def test_restricted_deployment_side_still_tracks_core(monkeypatch):
    image = np.zeros((920, 1177, 3), np.uint8)
    edge = [(170, 400), (370, 250), (580, 100)]
    battle = live_spells.Battle({"nw": edge}, (580, 400), image.copy())
    game = SimpleNamespace(screen=image, clock=lambda: game.frame_at,
                           deploy_outline=[*edge, (990, 400), (580, 690)])
    monkeypatch.setattr(attack.time, "monotonic", game.clock)
    for y in (370, 385, 400):
        image[y:y+4, 560:587] = (0, 255, 0)
    for stamp in (1., 1.15, 1.3):
        game.frame_at = stamp
        assert attack._observe_battle(game, Config(), battle)
    assert battle.choose("rage", 1.3, 1177)
    assert list(battle.edges) == ["nw"]


def test_stale_wave_ack_cannot_seed_motion(make_game, monkeypatch):
    army = SimulatedBattle([("troop", 8)])

    def screen(device):
        image = blank_screen()
        army.draw(image)
        device.frame_at = game.clock()
        if army.deployed:
            game.clock.sleep(.4)
        return image

    game, _ = make_game(screen, on_tap=army.tap)
    monkeypatch.setattr(attack.time, "monotonic", game.clock)
    monkeypatch.setattr(attack, "read_count", lambda *args: army.cards[0]["count"])
    game.combat_v2 = True
    game.verified_drops, game.deployment_names = [], {}
    game.live_battle = live_spells.Battle({}, None, None)
    cfg = Config()
    card, = armybar.find_cards(game.refresh(), cfg.bar)
    assert attack.deploy_taps(game, card, iter([(540, 310)] * 2), 2, cfg) is None
    assert not game.live_battle.entries and not game.verified_drops


def test_selected_spell_rises_past_normal_bar_while_other_cards_stay(make_game, monkeypatch):
    army = SimulatedBattle([("troop", 7), ("spell", 3)])
    game, _ = make_game(lambda _: blank_screen())
    cfg = Config()
    image = game.refresh()
    army.draw(image)
    troop, card = armybar.find_cards(image, cfg.bar)
    image[785:850, 515:590] = np.random.default_rng(8).integers(0, 256, (65, 75, 3), dtype=np.uint8)
    monkeypatch.setattr(attack, "_unshifted_bar", lambda *args: ([(troop, False)], image))
    game.later_spells, game.unit_pictures = [], {}
    attack._queue_live(game, card, "rage_spell", 3)
    spell, = game.later_spells
    image[748:870, 501:602] = image[760:882, 501:602].copy()
    cv2.rectangle(image, (card.left, 748), (card.right, 858), (255, 255, 255), 5)
    assert armybar.is_selected(image, card)
    assert not armybar.card_is(image, card, spell.art, threshold=attack.SPELL_ART_LIKE)
    assert attack._matches_live_spell(game, card, spell)
    assert attack._live_slot(game, cfg, spell) == (card, False)


def test_frozen_towers_do_not_justify_a_motion_only_heal():
    battle = live_spells.Battle({}, None, None)
    battle.packs = [live_spells.Pack((430, 330), [], 0, seen=5, friendly=True, motion=True)]
    live = scan(building("ad", 400), building("inferno", 450))
    assert battle.choose("heal", 1., 860, live)
    battle.reserve("freeze", (400, 330), 40, 1.)
    assert not battle.choose("heal", 2., 860, live)
    assert battle.choose("heal", 7., 860, live)


@pytest.mark.parametrize("visible", ["rage_spell", "dragon"])
def test_swipe_and_speed_check_use_corrected_card_kind(make_game, monkeypatch, visible):
    army = SimulatedBattle([("troop" if visible == "rage_spell" else "spell", 3)])

    def screen(_):
        image = blank_screen()
        army.draw(image)
        return image

    game, _ = make_game(screen)
    game.refresh()
    game.unit_pictures = {visible: []}
    monkeypatch.setattr(attack.roles, "identify", lambda img, cards, pics: {cards[0]: visible})
    assert attack._active_troops(game, Config()) == (visible == "dragon")


def test_shifted_result_check_reuses_only_the_same_frame(make_game, monkeypatch):
    image = blank_screen()
    game, _ = make_game(lambda _: image.copy())
    game.bar_shift, game.bar_top = ((200, 99),), 720
    initial = game.refresh()
    calls = []
    find = game.find

    def counted(name):
        calls.append(name)
        return find(name)

    monkeypatch.setattr(game, "find", counted)
    for _ in range(4):
        assert not attack._result_visible(game)
        assert game.screen is initial and game.bar_shift
    assert calls == [attack.T.RETURN_HOME]
    draw_button(image, "buttons/return_home", 900, 790)
    game.refresh()
    assert attack._result_visible(game)
    assert not game.bar_shift and game.bar_top is None


@pytest.mark.parametrize("interruption", ["stale", "reward", "result"])
def test_hold_feedback_must_belong_to_uninterrupted_battle(make_game, monkeypatch, interruption):
    army = SimulatedBattle([("troop", 24)])

    def screen(device):
        image = blank_screen()
        army.draw(image)
        draw_button(image, "buttons/end_battle", 100, 700)
        if interruption == "result" and army.cards[0]["count"] < 24:
            draw_button(image, "buttons/return_home", 900, 300)
        if interruption == "stale":
            device.frame_at = 0.
        return image

    game, _ = make_game(screen)
    game.combat_v2 = True
    game.live_battle = live_spells.Battle({}, None, None)
    game.deployment_names = {}
    cfg = Config()
    cfg.human.enabled = False
    monkeypatch.setattr(attack.time, "monotonic", game.clock)
    monkeypatch.setattr(attack, "took_reward", lambda *args: interruption == "reward")
    monkeypatch.setattr(attack, "read_count", lambda *args: 19)

    def slide(path, ms):
        army.cards[0]["count"] = 19
        return True

    monkeypatch.setattr(game, "slide", slide)
    card, = armybar.find_cards(game.refresh(), cfg.bar)
    points = attack.cycle_points({"nw": [(500, 200), (540, 200)]}, ["nw"])
    assert attack.hold_out(game, card, points, cfg, 24) == 24
    assert not game.live_battle.entries


def test_hero_watch_handles_pending_reward_and_reads_current_health(make_game, monkeypatch):
    game, device = make_game(lambda d: blank_screen())
    cfg = Config()
    cfg.human.enabled = False
    hero = armybar.Card(400, 494, 760, 870, "single", 120.)
    moved = armybar.Card(499, 593, 760, 870, "single", 120.)
    game.reward_pending = ([], 5.)
    game.bar_shift, game.bar_top = ((400, 99),), 720
    game._raw_bar_screen = blank_screen()
    checks = []

    def arrive(g, cfg):
        checks.append(g.clock())
        g.reward_pending = None
        g.screen = None

    def health(screen, card):
        assert screen is not game._raw_bar_screen and card == moved
        return .1

    monkeypatch.setattr(attack, "check_late_reward", arrive)
    monkeypatch.setattr(attack, "_resolve_live_card", lambda *args: (moved, True))
    monkeypatch.setattr(armybar, "hero_health", health)
    assert not attack.fire_abilities_when_hurt(game, [hero], cfg)
    assert checks == [0.]
    assert len(device.taps) == 1 and abs(device.taps[0][0] - moved.center[0]) < 10


@pytest.mark.parametrize("event", ["repeat", "result", "empty"])
def test_between_batches_never_invents_three_frames(make_game, monkeypatch, event):
    def screen(device):
        image = blank_screen()
        device.frame_at = 2.
        if event != "empty":
            for y in (330, 346, 362):
                image[y:y+4, 960:994] = (0, 255, 0)
        if event == "result" and game.clock() > 2.:
            draw_button(image, "buttons/return_home", 900, 300)
        return image

    game, device = make_game(screen)
    game.clock.sleep(2.)
    monkeypatch.setattr(attack.time, "monotonic", game.clock)
    game.live_battle = live_spells.Battle({}, None, None)
    game.later_spells = [SimpleNamespace(live_key="rage", due=1.)]
    assert attack._between_deployments(game, Config()) == (event == "result")
    assert not device.taps and all(p.seen == 1 for p in game.live_battle.packs)
    assert game.clock() == pytest.approx(2. if event == "empty" else 2.08)
