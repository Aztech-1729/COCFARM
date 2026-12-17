"""Claimed troops follow current buildings, including after a reward shifts the army bar."""
import itertools
import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from farmbot import tactical_plan, tactical_vision
from farmbot.config import Config
from farmbot.tasks import attack


def building(name, x, y, score=.9):
    return tactical_vision.Detection(name, score, (x-15, y-15, x+15, y+15), (x, y))


def scan(*detections, size=(1177, 920)):
    return tactical_vision.DefenseScan(tuple(detections), 20, "test", size)


@pytest.mark.parametrize("label", ["collector", "cannon", "townhall", "elixir_storage", "clancastle"])
def test_closest_edge_and_separate_retry(label):
    edges = {"nw": [(240, 365)], "se": [(810, 570), (805, 572), (934, 510)]}
    live = scan(building("heropad", 244, 365), building("giga_bomb", 250, 363),
                building("wall", 250, 360), building(label, 775, 560))
    side, points, target = tactical_plan.reinforcement_route(live, edges, .75)
    assert side == "se" and target.label == label
    assert points[0] == (805, 572) and len(points) == 2
    retry = tactical_plan.reinforcement_route(live, edges, .75, 1)
    assert retry[1] == [(934, 510)]
    assert tactical_plan.reinforcement_route(live, {}, .75) is None


def test_reward_screen_avoids_rubble_controls_and_obstructions(monkeypatch):
    cfg = Config()
    screen = np.full((920, 1177, 3), (45, 145, 84), np.uint8)
    screen[540:590, 710:760] = 0
    game = SimpleNamespace(screen=screen, reward_points=iter(()), reward_edges={
        "nw": [(221, 488)], "se": [(804, 664), (733, 563), (823, 653), (1074, 600), (723, 725), (1190, 505)]})
    live = scan(building("xbow", 282, 476, .55), building("gold_storage", 733, 637),
                building("mortar", 733, 556))
    monkeypatch.setattr(attack, "button_row_top", lambda g: 685)
    monkeypatch.setattr(tactical_vision, "scan_base", lambda *a: live)
    assert attack._reinforcement_points(game, cfg, jitter=1) == [(804, 664)]
    # Applying a wider tap spread here would risk hitting the damage panel.
    assert (804, 664) not in attack._reinforcement_points(game, cfg, jitter=3)
    cfg.attack.sides = ["nw"]
    assert attack._reinforcement_points(game, cfg) == [(221, 488)]


def test_no_reuse_of_scout_or_other_resolutions(monkeypatch):
    cfg = Config()
    game = SimpleNamespace(screen=np.zeros((920, 1177, 3), np.uint8), reward_edges={"nw": [(210, 390)]},
                           tactical_scan=scan(building("townhall", 300, 390)))
    for live in (None, scan(), scan(building("ad", 300, 390), size=(860, 672))):
        monkeypatch.setattr(tactical_vision, "scan_base", lambda *a, result=live: result)
        assert not attack._reinforcement_points(game, cfg)
    cfg.attack.tactical_ai = False
    monkeypatch.setattr(tactical_vision, "scan_base", lambda *a: pytest.fail("AI disabled"))
    assert not attack._reinforcement_points(game, cfg)


@pytest.mark.parametrize("event", ["normal", "slow", "result", "stale", "refused", "bad_count"])
def test_claim_and_later_batches_follow_surviving_buildings(make_game, monkeypatch, event):
    from conftest import SimulatedBattle, blank_screen, draw_button

    clock = [10.]
    monkeypatch.setattr(attack.time, "monotonic", lambda: clock[0])
    battle = SimulatedBattle([("troop", 10)])
    battle.cards[0]["left"] = 18

    def screens(device):
        clock[0] += .02
        image = blank_screen()
        image[280:600] = (45, 145, 84)
        if event == "result" and scans:
            draw_button(image, "buttons/return_home", 900, 300)
        battle.draw(image)
        draw_button(image, "buttons/end_battle", 100, 700)
        if battle.selected is not None and battle.cards[0]["count"]:
            cv2.rectangle(image, (18, 765), (112, 870), (255, 255, 255), 5)
        return image

    def tap(x, y):
        if event != "refused" or x < 1400:
            battle.tap(x, y)

    game, _ = make_game(screens, on_tap=tap)
    cfg = Config()
    cfg.human.enabled = False
    game.reward_points = itertools.cycle([(400, 330)])
    game.reward_edges = {"nw": [(400, 330)], "se": [(1410, 540)], "sw": [(490, 545)]}
    if event == "refused":
        game.reward_edges["se"].append((1270, 490))
    game.bar_top, game.bar_shift = 750, ((10, 99),)
    game.reward_picked, game.reward_cards = True, [(18, "troop", 1)]
    game.in_reward = True
    game.next_bar_check, game.bar_retries = 999., {}
    game.unit_pictures, game.later_spells = {}, []
    scans = []

    def detect(image, exclude):
        scans.append(len(battle.deployed))
        if event in ("slow", "result"):
            clock[0] += .36
        elif event == "stale":
            clock[0] += .62
        target = building("ad", 1350, 530) if not battle.deployed else building("collector", 521, 499)
        return scan(target, size=(2000, 920))

    monkeypatch.setattr(tactical_vision, "scan_base", detect)
    def read_count(*args):
        # One burst cannot take ten troops down to one.
        return 1 if event == "bad_count" and battle.deployed else battle.cards[0]["count"]

    monkeypatch.setattr(attack, "read_count", read_count)
    game.refresh()
    used = attack.place_reward_troops(game, cfg)
    if event == "bad_count":
        assert not used and 0 < len(battle.deployed) < 9
        assert game.bar_retries and not getattr(game, "reward_used_at", None)
        return
    if event in ("result", "stale"):
        assert not used and not battle.deployed and scans == [0]
        if event == "result":
            assert game.bar_top is None and not game.bar_shift
        return
    if event == "refused":
        assert not used and not battle.deployed
        game.in_reward = False
        game.wait(1.3, exact=True)
        game.refresh()
        assert attack._recover_bar(game, cfg)
        assert scans == [0, 0] and battle.deployed
        assert all(math.dist(pt, (1270, 490)) <= 2 for _, pt in battle.deployed)
        return
    assert used == 1
    first = len(battle.deployed)
    assert 0 < first < 10
    game.in_reward = False
    game.wait(.5, exact=True)
    game.refresh()
    assert attack._recover_bar(game, cfg)
    assert len(battle.deployed) == 10 and scans == [0, first]
    assert game.bar_shift == ((10, 99),)
    for i, (_, pt) in enumerate(battle.deployed):
        assert math.dist(pt, (1410, 540) if i < first else (490, 545)) <= 2
