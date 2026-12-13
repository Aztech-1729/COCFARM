"""Unit & integration tests for ONNX tactical vision and tactical battle planning."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from farmbot import form, tactical_plan, tactical_vision
from farmbot.config import Config
from farmbot.tactical_vision import CLASSES, DefenseScan, Detection


def _make_yolo_tensor(entries: list[tuple[int, float, float, float, float, float]]) -> np.ndarray:
    """Build a synthetic `(1, 20, 8400)` YOLO11 ONNX output tensor for testing."""
    arr = np.zeros((1, 4 + len(CLASSES), 8400), dtype=np.float32)
    for col, (cls_id, cx, cy, w, h, conf) in enumerate(entries):
        arr[0, 0, col] = cx
        arr[0, 1, col] = cy
        arr[0, 2, col] = w
        arr[0, 3, col] = h
        arr[0, 4 + cls_id, col] = conf
    return arr


def test_decode_yolo11_keeps_distinct_adjacent_classes_and_filters_hud():
    ad_idx = CLASSES.index("ad")
    sweeper_idx = CLASSES.index("airsweeper")
    eagle_idx = CLASSES.index("eagle")

    # 1:1 scale, zero padding -> coords directly match 860x672 screen
    raw = _make_yolo_tensor([
        (ad_idx, 420, 310, 34, 34, 0.88),
        (sweeper_idx, 444, 326, 30, 30, 0.72),
        # Lower duplicate AD that NMS should suppress against 0.88
        (ad_idx, 422, 312, 34, 34, 0.55),
        # HUD area (bottom troop bar y > 0.84*672=564) should be excluded
        (eagle_idx, 300, 610, 40, 40, 0.95),
    ])

    dets = tactical_vision.decode_yolo11_output(raw, 860, 672, scale=1.0, pad=(0.0, 0.0), conf=0.35)
    labels = [d.label for d in dets]
    assert labels == ["ad", "airsweeper"]
    assert dets[0].center == (420, 310)
    assert dets[1].center == (444, 326)


def test_decode_yolo11_respects_exclude_rects():
    eagle_idx = CLASSES.index("eagle")
    raw = _make_yolo_tensor([(eagle_idx, 90, 100, 40, 40, 0.91)])
    dets = tactical_vision.decode_yolo11_output(
        raw, 860, 672, scale=1.0, pad=(0.0, 0.0), exclude=[[0, 0, 180, 180]],
    )
    assert dets == ()


def test_tactical_focus_sides_prefers_dense_ad_eagle_corner_and_trusted_only():
    edges = {
        "nw": [(180, 300), (260, 210), (350, 140)],
        "ne": [(510, 140), (600, 210), (680, 300)],
        "se": [(680, 400), (600, 490), (510, 560)],
        "sw": [(180, 400), (260, 490), (350, 560)],
    }
    origins = {"nw": "red line", "ne": "red line", "se": "fixed line", "sw": "building ring"}
    scan = DefenseScan(
        detections=(
            Detection("ad", 0.90, (290, 210, 320, 240), (305, 225)),
            Detection("ad", 0.86, (490, 200, 520, 230), (505, 215)),
            Detection("eagle", 0.92, (410, 205, 450, 245), (430, 225)),
            Detection("inferno", 0.80, (550, 420, 580, 450), (565, 435)),
        ),
        elapsed_ms=42.0,
        model_name="coc_defenses",
        image_size=(860, 672),
    )
    picked = tactical_plan.tactical_focus_sides(scan, edges, origins, ["nw", "ne", "se", "sw"], kind="air", how="corner")
    assert picked == ["nw", "ne"]
    # Even if many things are near SE, fixed-line SE must not win
    assert "se" not in picked


def test_tactical_zap_spots_aims_dual_value_midpoint():
    edges = {"nw": [(200, 200), (300, 160)], "se": [(600, 500)]}
    scan = DefenseScan(
        detections=(
            Detection("ad", 0.90, (290, 230, 320, 260), (305, 245)),
            Detection("airsweeper", 0.85, (320, 250, 350, 280), (335, 265)),
            Detection("ad", 0.88, (540, 420, 570, 450), (555, 435)),
        ),
        elapsed_ms=30.0,
        model_name="coc_defenses",
        image_size=(860, 672),
    )
    spots = tactical_plan.tactical_zap_spots(scan, edges, ["nw"], width=860)
    assert len(spots) == 2
    # Nearest to nw first, shifted halfway between AD (305, 245) and Sweeper (335, 265)
    assert spots[0] == (320, 255)
    assert spots[1] == (555, 435)


def test_tactical_core_funnel_and_reactive_spell_targeting():
    edges = {
        "nw": [(150, 340), (220, 270), (290, 200), (360, 140)],
        "ne": [(480, 140), (550, 200), (620, 270), (690, 340)],
        "sw": [(200, 480), (320, 550)],
        "se": [(520, 550), (640, 480)],
    }
    scan = DefenseScan(
        detections=(
            Detection("eagle", 0.92, (410, 290, 450, 330), (430, 310)),
            Detection("inferno", 0.88, (460, 310, 490, 340), (475, 325)),
            Detection("ad", 0.82, (390, 330, 420, 360), (405, 345)),
        ),
        elapsed_ms=35.0,
        model_name="coc_defenses",
        image_size=(860, 672),
    )
    core = tactical_plan.tactical_core_point(scan, edges, (425, 340), ["nw", "ne"])
    assert core is not None and 400 <= core[0] <= 470 and 300 <= core[1] <= 350

    ends = tactical_plan.tactical_funnel_ends(edges, ["nw", "ne"], (425, 340))
    assert ends is not None and ends[0][0] < 250 and ends[1][0] > 580

    corridor = tactical_plan.tactical_inner_corridor(edges, ["nw", "ne"], (425, 340))
    corridor_xs = [p[0] for s in ("nw", "ne") for p in corridor[s]]
    assert min(corridor_xs) > 150 and max(corridor_xs) < 690

    live_troops = (340, 270)
    freeze_pt = tactical_plan.tactical_spell_spot(scan, live_troops, None, edges, (425, 340), ["nw", "ne"], "freeze", 860)
    assert freeze_pt == (430, 310)  # active Eagle inside strike radius

    rage_pt = tactical_plan.tactical_spell_spot(scan, live_troops, None, edges, (425, 340), ["nw", "ne"], "push", 860)
    assert rage_pt is not None
    # Rage leads live troops 45% toward Eagle (340->430, 270->310)
    assert 375 <= rage_pt[0] <= 390 and 282 <= rage_pt[1] <= 295


def test_tactical_config_form_and_api_exposure():
    cfg = Config()
    cfg.attack.placement = "tactical"
    cfg.attack.tactical_ai = True
    cfg.attack.tactical_funnel = True
    cfg.attack.tactical_spells = True
    cfg.validate()

    assert "attack.tactical_ai" in form.BY_PATH
    assert "attack.tactical_funnel" in form.BY_PATH
    assert "attack.tactical_spells" in form.BY_PATH

    from farmbot.web_controller import WebController, fallback_nl_command

    changes, note = fallback_nl_command("enable tactical attack")
    assert changes["attack.placement"] == "tactical"
    assert changes["attack.tactical_ai"] is True
    assert "tactical" in note

    fake_win = SimpleNamespace(
        _running=lambda: False,
        pause_event=SimpleNamespace(is_set=lambda: False),
        config=cfg,
        _village=None,
        _active_bot=None,
        _last_tactical_scan={"total": 6, "counts": {"ad": 4, "inferno": 2}},
    )
    fake_hub = SimpleNamespace(events=SimpleNamespace(put=lambda *a: None), farm_windows=lambda: {1: fake_win})
    ctl = WebController(fake_hub)
    status = ctl.extra_status()
    assert "tactical_onnx" in status
    assert status["farm_details"]["1"]["last_tactical_scan"]["total"] == 6


def test_local_onnx_model_runs_if_present():
    model = tactical_vision.default_model_path()
    sample = next(Path("screens/loot_bases").glob("*.png"), None)
    if not model.is_file() or sample is None:
        pytest.skip("Local coc_defenses.onnx or screens/loot_bases sample not present")
    import cv2

    img = cv2.imread(str(sample))
    scan = tactical_vision.scan_base(img, model_path=model)
    assert scan is not None
    assert len(scan.detections) > 0


def test_cast_history_prevents_duplicate_rage_and_freeze_and_rim_core():
    edges = {
        "nw": [(150, 340), (220, 270), (290, 200), (360, 140)],
        "ne": [(480, 140), (550, 200), (620, 270), (690, 340)],
        "sw": [(200, 480), (320, 550)],
        "se": [(520, 550), (640, 480)],
    }
    # Put two moderate outer buildings right on the SE rim and real heavy core inside
    scan = DefenseScan(
        detections=(
            Detection("xbow", 0.90, (590, 540, 620, 570), (605, 555)),
            Detection("inferno", 0.90, (610, 550, 640, 580), (625, 565)),
            Detection("eagle", 0.95, (410, 300, 450, 340), (430, 320)),
            Detection("townhall", 0.94, (520, 315, 560, 355), (540, 335)),
            Detection("ad", 0.90, (295, 325, 325, 355), (310, 340)),
        ),
        elapsed_ms=30.0,
        model_name="coc_defenses",
        image_size=(860, 672),
    )
    core = tactical_plan.tactical_core_point(scan, edges, (425, 345), ["nw", "ne"])
    assert core is not None and core[1] < 430

    # Progressive Rage waypoints never duplicate, and avoid_points forces distinct Rage targets
    waypoints = tactical_plan.tactical_rage_waypoints(4, 10.0, 8.5, 2.0, edges, (425, 345), ["nw", "ne"], core)
    assert len({pt for _, pt in waypoints}) == 4

    avoid_rage = []
    chosen_rage = []
    for _, wp in waypoints[:3]:
        spot = tactical_plan.tactical_spell_spot(
            scan, None, None, edges, (425, 345), ["nw", "ne"], "push", 860,
            avoid_points=avoid_rage, fallback=wp,
        )
        assert spot is not None
        assert all(((spot[0] - p[0]) ** 2 + (spot[1] - p[1]) ** 2) ** 0.5 >= 70 for p in chosen_rage)
        chosen_rage.append(spot)
        avoid_rage.append(spot)

    avoid_freeze = []
    chosen_freeze = []
    for _ in range(3):
        fpt = tactical_plan.tactical_spell_spot(
            scan, (420, 320), None, edges, (425, 345), ["nw", "ne"], "freeze", 860,
            avoid_points=avoid_freeze,
        )
        assert fpt is not None
        assert fpt not in chosen_freeze
        chosen_freeze.append(fpt)
        avoid_freeze.append(fpt)


def test_armybar_detects_amber_event_card_and_reward_troop_probe(monkeypatch):
    import random
    import cv2
    from farmbot import armybar
    from farmbot.tasks import attack

    cfg = Config().bar
    cfg.band = [0, -130, 0, 110]
    cfg.card_width = 90
    screen = np.zeros((920, 1177, 3), dtype=np.uint8)
    # Draw Ram Rider-like amber/gold border card (OpenCV hue=20, sat=190, val=220)
    card_hsv = np.zeros((110, 90, 3), dtype=np.uint8)
    card_hsv[:, :] = (20, 190, 220)
    screen[790:900, 550:640] = cv2.cvtColor(card_hsv, cv2.COLOR_HSV2BGR)
    screen[790:900, 547:550] = (10, 10, 10)
    screen[790:900, 640:643] = (10, 10, 10)
    screen[794:810, 608:632] = (245, 245, 245)  # "x5" count
    screen[875:892, 556:576] = (245, 245, 245)  # level badge
    cards = armybar.find_cards(screen, cfg)
    assert len(cards) == 1 and cards[0].kind == "troop"

    # Simulate an Ice Wizard reward troop misclassified as "spell": first tap inside base (red zone) leaves
    # card unspent & count unchanged, so place_reward_troops automatically retries via deploy_card on perimeter!
    fake_card = armybar.Card(550, 640, 790, 900, "spell", 150.0)
    deployed_edges = []
    monkeypatch.setattr(attack.armybar, "find_cards", lambda s, b: [fake_card])
    monkeypatch.setattr(attack.armybar, "is_spent", lambda s, c, b: False)
    monkeypatch.setattr(attack.armybar, "card_changed", lambda a, b, c: False)
    monkeypatch.setattr(attack, "read_count", lambda g, c, cfg_: 20)
    monkeypatch.setattr(attack, "deploy_card", lambda g, c, pts, cfg_: deployed_edges.append((c.left, next(pts))) or True)

    now_t = [10.0]

    def adv_clock():
        now_t[0] += 0.5
        return now_t[0]

    game = SimpleNamespace(
        reward_picked=True,
        reward_cards=[(550, "spell", 0)],
        reward_points=iter([(250, 320), (260, 330)]),
        bar_shift=(),
        spell_spot=(594, 325),
        tactical_scan=None,
        tactical_sides=["nw"],
        cast_history={},
        rng=random.Random(0),
        screen=screen,
        clock=adv_clock,
        tap=lambda *a, **k: None,
        wait=lambda *a, **k: None,
        note=lambda *a, **k: None,
        refresh=lambda: screen,
        find=lambda *a, **k: None,
    )
    used = attack.place_reward_troops(game, Config())
    assert used == 1
    assert deployed_edges == [(550, (250, 320))]

