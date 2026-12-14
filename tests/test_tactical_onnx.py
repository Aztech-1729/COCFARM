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


def test_follow_bar_ignores_midflight_shifted_cards_and_tracks_reward_shift(monkeypatch):
    import cv2
    from farmbot import armybar
    from farmbot.tasks import attack

    def _draw_card(canvas, left, seed, is_spell=False, count_x=True):
        rng = np.random.default_rng(seed)
        hsv = np.zeros((110, 90, 3), dtype=np.uint8)
        hsv[:, :] = (128 if is_spell else 102, 180, 210)
        patch = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        # Rich unique texture inside ART region so cv2.matchTemplate distinguishes cards cleanly
        patch[25:88, 12:78] = rng.integers(30, 240, (63, 66, 3), dtype=np.uint8)
        canvas[790:900, left:left + 90] = patch
        canvas[790:900, max(0, left - 2):left] = (10, 10, 10)
        canvas[790:900, left + 90:left + 92] = (10, 10, 10)
        if count_x:
            canvas[794:810, left + 56:left + 84] = (245, 245, 245)
        canvas[875:892, left + 6:left + 26] = (245, 245, 245)

    # Before popup: Warden@245 (single), Rage@352 (spell), Freeze@456 (spell)
    before_img = np.zeros((920, 1177, 3), dtype=np.uint8)
    _draw_card(before_img, 245, 11, is_spell=False, count_x=False)
    _draw_card(before_img, 352, 22, is_spell=True, count_x=True)
    _draw_card(before_img, 456, 33, is_spell=True, count_x=True)
    before_cards = [
        (armybar.Card(245, 335, 790, 900, "single", 140.0), False),
        (armybar.Card(352, 442, 790, 900, "spell", 150.0), False),
        (armybar.Card(456, 546, 790, 900, "spell", 150.0), False),
    ]

    # Mid-flight frame: cards slid +100px right while Ice Wizard at x=35 hasn't landed yet!
    midflight_img = np.zeros((920, 1177, 3), dtype=np.uint8)
    _draw_card(midflight_img, 345, 11, is_spell=False, count_x=False)
    _draw_card(midflight_img, 456, 22, is_spell=True, count_x=True)
    _draw_card(midflight_img, 554, 33, is_spell=True, count_x=True)
    midflight_cards = [
        (armybar.Card(345, 435, 790, 900, "single", 140.0), False),
        (armybar.Card(456, 546, 790, 900, "spell", 150.0), False),
        (armybar.Card(554, 644, 790, 900, "spell", 150.0), False),
    ]

    # Landed frame: Ice Wizard x18 landed at x=35!
    landed_img = midflight_img.copy()
    _draw_card(landed_img, 35, 99, is_spell=False, count_x=True)
    landed_cards = [
        (armybar.Card(35, 125, 790, 900, "troop", 120.0), False),
        *midflight_cards,
    ]

    frames = iter([(midflight_cards, midflight_img), (landed_cards, landed_img)])

    class FakeGame:
        now = 0.0
        bar_shift = ()
        bar_top = None
        reward_cards = []
        reward_pending = None
        reward_picked = True
        _before_bar_screen = before_img

        def clock(self):
            return self.now

        def wait(self, seconds, exact=False):
            self.now += seconds

    def fake_raw_bar(game, cfg):
        cards, scr = next(frames)
        game._raw_bar_screen = scr
        return cards

    game = FakeGame()
    monkeypatch.setattr(attack, "_raw_bar", fake_raw_bar)
    attack.follow_bar(game, Config(), before_cards)
    # Must ignore mid-flight Freeze@554, detect Ice Wizard@35 once landed, and shift cards >= 245 by +100!
    assert game.reward_cards == [(35, "troop", 1)]
    assert len(game.bar_shift) == 1
    anchor, by = game.bar_shift[0]
    assert anchor <= 245 and by >= 98

    # Even if Hero ("single") portrait alters slightly (e.g. glow/damage) while shifted +100px alongside spells,
    # _detect_came_in matches the shifted Hero cleanly and waits for Ram Rider at x=35!
    glowing_mid = midflight_img.copy()
    _draw_card(glowing_mid, 345, 777, is_spell=False, count_x=False)  # altered hero portrait
    assert attack._detect_came_in(before_cards, midflight_cards, before_img, glowing_mid) is None
    glowing_landed = landed_img.copy()
    _draw_card(glowing_landed, 345, 777, is_spell=False, count_x=False)
    det = attack._detect_came_in(before_cards, landed_cards, before_img, glowing_landed)
    assert det is not None and det[0] == 0 and det[1] >= 98



def test_cast_due_relocates_rage_when_bar_shifted_without_updating_bar_shift(monkeypatch):
    import random
    import cv2
    from farmbot import armybar
    from farmbot.tasks import attack

    cfg = Config()
    cfg.attack.smart_spells = False
    cfg.attack.tactical_spells = False

    def _draw_unit(canvas, left, seed, hue):
        rng = np.random.default_rng(seed)
        hsv = np.zeros((110, 90, 3), dtype=np.uint8)
        hsv[:, :] = (hue, 190, 220)
        patch = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        patch[25:88, 12:78] = rng.integers(30, 240, (63, 66, 3), dtype=np.uint8)
        canvas[790:900, left:left + 90] = patch

    # Original Rage card was at x=352, but on live bar Warden sits at x=345 and Rage moved to x=456!
    orig_screen = np.zeros((920, 1177, 3), dtype=np.uint8)
    _draw_unit(orig_screen, 245, 7, 102)
    _draw_unit(orig_screen, 352, 88, 130)
    rage_card = armybar.Card(352, 442, 790, 900, "spell", 190.0)
    rage_art = armybar.card_art(orig_screen, rage_card)

    live_screen = np.zeros((920, 1177, 3), dtype=np.uint8)
    _draw_unit(live_screen, 345, 7, 102)  # Warden moved onto 345 (almost overlapping old Rage slot 352!)
    _draw_unit(live_screen, 456, 88, 130)  # Rage moved to 456!
    warden_shifted = armybar.Card(345, 435, 790, 900, "single", 190.0)
    rage_shifted = armybar.Card(456, 546, 790, 900, "spell", 190.0)

    taps = []

    class FakeGame:
        bar_shift = ()
        bar_top = 758
        rng = random.Random(0)
        raw = live_screen
        screen = live_screen
        later_spells = [
            attack.LaterSpell(rage_card, "push", 5.0, (550, 380), 1, {}, (580, 400),
                              one=True, art=rage_art, kind="spell"),
        ]
        tactical_scan = None
        cast_history = {}

        def clock(self):
            return 10.0

        def wait(self, *a, **k):
            pass

        def note(self, *a, **k):
            pass

        def _rescale(self):
            self.screen = self.raw
            return self.screen

        def tap(self, x, y, **k):
            taps.append((x, y))

    monkeypatch.setattr(attack.armybar, "find_cards", lambda s, b: [warden_shifted, rage_shifted])
    monkeypatch.setattr(attack.armybar, "is_spent", lambda s, c, b: False)

    attack.cast_due(FakeGame(), cfg)
    # First tap MUST hit shifted Rage at x=501 (center of 456..546), NEVER Warden at 345..435!
    assert taps == [(501, 845), (550, 380)]


def test_freeze_rejects_outer_rim_threats_and_air_entry_avoids_sweepers():
    edges = {
        "nw": [(180, 320), (260, 250), (340, 190)],
        "ne": [(510, 190), (590, 250), (670, 320)],
        "sw": [(180, 370), (260, 440), (340, 500)],
        "se": [(510, 500), (590, 440), (670, 370)],
    }
    scan = DefenseScan(
        detections=(
            Detection("ad", 0.92, (280, 300, 310, 330), (295, 315)),
            Detection("ad", 0.92, (530, 300, 560, 330), (545, 315)),
            Detection("airsweeper", 0.95, (285, 235, 315, 265), (300, 250)),
            Detection("eagle", 0.95, (410, 305, 445, 340), (428, 322)),
            Detection("ad", 0.92, (520, 410, 550, 440), (535, 425)),
        ),
        elapsed_ms=20.0,
        model_name="coc_defenses",
        image_size=(860, 672),
    )
    # Outer-rim live red pixel (depth > 0.82) must NOT pull Freeze outside the base!
    spot = tactical_plan.tactical_spell_spot(
        scan, (425, 315), (425, 195), edges, (425, 345), ["nw", "ne"], "freeze", 860,
    )
    assert spot == (428, 322)

    # Symmetric ADs on ne/se vs nw, while nw has a Sweeper right at entry -> entry avoids nw!
    origins = {"nw": "red line", "ne": "red line", "sw": "red line", "se": "red line"}
    chosen = tactical_plan.tactical_focus_sides(scan, edges, origins, ["nw", "ne", "sw", "se"], kind="air", how="corner")
    assert chosen == ["ne", "se"]


def test_armybar_single_edge_fallback_detects_soft_left_hero_card():
    import cv2
    from farmbot import armybar

    cfg = Config().bar
    cfg.band = [0, -130, 0, 110]
    cfg.card_width = 90
    screen = np.zeros((920, 1177, 3), dtype=np.uint8)
    # Draw a hero card at x=244..334 whose left border blends softly across 4px (diff_share < 0.50)
    # while its right border at x=334 has a crisp contrast edge.
    hero_hsv = np.zeros((110, 90, 3), dtype=np.uint8)
    hero_hsv[:, :] = (128, 175, 195)
    card_bgr = cv2.cvtColor(hero_hsv, cv2.COLOR_HSV2BGR)
    screen[790:900, 244:334] = card_bgr
    # Gentle 16px gradient outside left edge (step < edge_contrast) so left edge is absent from _edge_columns
    for i in range(16):
        w = (i + 1) / 17.0
        screen[790:900, 228 + i:229 + i] = (card_bgr[:, 0:1] * w).astype(np.uint8)
    # Crisp dark separator ONLY at right edge x=334
    screen[790:900, 334:337] = (10, 10, 10)
    # Bottom-left hero level badge (no top-right troop count)
    screen[875:892, 250:268] = (245, 245, 245)

    assert len(armybar._edge_columns(cv2.cvtColor(screen[790:900], cv2.COLOR_BGR2GRAY), cfg)) == 1
    cards = armybar.find_cards(screen, cfg)
    assert len(cards) == 1
    assert cards[0].kind == "single"
    assert abs(cards[0].left - 244) <= 2


def test_tactical_entry_prefers_th_compartment_and_avoids_sweeper_corridor():
    edges = {
        "nw": [(190, 320), (260, 250), (340, 190)],
        "ne": [(520, 190), (600, 250), (670, 320)],
        "sw": [(190, 370), (260, 440), (340, 500)],
        "se": [(520, 500), (600, 440), (670, 370)],
    }
    origins = {s: "red line" for s in edges}
    # Town Hall sits cleanly in SE compartment; NW is buffered by storages & a headwind Air Sweeper.
    scan = DefenseScan(
        detections=(
            Detection("townhall", 0.96, (545, 405, 585, 445), (565, 425)),
            Detection("monolith", 0.94, (515, 390, 545, 420), (530, 405)),
            Detection("airsweeper", 0.95, (320, 270, 350, 300), (335, 285)),
            Detection("gold_storage", 0.90, (240, 265, 270, 295), (255, 280)),
            Detection("elixir_storage", 0.90, (280, 295, 310, 325), (295, 310)),
            Detection("collector", 0.88, (220, 295, 250, 325), (235, 310)),
        ),
        elapsed_ms=14.0,
        model_name="coc_defenses",
        image_size=(860, 672),
    )
    chosen = tactical_plan.tactical_focus_sides(scan, edges, origins, ["nw", "ne", "sw", "se"], kind="air", how="corner")
    assert set(chosen) == {"se", "ne"} or "se" in chosen
    chosen_ground = tactical_plan.tactical_focus_sides(scan, edges, origins, ["nw", "ne", "sw", "se"], kind="ground", how="side")
    assert chosen_ground == ["se"]


def test_tactical_funnel_snaps_outer_flanks_and_picks_non_tank_clearers():
    from farmbot import armybar
    from farmbot.tasks import attack

    edges = {
        "nw": [(180, 340), (220, 295), (265, 250), (315, 210), (365, 175)],
        "ne": [(495, 175), (545, 210), (595, 250), (640, 295), (680, 340)],
        "sw": [(200, 420)],
        "se": [(660, 420)],
    }
    scan = DefenseScan(
        detections=(
            Detection("townhall", 0.96, (415, 275, 455, 315), (435, 295)),
            Detection("collector", 0.92, (195, 320, 225, 350), (210, 335)),  # far left outer flank
            Detection("archertower", 0.91, (645, 320, 675, 350), (660, 335)),  # far right outer flank
        ),
        elapsed_ms=12.0,
        model_name="coc_defenses",
        image_size=(860, 672),
    )
    ends = tactical_plan.tactical_funnel_ends(edges, ["nw", "ne"], (430, 340), scan=scan)
    assert ends is not None
    left_pt, right_pt = ends
    assert left_pt == (180, 340)  # snapped to point closest to left collector
    assert right_pt == (680, 340)  # snapped to point closest to right archer tower

    # Role-aware clearer selection avoids Root Riders / Healers / Wall Breakers and picks Valkyrie/Baby Dragon.
    rr = armybar.Card(50, 140, 790, 900, "troop", 150.0)
    healer = armybar.Card(150, 240, 790, 900, "troop", 150.0)
    valk = armybar.Card(250, 340, 790, 900, "troop", 150.0)
    wb = armybar.Card(350, 440, 790, 900, "troop", 150.0)
    picked = attack._funnel_troop_card(
        SimpleNamespace(),
        [rr, healer, valk, wb],
        {rr: 10, healer: 4, valk: 8, wb: 3},
        {rr: "root_rider", healer: "healer", valk: "valkyrie", wb: "wall_breaker"},
        prefer_funnel=True,
    )
    assert picked is valk


def test_reactive_heal_and_freeze_fire_only_when_hurt_or_threatened(monkeypatch):
    import cv2
    from farmbot import armybar, roles
    from farmbot.tasks import attack

    screen = np.zeros((672, 860, 3), dtype=np.uint8)
    # Paint 2 yellow-amber damaged troop HP bars inside the base near (500, 330)
    hurt_bgr = cv2.cvtColor(np.full((4, 18, 3), (18, 220, 230), dtype=np.uint8), cv2.COLOR_HSV2BGR)
    screen[326:330, 488:506] = hurt_bgr
    screen[338:342, 504:522] = hurt_bgr

    hurt = attack.live_hurt_cluster(screen)
    assert hurt is not None and hurt[1] == 2

    scan = DefenseScan(
        detections=(
            Detection("monolith", 0.96, (515, 315, 545, 345), (530, 330)),
            Detection("ad", 0.90, (200, 200, 230, 230), (215, 215)),
        ),
        elapsed_ms=10.0,
        model_name="coc_defenses",
        image_size=(860, 672),
    )
    # Before troops enter range, threat helper returns None
    assert tactical_plan.tactical_freeze_threat_near_troops(scan, None, None, {}, (430, 336), width=860) is None
    # Once hurt troops are beside the Monolith, Freeze pins Monolith!
    hit = tactical_plan.tactical_freeze_threat_near_troops(scan, None, hurt[0], {}, (430, 336), width=860)
    assert hit is not None and hit[0] == (530, 330) and hit[1] == "monolith"

    # End-to-end cast_due fires reactive Heal & Freeze immediately after min_due despite later due deadline!
    heal_card = armybar.Card(200, 290, 560, 660, "spell", 150.0)
    freeze_card = armybar.Card(310, 400, 560, 660, "spell", 150.0)
    taps = []
    clock_t = [5.0]
    cfg = Config()
    cfg.attack.smart_spells = True
    cfg.attack.tactical_spells = True
    monkeypatch.setattr(armybar, "find_cards", lambda *a: [heal_card, freeze_card])
    monkeypatch.setattr(armybar, "is_spent", lambda *a: False)
    monkeypatch.setattr(attack, "cast_one", lambda g, card, spot, c: taps.append((card.left, spot)))
    game = SimpleNamespace(
        clock=lambda: clock_t[0],
        screen=screen,
        refresh=lambda: screen,
        tactical_scan=scan,
        tactical_sides=["nw", "ne"],
        cast_history={},
        later_spells=[
            attack.LaterSpell(heal_card, roles.HEAL, due=25.0, spot=(400, 300), count=1,
                              one=True, reactive=True, min_due=3.0),
            attack.LaterSpell(freeze_card, roles.FREEZE, due=28.0, spot=(400, 300), count=1,
                              one=True, reactive=True, min_due=3.0),
        ],
    )
    attack.cast_due(game, cfg)
    assert game.later_spells == []
    assert taps[0][0] == 200  # Heal aimed on hurt cluster
    assert taps[1] == (310, (530, 330))  # Freeze pinned directly onto active Monolith


def test_giant_arrow_deploy_point_aligns_collinear_air_defenses():
    edges = {
        "nw": [(160, 310), (220, 220), (300, 170)],
        "ne": [(600, 170), (680, 280)],
    }
    scan = DefenseScan(
        detections=(
            Detection("collector", 0.90, (240, 295, 270, 325), (255, 310)),  # Queen first target from (160, 310)
            Detection("ad", 0.95, (380, 295, 410, 325), (395, 310)),
            Detection("ad", 0.94, (575, 295, 605, 325), (590, 310)),
            Detection("airsweeper", 0.90, (475, 298, 505, 328), (490, 313)),
        ),
        elapsed_ms=11.0,
        model_name="coc_defenses",
        image_size=(860, 672),
    )
    ray = tactical_plan.giant_arrow_deploy_point(scan, edges, (430, 336), width=860, allowed_sides=["nw", "ne"])
    assert ray is not None
    deploy_pt, ad_hits, total_hits = ray
    assert deploy_pt == (160, 310)
    assert ad_hits == 2 and total_hits >= 3


def test_recall_walk_hero_lifts_living_walker_and_redeploys_behind_push(monkeypatch):
    from farmbot import armybar
    from farmbot.tasks import attack, walk

    screen = np.zeros((920, 1177, 3), dtype=np.uint8)
    queen_card = armybar.Card(50, 140, 790, 900, "single", 150.0)
    recall_card = armybar.Card(350, 440, 790, 900, "spell", 150.0)
    recalled_card = armybar.Card(460, 550, 790, 900, "single", 150.0)

    bars = [
        [queen_card, recall_card],  # before recall
        [queen_card, recall_card, recalled_card],  # right after Recall lifts Queen + Healers
    ]
    taps = []
    calls = {"idx": 0}
    clock_t = [0.0]
    cfg = Config()
    cfg.attack.recall_walk = True

    def fake_refresh():
        return screen

    def fake_find_cards(scr, bar_cfg):
        idx = min(calls["idx"], len(bars) - 1)
        calls["idx"] += 1
        return bars[idx]

    monkeypatch.setattr(walk, "walk_alive", lambda scr, done, c: True)
    monkeypatch.setattr(armybar, "find_cards", fake_find_cards)
    monkeypatch.setattr(armybar, "is_spent", lambda scr, c, b: c is recall_card and calls["idx"] >= 2)
    monkeypatch.setattr(armybar, "card_changed", lambda *a: False)
    monkeypatch.setattr(attack, "_wait", lambda g, c, s, *a: clock_t.__setitem__(0, clock_t[0] + s))
    deployed = []
    monkeypatch.setattr(attack, "place_singles", lambda g, cards, pts, c, fb: deployed.extend(cards) or cards)

    game = SimpleNamespace(
        screen=screen,
        refresh=fake_refresh,
        clock=lambda: clock_t[0],
        tap=lambda x, y, jitter=0: taps.append((x, y)),
    )
    went = walk.Walk(queen_card, "nw", (200, 300), 0.0, seen=(280, 340), found=True)
    recalled, used = attack.recall_walk_hero(game, cfg, went, [recall_card], iter([(500, 220)]), iter([(500, 200)]))
    assert used is True
    assert recalled is recalled_card
    assert deployed == [recalled_card]
    assert taps == [recall_card.center, (280, 340)]


def test_decode_yolo11_cross_class_nms_and_per_class_thresholds():
    # Uses default fallback CLASSES plus custom extended class list cleanly
    custom_classes = (*CLASSES, "townhall", "heropad")
    th_idx = custom_classes.index("townhall")
    eagle_idx = custom_classes.index("eagle")
    inferno_idx = custom_classes.index("inferno")
    hero_idx = custom_classes.index("heropad")

    raw = np.zeros((1, 4 + len(custom_classes), 16), dtype=np.float32)
    entries = [
        (eagle_idx, 420, 310, 44, 44, 0.84),
        # Overlapping Inferno on exact same footprint (IoU >= 0.55) must be suppressed
        (inferno_idx, 421, 311, 42, 42, 0.58),
        # Town Hall at 0.26 passes calibrated 0.22 while Heropad at 0.36 fails calibrated 0.45
        (th_idx, 520, 300, 44, 44, 0.26),
        (hero_idx, 290, 260, 28, 28, 0.36),
    ]
    for col, (cid, cx, cy, w, h, conf) in enumerate(entries):
        raw[0, 0, col] = cx
        raw[0, 1, col] = cy
        raw[0, 2, col] = w
        raw[0, 3, col] = h
        raw[0, 4 + cid, col] = conf

    dets = tactical_vision.decode_yolo11_output(
        raw,
        860,
        672,
        scale=1.0,
        pad=(0.0, 0.0),
        conf=0.32,
        cross_iou=0.55,
        class_conf={"townhall": 0.22, "heropad": 0.45},
        classes=custom_classes,
    )
    assert [(d.label, round(d.confidence, 2)) for d in dets] == [("eagle", 0.84), ("townhall", 0.26)]


def test_scan_base_reads_policy_from_json(tmp_path, monkeypatch):
    import json

    custom_classes = ("ad", "airsweeper", "eagle", "inferno", "townhall", "heropad")
    model_file = tmp_path / "custom_v3.onnx"
    model_file.write_bytes(b"fake-onnx")
    policy_file = tmp_path / "custom_v3.json"
    policy_file.write_text(
        json.dumps({
            "input_size": 640,
            "classes": list(custom_classes),
            "default_conf": 0.34,
            "default_iou": 0.45,
            "cross_iou": 0.55,
            "class_conf": {"townhall": 0.22, "heropad": 0.45},
            "role_weights": {"rage": {"monolith": 140.0}},
            "spell_tiles": {"rage": 5.5},
        }),
        encoding="utf-8",
    )

    th_idx = custom_classes.index("townhall")
    eagle_idx = custom_classes.index("eagle")
    inferno_idx = custom_classes.index("inferno")
    hero_idx = custom_classes.index("heropad")
    fake_raw = np.zeros((1, 4 + len(custom_classes), 16), dtype=np.float32)
    for col, (cid, cx, cy, w, h, conf) in enumerate([
        (eagle_idx, 320, 240, 38, 38, 0.82),
        (inferno_idx, 320, 240, 36, 36, 0.52),
        (th_idx, 400, 240, 38, 38, 0.26),
        (hero_idx, 200, 200, 26, 26, 0.36),
    ]):
        fake_raw[0, 0, col] = cx
        fake_raw[0, 1, col] = cy
        fake_raw[0, 2, col] = w
        fake_raw[0, 3, col] = h
        fake_raw[0, 4 + cid, col] = conf

    class FakeSession:
        def get_inputs(self):
            return [SimpleNamespace(name="images")]

        def run(self, _out, _inp):
            return [fake_raw]

    monkeypatch.setattr(tactical_vision, "_get_session", lambda _p: FakeSession())
    img = np.full((672, 860, 3), 120, dtype=np.uint8)
    img[::20, ::20] = 200
    scan = tactical_vision.scan_base(img, model_path=model_file)
    assert scan is not None
    assert [d.label for d in scan.detections] == ["eagle", "townhall"]
    assert tactical_vision.role_weights("rage", model_file)["monolith"] == 140.0
    assert tactical_vision.spell_tiles("rage", model_file) == 5.5


def test_rage_never_jumps_to_far_corner_when_live_bars_obscured():
    edges = {
        "nw": [(180, 320), (260, 240), (350, 175)],
        "ne": [(510, 175), (600, 240), (680, 320)],
        "sw": [(200, 460), (330, 540)],
        "se": [(530, 540), (680, 460)],
    }
    scan = DefenseScan(
        detections=(
            Detection("townhall", 0.96, (405, 290, 445, 330), (425, 310)),
            Detection("inferno", 0.92, (365, 275, 395, 305), (380, 290)),
            Detection("scattershot", 0.91, (455, 275, 485, 305), (470, 290)),
            # Distracting far SE corner defense opposite to active NW/NE corridor
            Detection("ad", 0.95, (645, 485, 675, 515), (660, 500)),
        ),
        elapsed_ms=20.0,
        model_name="coc_defenses",
        image_size=(860, 672),
    )
    avoid = [(330, 250), (420, 310)]
    spot = tactical_plan.tactical_spell_spot(
        scan, None, None, edges, (425, 335), ["nw", "ne"], "push", 860,
        avoid_points=avoid, fallback=(420, 310),
    )
    assert spot is not None
    # Must stay inside active core/corridor (never jump out to distant SE 660,500)
    assert math_dist(spot, (660, 500)) > 160.0
    assert spot[1] < 400


def math_dist(a: tuple[int, int], b: tuple[int, int]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def test_wave_tracker_survives_rage_aura_and_velocity_projects():
    import cv2
    from farmbot.tasks import attack

    game = SimpleNamespace(clock=lambda: 10.0)
    screen1 = np.zeros((672, 860, 3), dtype=np.uint8)
    # Rage-tinted cyan-green HP bar (H=82, S=92, V=195) near (280, 250)
    rage_bar = cv2.cvtColor(np.full((4, 18, 3), (82, 92, 195), dtype=np.uint8), cv2.COLOR_HSV2BGR)
    screen1[248:252, 271:289] = rage_bar
    pt1 = attack.track_live_wave(game, screen1)
    assert pt1 is not None and 270 <= pt1[0] <= 290 and 245 <= pt1[1] <= 255

    # Two seconds later wave moved forward toward (350, 285)
    t_now = [12.0]
    game.clock = lambda: t_now[0]
    screen2 = np.zeros((672, 860, 3), dtype=np.uint8)
    screen2[283:287, 341:359] = rage_bar
    pt2 = attack.track_live_wave(game, screen2)
    assert pt2 is not None and pt2[0] > pt1[0] and pt2[1] > pt1[1]

    # Momentarily obscured frame (+2s later): velocity projection extrapolates forward instead of None
    t_now[0] = 14.0
    blank = np.zeros((672, 860, 3), dtype=np.uint8)
    pt3 = attack.track_live_wave(game, blank)
    assert pt3 is not None and pt3[0] > pt2[0] and pt3[1] > pt2[1]


def test_missing_weights_never_block_battle_or_launch_duplicate_downloads(tmp_path, monkeypatch):
    import threading

    started, release = threading.Event(), threading.Event()
    calls = []

    def stall(path):
        calls.append(path)
        started.set()
        release.wait(3)

    monkeypatch.setenv("COCFARM_MODELS_DIR", str(tmp_path))
    monkeypatch.delenv("COCFARM_DISABLE_ONNX", raising=False)
    monkeypatch.setattr(tactical_vision, "_download_worker", None)
    monkeypatch.setattr(tactical_vision, "_download_attempted", False)
    monkeypatch.setattr(tactical_vision, "ensure_model", stall)
    img = np.random.default_rng(1).integers(0, 256, (300, 300, 3), dtype=np.uint8)
    try:
        assert tactical_vision.scan_base(img, auto_download=True) is None
        assert started.wait(1)
        worker = tactical_vision._download_worker
        assert worker.is_alive()
        assert tactical_vision.scan_base(img, auto_download=True) is None
        assert calls == [tmp_path / tactical_vision.MODEL_FILENAME]
    finally:
        release.set()
        if tactical_vision._download_worker:
            tactical_vision._download_worker.join(2)
