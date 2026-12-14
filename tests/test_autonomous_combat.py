"""Tests for Kalman+optical-flow tracking, combat state vision, bandit learning,
Siege/Zap-Quake planning, multitouch protocol-B slots, and API learner exposure.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import cv2
import numpy as np

from farmbot import combat_vision, kalman, learner, stream_capture, tactical_plan, touch
from farmbot.config import Config
from farmbot.tactical_vision import DefenseScan, Detection
from farmbot.web_controller import WebController


def test_kalman_and_optical_flow_tracking():
    kf = kalman.Kalman2D(max_speed=60.0)
    pt0, ok0 = kf.update(200.0, 200.0, 0.0, max_jump=180.0)
    assert ok0 and pt0 == (200, 200)
    pt1, ok1 = kf.update(240.0, 220.0, 2.0, max_jump=180.0)
    assert ok1 and pt1[0] > 200 and pt1[1] > 200
    # Outlier far jump > 180px must be rejected cleanly
    pt_bad, ok_bad = kf.update(760.0, 600.0, 2.5, max_jump=180.0)
    assert ok_bad is False and pt_bad[0] < 320

    # Optical flow follows shifting textured troop patch
    prev = np.zeros((240, 320), dtype=np.uint8)
    cur = np.zeros((240, 320), dtype=np.uint8)
    for ox, oy in ((110, 110), (126, 118)):
        canvas = prev if ox == 110 else cur
        cv2.rectangle(canvas, (ox - 12, oy - 12), (ox + 12, oy + 12), 210, -1)
        cv2.circle(canvas, (ox - 5, oy - 5), 3, 40, -1)
        cv2.circle(canvas, (ox + 6, oy + 4), 3, 50, -1)
    moved = kalman.flow_step(prev, cur, (110, 110), patch_radius=26)
    assert moved is not None and moved[0] > 118 and moved[1] > 113


def test_combat_vision_sweeper_direction_inferno_modes_and_hazards():
    screen = np.full((672, 860, 3), 40, dtype=np.uint8)
    # Draw Air Sweeper at (300, 300) blowing LEFT (-x) toward NW entry: dark body at right, bright steel nozzle at left
    cv2.rectangle(screen, (295, 290), (318, 310), (85, 95, 75), -1)
    cv2.circle(screen, (282, 300), 8, (240, 240, 240), -1)
    # Draw Single-target Inferno (tall central flame) vs Multi-target Inferno (split outer peaks)
    cv2.rectangle(screen, (414, 296), (426, 314), (40, 185, 255), -1)
    cv2.rectangle(screen, (505, 298), (512, 314), (40, 185, 255), -1)
    cv2.rectangle(screen, (528, 298), (535, 314), (40, 185, 255), -1)

    scan = DefenseScan(
        detections=(
            Detection("airsweeper", 0.90, (274, 285, 324, 315), (299, 300)),
            Detection("inferno", 0.92, (405, 290, 435, 330), (420, 310)),
            Detection("inferno", 0.91, (502, 290, 538, 330), (520, 310)),
            Detection("townhall", 0.95, (445, 305, 485, 345), (465, 325)),
        ),
        elapsed_ms=25.0,
        model_name="coc_defenses",
        image_size=(860, 672),
    )

    orients = combat_vision.analyze_sweeper_orientations(screen, scan, (430, 336))
    assert len(orients) == 1
    assert orients[0].direction[0] < -0.5  # blows toward left / NW

    modes = combat_vision.classify_inferno_modes(screen, scan)
    assert modes[(420, 310)] == "single"
    assert modes[(520, 310)] == "multi"

    # Active beam + TH poison hazard
    haz_screen = screen.copy()
    cv2.line(haz_screen, (420, 310), (350, 250), (35, 200, 255), 4)
    cv2.circle(haz_screen, (465, 325), 22, (60, 235, 110), -1)
    hazards = combat_vision.detect_live_hazards(haz_screen)
    kinds = {h["kind"] for h in hazards}
    assert "beam" in kinds
    assert "th_poison" in kinds

    edges = {"nw": [(180, 260), (260, 210)], "se": [(620, 460), (540, 520)]}
    frz = tactical_plan.tactical_spell_spot(
        scan, (370, 270), None, edges, (430, 336), ["nw"], "freeze", 860,
        inferno_modes=modes, hazards=hazards,
    )
    assert frz is not None and math_dist(frz, (385, 280)) < 60.0

    # Rage should avoid landing straight inside the TH Poison puddle at (465, 325)
    rage = tactical_plan.tactical_spell_spot(
        scan, None, None, edges, (430, 336), ["nw"], "push", 860,
        hazards=hazards,
    )
    assert rage is not None and math_dist(rage, (465, 325)) > 40.0


def test_siege_alignment_and_zap_quake_cluster():
    edges = {
        "nw": [(180, 310), (220, 220), (320, 170)],
        "ne": [(560, 170), (650, 240)],
    }
    scan = DefenseScan(
        detections=(
            Detection("ad", 0.94, (270, 225, 300, 255), (285, 240)),
            Detection("inferno", 0.92, (295, 240, 325, 270), (310, 255)),
            Detection("eagle", 0.95, (345, 265, 385, 305), (365, 285)),
            Detection("townhall", 0.96, (410, 300, 450, 340), (430, 320)),
        ),
        elapsed_ms=20.0,
        model_name="coc_defenses",
        image_size=(860, 672),
    )
    siege_pt = tactical_plan.tactical_siege_spot(scan, edges, (430, 320), ["nw", "ne"], 860)
    assert siege_pt in ((180, 310), (220, 220))  # aligns directly down AD+Inferno+Eagle+TH ray

    eq_spots, zap_spots = tactical_plan.tactical_zap_quake_plan(
        scan, edges, ["nw"], 860, eq_count=1,
    )
    assert len(eq_spots) == 1
    assert math_dist(eq_spots[0], (310, 255)) < 80.0
    assert len(zap_spots) >= 1


def test_learner_bandit_diagnosis_and_hard_examples(tmp_path):
    bl_file = tmp_path / "star_learner.json"
    bl = learner.BattleLearner(bl_file)
    arch = "th11_13|wide|core|air"

    # Explore untried arms first, feeding strong reward to th_rush and weak to others
    seen_arms = []
    for _ in range(len(learner.TACTICAL_ARMS)):
        arm, params = bl.select_arm(arch)
        assert "rage_lead" in params
        seen_arms.append(arm)
        if arm == "th_rush":
            bl.record_outcome(arch, arm, stars=3, damage=100, taken=0.95)
        else:
            bl.record_outcome(arch, arm, stars=0, damage=22, taken=0.12, failures=["low_damage_abort"])
    assert set(seen_arms) == set(learner.TACTICAL_ARMS)

    # Exploit: th_rush must win subsequent selection cleanly and persist to JSON
    chosen, _ = bl.select_arm(arch, explore_c=0.15)
    assert chosen == "th_rush"
    bl_reloaded = learner.BattleLearner(bl_file)
    assert bl_reloaded.summary()["archetypes"][arch]["best_arm"] == "th_rush"

    # Diagnosis + hard example capture
    fake_scan = DefenseScan(
        detections=tuple(Detection("cannon", 0.9, (100 + i * 20, 200, 120 + i * 20, 220), (110 + i * 20, 210)) for i in range(15)),
        elapsed_ms=50.0,
        model_name="coc_defenses",
        image_size=(860, 672),
    )
    fake_game = SimpleNamespace(tactical_scan=fake_scan, deploy_failed=None, unspent_spells_end=2, sweeper_headwind_flag=True)
    tags = learner.diagnose_battle(fake_game, taken=0.20, stars=0, damage=25)
    assert "no_th_detected" in tags and "spells_unused" in tags and "sweeper_headwind" in tags and "low_damage_abort" in tags

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    saved = learner.maybe_capture_hard_example(img, fake_scan, ["no_th_detected"], out_dir=tmp_path / "hard")
    assert saved is not None and saved.is_file() and saved.with_suffix(".json").is_file()


def test_multitouch_slots_and_web_learner_endpoint(tmp_path):
    ts = touch.TouchScreen("/dev/input/event4", 859, 671, event_size=24, slots=True, btn_touch=True, pressure=2)
    data = touch.slot_tap_events([(300, 400)], (860, 672), ts, slot=1)
    assert len(data) > 0
    frames, release = touch.multitouch_hold_and_tap_events([(200, 200), (260, 240), (320, 280)], (450, 330), (860, 672), ts)
    assert len(frames) > 0 and len(release) > 0

    cfg = Config()
    cfg.bot.history = str(tmp_path / "attacks.csv")
    bl = learner.BattleLearner(learner.learner_path(cfg))
    bl.record_outcome("th11_13|wide|core|air", "balanced_th", stars=2, damage=85)

    fake_win = SimpleNamespace(
        _running=lambda: False,
        pause_event=SimpleNamespace(is_set=lambda: False),
        config=cfg,
        _village=None,
        _active_bot=None,
        _last_tactical_scan=None,
    )
    ctl = WebController(SimpleNamespace(events=SimpleNamespace(put=lambda *a: None), farm_windows=lambda: {1: fake_win}))
    status = ctl.extra_status()
    assert status["farm_details"]["1"]["learner"]["total_episodes"] == 1
    assert ctl.get_learner(1)["learner"]["total_episodes"] == 1
    ctl.reset_learner(1)
    assert ctl.get_learner(1)["learner"]["total_episodes"] == 0


def test_stream_capture_reader_and_staleness_fallback():
    disabled = stream_capture.H264StreamReader("adb", [], "127.0.0.1:5555", (0, 0), ffmpeg_path="ffmpeg")
    assert disabled.available is False
    assert disabled.start() is False

    reader = stream_capture.H264StreamReader("adb", [], "127.0.0.1:5555", (160, 120), ffmpeg_path="ffmpeg")
    assert reader.available is True
    assert reader.latest() is None

    frame = np.full((120, 160, 3), 77, dtype=np.uint8)
    with reader._lock:
        reader._started_at = time.monotonic() - 1.0
        reader._frames_ok = 30
        reader._frame = frame
        reader._frame_at = time.monotonic()

    got = reader.latest(max_age=0.25)
    assert got is not None and got.shape == (120, 160, 3) and int(got[0, 0, 0]) == 77
    stats = reader.stats()
    assert stats["frames"] == 30 and stats["resolution"] == [160, 120] and stats["fps"] > 0

    # Stale frame must expire cleanly to None so callers fall back to screencap
    with reader._lock:
        reader._frame_at = time.monotonic() - 1.0
    assert reader.latest(max_age=0.25) is None
    reader.close()


def test_pale_ice_event_card_not_marked_spent_after_flash_and_leftover_sweep(monkeypatch):
    from farmbot import armybar
    from farmbot.tasks import attack

    cfg = Config()
    # Active pale ice card: saturation ~52 (even if arrival flash inflated initial card.saturation to 120)
    active = np.full((130, 110, 3), (210, 185, 165), dtype=np.uint8)
    card_flash = armybar.Card(10, 90, 10, 110, "troop", saturation=120.0)
    assert not armybar.is_spent(active, card_flash, cfg.bar)
    assert armybar.card_is_active(active, card_flash)

    # Pure monochrome greyscale card (x0 spent): must still be marked spent
    spent = np.full((130, 110, 3), (110, 110, 110), dtype=np.uint8)
    assert armybar.is_spent(spent, card_flash, cfg.bar)
    assert not armybar.card_is_active(spent, card_flash)

    # Leftover sweep deploys active troop not in later_spells and skips pending spell slot
    placed = []
    pending_spell = armybar.Card(200, 280, 10, 110, "spell", saturation=140.0)
    leftover_troop = armybar.Card(35, 115, 10, 110, "troop", saturation=52.0)
    fake_game = SimpleNamespace(
        screen=active,
        raw=active,
        reward_points=iter([(100, 100)]),
        reward_fallback=iter([(120, 120)]),
        reward_needs_sweep=True,
        unspent_sweep_tries=0,
        unspent_sweep_at=0.0,
        later_spells=[SimpleNamespace(card=pending_spell)],
        clock=lambda: 10.0,
        find=lambda *a, **k: None,
        refresh=lambda: active,
        spell_spot=(300, 300),
    )
    monkeypatch.setattr(attack.armybar, "find_cards", lambda scr, bar: [leftover_troop, pending_spell])
    monkeypatch.setattr(attack, "_deploy_reward_card", lambda g, c, p, cf: placed.append((c.left, c.kind)))
    assert attack.sweep_unspent_cards(fake_game, cfg) == 1
    assert placed == [(35, "troop")]


def test_detect_came_in_ignores_shifted_hero_with_flipped_spent_state():
    from farmbot import armybar
    from farmbot.tasks import attack

    before_scr = np.zeros((920, 1177, 3), dtype=np.uint8)
    after_scr = np.zeros((920, 1177, 3), dtype=np.uint8)
    # Give Rage distinct texture so art matching sees the +101 px shift cleanly
    rage_tex = np.random.default_rng(7).integers(30, 230, (110, 80, 3), dtype=np.uint8)
    before_scr[790:900, 355:435] = rage_tex
    after_scr[790:900, 456:536] = rage_tex
    # Warden art changed slightly (e.g. ability glow / spent flip) and shifted 245 -> 345
    before_scr[790:900, 245:325] = np.full((110, 80, 3), (80, 80, 80), dtype=np.uint8)
    after_scr[790:900, 345:425] = np.full((110, 80, 3), (180, 180, 180), dtype=np.uint8)
    # New x16 event troop at x=35 (cyan/ice texture)
    after_scr[790:900, 35:115] = np.full((110, 80, 3), (210, 185, 165), dtype=np.uint8)

    before = [
        (armybar.Card(245, 325, 790, 900, "single", 40.0), True),
        (armybar.Card(355, 435, 790, 900, "spell", 140.0), False),
    ]
    after_with_x16 = [
        (armybar.Card(35, 115, 790, 900, "troop", 52.0), False),
        (armybar.Card(345, 425, 790, 900, "single", 65.0), False),
        (armybar.Card(456, 536, 790, 900, "spell", 140.0), False),
    ]
    det = attack._detect_came_in(before, after_with_x16, before_scr, after_scr)
    assert det is not None and det[0] == 0 and det[1] == 101

    # Even if x=35 wasn't rendered yet, shifted hero at x=345 must NOT be picked as a reward card
    after_mid_slide = after_with_x16[1:]
    assert attack._detect_came_in(before, after_mid_slide, before_scr, after_scr) is None


def test_coc_caps_th1_to_th19_and_shared_townhall_quota():
    from farmbot import coc_caps

    dets = (
        Detection("townhall", 0.92, (400, 300, 440, 340), (420, 320)),
        Detection("th13", 0.85, (200, 200, 240, 240), (220, 220)),
        Detection("townhall", 0.70, (500, 400, 540, 440), (520, 420)),
        Detection("clancastle", 0.88, (300, 300, 340, 340), (320, 320)),
        Detection("clancastle", 0.60, (360, 320, 400, 360), (380, 340)),
        Detection("eagle", 0.80, (310, 240, 350, 280), (330, 260)),
        Detection("eagle", 0.55, (480, 240, 520, 280), (500, 260)),
        Detection("inferno", 0.90, (250, 250, 280, 280), (265, 265)),
        Detection("inferno", 0.85, (350, 250, 380, 280), (365, 265)),
        Detection("inferno", 0.80, (450, 250, 480, 280), (465, 265)),
        Detection("inferno", 0.65, (550, 250, 580, 280), (565, 265)),
        Detection("ad", 0.91, (100, 100, 130, 130), (115, 115)),
        Detection("ad", 0.89, (200, 100, 230, 130), (215, 115)),
        Detection("ad", 0.87, (300, 100, 330, 130), (315, 115)),
        Detection("ad", 0.85, (400, 100, 430, 130), (415, 115)),
        Detection("ad", 0.62, (500, 100, 530, 130), (515, 115)),
        Detection("ad", 0.40, (600, 100, 630, 130), (615, 115)),
    )
    capped = coc_caps.cap_detections(dets)
    counts = {}
    for d in capped:
        counts[d.label] = counts.get(d.label, 0) + 1
    assert counts["townhall"] == 1 and "th13" not in counts
    assert counts["clancastle"] == 1
    assert counts["eagle"] == 1
    assert counts["inferno"] == 3
    assert counts["ad"] == 4  # 5th ad conf=0.62 < TH19_EXTRA_AD_CONF (0.75) dropped when TH unknown

    # Explicit TH19 keeps 5th Air Defense, drops 6th
    capped_19 = coc_caps.cap_detections(dets, town_hall=19)
    assert sum(1 for d in capped_19 if d.label == "ad") == 5
    # Explicit TH18 caps Air Defense at 4 even for high confidence
    capped_18 = coc_caps.cap_detections(dets, town_hall=18)
    assert sum(1 for d in capped_18 if d.label == "ad") == 4
    assert coc_caps.TH19_MAX_LEVELS["townhall"] == 19 and coc_caps.TH19_MAX_LEVELS["ad"] == 17

    # Pre-cap anomaly tags must still surface for hard-example capture even after capping drops duplicates
    kept_anom, tags = coc_caps.cap_detections_with_anomalies(dets)
    assert len(kept_anom) == len(capped)
    assert {"th_duplicate_anomaly", "clancastle_duplicate_anomaly", "eagle_duplicate_anomaly",
            "inferno_duplicate_anomaly", "ad_duplicate_anomaly"}.issubset(set(tags))


def test_learner_three_star_reward_null_skip_and_sanitize(tmp_path):
    # 3 stars with unread damage (? damage) must score full destruction (1.0), never 0.52
    assert learner.compute_reward(stars=3, damage=None, taken=None) == 1.0
    assert learner.compute_reward(stars=2, damage=None, taken=0.8) > 0.7

    bl_file = tmp_path / "star_learner.json"
    bl = learner.BattleLearner(bl_file)
    assert bl.record_outcome("th_low|compact|mixed|mixed", "balanced_th", stars=None, damage=None, taken=None) is None
    assert bl.summary()["total_episodes"] == 0

    # Seed historical null pollution + a 3-star null-damage episode, then sanitize
    import json

    bl_file.write_text(json.dumps({
        "version": 1,
        "archetypes": {},
        "anomalies": 0,
        "history": [
            {"time": "2026-12-14T06:56:00", "archetype": "th_low|compact|mixed|mixed", "arm": "balanced_th",
             "reward": 0.45, "stars": None, "damage": None, "taken": None, "failures": []},
            {"time": "2026-12-14T08:41:35", "archetype": "th11_13|compact|core|air", "arm": "balanced_th",
             "reward": 0.52, "stars": 3, "damage": None, "taken": None, "failures": []},
        ],
    }), encoding="utf-8")
    bl2 = learner.BattleLearner(bl_file)
    removed = bl2.sanitize()
    assert removed == 1
    summary = bl2.summary()
    assert summary["total_episodes"] == 1
    assert summary["archetypes"]["th11_13|compact|core|air"]["arms"]["balanced_th"]["mean_reward"] == 1.0


def test_autotrain_readiness_gate(tmp_path, monkeypatch):
    import json
    from farmbot import autotrain

    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    (ds_dir / "data.yaml").write_text("path: .\ntrain: train/images\nval: valid/images\nnames: [townhall]\n", encoding="utf-8")
    (ds_dir / "manifest.json").write_text(json.dumps({
        "village_clusters": 2,
        "items": [{"image": "a.png", "needs_review": True}, {"image": "b.png", "verified": True}],
    }), encoding="utf-8")

    # Positive example capture
    scan = DefenseScan(
        detections=(Detection("townhall", 0.9, (100, 100, 140, 140), (120, 120)),),
        elapsed_ms=15.0, model_name="coc_defenses", image_size=(860, 672),
    )
    saved = autotrain.maybe_capture_positive_example(
        np.zeros((200, 200, 3), dtype=np.uint8), scan, stars=3, damage=100, out_dir=tmp_path / "pos"
    )
    assert saved is not None and saved.is_file() and saved.with_suffix(".json").is_file()

    monkeypatch.setattr(autotrain, "find_train_python", lambda: "python")
    monkeypatch.setattr(autotrain, "_probe_cuda", lambda _exe: True)
    # Gate blocks unverified/insufficient retraining
    dry = autotrain.run_cycle(dry_run=True, dataset_dir=ds_dir, min_verified_new=10)
    assert dry["ok"] is True and dry["action"] == "skip"
    blocked = autotrain.run_cycle(dry_run=False, dataset_dir=ds_dir, min_verified_new=10)
    assert blocked["ok"] is False and "newly verified" in blocked["error"]


def test_model_generation_roundtrip(tmp_path, monkeypatch):
    from farmbot import autotrain, model_store

    base = tmp_path / "coc_defenses.onnx"
    cand = tmp_path / "candidate.onnx"
    base.write_bytes(b"old")
    base.with_suffix(".json").write_text('{"version": 3}')
    cand.write_bytes(b"new")
    monkeypatch.setattr(model_store, "smoke", lambda p: p.read_bytes())
    assert autotrain.promote_onnx_atomic(cand, {"version": 4}, model_onnx=base) == base
    active = model_store.active(base)
    assert active.read_bytes() == b"new" and '"version": 4' in active.with_suffix(".json").read_text()
    assert autotrain.rollback_model(model_onnx=base)["ok"]
    assert model_store.active(base) == base and base.read_bytes() == b"old"


def math_dist(a: tuple[int, int], b: tuple[int, int]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
