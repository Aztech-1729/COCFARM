"""Regression coverage for the v4 vision and training paths. No downloads."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from farmbot import armybar, card_vision, learner, live_spells, roles, tactical_vision as tv, training_data
from farmbot.config import Config
from farmbot.tasks import attack
from scripts import prepare_v4_dataset as prep, train_cards_v4, train_v4


def test_boost_reservation_is_for_taps_only():
    cfg = Config()
    cfg.zone.exclude.append([525, 337, 40, 50])
    visible = tv.visible_regions(cfg.zone.exclude)
    assert not tv._in_excluded((585, 717), 1177, 920, visible)
    assert tv._in_excluded((585, 717), 1177, 920, cfg.zone.exclude)
    for point in [(535, 340), (140, 140), (550, 800), (925, 640)]:
        assert tv._in_excluded(point, 1177, 920, visible)


def _det(x, y, name="townhall", score=.9):
    return tv.Detection(name, score, (x-20, y-20, x+20, y+20), (x, y))


@pytest.mark.parametrize("case", ["scout", "live", "disagree", "conflict", "duplicate", "weak", "outside"])
def test_townhall_needs_two_consistent_localizations(tmp_path, monkeypatch, case):
    model = tmp_path / "test.onnx"
    model.touch()
    labels = ["townhall", "cannon"]
    model.with_suffix(".json").write_text(json.dumps({"classes": labels, "class_conf": {"townhall": .48}}))
    img = np.random.default_rng(4).integers(0, 200, (640, 640, 3), dtype=np.uint8)
    calls = []

    def run(*args):
        calls.append(True)
        raw = np.zeros((1, 6, 10), dtype=np.float32)
        if len(calls) == 1:
            raw[0, :, 0] = [320 if case != "outside" else 50, 320, 40, 40, .16, 0]
            for i in range(1, 6):
                raw[0, :, i] = [80*i, 160, 30, 30, 0, .8]
            if case == "conflict":
                raw[0, :, 6] = [320, 320, 40, 40, 0, .9]
        else:
            raw[0, :, 0] = [400 if case == "disagree" else 320, 320, 62, 62, .4 if case == "weak" else .6, 0]
            if case == "duplicate":
                raw[0, :, 1] = [450, 320, 62, 62, .65, 0]
        return [raw]

    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="input")], run=run)
    monkeypatch.delenv("COCFARM_DISABLE_ONNX", raising=False)
    monkeypatch.setattr(tv, "_get_session", lambda _: session)
    scan = tv.scan_base(img, model_path=model, scout=case != "live")
    assert scan.town_halls == ([(320, 320)] if case == "scout" else [])
    assert len(calls) == (1 if case in ("live", "conflict", "outside") else 2)


def test_ambiguous_cards_require_agreement(monkeypatch):
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
    spell = armybar.Card(15, 105, 10, 120, "spell", 180.)
    pics = {"rage_spell": [frame[:50, :40]]}
    monkeypatch.setattr(roles, "likeness", lambda *args: .76)
    monkeypatch.setattr(card_vision, "corroborates", lambda *args: False)
    assert not roles.identify(frame, [spell], pics)
    monkeypatch.setattr(card_vision, "corroborates", lambda *args: True)
    assert roles.identify(frame, [spell], pics) == {spell: "rage_spell"}
    assert not roles.identify(frame, [spell], {"dragon": pics["rage_spell"]})
    assert not roles.identify(frame, [spell], pics | {"haste_spell": pics["rage_spell"]})
    assert not roles.identify(np.zeros_like(frame), [spell], pics)


def test_card_fit_has_no_external_dependencies():
    rng = np.random.default_rng(900)
    pictures = {name: [rng.integers(0, 255, (58, 66, 3), dtype=np.uint8)] for name in ("rage", "heal")}
    labels, weights, x = train_cards_v4.fit(pictures)
    assert labels == ["heal", "rage"]
    assert weights.shape == (card_vision.FEATURES, 2)
    assert (x[::32] @ weights).argmax(axis=1).tolist() == [0, 1]


def test_crossing_groups_keep_origins(monkeypatch):
    frame = np.zeros((672, 860, 3), np.uint8)
    battle = live_spells.Battle({}, None, frame.copy())
    battle.stamp = 10.
    for x, speed, name in [(280, 120, "dragon"), (320, -120, "balloon")]:
        battle.packs.append(live_spells.Pack((x, 255), [], 0, seen=4, velocity=(speed, 0),
                                            origin=name, friendly=True))
    # Targets are based on new observations, projection alone cannot trigger.
    assert live_spells._project(battle.packs[0], .3, 860)[0] > 300
    groups = [live_spells.Pack((288, 255), [(287, 255), (289, 255)], 0),
              live_spells.Pack((312, 255), [(311, 255), (313, 255)], 0)]
    monkeypatch.setattr(live_spells, "_groups", lambda *_: groups)
    battle.observe(frame, np.ones(frame.shape[:2], np.uint8)*255, 10.3)
    assert [p.origin for p in battle.packs] == ["balloon", "dragon"]
    monkeypatch.setattr(live_spells, "_groups", lambda *_: [])
    battle.observe(frame, np.ones(frame.shape[:2], np.uint8)*255, 10.45)
    assert not battle.packs and battle.choose("rage", 10.3, 860) is None


def test_live_capture_is_opt_in_and_bounded(monkeypatch):
    cfg = Config()
    game = SimpleNamespace(_training_frames={}, screen=np.ones((60, 40, 3), np.uint8), bar_shift=(),
                           _scout_screen=None, unspent_spells_end=1)
    monkeypatch.setattr(attack, "_active_field", lambda _: True)
    attack._sample_training_frame(game, cfg, "held_spell")
    assert not game._training_frames
    cfg.attack.training_capture = True
    for reason in ("live_bar", "held_spell", "unchanged_troops"):
        attack._sample_training_frame(game, cfg, reason)
    game.screen[:] = 0
    assert len(game._training_frames) == 2 and game._training_frames["live_bar"].all()
    attack._finalize_battle_learning(game, cfg, None)
    records = [json.loads(f.read_text()) for f in learner.HARD_EXAMPLES_DIR.rglob("*.json")]
    assert len(records) == 2 and len({r["battle_id"] for r in records}) == 1
    assert all("spells_unused" in r["reasons"] and r["scene"] == "battle" for r in records)


def test_different_views_of_same_attack_stay_together(tmp_path):
    rng = np.random.default_rng(7)
    source = tmp_path / "source"
    source.mkdir()
    for i in range(7):
        path = source / f"{i}.png"
        assert cv2.imwrite(str(path), rng.integers(0, 255, (100, 120, 3), dtype=np.uint8))
        path.with_suffix(".json").write_text(json.dumps({"battle_id": str(max(i, 1))}))
    root = tmp_path / "dataset"
    manifest = prep.build_dataset([source], root, draft_labels=False)
    first, second = [r for r in manifest["items"] if r["battle_id"] == "1"]
    assert first["cluster_id"] == second["cluster_id"] and first["split"] == second["split"]
    first.update(verified=True, needs_review=False, split="train")
    second.update(verified=True, needs_review=False, split="valid", cluster_id="different")
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Battle shared"):
        training_data.snapshot(root, tmp_path / "snapshot", [])


def test_gate_counts_real_localizations_only(tmp_path, monkeypatch):
    frame = tmp_path / "test.png"
    assert cv2.imwrite(str(frame), np.zeros((920, 920, 3), np.uint8))
    frame.with_suffix(".txt").write_text("0 0.5 0.5 0.044 0.044")
    monkeypatch.setattr(tv, "load_policy", lambda _: {"classes": ["townhall"]})
    scan = tv.DefenseScan((_det(460, 460), _det(461, 460)), 3, "test", (920, 920), ("th_duplicate_anomaly",))
    monkeypatch.setattr(tv, "scan_base", lambda *args, **kwargs: scan)
    stats = train_v4.benchmark(None, [frame])
    assert stats["dup_townhall"] == stats["labelled"] == 1
    assert stats["per_class"]["townhall"]["precision"] == .5
    assert stats["per_class"]["townhall"]["recall"] == 1.


def test_runtime_regression_blocks_promotion():
    rows = {k: dict(objects=10, precision=.95, recall=.9) for k in train_v4.CORE_DEFENSES}
    stats = dict(labelled=12, images=12, p95_us=80_000, per_class=rows)
    assert train_v4.runtime_improved(stats, stats)
    assert not train_v4.runtime_improved(stats | {"labelled": 11}, stats)
    assert not train_v4.runtime_improved(stats | {"p95_us": 200_000}, stats)
    for change in ({"precision": .9}, {"recall": .8}, {"objects": 0}):
        candidate = rows | {"ad": rows["ad"] | change}
        assert not train_v4.runtime_improved(stats | {"per_class": candidate}, stats)


def test_missing_published_model_rolls_back_once(tmp_path, monkeypatch):
    from farmbot import model_store

    monkeypatch.setenv("COCFARM_MODELS_DIR", str(tmp_path))
    monkeypatch.delenv("COCFARM_DISABLE_ONNX", raising=False)
    base = tmp_path / tv.MODEL_FILENAME
    base.write_bytes(b"known")
    key = "a" * 32
    base.with_suffix(".active.json").write_text(json.dumps([key]))
    calls = []

    def smoke(path):
        calls.append(path)
        path.read_bytes()

    monkeypatch.setattr(model_store, "smoke", smoke)
    missing = tv.default_model_path()
    img = np.random.default_rng(5).integers(0, 200, (400, 400, 3), dtype=np.uint8)
    assert tv.scan_base(img) is None
    assert tv.default_model_path() == base
    assert calls == [missing, base]


def test_rollback_cannot_revert_a_newer_publication(tmp_path):
    from farmbot import model_store

    base = tmp_path / tv.MODEL_FILENAME
    base.with_suffix(".active.json").write_text(json.dumps(["c"*32, "b"*32]))
    with pytest.raises(ValueError, match="changed"):
        model_store.rollback(base, expected=tmp_path / "previous.onnx")
    assert model_store.active(base).parent.name == "c"*32


def test_shipped_model_can_confirm_compressed_portrait(monkeypatch, tmp_path):
    from pathlib import Path
    from farmbot.vision import TemplateLibrary

    pytest.importorskip("onnxruntime")
    monkeypatch.setenv("COCFARM_MODELS_DIR", str(tmp_path))
    monkeypatch.delenv("COCFARM_DISABLE_ONNX", raising=False)
    known = roles.pictures(TemplateLibrary(Path(__file__).resolve().parents[1] / "templates"))
    portrait = known["freeze_spell"][0]
    card = armybar.Card(14, 105, 10, 120, "spell", 160.)
    frame = np.zeros((140, 130, 3), np.uint8)
    area = armybar.card_art(frame, card, 6)
    h, w = portrait.shape[:2]
    compressed = cv2.resize(cv2.resize(portrait, (32, 29)), (w, h))
    area[6:6+h, 6:6+w] = compressed
    assert card_vision.corroborates(frame, card, "freeze_spell", [portrait])
    assert not card_vision.corroborates(frame, card, "rage_spell", [portrait])
