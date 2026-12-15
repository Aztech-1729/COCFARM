"""Guard the bundled V5.2 path separately from custom YOLO models."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from farmbot import coc_caps, tactical_plan
from farmbot import tactical_vision as tv
from farmbot import vision52 as v


def item(k, conf=0.9, level=None, x=120):
    return tv.Detection(v.LABELS[k], conf, (x - 10, 90, x + 10, 110), (x, 100), level, k)


@pytest.fixture
def frame():
    return np.random.default_rng(42).integers(0, 255, size=(240, 320, 3), dtype=np.uint8)


@pytest.fixture
def detector(monkeypatch):
    model = NS(provider="test", levels=lambda f, d: d, detect=Mock())
    monkeypatch.setattr(v, "_get", lambda: model)
    monkeypatch.setenv("COCFARM_TACTICAL_MODEL", "v52")
    monkeypatch.delenv("COCFARM_DISABLE_ONNX", raising=False)
    return model


def test_level_and_cap_rules():
    dets = [item(k) for k in (33, 18, 49, 48, 26, 46, 0, 23, 23, 23, 30, 30, 30, 30, 30)]
    kept, tags = coc_caps.cap_detections_with_anomalies(dets, town_hall=11)
    assert [d.label for d in kept] == ["eagle", "inferno", "inferno", "ad", "ad", "ad", "ad"]
    assert "monolith_level_anomaly" in tags and "firespitter_level_anomaly" in tags
    assert coc_caps.max_count_for("monolith", 15) == 1
    assert coc_caps.max_count_for("firespitter", 17) == 2
    assert coc_caps.max_count_for("monolith", None) == 1


def test_no_town_hall_reuse_across_battles(frame, detector):
    detector.detect.side_effect = [
        [item(38, level=11), item(18)],
        [item(38, level=17)],
        [item(18)],
        [item(18)],
    ]
    a = tv.scan_base(frame, scout=True)
    b = tv.scan_base(frame, scout=True)
    assert a.views == 4 and not a.firespitters
    live = tv.scan_live(frame, [], a)
    assert not live.town_halls and not live.firespitters and live.townhall_level == 11
    other = tv.scan_live(frame, [], b)
    assert other.firespitters and other.to_dict()["views"] == 1


@pytest.mark.parametrize(
    "duplicate, overlap, expected",
    [(False, False, True), (True, False, False), (False, True, False)],
)
def test_v3_missing_hall_only(monkeypatch, frame, detector, duplicate, overlap, expected):
    detector.detect.side_effect = [[item(30)], [item(30)]]
    legacy = tv.DefenseScan(
        (item(38, x=120 if overlap else 230), item(18)),
        1,
        "v3",
        (320, 240),
        ("th_duplicate_anomaly",) if duplicate else (),
    )
    old = Mock(return_value=legacy)
    monkeypatch.setattr(tv, "scan_base", old)
    scan = v.scan(frame, [], True, None, v.MODEL, False)
    assert bool(scan.town_halls) == scan.townhall_fallback == expected
    assert len(scan.air_defenses) == 1 and not scan.firespitters
    assert not v.scan(frame, [], False, None, v.MODEL, False).town_halls
    old.assert_called_once_with(frame, [], model_path=v.MODEL, auto_download=False)


def test_existing_hall_never_calls_v3(monkeypatch, frame, detector):
    detector.detect.return_value = [item(38, level=11)]
    monkeypatch.setattr(tv, "scan_base", Mock(side_effect=AssertionError))
    assert v.scan(frame, [], True, None, v.MODEL, False).townhall_level == 11


def test_no_hero_duplicates_and_no_weak_scenery():
    ds = [
        item(55, 0.4),
        item(55, 0.75),
        item(36, 0.61),
        item(1, 0.45),
        item(29, 0.4),
        item(3, 0.41),
    ]
    assert list(v._filter(ds, False)) == [ds[1]]
    assert len(list(v._filter(ds, True))) == 4
    scan = tv.DefenseScan((item(1), item(39), item(3)), 0, "v5_640", (320, 240))
    assert not tactical_plan.rocket_spear_in_range((120, 100), scan)
    assert tactical_plan.reinforcement_route(scan, {"nw": [(100, 100), (100, 90)]}, 0.75)


def test_detail_abstention_does_not_equal_negative(frame):
    m = object.__new__(v.Detector)
    m.meta = {
        "threshold": 0.75,
        "labels": ["other"]
        + ["th" + str(i) for i in range(1, 20)]
        + ["ad" + str(i) for i in range(1, 17)],
    }
    logits = np.zeros((12, 36))
    logits[np.arange(12), [11, 11, 0, 28, 28, 0, 28, 0, 28, 0, 0, 2]] = [
        0.98,
        0.9,
        0.8,
        0.9,
        0.88,
        0.9,
        0.64,
        0.7,
        0.9,
        0.78,
        0.61,
        0.37,
    ]
    m.detail = NS(run=lambda *args: [logits])
    m.detail_lock = v.threading.Lock()
    dets = m.levels(frame, [item(38), item(30), item(30, 0.48), item(30, 0.83)])
    assert [d.level for d in dets] == [11, 9, None, None]
    assert list(v._filter(dets, False)) == dets[:3]


def test_directml_options_and_cpu_retry(monkeypatch, frame):
    ort = NS(SessionOptions=NS, ExecutionMode=NS(ORT_SEQUENTIAL="seq"), InferenceSession=Mock())
    v._session(ort, v.MODEL, v.DML)
    kw = ort.InferenceSession.call_args.kwargs
    assert kw["providers"] == [v.DML, v.CPU]
    assert not kw["sess_options"].enable_mem_pattern and kw["sess_options"].execution_mode == "seq"
    model = object.__new__(v.Detector)
    model.ort, model.provider, model.run_lock = ort, v.DML, v.threading.Lock()
    broken = NS(run=Mock(side_effect=RuntimeError("device lost")))
    model.net = broken
    cpu = NS(run=Mock(return_value=[np.zeros((1, 64, 4800))]), get_providers=lambda: [v.CPU])
    monkeypatch.setattr(v, "_session", lambda *a: cpu)
    model.forward(frame)
    model.forward(frame)
    assert model.provider == v.CPU and broken.run.call_count == 1 and cpu.run.call_count == 2
    cpu.run.return_value = [np.full((1, 64, 4800), np.nan)]
    with pytest.raises(ValueError):
        model.forward(frame)


def test_geometry_views_and_hud(frame):
    m = object.__new__(v.Detector)
    m.settings = {"scout": 0.34, "live": 0.36}
    m.forward = Mock(return_value=None)
    m.unpack = lambda _: [(38, 0.95, [180, 160, 220, 200]), (30, 0.99, [0, 0, 80, 80])]
    dets = m.detect(frame, [[0, 0, 45, 45]], False)
    assert len(dets) == 1 and dets[0].center == (100, 90)
    assert m.forward.call_count == 1
    m.detect(frame, [], True)
    assert m.forward.call_count == 5


def test_cpu_assets_and_selection(monkeypatch, frame, tmp_path):
    pytest.importorskip("onnxruntime")
    monkeypatch.setenv("COCFARM_VISION_PROVIDER", "cpu")
    monkeypatch.delenv("COCFARM_DISABLE_ONNX", raising=False)
    monkeypatch.delenv("COCFARM_TACTICAL_MODEL", raising=False)
    monkeypatch.delenv("COCFARM_MODELS_DIR", raising=False)
    scan = tv.scan_base(frame)
    assert scan.model_name == "v5_640" and scan.provider == v.CPU
    assert len(tv.status_info()["classes"]) == 60
    monkeypatch.setenv("COCFARM_MODELS_DIR", str(tmp_path))
    assert tv.scan_base(frame) is None
    monkeypatch.setenv("COCFARM_TACTICAL_MODEL", "v52")
    assert tv.scan_base(frame).model_name == "v5_640"
    monkeypatch.setenv("COCFARM_DISABLE_ONNX", "1")
    assert tv.scan_base(frame) is None


def test_aligned_scout_veto_cannot_resurrect_structures(frame, detector):
    ads = [item(30, level=9, x=x) for x in (25, 75, 125, 175)]
    weak = item(30, conf=0.41, x=250)
    scout = tv.DefenseScan(tuple(ads), 1, "v5_640", (320, 240), townhall_level=11)
    detector.detect.side_effect = [[*ads[:2], weak], [ads[0], weak], [*ads[:2], weak]]
    live = tv.scan_live(frame, [], scout)
    assert live.of("ad") == ads[:2]
    assert weak in tv.scan_live(frame, [], scout).detections
    partial = tv.DefenseScan(tuple(ads[:3]), 1, "v5_640", (320, 240), townhall_level=11)
    assert weak in tv.scan_live(frame, [], partial).detections


def test_isolated_uncertain_live_ad_is_not_a_spell_anchor():
    cluster = [item(24, x=x) for x in (50, 90, 130)]
    lost = item(30, 0.42, x=280)
    near = item(30, 0.42, x=160)
    confirmed = item(30, 0.42, level=8, x=280)
    assert lost not in list(v._filter([*cluster, lost], False))
    assert near in list(v._filter([*cluster, near], False))
    assert confirmed in list(v._filter([*cluster, confirmed], False))
    assert lost in list(v._filter([lost], False))
    assert lost in list(v._filter([*cluster, lost], True))
