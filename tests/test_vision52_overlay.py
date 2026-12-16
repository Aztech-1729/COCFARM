"""Production overlays must neither hide retained labels nor change the input."""

import itertools
from dataclasses import replace

import numpy as np
import pytest

from farmbot import tactical_vision as tv
from farmbot import vision52 as v
from farmbot.vision52_overlay import building_name, render_buildings
from farmbot.vision52_scenery import scenery_reason


def detection(k, x=45, y=40, level=None):
    return tv.Detection(v.LABELS[k], 0.48, (x - 12, y - 12, x + 12, y + 12), (x, y), level, k)


def test_class_names_and_levels():
    assert building_name(detection(38, level=11)) == "Town Hall L11"
    assert building_name(detection(30, level=9)) == "Air Defense L9"
    assert building_name(detection(30)) == "Air Defense"
    assert building_name(detection(20)) == "Gold Mine"
    assert building_name(detection(10)) == "Dark Elixir Drill"
    assert building_name(detection(17)) == "Elixir Collector"
    assert building_name(replace(detection(38), label="th13", source_id=None)) == "Town Hall"
    assert building_name(detection(1, level=11)) == "Army Camp"


def test_all_classes_visible_without_caption_overlap():
    frame = np.full((672, 860, 3), 30, np.uint8)
    before = frame.copy()
    items = [detection(i, 310 + i % 10 * 25, 245 + i // 10 * 28) for i in range(len(v.LABELS))]
    items.extend([detection(3, 13, 13), detection(3, 845, 658)])
    scan = tv.DefenseScan(tuple(items), 0, "v5_640", (860, 672))
    overlay, rows = render_buildings(frame, scan)
    assert np.array_equal(frame, before)
    assert len(rows) == len(items)
    assert sorted(row["name"] for row in rows) == sorted(building_name(i) for i in items)
    for row in rows:
        l, t, r, b = row["caption"]
        assert 0 <= l < r < overlay.shape[1] and 0 <= t < b < overlay.shape[0]
        assert overlay[t:b, l:r].max() == 255
    for a, b in itertools.combinations(rows, 2):
        l, t, r, u = a["caption"]
        x, y, w, h = b["caption"]
        assert r < x or w < l or u < y or h < t
    with pytest.raises(ValueError):
        render_buildings(frame[:300], scan)


def test_empty_scan():
    frame = np.zeros((120, 160, 3), np.uint8)
    result, rows = render_buildings(frame, tv.DefenseScan((), 0, "v5_640", (160, 120)))
    assert result is not frame and np.array_equal(result, frame) and not rows


@pytest.mark.parametrize(
    "color,k,reason",
    [
        ((35, 153, 84), 3, "grass"),
        ((210, 155, 51), 16, "ice"),
        ((105, 122, 140), 1, "unlit debris"),
        ((124, 134, 153), 55, "flat debris"),
    ],
)
def test_scenery_and_strong_or_verified_exemptions(color, k, reason):
    frame = np.full((80, 90, 3), color, np.uint8)
    assert scenery_reason(frame, detection(k)) == reason
    assert scenery_reason(frame, replace(detection(k), confidence=0.96)) is None
    assert scenery_reason(frame, detection(38)) is None
    assert scenery_reason(frame, detection(30, level=8)) is None


def test_perimeter_is_not_a_rejection_rule():
    frame = np.full((80, 90, 3), (35, 153, 84), np.uint8)
    frame[4:22, 4:22] = (28, 30, 44)
    assert scenery_reason(frame, detection(3, 13, 13)) is None
    frame[4:22, 4:22] = (23, 94, 245)
    assert scenery_reason(frame, detection(1, 13, 13)) is None


def test_filter_precedes_caps_and_preserves_actual_building(monkeypatch):
    from types import SimpleNamespace

    frame = np.full((300, 480, 3), (210, 155, 51), np.uint8)
    items = [detection(38, 200, 110, 11), replace(detection(16, 40, 40), confidence=0.61)]
    for i in range(4):
        x = 90 + 75 * i
        items.append(replace(detection(16, x, 200), confidence=0.58))
        frame[188:213, x - 12 : x + 13] = (169, 50, 187)
    model = SimpleNamespace(detect=lambda *_: items, levels=lambda _, d: d, provider="test")
    monkeypatch.setattr(v, "_get", lambda: model)
    for scout in (True, False):
        scan = v.scan(frame, [], scout, None, None, False)
        assert len(scan.of("elixir_storage")) == 4
        assert items[1] not in scan.detections
        assert scan.townhall_level == 11


@pytest.mark.parametrize("case", ["clear", "weak", "split", "hud", "overlap", "other", "clipped"])
def test_live_hall_recovery(case):
    from unittest.mock import Mock

    m = object.__new__(v.Detector)
    m.settings = {"live": 0.36}
    m.meta = {"labels": ["other"] + [f"th{i}" for i in range(1, 36)], "threshold": 0.75}
    raw = np.zeros((1, 64, 4800), np.float32)
    raw[0, :4, 0] = (2 if case == "clipped" else 320, 240, 40, 40)
    raw[0, 42, 0] = 0.4
    if case == "other":
        raw[0, 11, 0] = 0.6
    m.forward = Mock(return_value=raw)
    m.unpack = Mock(return_value=[(20, 0.7, (300, 220, 340, 260))] if case == "overlap" else [])
    m.detail_lock = v.threading.Lock()
    votes = np.zeros((3, 36))
    votes[:, 12] = 0.96
    if case == "weak":
        votes[2, 12] = 0.89
    if case == "split":
        votes[2, 12] = 0
        votes[2, 11] = 0.99
    m.detail = Mock()
    m.detail.run.return_value = [votes]
    frame = np.zeros((480, 640, 3), np.uint8)
    items = m.detect(frame, [[300, 220, 40, 40]] if case == "hud" else [], False)
    halls = [d for d in items if d.label == "townhall"]
    assert [d.level for d in halls] == ([12] if case == "clear" else [])
    m.levels(frame, items)
    assert m.detail.run.call_count <= 1
    assert m.forward.call_count == 1


@pytest.mark.parametrize("case", ["agreement", "lone", "distant", "weak", "split", "blocked"])
def test_tower_confusion_requires_local_and_crop_consensus(case):
    from unittest.mock import Mock

    m = object.__new__(v.Detector)
    m.settings = {"live": 0.36}
    m.meta = {"labels": ["other"] + [f"th{i}" for i in range(1, 36)], "threshold": 0.75}
    raw = np.zeros((1, 64, 4800), np.float32)
    raw[0, :4, :2] = [[320, 410 if case == "distant" else 321], [240, 240], [28, 27], [38, 38]]
    raw[0, 42, :2] = [0.29, 0 if case == "lone" else 0.25]
    raw[0, 10, :2] = [0.34, 0.31]
    m.forward = Mock(return_value=raw)
    m.unpack = Mock(return_value=[(6, 0.6, (300, 220, 340, 260))] if case == "blocked" else [])
    m.detail_lock = v.threading.Lock()
    votes = np.zeros((3, 36))
    votes[:, 13] = 0.86
    if case == "weak":
        votes[0, 13] = 0.7
    if case == "split":
        votes[2, 13] = 0
        votes[2, 10] = 0.95
    m.detail = Mock()
    m.detail.run.return_value = [votes]
    items = m.detect(np.zeros((480, 640, 3), np.uint8), [], False)
    assert [d.level for d in items if d.label == "townhall"] == (
        [13] if case == "agreement" else []
    )
    assert m.forward.call_count == 1


@pytest.mark.parametrize("level, expected", [(6, 24), (None, 24), (15, 12)])
def test_geared_name_needs_confirmed_tier(level, expected):
    from unittest.mock import Mock

    m = object.__new__(v.Detector)
    m.settings = {"live": 0.36}
    raw = np.zeros((1, 64, 4800), np.float32)
    raw[0, :2, :3] = [[120, 121, 119], [120, 120, 120]]
    raw[0, 16, :3] = [0.6, 0.31, 0.24]
    m.forward = Mock(return_value=raw)
    m.unpack = Mock(return_value=[(38, 0.9, (300, 220, 340, 260)), (24, 0.7, (100, 100, 140, 140))])
    m.levels = lambda _, ds: [replace(ds[0], level=level)]
    items = m.detect(np.zeros((480, 640, 3), np.uint8), [], False)
    assert items[1].source_id == expected
    assert items[1].center == (120, 120) and items[1].label == "cannon"


def test_ice_cliff_needs_all_three_signals():
    frame = np.full((80, 100, 3), (240, 150, 42), np.uint8)
    hall = detection(38, level=12)
    assert scenery_reason(frame, hall) == "ice cliff"
    assert scenery_reason(frame, replace(hall, confidence=0.8)) is None
    frame[30:38, :, :] = 0
    assert scenery_reason(frame, hall) is None


def test_sparse_decode_matches_dense_for_ties_and_empty_frames():
    from farmbot.vision52_decode import predictions

    raw = np.zeros((1, 64, 4800), np.float32)
    assert predictions(raw) == []
    raw[0, :4, 12] = (250, 200, 40, 50)
    raw[0, (7, 42), 12] = 0.88
    assert predictions(raw)[0][0] == 3


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_intersection_matches_dense_decoder(dtype):
    from farmbot.vision52_decode import _intersection

    rng = np.random.default_rng(77)
    a, b = [rng.uniform(-50, 650, (n, 4)).astype(dtype) for n in (175, 700)]
    expected = np.maximum(
        0, np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    ).prod(2)
    np.testing.assert_array_equal(_intersection(a, b), expected)


@pytest.mark.parametrize("score, keep", [(0.29, False), (0.75, True)])
def test_prior_level_only_vetoes_weak_rescue(monkeypatch, score, keep):
    m = object.__new__(v.Detector)
    m.settings = {"live": 0.36}
    m.provider = "test"
    m.detect = lambda *_: [replace(detection(38, level=13), confidence=score)]
    m.levels = lambda _, ds: ds
    monkeypatch.setattr(v, "_get", lambda: m)
    scan = v.scan(np.zeros((100, 100, 3), np.uint8), [], False, 11, None, False)
    assert bool(scan.town_halls) is keep
