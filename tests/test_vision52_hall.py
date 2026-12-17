import json
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from farmbot import vision52 as v
from farmbot.tactical_vision import Detection


def hall(level=None):
    return Detection("townhall", 0.9, (10, 10, 50, 50), (30, 30), level, 38)


def test_fallback_preserves_known_and_ambiguous():
    model = SimpleNamespace(provider="mock", hall_reader=Mock(), detail_lock=Lock())
    for items in [(), (hall(11),), (hall(), hall())]:
        assert v._read_unknown_hall(model, None, items) == (items, None)
    model.hall_reader.forward.assert_not_called()


@pytest.mark.parametrize("votes,expected", [([5,5,5,6,6],5), ([19]*5,19), ([20]*5,None),
                                             ([1,1,2,2,3],None), ([0]*5,None)])
def test_crop_consensus(votes, expected):
    model = SimpleNamespace(provider="mock", hall_reader=Mock(), detail_lock=Lock())
    model.hall_reader.forward.return_value = np.eye(36)[votes]
    frame = np.zeros((64,64,3),np.uint8)
    dets, level = v._read_unknown_hall(model, frame, (hall(),))
    assert level == expected
    assert dets == (hall(expected),)


def test_reader_asset_and_hash():
    config = json.loads(v.CONFIG.read_text())
    reader = v._load_hall_reader(config)
    reader.setInput(np.zeros((5,3,32,32),np.float32))
    scores = reader.forward()
    assert scores.shape == (5,36)
    assert np.allclose(scores.sum(axis=1),1)
    config["sha256"][v.HALL.name] = "wrong"
    assert v._load_hall_reader(config) is None


@pytest.mark.parametrize("prior,expected", [(None, 5), (11, 11)])
def test_final_scan_uses_second_opinion_only_without_prior(monkeypatch, prior, expected):
    model = SimpleNamespace(provider="mock", hall_reader=Mock(), detail_lock=Lock())
    model.hall_reader.forward.return_value = np.eye(36)[[5] * 5]
    model.detect = lambda *_: [hall()]
    model.levels = lambda _, items: items
    monkeypatch.setattr(v, "_get", lambda: model)
    frame = np.full((128, 160, 3), 100, np.uint8)
    scan = v.scan(frame, [], False, prior, None, False)
    assert scan.townhall_level == expected
    assert scan.detections[0].level == (None if prior else 5)
    assert model.hall_reader.forward.call_count == int(prior is None)


def _fake_hall_scores(rows):
    scores = np.zeros((len(rows), 36), dtype=np.float32)
    for idx, (cls_id, val) in enumerate(rows):
        scores[idx, cls_id] = val
        scores[idx, 0] = 1 - val
    return scores


class _FakeHallNet:
    def __init__(self, rows):
        self.rows = rows
        self.calls = 0

    def setInput(self, _):
        pass

    def forward(self):
        self.calls += 1
        return _fake_hall_scores(self.rows)


def test_confirm_hall_level_bands_and_dnn_net_guard(monkeypatch):
    from dataclasses import replace
    import cv2

    frame = np.full((128, 160, 3), 100, np.uint8)
    # Non-cv2.dnn.Net (Mock) is ignored by _confirm_hall_level.
    mock_model = SimpleNamespace(hall_reader=Mock(), detail_lock=Lock())
    dets_mock, lvl_mock = v._confirm_hall_level(mock_model, frame, [replace(hall(), level=6)], 6)
    assert lvl_mock == 6
    assert dets_mock[0].level == 6
    assert mock_model.hall_reader.forward.call_count == 0

    monkeypatch.setattr(cv2.dnn, "Net", _FakeHallNet)
    # Weak band (e.g. TH6): >=4/5 agreement at >=0.80 overrides initial level to TH15.
    weak_net = _FakeHallNet([(15, .875)] * 4 + [(6, .875)])
    m_weak = SimpleNamespace(hall_reader=weak_net, detail_lock=Lock())
    dets_weak, lvl_weak = v._confirm_hall_level(m_weak, frame, [replace(hall(), level=6)], 6)
    assert lvl_weak == 15
    assert dets_weak[0].level == 15
    assert weak_net.calls == 1

    # Strong band (TH12): 4/5 @ ~0.875 is NOT enough (requires 5/5 @ >=0.92).
    strong_low = _FakeHallNet([(15, .875)] * 4 + [(12, .875)])
    m_strong_low = SimpleNamespace(hall_reader=strong_low, detail_lock=Lock())
    dets_sl, lvl_sl = v._confirm_hall_level(m_strong_low, frame, [replace(hall(), level=12)], 12)
    assert lvl_sl == 12
    assert dets_sl[0].level == 12

    # Strong band (TH12): 5/5 @ >=0.92 overrides to TH15.
    strong_high = _FakeHallNet([(15, .98)] * 5)
    m_strong_high = SimpleNamespace(hall_reader=strong_high, detail_lock=Lock())
    dets_sh, lvl_sh = v._confirm_hall_level(m_strong_high, frame, [replace(hall(), level=12)], 12)
    assert lvl_sh == 15
    assert dets_sh[0].level == 15


def test_post_filter_single_hall_and_anomaly_recap(monkeypatch):
    from dataclasses import replace
    import cv2

    monkeypatch.setattr(cv2.dnn, "Net", _FakeHallNet)
    frame = np.full((128, 160, 3), 100, np.uint8)

    # Extra pre-filter duplicate weak TH gets capped to 1 TH -> _read_unknown_hall runs.
    th_main = replace(hall(), confidence=0.92, box=(20, 20, 80, 80))
    th_dup = replace(hall(), confidence=0.45, box=(90, 20, 140, 80))
    m_unknown = SimpleNamespace(
        provider="mock",
        hall_reader=_FakeHallNet([(17, .98)] * 5),
        detail_lock=Lock(),
        detect=lambda *_: [th_main, th_dup],
        levels=lambda _, items: items,
    )
    monkeypatch.setattr(v, "_get", lambda: m_unknown)
    scan_unknown = v.scan(frame, [], False, None, None, False)
    assert len([d for d in scan_unknown.detections if d.label == "townhall"]) == 1
    assert scan_unknown.townhall_level == 17

    # _confirm_hall_level overrides TH15 -> TH11 and re-runs anomaly cap to strip TH15-only monolith.
    th_15 = replace(hall(), level=15, confidence=0.95, box=(20, 20, 80, 80))
    monolith = replace(hall(), label="monolith", level=1, confidence=0.88, box=(90, 20, 140, 80))
    m_recap = SimpleNamespace(
        provider="mock",
        hall_reader=_FakeHallNet([(11, .875)] * 5),
        detail_lock=Lock(),
        detect=lambda *_: [th_15, monolith],
        levels=lambda _, items: items,
    )
    monkeypatch.setattr(v, "_get", lambda: m_recap)
    scan_recap = v.scan(frame, [], False, None, None, False)
    assert scan_recap.townhall_level == 11
    assert all(d.label != "monolith" for d in scan_recap.detections)
    assert any("monolith" in str(a) for a in scan_recap.raw_anomalies)



def test_retained_hall_keeps_level_and_duplicate_warning(monkeypatch):
    from dataclasses import replace

    kept = hall(11)
    extra = replace(hall(15), confidence=.42, box=(80, 10, 120, 50), center=(100, 30))
    monolith = Detection("monolith", .91, (50, 60, 80, 90), (65, 75), source_id=33)
    model = SimpleNamespace(provider="mock", hall_reader=None, detect=lambda *_: [extra, kept, monolith],
                            levels=lambda _, items: items)
    monkeypatch.setattr(v, "_get", lambda: model)
    result = v.scan(np.full((128, 160, 3), 100, np.uint8), [], False, None, None, False)
    assert result.townhall_level == 11
    assert not result.of("monolith")
    assert "th_duplicate_anomaly" in result.raw_anomalies


@pytest.mark.parametrize("prior", [None, 19])
def test_confirmed_hall_level_applies_before_th12_ad_filter(monkeypatch, prior):
    import cv2

    monkeypatch.setattr(cv2.dnn, "Net", _FakeHallNet)
    reader = _FakeHallNet([(19, .96)] * 5)
    ads = [Detection("ad", .94, (x, 80, x + 18, 100), (x + 9, 90), level, 30)
           for x, level in zip(range(10, 150, 30), [10, 10, 10, 10, 14])]
    model = SimpleNamespace(provider="mock", hall_reader=reader, detail_lock=Lock(),
                            detect=lambda *_: [hall(12), *ads], levels=lambda _, items: items)
    monkeypatch.setattr(v, "_get", lambda: model)
    result = v.scan(np.full((128, 160, 3), 100, np.uint8), [], False, prior, None, False)
    assert result.townhall_level == 19
    assert len(result.air_defenses) == 5
    assert reader.calls == int(prior is None)


def test_recap_preserves_raw_hall_duplicate(monkeypatch):
    from dataclasses import replace

    reader = Mock()
    reader.forward.return_value = np.eye(36)[[11] * 5]
    model = SimpleNamespace(provider="mock", hall_reader=reader, detail_lock=Lock(),
                            detect=lambda *_: [hall(), replace(hall(), confidence=.42)],
                            levels=lambda _, items: items)
    monkeypatch.setattr(v, "_get", lambda: model)
    result = v.scan(np.full((128, 160, 3), 100, np.uint8), [], False, None, None, False)
    assert result.townhall_level == 11
    assert "th_duplicate_anomaly" in result.raw_anomalies


@pytest.mark.parametrize(("level", "score", "votes", "expected"), [
    (11, .919, 5, 11), (12, .92, 4, 12), (13, .92, 5, 15),
    (10, .799, 5, 10), (14, .80, 4, 15), (11, 5.5, 5, 11),
])
def test_hall_confidence_boundaries(monkeypatch, level, score, votes, expected):
    import cv2

    monkeypatch.setattr(cv2.dnn, "Net", _FakeHallNet)
    reader = _FakeHallNet([(15, score)] * votes + [(level, .99)] * (5 - votes))
    model = SimpleNamespace(hall_reader=reader, detail_lock=Lock())
    frame = np.full((128, 160, 3), 100, np.uint8)
    result, tier = v._confirm_hall_level(model, frame, (hall(level),), level)
    assert result == (hall(expected),) and tier == expected
