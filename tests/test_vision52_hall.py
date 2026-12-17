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
