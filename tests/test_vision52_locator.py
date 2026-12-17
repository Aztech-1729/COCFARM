from unittest.mock import Mock

import numpy as np
import pytest

from farmbot import vision52 as v
from farmbot import vision52_locator as loc
from farmbot.tactical_vision import Detection, DefenseScan


def test_assets_and_empty_frame():
    assert loc.load()[0].shape == (9, 8, 8)
    frame = np.zeros((320, 480, 3), np.uint8)
    assert loc.padding(frame) == 0
    for early in (True, False):
        assert loc.locate(frame, early, True) is None


def test_padding_with_negative_hud_coordinates_and_prior(monkeypatch):
    im = np.zeros((480, 480, 3), np.uint8)
    im[90:-90] = 150
    item = Detection("ad", 0.91, (10, 110, 40, 140), (25, 125), source_id=30)
    prior = DefenseScan((item,), 1, "v5_640", (480, 480))

    def check(frame, exclude, scout, level, legacy, auto, context):
        assert frame.shape == (300, 480, 3)
        assert context.image_size == (480, 300)
        assert context.detections[0].center == (25, 35)
        assert exclude == [[10, 0, 90, 30], [-30, 290, 0, 10]]
        return context

    monkeypatch.setattr(v, "_scan", check)
    result = v.scan(im, [[10, 70, 90, 50], [-30, -100, 0, 0]], False, None, None, False, prior)
    assert result.image_size == (480, 480)
    assert result.detections == (item,)
    im[3, 23] = 255
    assert loc.padding(im) == 0


@pytest.mark.parametrize("guard", ["excluded", "overlap", "accepted"])
def test_rescue_checks_existing_items(monkeypatch, guard):
    frame = np.full((480, 640, 3), 120, np.uint8)
    items = [Detection("ad", 0.9, (200, 200, 240, 240), (220, 220))] * 20
    if guard == "overlap":
        items.append(Detection("xbow", 0.8, (20, 20, 60, 60), (40, 40)))
    monkeypatch.setattr(loc, "locate", lambda *_: (19, 0.8, (20, 20, 60, 60)))
    exclude = [[0, 0, 80, 80]] if guard == "excluded" else []
    hall = v._missing_hall(None, frame, items, exclude, True)
    if guard == "accepted":
        assert hall.level == 19 and hall.center == (40, 40)
    else:
        assert hall is None


def test_prior_blocks_rescue(monkeypatch):
    model = object.__new__(v.Detector)
    model.detect = lambda *_: []
    model.levels = lambda *_: []
    model.provider = "mock"
    monkeypatch.setattr(v, "_get", lambda: model)
    rescue = Mock()
    monkeypatch.setattr(v, "_missing_hall", rescue)
    v.scan(np.ones((480, 640, 3), np.uint8), [], False, 11, None, False)
    rescue.assert_not_called()


def test_recovery_is_distinct_from_legacy(monkeypatch):
    model = object.__new__(v.Detector)
    model.detect = lambda *_: []
    model.levels = lambda *_: []
    model.provider = "mock"
    monkeypatch.setattr(v, "_get", lambda: model)
    hall = Detection("townhall", 0.8, (20, 20, 60, 60), (40, 40), level=19, source_id=38)
    monkeypatch.setattr(v, "_missing_hall", lambda *_: hall)
    scan = v.scan(np.ones((480, 640, 3), np.uint8), [], False, None, None, False)
    assert scan.hall_recovered and not scan.townhall_fallback
    assert scan.townhall_level == 19


def test_unknown_tier_rejects_flat_crop():
    assert loc.read_tier(np.zeros((160, 160, 3), np.uint8), (32, 32, 128, 128)) is None
