"""Precision regressions, independent of the ONNX runtime."""

import numpy as np

from farmbot import vision52 as v
from farmbot.tactical_vision import Detection
from farmbot.vision52_decode import fuse
from farmbot.vision52_scenery import scenery_reason


def obj(k, box, score=0.4, level=None):
    x, y, u, b = box
    return Detection(v.LABELS[k], score, box, ((x + u) // 2, (y + b) // 2), level, k)


def test_scout_singletons():
    row = (3, 0.7, [12, 13, 40, 39])
    assert not fuse([[], [row], [], []])
    assert fuse([[row], [], [], []])
    assert fuse([[], [row], [row], []])
    assert fuse([[], [(38, *row[1:])], [], []])
    assert fuse([[], [(30, *row[1:])], [], []])


def test_hall_requires_distinct_aligned_views():
    hall = obj(38, (10, 20, 40, 50))
    row = (38, 0.3, [20, 40, 80, 100])
    assert not v._confirmed_hall(hall, [[row, row], [], [], []], 320, 240)
    assert v._confirmed_hall(hall, [[row], [], [row], []], 320, 240)
    assert not v._confirmed_hall(hall, [[row], [(38, 0.4, [130, 140, 180, 200])]], 320, 240)


def test_grass_is_not_a_building():
    im = np.full((120, 160, 3), (10, 180, 100), np.uint8)
    assert scenery_reason(im, obj(24, (25, 25, 55, 55))) == "vegetation"
    assert scenery_reason(im, obj(24, (25, 25, 55, 55), 0.9)) is None
    assert scenery_reason(im, obj(38, (25, 25, 55, 55), 0.9, 11)) is None


def test_partial_army_camp_in_compact_view_survives():
    im = np.full((600, 800, 3), (0, 0, 220), np.uint8)
    assert scenery_reason(im, obj(1, (392, 586, 421, 598), 0.61)) is None
