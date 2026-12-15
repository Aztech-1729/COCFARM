"""Optional second opinion for an ambiguous, counted army-bar portrait."""
from __future__ import annotations

from functools import lru_cache
import json
import logging
import os
from pathlib import Path

import cv2
import numpy as np

from farmbot import armybar, tactical_vision

FILENAME = "coc_cards_v4.onnx"
SIZE = (12, 10)
FEATURES = SIZE[0] * SIZE[1] * 3
log = logging.getLogger(__name__)


def features(art):
    small = cv2.resize(art, SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
    small -= small.mean(axis=(0, 1))
    return small.ravel() / max(float(small.std()), 8.)


@lru_cache(maxsize=1)
def _load(path, mtime):
    try:
        import onnxruntime as ort

        ort.disable_telemetry_events()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        labels = json.loads(session.get_modelmeta().custom_metadata_map["cards"])
        if (not isinstance(labels, list) or len(labels) < 2 or len(set(labels)) != len(labels)
                or session.get_inputs()[0].shape != [1, FEATURES] or session.get_outputs()[0].shape != [1, len(labels)]):
            raise ValueError("Unexpected card model")
        return session, labels
    except Exception as exc:
        log.warning("Card classifier unavailable: %s", exc)
        return None


def corroborates(screen, card, name, pictures):
    """Reject unknowns unless a separate classifier agrees with the best template."""
    path = tactical_vision.default_model_dir() / FILENAME
    if not path.is_file():
        path = Path(__file__).parent / "assets" / FILENAME
    if not path.is_file() or os.environ.get("COCFARM_DISABLE_ONNX", "").strip() in ("1", "true", "yes"):
        return False
    try:
        pair = _load(path, path.stat().st_mtime_ns)
        if pair is None:
            return False
        session, labels = pair
        area = armybar.card_art(screen, card, armybar.ART_SLACK)
        best = None
        for picture in pictures:
            h, w = picture.shape[:2]
            if h > area.shape[0] or w > area.shape[1]:
                continue
            _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(area, picture, cv2.TM_CCOEFF_NORMED))
            if best is None or score > best[0]:
                best = score, area[y:y+h, x:x+w]
        if best is None:
            return False
        votes = session.run(None, {"features": features(best[1])[None]})[0][0]
        second, winner = np.argsort(votes)[-2:]
        return (np.isfinite(votes).all() and labels[winner] == name and votes[winner] >= .65
                and votes[winner] - votes[second] >= .40)
    except Exception as exc:
        log.debug("Skipping card confirmation: %s", exc)
        return False
