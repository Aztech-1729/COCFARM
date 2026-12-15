"""Local V5.2 detector. Share sessions, never battle state, across farms."""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import math
import os
import threading
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from farmbot import tactical_vision as tv
from farmbot.coc_caps import cap_detections_with_anomalies
from farmbot.vision52_decode import fuse, predictions, views

log = logging.getLogger(__name__)
ASSETS = Path(__file__).resolve().parent / "assets"
MODEL = ASSETS / "v5_640.onnx"
DETAIL = ASSETS / "detail52.onnx"
CONFIG = ASSETS / "vision52.json"
CPU = "CPUExecutionProvider"
DML = "DmlExecutionProvider"
# Position corresponds to the English name at the same index in vision52.json.
LABELS = (
    "eagle",
    "army_camp",
    "heropad",
    "builder_hut",
    "pet_house",
    "bob_hut",
    "archertower",
    "bombtower",
    "heropad",
    "clancastle",
    "collector",
    "dark_storage",
    "cannon",
    "mortar",
    "dark_barracks",
    "dark_spell_factory",
    "elixir_storage",
    "collector",
    "firespitter",
    "gold_storage",
    "collector",
    "hero_hall",
    "helper_hut",
    "inferno",
    "cannon",
    "barracks",
    "scattershot",
    "laboratory",
    "heropad",
    "airsweeper",
    "ad",
    "wizztower",
    "mortar",
    "monolith",
    "multi_archer_tower",
    "multi_gear_tower",
    "heropad",
    "ricochet_cannon",
    "townhall",
    "blacksmith",
    "archertower",
    "hidden_tesla",
    "heropad",
    "workshop",
    "xbow",
    "spell_factory",
    "spell_tower",
    "super_wizard_tower",
    "revenge_tower",
    "giga_bomb",
    "heropad",
    "lava_launcher",
    "air_bombs",
    "roaster",
    "heropad",
    "heropad",
    "heropad",
    "heropad",
    "cake_a_pult",
    "hot_candle",
)
HERO_ALIAS = {54: 2, 55: 36, 56: 42, 57: 8}
_lock = threading.Lock()
_cache = {}


def selected(legacy):
    mode = os.getenv("COCFARM_TACTICAL_MODEL", "auto").strip().lower()
    if mode == "legacy":
        return False
    if mode != "v52" and (
        os.getenv("COCFARM_MODELS_DIR", "").strip() or legacy.parent != tv.default_model_dir()
    ):
        return False
    return MODEL.is_file() and CONFIG.is_file() and DETAIL.is_file()


def _session(ort, path, provider):
    opts = ort.SessionOptions()
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.intra_op_num_threads = 1 if path == DETAIL else min(4, os.cpu_count() or 1)
    opts.inter_op_num_threads = 1
    providers = [CPU]
    if provider == DML:
        opts.enable_mem_pattern = False
        providers.insert(0, DML)
    return ort.InferenceSession(str(path), sess_options=opts, providers=providers)


class Detector:
    width, height = 640, 480

    def __init__(self, preference):
        import onnxruntime as ort

        ort.disable_telemetry_events()
        self.ort = ort
        self.settings = json.loads(CONFIG.read_text(encoding="utf-8"))
        for path in (MODEL, DETAIL):
            if hashlib.sha256(path.read_bytes()).hexdigest() != self.settings["sha256"][path.name]:
                raise ValueError(f"V5.2 checksum mismatch for {path.name}")
        self.run_lock = threading.Lock()
        self.detail_lock = threading.Lock()
        use_dml = preference != "cpu" and DML in ort.get_available_providers()
        try:
            self.net = _session(ort, MODEL, DML if use_dml else CPU)
        except Exception:
            if not use_dml:
                raise
            log.warning("DirectML initialization failed. Using CPU.", exc_info=True)
            self.net = _session(ort, MODEL, CPU)
        self.provider = self.net.get_providers()[0]
        names = ast.literal_eval(self.net.get_modelmeta().custom_metadata_map["names"])
        if (
            self.net.get_inputs()[0].shape != [1, 3, 480, 640]
            or self.net.get_outputs()[0].shape != [1, 64, 4800]
            or names != dict(enumerate(self.settings["classes"]))
            or len(names) != len(LABELS)
        ):
            raise ValueError("Wrong V5.2 model or class order")
        self.meta = self.settings["details"]
        self.detail = _session(ort, DETAIL, CPU)
        if len(self.meta["labels"]) != 36 or self.detail.get_outputs()[0].shape[-1] != 36:
            raise ValueError("Wrong level classifier")
        log.info("V5.2 detector on %s, level classifier on CPU", self.provider)

    def forward(self, image):
        blob = cv2.dnn.blobFromImage(image, 1 / 255.0, (640, 480), swapRB=True)
        # Release between scout views so another farm can scan a live frame.
        with self.run_lock:
            try:
                out = self.net.run(None, {"images": blob})[0]
            except Exception:
                if self.provider != DML:
                    raise
                log.warning("DirectML scan failed. Retrying on CPU.", exc_info=True)
                self.net = _session(self.ort, MODEL, CPU)
                self.provider = CPU
                out = self.net.run(None, {"images": blob})[0]
            self.provider = self.net.get_providers()[0]
        if out.shape != (1, 64, 4800) or not np.isfinite(out).all():
            raise ValueError("Invalid V5.2 output")
        return out

    def unpack(self, raw):
        return predictions(raw, 0.12, **self.settings["policy"])

    def detect(self, frame, exclude, scout):
        h, w = frame.shape[:2]
        ranked = fuse(list(views(self, frame))) if scout else self.unpack(self.forward(frame))
        cutoff = self.settings["scout" if scout else "live"]
        items = []
        for k, score, coords in ranked:
            if score < cutoff:
                continue
            box = tuple(
                max(0, min(size - 1, round(value * size / limit)))
                for value, size, limit in zip(coords, (w, h, w, h), (640, 480, 640, 480))
            )
            x, y, u, v = box
            pt = ((x + u) // 2, (y + v) // 2)
            if x >= u or y >= v or tv._in_excluded(pt, w, h, exclude):
                continue
            items.append(tv.Detection(LABELS[k], score, box, pt, source_id=k))
        return items

    def levels(self, frame, items):
        patches, refs = [], []
        for i, item in enumerate(items):
            if item.label not in ("ad", "townhall", "th13"):
                continue
            x, y, u, v = item.box
            if min(u - x, v - y) < 9:
                continue
            for gain in (0.94, 1.0, 1.12):
                a, b = (u - x) * (gain - 1) / 2, (v - y) * (gain - 1) / 2
                patch = frame[
                    max(0, round(y - b)) : round(v + b), max(0, round(x - a)) : round(u + a)
                ]
                patches.append(cv2.resize(patch, (32, 32), interpolation=cv2.INTER_AREA))
            refs.append(i)
        if not patches:
            return items
        batch = cv2.dnn.blobFromImages(patches, 1 / 255.0, swapRB=True)
        with self.detail_lock:
            raw = self.detail.run(None, {"images": batch})[0]
        if raw.shape != (len(patches), 36) or not np.isfinite(raw).all():
            raise ValueError("Invalid V5.2 level output")
        for i, p in zip(refs, raw.reshape(-1, 3, 36)):
            k = p.argmax(1)
            j = int(np.bincount(k).argmax())
            label = self.meta["labels"][j]
            expected = "ad" if items[i].label == "ad" else "th"
            # An uncertain AD level is useful evidence of the building family.
            # Reject scenery only when no crop supports AD and most vote against it.
            if expected == "ad" and not any(self.meta["labels"][idx].startswith("ad") for idx in k):
                if np.count_nonzero(k == 0) >= 2 or items[i].confidence < 0.60:
                    items[i] = replace(items[i], detail_rejected=True)
            if (
                label.startswith(expected)
                and np.count_nonzero((k == j) & (p[:, j] >= self.meta["threshold"])) >= 2
            ):
                items[i] = replace(items[i], level=int(label[2:]))
        return items


def _get():
    pref = os.getenv("COCFARM_VISION_PROVIDER", "auto").strip().lower()
    with _lock:
        if pref not in _cache:
            try:
                _cache[pref] = Detector(pref)
            except Exception:
                log.warning("V5.2 unavailable, falling back to legacy detector", exc_info=True)
                _cache[pref] = None
        return _cache[pref]


def _filter(items, scout):
    seen_heroes = set()
    anchors = [
        d for d in items if d.confidence >= 0.60 and not d.detail_rejected and d.label != "heropad"
    ]
    for det in sorted(items, key=lambda d: -d.confidence):
        if det.label == "heropad":
            hero = HERO_ALIAS.get(det.source_id, det.source_id)
            if hero in seen_heroes or (not scout and det.confidence < 0.60):
                continue
            seen_heroes.add(hero)
        if det.detail_rejected:
            continue
        if not scout:
            # Avoid steering a live spell toward a lone scenery match outside the base.
            # Keep low-score calls in clusters, confirmed levels and sparse endgames.
            if det.label == "ad" and not det.level and det.confidence < 0.45 and len(anchors) >= 3:
                x, y, u, b = det.box
                reach = 2 * max(u - x, b - y)
                if not any(math.dist(a.center, det.center) <= reach for a in anchors):
                    continue
            # Trees, rubble and combat effects can look like low-score perimeter buildings.
            if (
                det.label in ("army_camp", "builder_hut", "airsweeper", "elixir_storage")
                and det.confidence < 0.55
            ):
                continue
        yield det


def scan(frame, exclude, scout, prior_level, legacy, auto_download):
    start = time.perf_counter()
    model = _get()
    if model is None:
        return None
    items = model.detect(frame, exclude, scout)
    fallback = False
    if scout and not any(d.label == "townhall" for d in items):
        old = tv.scan_base(frame, exclude, model_path=legacy, auto_download=auto_download)
        if old and len(old.town_halls) == 1 and "th_duplicate_anomaly" not in old.raw_anomalies:
            th = old.of("townhall", "th13")[0]
            if not any(tv._box_iou(th.box, d.box) >= 0.45 for d in items):
                items.append(th)
                fallback = True
    items = model.levels(frame, items)
    halls = [d for d in items if d.label in ("townhall", "th13")]
    level = prior_level or (halls[0].level if len(halls) == 1 else None)
    dets, anomalies = cap_detections_with_anomalies(list(_filter(items, scout)), town_hall=level)
    h, w = frame.shape[:2]
    return tv.DefenseScan(
        dets,
        (time.perf_counter() - start) * 1000,
        "v5_640",
        (w, h),
        anomalies,
        townhall_level=level,
        provider=model.provider,
        views=4 if scout else 1,
        townhall_fallback=fallback,
    )
