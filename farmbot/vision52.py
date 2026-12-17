"""Local V5.2 detector. Share sessions, never battle state, across farms."""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import math
import os
from statistics import median
import threading
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from farmbot import tactical_vision as tv
from farmbot import vision52_locator as locator
from farmbot.coc_caps import cap_detections_with_anomalies, max_count_for
from farmbot.vision52_decode import fuse, predictions, views
from farmbot.vision52_scenery import scenery_reason

log = logging.getLogger(__name__)
ASSETS = Path(__file__).resolve().parent / "assets"
MODEL = ASSETS / "v5_640.onnx"
DETAIL = ASSETS / "detail52.onnx"
HALL = ASSETS / "hall_r6.onnx"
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
    opts.intra_op_num_threads = 1 if path.name in (DETAIL.name, "detail_r8.onnx") else min(4, os.cpu_count() or 1)
    opts.inter_op_num_threads = 1
    providers = [CPU]
    if provider == DML:
        opts.enable_mem_pattern = False
        providers.insert(0, DML)
    return ort.InferenceSession(str(path), sess_options=opts, providers=providers)


class Detector:
    width, height = 640, 480

    def __init__(self, preference, overlay=None):
        import onnxruntime as ort

        ort.disable_telemetry_events()
        self.ort = ort
        self.settings = json.loads(CONFIG.read_text(encoding="utf-8"))
        self.model_path, detail, hall = MODEL, DETAIL, HALL
        if overlay is not None:
            # The caller supplies trusted local exports. Never rewrite bundled assets.
            if (overlay / MODEL.name).is_file():
                self.model_path = overlay / MODEL.name
            if (overlay / "detail_r8.onnx").is_file():
                detail = overlay / "detail_r8.onnx"
            if (overlay / "hall_r8.onnx").is_file():
                hall = overlay / "hall_r8.onnx"
            labels = overlay / "labels.json"
            if labels.is_file() and json.loads(labels.read_text(encoding="utf-8")) != self.settings["details"]["labels"]:
                raise ValueError("R8 crop labels do not match vision52.json")
        self.overrides = [path.name for path in (self.model_path, detail, hall)
                          if path not in (MODEL, DETAIL, HALL)]
        self.digests = {}
        for path in (self.model_path, detail):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if path in (MODEL, DETAIL) and digest != self.settings["sha256"][path.name]:
                raise ValueError(f"V5.2 checksum mismatch for {path.name}")
            self.digests[path.name] = digest
            log.info("Vision %s sha256=%s", path, digest)
        self.run_lock = threading.Lock()
        self.detail_lock = threading.Lock()
        use_dml = preference != "cpu" and DML in ort.get_available_providers()
        try:
            self.net = _session(ort, self.model_path, DML if use_dml else CPU)
        except Exception:
            if not use_dml:
                raise
            log.warning("DirectML initialization failed. Using CPU.", exc_info=True)
            self.net = _session(ort, self.model_path, CPU)
        self.provider = self.net.get_providers()[0]
        names = ast.literal_eval(self.net.get_modelmeta().custom_metadata_map["names"])
        if (
            self.net.get_inputs()[0].shape != [1, 3, 480, 640]
            or self.net.get_outputs()[0].shape != [1, 64, 4800]
            or self.net.get_inputs()[0].name != "images"
            or names != dict(enumerate(self.settings["classes"]))
            or len(names) != len(LABELS)
        ):
            raise ValueError("Wrong V5.2 model or class order")
        self.meta = self.settings["details"]
        self.detail = _session(ort, detail, CPU)
        self.detail_input = self.detail.get_inputs()[0].name
        self.hall_reader = _load_hall_reader(self.settings) if hall == HALL else _overlay_reader(hall)
        if self.hall_reader is not None:
            self.digests[hall.name] = hashlib.sha256(hall.read_bytes()).hexdigest()
        if overlay is not None:
            if self.model_path != MODEL:
                self.forward(np.zeros((480, 640, 3), np.uint8))
            for n in (3, 15):
                probe = np.zeros((n, 3, 32, 32), np.float32)
                _check_scores(self.detail.run(None, {self.detail_input: probe})[0], n)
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
                self.net = _session(self.ort, getattr(self, "model_path", MODEL), CPU)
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
        raw = self.forward(frame)
        first = self.unpack(raw)
        batches = list(views(self, frame, first)) if scout else []
        ranked = fuse(batches) if scout else first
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
        if not any(d.label in ("townhall", "th13") for d in items):
            extra = self._recover_hall(frame, raw, exclude, items)
            if extra is not None and (not scout or _confirmed_hall(extra, batches, w, h)):
                items.append(extra)
        halls = [i for i, d in enumerate(items) if d.label == "townhall"]
        if halls and (
            items[halls[0]].confidence < 0.50
            or any(tv._box_iou(items[halls[0]].box, items[j].box) < 0.1 for j in halls[1:])
        ):
            candidates = [items[i] for i in halls]
            for k, score, coords in ranked:
                if k != 38 or score >= cutoff or score < 0.28:
                    continue
                box = tuple(
                    max(0, min(size - 1, round(c * size / limit)))
                    for c, size, limit in zip(coords, (w, h, w, h), (640, 480, 640, 480))
                )
                x, y, u, b = box
                center = ((x + u) // 2, (y + b) // 2)
                if (
                    min(u - x, b - y) >= 10
                    and not tv._in_excluded(center, w, h, exclude)
                    and not any(tv._box_iou(box, d.box) > 0.35 for d in items)
                ):
                    candidates.append(tv.Detection("townhall", score, box, center, source_id=k))
            if len(candidates) > 1:
                checked = self.levels(frame, candidates)
                if checked[0].level and len(halls) < 4:
                    items[halls[0]] = checked[0]
                    items = [d for i, d in enumerate(items) if i not in halls[1:]]
                    halls = halls[:1]
                else:
                    valid = [
                        d
                        for d in checked
                        if d.level and d.confidence >= 0.7 * checked[0].confidence
                    ]
                    if valid:
                        items[halls[0]] = max(
                            valid,
                            key=lambda d: (
                                d.confidence * (d.box[2] - d.box[0]) * (d.box[3] - d.box[1])
                            ),
                        )
                        items = [d for i, d in enumerate(items) if i not in halls[1:]]
                        halls = halls[:1]
        if len(halls) == 1:
            changes = list(_live_variants(raw, items, w, h))
            changes.extend(_alternatives(raw, items, w, h))
            if changes:
                i = halls[0]
                items[i] = self.levels(frame, [items[i]])[0]
                level = items[i].level
                for idx, variant in changes:
                    if (
                        variant in (12, 13, 40)
                        and (level or 0) < 10
                        and not (
                            variant == 13 and any(d.label in ("inferno", "eagle") for d in items)
                        )
                    ):
                        continue
                    if variant == 15 and (
                        not level or level < 8 or any(d.source_id == 15 for d in items)
                    ):
                        continue
                    if variant == 26 and (
                        not level or level < 16 or sum(d.source_id == 26 for d in items) >= 2
                    ):
                        continue
                    if variant == 3 and (not level or level >= 14):
                        continue
                    if variant == 30 and (
                        level != 6
                        or sum(d.label == "mortar" for d in items) <= 2
                        or sum(d.label == "ad" for d in items) >= 2
                    ):
                        continue
                    if variant == 20 and level and level > 6:
                        continue
                    items[idx] = replace(items[idx], source_id=variant, label=LABELS[variant])
        return items

    def _recover_hall(self, frame, raw, exclude, items):
        """A raw peak can lose support in combat. Require independent crop agreement."""
        k = LABELS.index("townhall")
        scores = raw[0, 4 + k]
        index = int(scores.argmax())
        score = float(scores[index])
        if score < 0.26:
            return None
        winner = int(raw[0, 4:, index].argmax())
        x, y, dx, dy = raw[0, :4, index].tolist()
        confused = winner != k
        if confused:
            # A tower-shaped proposal can clip the sides and bottom of the hall.
            # Require a second strong local vote and a close class contest.
            if (
                LABELS[winner] != "archertower"
                or score < 0.8 * raw[0, 4 + winner, index]
                or not 0.60 * dy <= dx <= 0.85 * dy
                or min(dx, dy) < 12
            ):
                return None
            near = raw[0, :2, scores >= 0.8 * score]
            if (
                np.count_nonzero((abs(near[:, 0] - x) < dx / 4) & (abs(near[:, 1] - y) < dy / 4))
                < 2
            ):
                return None
            dx = dy * 0.90
            y += dy * 0.1
        elif score < self.settings["live"]:
            return None
        h, w = frame.shape[:2]
        left, right = (round((x + sign * dx / 2) * w / 640) for sign in (-1, 1))
        top, bottom = (round((y + sign * dy / 2) * h / 480) for sign in (-1, 1))
        if not (0 <= left < right < w and 0 <= top < bottom < h):
            return None
        box = (left, top, right, bottom)
        pt = ((left + right) // 2, (top + bottom) // 2)
        if tv._in_excluded(pt, w, h, exclude) or any(
            tv._box_iou(box, d.box) >= 0.35 for d in items
        ):
            return None
        candidate = tv.Detection("townhall", score, box, pt, source_id=k)
        verified = self.levels(frame, [candidate], strict=True, tower=confused)[0]
        return verified if verified.level else None

    def levels(self, frame, items, *, strict=False, tower=False):
        patches, refs = [], []
        for i, item in enumerate(items):
            if item.level is not None:
                continue
            # Low-level AD and mortar silhouettes can be confused. Verify weak calls
            # in the same batch so this does not add another detector pass.
            weak_mortar = item.source_id == 32 and item.confidence < 0.70
            if not weak_mortar and item.label not in ("ad", "townhall", "th13"):
                continue
            x, y, u, v = item.box
            if min(u - x, v - y) < 9:
                continue
            for gain in (0.9, 1.0, 1.1) if tower else (0.94, 1.0, 1.12):
                a, b = (u - x) * (gain - 1) / 2, (v - y) * (gain - 1) / 2
                if tower:
                    b = 0
                patch = frame[
                    max(0, round(y - b)) : round(v + b), max(0, round(x - a)) : round(u + a)
                ]
                patches.append(cv2.resize(patch, (32, 32), interpolation=cv2.INTER_AREA))
            refs.append(i)
        if not patches:
            return items
        batch = cv2.dnn.blobFromImages(patches, 1 / 255.0, swapRB=True)
        with self.detail_lock:
            raw = self.detail.run(None, {getattr(self, "detail_input", "images"): batch})[0]
        if raw.shape != (len(patches), 36) or not np.isfinite(raw).all():
            raise ValueError("Invalid V5.2 level output")
        possible_ad = {}
        for i, p in zip(refs, raw.reshape(-1, 3, 36)):
            k = p.argmax(1)
            j = int(np.bincount(k).argmax())
            label = self.meta["labels"][j]
            if items[i].label == "mortar":
                if (
                    label.startswith("ad")
                    and np.count_nonzero((k == j) & (p[:, j] >= self.meta["threshold"])) >= 2
                ):
                    possible_ad[i] = int(label[2:])
                continue
            if strict and not np.all((k == j) & (p[:, j] >= (0.75 if tower else 0.90))):
                continue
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
        return _resolve_mortars(items, possible_ad)


def _confirmed_hall(extra, batches, w, h):
    """A rescued scout hall must also have votes from distinct aligned views."""
    box = tuple(c * scale for c, scale in zip(extra.box, (640 / w, 480 / h) * 2))
    return (
        sum(any(k == 38 and tv._box_iou(box, b) >= 0.35 for k, _, b in batch) for batch in batches)
        >= 2
    )


def _alternatives(raw, items, w, h):
    # Reuse scores from unsuppressed cells within the detected object.
    for i, d in enumerate(items):
        if d.source_id == 1 and not any(a.source_id == 15 for a in items) and d.confidence < 0.8:
            alt = 15
        elif d.source_id == 37 and d.confidence < 0.5 and sum(a.source_id == 37 for a in items) > 2:
            alt = 26
        elif d.confidence >= 0.5:
            continue
        else:
            alt = {5: 3, 24: 20, 32: 30}.get(d.source_id)
        if alt is None:
            continue
        x, y, u, b = d.box
        cells = raw[0, :, raw[0, 4 + alt] >= 0.2]
        near = (abs(cells[:, 0] * w / 640 - d.center[0]) < 0.36 * (u - x)) & (
            abs(cells[:, 1] * h / 480 - d.center[1]) < 0.36 * (b - y)
        )
        if near.sum() >= (2 if alt == 15 else 4) and cells[near, 4 + alt].max() >= (
            0.39 if alt == 15 else 0.4
        ):
            yield i, alt


def _live_variants(raw, items, w, h):
    """Retain tactical roles and positions while resolving geared building names."""
    for common, variant in ((24, 12), (32, 13), (6, 40)):
        if not any(d.source_id == common for d in items) or any(
            d.source_id == variant for d in items
        ):
            continue
        # Only infer weak geared variants in a complete battery.
        if variant in (13, 40) and sum(d.source_id == common for d in items) < (
            4 if variant == 13 else 8
        ):
            continue
        votes = raw[0, variant + 4]
        if votes.max() < 0.27:
            continue
        cells = raw[0, :, votes >= 0.15]
        candidates = []
        for i, d in enumerate(items):
            if d.source_id != common:
                continue
            x, y, u, b = d.box
            near = (abs(cells[:, 0] * w / 640 - d.center[0]) <= 0.35 * (u - x)) & (
                abs(cells[:, 1] * h / 480 - d.center[1]) <= 0.35 * (b - y)
            )
            threshold = {12: 0.45, 13: 0.26, 40: 0.35}[variant]
            if np.count_nonzero(near) >= 2 and cells[near, variant + 4].max() >= threshold:
                candidates.append(i)
        if len(candidates) > 1 and variant in (13, 40):
            candidates = [
                i for i in candidates if items[i].confidence < (0.8 if variant == 13 else 0.6)
            ]
        if len(candidates) == 1:
            yield candidates[0], variant


def _resolve_mortars(items, possible_ad):
    """A crop vote cannot displace a real AD or override a plausible mortar count."""
    halls = [d for d in items if d.label in ("townhall", "th13")]
    th = halls[0].level if len(halls) == 1 else None
    if not possible_ad or not th or not 4 <= th <= 8:
        return items
    ads = [d for d in items if d.label == "ad" and not d.detail_rejected]
    spare = max_count_for("ad", th) - len(ads)
    surplus = sum(d.label == "mortar" for d in items) - max_count_for("mortar", th)
    for i in sorted(possible_ad, key=lambda i: items[i].confidence):
        if min(spare, surplus) <= 0:
            break
        level = possible_ad[i]
        if level > th - 2 or not any(d.level == level for d in ads):
            continue
        items[i] = replace(items[i], label="ad", source_id=30, level=level)
        spare -= 1
        surplus -= 1
    return items


def _check_scores(scores, n):
    if (scores.shape != (n, 36) or not np.isfinite(scores).all()
            or scores.min() < 0 or scores.max() > 1
            or not np.allclose(scores.sum(axis=1), 1., atol=.01)):
        raise ValueError("Expected 36 probabilities in the vision52.json level order")


def _overlay_reader(path):
    data = path.read_bytes()
    log.info("Vision %s sha256=%s", path, hashlib.sha256(data).hexdigest())
    reader = cv2.dnn.readNetFromONNX(np.frombuffer(data, dtype=np.uint8))
    reader.setInput(np.zeros((5, 3, 32, 32), np.float32))
    _check_scores(reader.forward(), 5)
    return reader


def _load_detector(pref):
    directory = Path(os.getenv("COCFARM_R8_DIR") or ASSETS / "r8")
    if any((directory / name).is_file() for name in (MODEL.name, "detail_r8.onnx", "hall_r8.onnx")):
        try:
            upgraded = Detector(pref, directory)
            log.info("Using local vision overrides from %s", directory)
            return upgraded
        except Exception:
            log.warning("Incompatible vision override. Restoring bundled models.", exc_info=True)
    return Detector(pref)


def _get():
    pref = os.getenv("COCFARM_VISION_PROVIDER", "auto").strip().lower()
    with _lock:
        if pref not in _cache:
            try:
                _cache[pref] = _load_detector(pref)
            except Exception:
                log.warning("V5.2 unavailable, falling back to legacy detector", exc_info=True)
                _cache[pref] = None
        return _cache[pref]


def _filter(items, scout, level=None):
    seen_heroes = set()
    anchors = [
        d for d in items if d.confidence >= 0.60 and not d.detail_rejected and d.label != "heropad"
    ]
    if level is None:
        halls = [d.level for d in items if d.label == "townhall"]
        level = halls[0] if len(halls) == 1 else None
    ads = [d for d in items if d.label == "ad" and not d.detail_rejected]
    if level == 12 and len(ads) == 5:
        # A complete consistent set outweighs a lone implausible level.
        items = [
            d
            for d in items
            if not (
                d.label == "ad"
                and d.level
                and d.level > level - 2
                and sum(a.level == level - 2 for a in ads) == 4
            )
        ]
    for det in sorted(items, key=lambda d: -d.confidence):
        if (
            det.label == "inferno"
            and det.confidence < 0.6
            and any(
                other.label == det.label
                and other.confidence > 0.75
                and tv._box_iou(other.box, det.box) > 0.25
                for other in items
            )
        ):
            continue
        if (
            det.source_id == 15
            and det.confidence < 0.5
            and any(d.source_id == 15 and d.confidence > 0.65 for d in items)
        ):
            continue
        if (
            det.label == "workshop"
            and det.confidence < 0.5
            and any(d.label == "workshop" and d.confidence >= 0.7 for d in items)
        ):
            continue
        if (
            det.source_id == 20
            and det.confidence < 0.55
            and sum(d.source_id == 20 and d.confidence >= 0.6 for d in items) >= 7
        ):
            continue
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


# Median scale and center residuals on the 4:3 layout training split.
# Use partial correction to limit the effect of a different annotation style.
_COMPACT = {
    30: (1.04, 1.04, 0.0, 0.01),  # Air Defense
    20: (1.018, 1.034, 0.017, 0.010),  # Gold Mine
    41: (0.974, 1.089, 0.0, -0.033),  # Hidden Tesla
    29: (0.90, 0.90, 0, 0),
    10: (1.0, 0.95, -0.08, 0),
    23: (1.0, 1.20, 0, 0.10),
    43: (1.58, 1.65, 0.17, -0.05),  # Workshop
}


def _refine_boxes(dets, w, h):
    """Correct footprint bias without changing targeting points or classifier crops."""
    wide = w >= 1.85 * h
    # Wide-screen collector and storage sizing comes from the COD training split only.
    # Identical-level air defenses share a sprite size within one view.
    groups = {}
    for d in dets:
        if d.label == "ad" and d.level:
            x, y, u, b = d.box
            groups.setdefault(d.level, []).append((u - x, b - y))
    refined = []
    for d in dets:
        x, y, u, b = d.box
        dx, dy = u - x, b - y
        # Wide and square exports tend to omit the footprint around gold
        # buildings. Compact village views use separate calibration below.
        if d.source_id in (19, 20) and (wide or w <= 1.1 * h):
            dw, dh = (dx * 1.19, dy * 1.22) if d.source_id == 19 else (dx * 1.12, dy * 1.12)
        elif not wide:
            if not 1.2 * h <= w <= 1.5 * h or d.source_id not in _COMPACT:
                refined.append(d)
                continue
            if d.source_id == 23 and dy < 1.5 * dx:
                refined.append(d)
                continue
            sx, sy, ox, oy = _COMPACT[d.source_id]
            cx = (x + u) / 2 + 0.75 * ox * dx
            cy = (y + b) / 2 + 0.75 * oy * dy
            rx, ry = dx * (1 + 0.75 * (sx - 1)) / 2, dy * (1 + 0.75 * (sy - 1)) / 2
            box = (
                max(0, round(cx - rx)),
                max(0, round(cy - ry)),
                min(w - 1, round(cx + rx)),
                min(h - 1, round(cy + ry)),
            )
            refined.append(replace(d, box=box))
            continue
        elif d.source_id == 1:
            dw, dh = dx * 0.82, dy * 0.84
        elif d.source_id == 21:
            dw, dh = dx * 0.95, dy * 0.98
        elif d.source_id == 17:
            dw, dh = dx * 1.18, dy * 1.12
        elif d.source_id == 16:
            dw, dh = dx * 1.19, dy * 1.14
        elif d.label == "ad" and len(groups.get(d.level, ())) >= 3:
            widths, heights = zip(*groups[d.level])
            dw, dh = (dx + median(widths)) / 2, (dy + median(heights)) / 2
            if d.level in (7, 8):
                dw, dh = dw * 0.91, dh * 0.91
            elif d.level == 10 and w >= 1600:
                dw, dh = dw * 1.06, dh * 1.06
        else:
            refined.append(d)
            continue
        left, top = round((x + u - dw) / 2), round((y + b - dh) / 2)
        box = (max(0, left), max(0, top), min(w - 1, left + round(dw)), min(h - 1, top + round(dh)))
        refined.append(replace(d, box=box))
    return tuple(refined)


_STATIC = frozenset(
    {
        "ad",
        "airsweeper",
        "xbow",
        "monolith",
        "inferno",
        "scattershot",
        "firespitter",
        "eagle",
        "spell_tower",
        "townhall",
        "bombtower",
        "mortar",
        "archertower",
        "cannon",
        "wizztower",
        "clancastle",
    }
)


def _supported_live(items, prior, size, level):
    """Reject weak, new positions only when the scout accounts for every slot.

    Verify registration with distinct structures. A panned or sparse frame, unknown
    level or missing scout provides no veto. Neither a scout box nor its score is
    ever returned as a live detection. Hidden and newly revealed traps are exempt.
    """
    if (
        not level
        or not isinstance(prior, tv.DefenseScan)
        or prior.model_name != "v5_640"
        or prior.image_size != size
        or prior.townhall_level != level
    ):
        return items
    known = {}
    for d in prior.detections:
        if d.label in _STATIC and (d.confidence >= 0.55 or d.level):
            known.setdefault(d.label, []).append(d)
    matched = {}
    for d in items:
        if d.confidence < 0.65 or d.label not in known:
            continue
        anchor = next(
            (
                a
                for a in known[d.label]
                if a.center not in matched and tv._box_iou(d.box, a.box) > 0.5
            ),
            None,
        )
        if anchor is None:
            continue
        if any(
            math.dist(d.center, c) >= 0.10 * size[0]
            and math.dist(anchor.center, p) >= 0.10 * size[0]
            for p, c in matched.items()
        ):
            break
        matched[anchor.center] = d.center
    else:
        return items
    complete = {k: group for k, group in known.items() if len(group) == max_count_for(k, level)}
    return [
        d
        for d in items
        if d.label not in complete
        or d.confidence >= 0.60
        or d.level
        or any(tv._box_iou(d.box, a.box) >= 0.2 for a in complete[d.label])
    ]


def _load_hall_reader(settings):
    """Optional CPU reader. Keep the detail classifier usable if the hall reader is unavailable."""
    try:
        data = HALL.read_bytes()
        if hashlib.sha256(data).hexdigest() != settings["sha256"].get(HALL.name):
            raise ValueError("unexpected hall reader checksum")
        return cv2.dnn.readNetFromONNX(np.frombuffer(data, dtype=np.uint8))
    except (OSError, ValueError, cv2.error):
        log.warning("Town Hall reader unavailable, retaining detail classifier levels", exc_info=True)
        return None


_VERIFY_STRONG_BAND = frozenset({11, 12, 13})


def _score_hall_crops(model, frame, dets, *, allow_known: bool):
    reader = getattr(model, "hall_reader", None)
    indices = [i for i, d in enumerate(dets) if d.label in ("townhall", "th13")]
    if reader is None or len(indices) != 1:
        return None, None
    idx = indices[0]
    hall = dets[idx]
    if hall.source_id != 38 or (not allow_known and hall.level is not None):
        return None, None
    x, y, u, v = hall.box
    h, w = frame.shape[:2]
    if min(u - x, v - y) < 10 or x < 0 or y < 0 or u > w or v > h:
        return None, None
    patches = []
    for gain in (0.88, 0.94, 1.0, 1.06, 1.12):
        dx, dy = (u - x) * (gain - 1) / 2, (v - y) * (gain - 1) / 2
        crop = frame[max(0, round(y - dy)):round(v + dy), max(0, round(x - dx)):round(u + dx)]
        patches.append(cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA))
    batch = cv2.dnn.blobFromImages(patches, 1 / 255.0, swapRB=True)
    with model.detail_lock:
        try:
            reader.setInput(batch)
            scores = reader.forward().copy()
        except cv2.error:
            log.warning("Disabling Town Hall reader after inference error", exc_info=True)
            model.hall_reader = None
            return None, None
    try:
        _check_scores(scores, 5)
    except ValueError:
        return None, None
    return idx, scores


def _read_unknown_hall(model, frame, dets):
    """Read only an accepted, unresolved hall. Never add or move a building."""
    idx, scores = _score_hall_crops(model, frame, dets, allow_known=False)
    if idx is None:
        return dets, None
    votes = (scores >= 0.75).sum(axis=0)
    level = int(votes.argmax())
    if not 1 <= level <= 19 or votes[level] < 3:
        return dets, None
    updated = list(dets)
    updated[idx] = replace(dets[idx], level=level)
    return tuple(updated), level


def _confirm_hall_level(model, frame, dets, level):
    """Confirm or override detail52 TH reads when hall_r8 has strong consensus."""
    if level is None or not isinstance(getattr(model, "hall_reader", None), cv2.dnn.Net):
        return dets, level
    idx, scores = _score_hall_crops(model, frame, dets, allow_known=True)
    if idx is None:
        return dets, level
    min_prob, min_votes = (0.92, 5) if level in _VERIFY_STRONG_BAND else (0.80, 4)
    votes = (scores >= min_prob).sum(axis=0)
    cand = int(votes.argmax())
    if 1 <= cand <= 19 and cand != level and votes[cand] >= min_votes:
        updated = list(dets)
        updated[idx] = replace(dets[idx], level=cand)
        return tuple(updated), cand
    return dets, level


def _shift(d, offset):
    x, y, u, v = d.box
    return replace(
        d, box=(x, y + offset, u, v + offset), center=(d.center[0], d.center[1] + offset)
    )


def _crop_exclusions(exclude, w, h, pad):
    rects = []
    for x, y, width, height in exclude:
        top = h + y if y < 0 else y
        bottom = h + height if height <= 0 else top + height
        lo = max(top, pad)
        hi = min(bottom, h - pad)
        if hi > lo:
            rects.append([x, lo - pad, width, hi - lo])
    return rects


def _missing_hall(model, frame, items, exclude, scout):
    early = len(items) < 12
    if not early and len(items) < 20:
        return None
    proposal = locator.locate(frame, early, scout)
    if proposal is None:
        return None
    level, similarity, box = proposal
    h, w = frame.shape[:2]
    x, y, u, b = box
    point = ((x + u) // 2, (y + b) // 2)
    if tv._in_excluded(point, w, h, exclude):
        return None
    if any(tv._box_iou(box, d.box) >= 0.5 for d in items):
        return None
    hall = tv.Detection("townhall", similarity, box, point, source_id=38)
    if early:
        _, check = _read_unknown_hall(model, frame, (hall,))
        if check != 1:
            return None
    return replace(hall, level=level)


def scan(frame, exclude, scout, prior_level, legacy, auto_download, prior_scout=None):
    start = time.perf_counter()
    pad = locator.padding(frame)
    if not pad:
        return _scan(frame, exclude, scout, prior_level, legacy, auto_download, prior_scout)
    h, w = frame.shape[:2]
    cropped = frame[pad:-pad]
    if isinstance(prior_scout, tv.DefenseScan) and prior_scout.image_size == (w, h):
        prior_scout = replace(
            prior_scout,
            image_size=(w, h - 2 * pad),
            detections=tuple(_shift(d, -pad) for d in prior_scout.detections),
        )
    else:
        prior_scout = None
    result = _scan(
        cropped,
        _crop_exclusions(exclude, w, h, pad),
        scout,
        prior_level,
        legacy,
        auto_download,
        prior_scout,
    )
    if result is None:
        return None
    return replace(
        result,
        image_size=(w, h),
        detections=tuple(_shift(d, pad) for d in result.detections),
        elapsed_ms=(time.perf_counter() - start) * 1000,
    )


def _scan(frame, exclude, scout, prior_level, legacy, auto_download, prior_scout=None):
    start = time.perf_counter()
    model = _get()
    if model is None:
        return None
    items = model.detect(frame, exclude, scout)
    fallback = False
    if scout and not any(d.label in ("townhall", "th13") for d in items):
        old = tv.scan_base(frame, exclude, model_path=legacy, auto_download=auto_download)
        if old and len(old.town_halls) == 1 and "th_duplicate_anomaly" not in old.raw_anomalies:
            th = old.of("townhall", "th13")[0]
            if not any(tv._box_iou(th.box, d.box) >= 0.45 for d in items):
                items.append(th)
                fallback = True
    if not scout and prior_level and isinstance(model, Detector):
        # Only a below-cutoff rescue needs this veto. A normal detection may
        # already have its level from the geared variant check.
        items = [
            d
            for d in items
            if not (
                d.label == "townhall"
                and d.confidence < model.settings["live"]
                and d.level
                and d.level != prior_level
            )
        ]
    items = model.levels(frame, items)
    items = [item for item in items if scenery_reason(frame, item) is None]
    # Pick the same hall as the shared quota (stable, highest score first).
    # Resolve its level before the TH12 filter can discard an Air Defense.
    # Retain all candidates for the raw duplicate diagnostics.
    hall = max((d for d in items if d.label in ("townhall", "th13") and not d.detail_rejected),
               key=lambda d: d.confidence, default=None)
    level = prior_level
    if hall is not None and level is None:
        level = hall.level
        if not fallback:
            if level is None:
                resolved, level = _read_unknown_hall(model, frame, (hall,))
            else:
                resolved, level = _confirm_hall_level(model, frame, (hall,), level)
            if resolved[0] is not hall:
                items = [resolved[0] if d is hall else d for d in items]
                hall = resolved[0]

    h, w = frame.shape[:2]
    filtered = list(_filter(items, scout, level))
    if not scout:
        filtered = _supported_live(filtered, prior_scout, (w, h), level)
    dets, anomalies = cap_detections_with_anomalies(filtered, town_hall=level)
    recovered = False
    if level is None and not fallback:
        if hall is not None and hall.source_id == 38 and len(dets) < 55:
            level = locator.read_tier(frame, hall.box)
            if level is not None:
                filtered = [replace(d, level=level) if d is hall else d for d in filtered]
        elif hall is None and prior_scout is None and isinstance(model, Detector):
            extra = _missing_hall(model, frame, dets, exclude, scout)
            if extra is not None:
                filtered.append(extra)
                level = extra.level
                recovered = True
        if level is not None:
            # A late locator result can restore buildings cut by the unknown quota.
            dets, anomalies = cap_detections_with_anomalies(filtered, town_hall=level)
    return tv.DefenseScan(
        _refine_boxes(dets, w, h),
        (time.perf_counter() - start) * 1000,
        "v5_640",
        (w, h),
        anomalies,
        townhall_level=level,
        provider=model.provider,
        views=4 if scout else 1,
        townhall_fallback=fallback,
        hall_recovered=recovered,
    )
