"""Local ONNX object-detection scanner for Clash of Clans enemy bases.

Runs bundled V5.2 or legacy ``models/coc_defenses.onnx`` purely through ``onnxruntime`` + OpenCV +
NumPy (zero PyTorch or cloud dependency at runtime). Automatically locates
local cached weights or optionally fetches the exported weights published to
``azttech/cocfarm-tactical-onnx`` on Hugging Face Hub when absent.
"""

from __future__ import annotations

import hashlib
import tempfile
import urllib.parse
import json
import logging
import os
import threading
import time
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from farmbot.geometry import Point

log = logging.getLogger(__name__)

MODEL_FILENAME = "coc_defenses.onnx"
META_FILENAME = "coc_defenses.json"
HF_REPO = "azttech/cocfarm-tactical-onnx"
HF_MODEL_URL = f"https://huggingface.co/{HF_REPO}/resolve/main/{MODEL_FILENAME}"
HF_META_URL = f"https://huggingface.co/{HF_REPO}/resolve/main/{META_FILENAME}"

CLASSES: tuple[str, ...] = (
    "ad",
    "airsweeper",
    "bombtower",
    "canon",
    "clancastle",
    "eagle",
    "inferno",
    "kingpad",
    "mortar",
    "queenpad",
    "rcpad",
    "scattershot",
    "th13",
    "wardenpad",
    "wizztower",
    "xbow",
)

CORE_PRIORITY: dict[str, float] = {
    "eagle": 5.0,
    "monolith": 4.9,
    "townhall": 4.7,
    "th13": 4.5,
    "firespitter": 4.4,
    "inferno": 4.2,
    "scattershot": 4.2,
    "ad": 3.8,
    "spell_tower": 3.4,
    "xbow": 2.4,
    "clancastle": 2.2,
    "airsweeper": 2.0,
    "wizztower": 1.6,
    "bombtower": 1.2,
    "archertower": 1.0,
    "mortar": 0.9,
    "cannon": 0.7,
    "canon": 0.7,
    "heropad": 0.6,
    "kingpad": 0.6,
    "queenpad": 0.6,
    "wardenpad": 0.6,
    "rcpad": 0.6,
    "giga_bomb": 2.2,
}

DEFAULT_INPUT_SIZE = 640
DEFAULT_CONF = 0.35
DEFAULT_IOU = 0.45

_session_lock = threading.Lock()
_infer_lock = threading.Lock()
_sessions: dict[str, Any] = {}
_ort_broken = False
_download_attempted = False
_download_lock = threading.Lock()
_download_worker: threading.Thread | None = None


@dataclass(frozen=True)
class Detection:
    """One detected building or defense on an enemy village screenshot."""

    label: str
    confidence: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2
    center: Point
    level: int | None = None
    source_id: int | None = None
    detail_rejected: bool = False


@dataclass(frozen=True)
class DefenseScan:
    """Structured tactical perception of a scouted enemy base."""

    detections: tuple[Detection, ...]
    elapsed_ms: float
    model_name: str
    image_size: tuple[int, int]  # (width, height)
    raw_anomalies: tuple[str, ...] = ()
    townhall_level: int | None = None
    provider: str = ""
    views: int = 1
    townhall_fallback: bool = False

    def of(self, *labels: str) -> list[Detection]:
        """All detections whose label matches one of ``labels``, highest confidence first."""
        wanted = set(labels)
        return sorted((d for d in self.detections if d.label in wanted), key=lambda d: -d.confidence)

    def points(self, *labels: str) -> list[Point]:
        """Center points for detections matching ``labels``, highest confidence first."""
        return [d.center for d in self.of(*labels)]

    @property
    def air_defenses(self) -> list[Point]:
        return self.points("ad")

    @property
    def air_sweepers(self) -> list[Point]:
        return self.points("airsweeper")

    @property
    def infernos(self) -> list[Point]:
        return self.points("inferno")

    @property
    def eagles(self) -> list[Point]:
        return self.points("eagle")

    @property
    def scattershots(self) -> list[Point]:
        return self.points("scattershot")

    @property
    def town_halls(self) -> list[Point]:
        return self.points("townhall", "th13")

    @property
    def monoliths(self) -> list[Point]:
        return self.points("monolith")

    @property
    def firespitters(self) -> list[Point]:
        return self.points("firespitter")

    @property
    def loot_storages(self) -> list[Point]:
        return self.points("gold_storage", "elixir_storage", "dark_storage")

    @property
    def loot_collectors(self) -> list[Point]:
        return self.points("collector")

    @property
    def xbows(self) -> list[Point]:
        return self.points("xbow")

    @property
    def clan_castles(self) -> list[Point]:
        return self.points("clancastle")

    @property
    def wizztowers(self) -> list[Point]:
        return self.points("wizztower")

    @property
    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for d in self.detections:
            out[d.label] = out.get(d.label, 0) + 1
        return out

    def to_dict(self) -> dict[str, Any]:
        """Compact JSON-safe summary for API inspection and telemetry."""
        return {
            "model": self.model_name,
            "townhall_level": self.townhall_level,
            "provider": self.provider,
            "views": self.views,
            "townhall_fallback": self.townhall_fallback,
            "anomalies": list(self.raw_anomalies),
            "elapsed_ms": round(self.elapsed_ms, 1),
            "total": len(self.detections),
            "counts": self.counts,
            "air_defenses": [list(p) for p in self.air_defenses],
            "infernos": [list(p) for p in self.infernos],
            "eagles": [list(p) for p in self.eagles],
            "scattershots": [list(p) for p in self.scattershots],
            "monoliths": [list(p) for p in self.monoliths],
            "firespitters": [list(p) for p in self.firespitters],
            "sweepers": [list(p) for p in self.air_sweepers],
            "clan_castles": [list(p) for p in self.clan_castles],
            "town_halls": [list(p) for p in self.town_halls],
            "loot_storages": [list(p) for p in self.loot_storages],
        }


def default_model_dir() -> Path:
    """Directory holding locally cached ONNX tactical models."""
    override = os.environ.get("COCFARM_MODELS_DIR", "").strip()
    if override:
        return Path(override)
    return Path(__file__).resolve().parent.parent / "models"


def default_model_path() -> Path:
    """Default path to ``coc_defenses.onnx``."""
    from farmbot.model_store import active
    return active(default_model_dir() / MODEL_FILENAME)


def is_model_ready(model_path: Path | None = None) -> bool:
    """True when ``onnxruntime`` is importable and the ONNX file exists locally."""
    from farmbot import vision52

    path = model_path or default_model_path()
    if model_path is None and vision52.selected(path):
        path = vision52.MODEL
    elif _ort_broken:
        return False
    if not path.is_file():
        return False
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def status_info(model_path: Path | None = None) -> dict[str, Any]:
    """Read-only availability & provenance metadata for GUI and local API."""
    path = model_path or default_model_path()
    try:
        import onnxruntime as ort

        ort_ver = getattr(ort, "__version__", "unknown")
        providers = ort.get_available_providers()
    except ImportError:
        ort_ver = None
        providers = []
    meta: dict[str, Any] = {}
    from farmbot import vision52

    bundled = model_path is None and vision52.selected(path)
    if bundled:
        path = vision52.MODEL
    meta_path = vision52.CONFIG if bundled else path.with_suffix(".json")
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    return {
        "onnxruntime": ort_ver,
        "providers": providers,
        "model_path": str(path),
        "model_present": path.is_file(),
        "model_size_mb": round(path.stat().st_size / 1e6, 2) if path.is_file() else 0.0,
        "ready": bool(ort_ver and path.is_file()),
        "hf_repo": None if bundled else HF_REPO,
        "classes": meta.get("classes") or list(CLASSES),
        "architecture": "V5.2" if bundled else meta.get("architecture", "yolo11s"),
    }


_PINS = {
    HF_MODEL_URL: ("a4d7e263133aff1ef68b42d373ba75fef420ec6906c6a973ce2b332774c918f3", 64 << 20),
    HF_META_URL: ("6aa5a7778c42285a7f5ccb66742b11208bc662298f689da190dfb3c89e46a566", 1 << 20),
}


class _HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme != "https":
            raise ValueError("Model download requires HTTPS")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download(url: str, target: Path, timeout: float) -> None:
    expected, limit = _PINS[url]
    if urllib.parse.urlsplit(url).scheme != "https":
        raise ValueError("Model download requires HTTPS")
    digest = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": "COCFARM-ONNX/1.0"})
    opener = urllib.request.build_opener(_HTTPSRedirect())
    with opener.open(request, timeout=timeout) as response, target.open("xb") as out:
        while chunk := response.read(65536):
            if out.tell() + len(chunk) > limit:
                raise ValueError("Model asset too large")
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != expected:
        raise ValueError("Model asset checksum mismatch")


def ensure_model(model_path: Path | None = None, timeout: float = 45.0) -> Path | None:
    """Install the pinned original pair only when the model is absent."""
    global _download_attempted
    path = model_path or default_model_path()
    if path.is_file():
        return path
    with _download_lock:
        if path.is_file():
            return path
        if _download_attempted or path != default_model_dir() / MODEL_FILENAME:
            return None
        _download_attempted = True
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as folder:
                staged = Path(folder) / path.name
                policy = staged.with_suffix(".json")
                _download(HF_MODEL_URL, staged, timeout)
                _download(HF_META_URL, policy, timeout)
                meta = path.with_suffix(".json")
                if meta.exists() and meta.read_bytes() != policy.read_bytes():
                    raise ValueError("Existing custom policy requires its own matching model")
                policy.replace(meta)
                staged.replace(path)
            return path
        except (OSError, ValueError) as exc:
            log.warning("Tactical model installation failed: %s", exc)
            return None


def _request_model(path: Path) -> None:
    """Start one background installation without waiting for HTTP on a battle tick."""
    global _download_worker
    if path != default_model_dir() / MODEL_FILENAME:
        return
    with _session_lock:
        if _download_attempted or (_download_worker and _download_worker.is_alive()):
            return
        log.info("Downloading the defense model in the background. Freeze waits for a live scan.")
        _download_worker = threading.Thread(
            target=ensure_model, args=(path,), name="defense-model-install", daemon=True,
        )
        _download_worker.start()


def _get_session(model_path: Path) -> Any | None:
    """Thread-safe singleton loader for an ``onnxruntime.InferenceSession``."""
    global _ort_broken
    if _ort_broken:
        return None
    key = str(model_path.resolve())
    with _session_lock:
        if key in _sessions:
            return _sessions[key]
        try:
            import onnxruntime as ort
        except ImportError:
            _ort_broken = True
            return None
        try:
            ort.disable_telemetry_events()
            opts = ort.SessionOptions()
            threads = max(1, min(4, (os.cpu_count() or 4) // 2))
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            avail = set(ort.get_available_providers())
            if "DmlExecutionProvider" in avail:
                opts.enable_mem_pattern = False
            providers = [
                p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in avail
            ] or ["CPUExecutionProvider"]
            try:
                sess = ort.InferenceSession(key, sess_options=opts, providers=providers)
            except Exception:
                # Low-memory / fragmented-heap / DirectML fallback.
                low_opts = ort.SessionOptions()
                low_opts.intra_op_num_threads = 2
                low_opts.inter_op_num_threads = 1
                low_opts.enable_cpu_mem_arena = False
                low_opts.enable_mem_pattern = False
                sess = ort.InferenceSession(key, sess_options=low_opts, providers=["CPUExecutionProvider"])
            # Live readers retain their own session reference until inference completes.
            if len(_sessions) >= 2:
                _sessions.pop(next(iter(_sessions)))
            _sessions[key] = sess
            return sess
        except Exception as exc:
            log.warning("Tactical ONNX model failed to load (%s): %s", model_path, exc)
            return None


def _letterbox(image: np.ndarray, size: int = DEFAULT_INPUT_SIZE) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad ``image`` cleanly into ``size x size`` preserving aspect ratio."""
    h, w = image.shape[:2]
    scale = min(size / max(h, 1), size / max(w, 1))
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    dw, dh = (size - nw) / 2.0, (size - nh) / 2.0
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    padded = cv2.copyMakeBorder(
        resized, max(0, top), max(0, bottom), max(0, left), max(0, right),
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    if padded.shape[0] != size or padded.shape[1] != size:
        padded = cv2.resize(padded, (size, size), interpolation=cv2.INTER_LINEAR)
    return padded, scale, (dw, dh)


def _in_excluded(point: Point, width: int, height: int, exclude: list[list[int]]) -> bool:
    """True when ``point`` lies inside an excluded HUD rectangle."""
    px, py = point
    for rx, ry, rw, rh in exclude:
        x1 = width + rx if rx < 0 else rx
        y1 = height + ry if ry < 0 else ry
        x2 = (width + rw) if rw <= 0 else (x1 + rw)
        y2 = (height + rh) if rh <= 0 else (y1 + rh)
        if x1 <= px <= x2 and y1 <= py <= y2:
            return True
    return False


DEFAULT_CROSS_IOU = 0.55
_policy_cache: dict[str, tuple[int, dict[str, Any]]] = {}


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1)


def decode_yolo11_output(
    raw: np.ndarray,
    img_w: int,
    img_h: int,
    scale: float,
    pad: tuple[float, float],
    *,
    conf: float = DEFAULT_CONF,
    iou: float = DEFAULT_IOU,
    cross_iou: float | None = DEFAULT_CROSS_IOU,
    class_conf: dict[str, float] | None = None,
    classes: tuple[str, ...] = CLASSES,
    exclude: list[list[int]] = (),
    apply_caps: bool = True,
) -> tuple[Detection, ...]:
    """Decode raw YOLO11 `(1, 4+C, N)` or `(4+C, N)` ONNX tensor into ``Detection``s."""
    arr = np.asarray(raw)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] < 5:
        return ()
    preds = arr.T if arr.shape[0] <= 4 + len(classes) else arr
    cls_scores = preds[:, 4:]
    max_scores = cls_scores.max(axis=1)
    min_conf = min([conf, *(float(v) for v in class_conf.values())]) if class_conf else conf
    keep = max_scores >= min_conf
    if not np.any(keep):
        return ()
    preds = preds[keep]
    scores = max_scores[keep]
    cls_ids = cls_scores[keep].argmax(axis=1)

    dw, dh = pad
    inv_scale = 1.0 / max(scale, 1e-6)
    cx = preds[:, 0]
    cy = preds[:, 1]
    bw = preds[:, 2] * inv_scale
    bh = preds[:, 3] * inv_scale
    x1 = (cx - preds[:, 2] * 0.5 - dw) * inv_scale
    y1 = (cy - preds[:, 3] * 0.5 - dh) * inv_scale

    detections: list[Detection] = []
    # Class-wise NMS first using calibrated per-class thresholds.
    for cls_idx in np.unique(cls_ids):
        cid = int(cls_idx)
        if cid < 0 or cid >= len(classes):
            continue
        label = classes[cid]
        c_conf = float(class_conf.get(label, conf)) if class_conf else conf
        mask = cls_ids == cid
        c_boxes = [
            [float(a), float(b), float(c), float(d)]
            for a, b, c, d in zip(x1[mask], y1[mask], bw[mask], bh[mask])
        ]
        c_scores = [float(s) for s in scores[mask]]
        kept = cv2.dnn.NMSBoxes(c_boxes, c_scores, c_conf, iou)
        indices = kept.flatten().tolist() if len(kept) else []
        c_x1, c_y1, c_bw, c_bh = x1[mask], y1[mask], bw[mask], bh[mask]
        c_sc = scores[mask]
        for idx in indices:
            bx1 = max(0, min(img_w - 1, round(float(c_x1[idx]))))
            by1 = max(0, min(img_h - 1, round(float(c_y1[idx]))))
            bx2 = max(bx1 + 1, min(img_w, round(float(c_x1[idx] + c_bw[idx]))))
            by2 = max(by1 + 1, min(img_h, round(float(c_y1[idx] + c_bh[idx]))))
            center = ((bx1 + bx2) // 2, (by1 + by2) // 2)
            # Ignore outer HUD bar / top loot panels if specified
            if center[1] < round(0.06 * img_h) or center[1] > round(0.84 * img_h):
                continue
            if exclude and _in_excluded(center, img_w, img_h, exclude):
                continue
            detections.append(Detection(label, float(c_sc[idx]), (bx1, by1, bx2, by2), center))
    detections.sort(key=lambda d: -d.confidence)
    if cross_iou is not None and 0.0 < cross_iou < 1.0 and len(detections) > 1:
        suppressed: list[Detection] = []
        for det in detections:
            if all(_box_iou(det.box, kept_det.box) < cross_iou for kept_det in suppressed):
                suppressed.append(det)
        detections = suppressed
    if not apply_caps:
        return tuple(detections)
    from farmbot.coc_caps import cap_detections

    return cap_detections(detections)


def load_policy(model_path: Path | str | None = None) -> dict[str, Any]:
    """Load model thresholds, cross-class NMS IoU, role weights, and spell tile radii from ``<model>.json``."""
    base = Path(model_path) if model_path is not None else default_model_path()
    resolved = base.with_suffix(".json")
    defaults: dict[str, Any] = {
        "classes": CLASSES,
        "input_size": DEFAULT_INPUT_SIZE,
        "default_conf": DEFAULT_CONF,
        "default_iou": DEFAULT_IOU,
        "cross_iou": DEFAULT_CROSS_IOU,
        "class_conf": {},
        "role_weights": {},
        "spell_tiles": {},
    }
    if not resolved.is_file():
        return defaults
    try:
        mtime = resolved.stat().st_mtime_ns
        key = str(resolved.resolve())
    except OSError:
        return defaults
    with _session_lock:
        cached = _policy_cache.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
    try:
        meta = json.loads(resolved.read_text(encoding="utf-8"))
        cls = meta.get("classes")
        policy = {
            "classes": tuple(cls) if isinstance(cls, list) and all(isinstance(c, str) for c in cls) else CLASSES,
            "input_size": int(meta.get("input_size") or DEFAULT_INPUT_SIZE),
            "default_conf": float(meta.get("default_conf") or DEFAULT_CONF),
            "default_iou": float(meta.get("default_iou") or DEFAULT_IOU),
            "cross_iou": float(meta.get("cross_iou") or DEFAULT_CROSS_IOU),
            "class_conf": {str(k): float(v) for k, v in (meta.get("class_conf") or {}).items()},
            "role_weights": {
                str(rk): {str(k): float(v) for k, v in rv.items()}
                for rk, rv in (meta.get("role_weights") or {}).items()
                if isinstance(rv, dict)
            },
            "spell_tiles": {str(k): float(v) for k, v in (meta.get("spell_tiles") or {}).items()},
        }
        with _session_lock:
            if len(_policy_cache) >= 8:
                _policy_cache.pop(next(iter(_policy_cache)))
            _policy_cache[key] = (mtime, policy)
        return policy
    except Exception:
        return defaults


def role_weights(role: str, model_path: Path | None = None) -> dict[str, float]:
    """Return calibrated class weights for a tactical role (empty dict when absent in JSON)."""
    return load_policy(model_path).get("role_weights", {}).get(role, {})


def spell_tiles(role: str, model_path: Path | None = None) -> float | None:
    """Return calibrated splash radius in CoC tiles for ``role`` when present in model JSON."""
    return load_policy(model_path).get("spell_tiles", {}).get(role)


def _loaded_classes(model_path: Path) -> tuple[str, ...]:
    """Load class names from adjacent ``<model>.json`` when present, else default ``CLASSES``."""
    return load_policy(model_path)["classes"]


def _check_generation(path):
    """Revert a broken active generation only if a CPU smoke test confirms it."""
    from farmbot import model_store

    base = default_model_dir() / MODEL_FILENAME
    if path.parent.parent != base.parent / "generations":
        return
    try:
        if model_store.active(base) != path:
            return
        try:
            model_store.smoke(path)
        except Exception:
            previous = model_store.rollback(base, expected=path)
            log.warning("Rejected broken defense model %s. Restored %s", path, previous)
    except Exception as exc:
        log.warning("Could not restore previous defense model: %s", exc)


def visible_regions(exclude):
    """The optional boost buttons block taps, but do not hide the ground in combat.

    Keep the actual HUD and all custom rectangles. Tap checks always use the
    original configuration, including this conservative button reservation.
    """
    return [r for r in exclude if tuple(r) != (300, -260, 470, 70)]


def _scout_townhall(screen, weak, existing, exclude, path):
    """Require a second, independently thresholded view at the same location."""
    h, w = screen.shape[:2]
    x, y = round(.18 * w), round(.18 * h)
    if not any(x < d.center[0] < w-x and y < d.center[1] < h-y for d in weak):
        return None
    zoom = scan_base(screen[y:h-y, x:w-x], model_path=path)
    if not zoom or len(zoom.town_halls) != 1 or "th_duplicate_anomaly" in zoom.raw_anomalies:
        return None
    det = zoom.of("townhall", "th13")[0]
    a, b, c, d = det.box
    box = (a+x, b+y, c+x, d+y)
    pt = (det.center[0]+x, det.center[1]+y)
    if (_in_excluded(pt, w, h, exclude) or not any(_box_iou(box, t.box) >= .5 for t in weak)
            or any(_box_iou(box, t.box) >= .45 for t in existing)):
        return None
    return Detection(det.label, det.confidence, box, pt)


def scan_base(
    screen: np.ndarray | None,
    exclude: list[list[int]] = (),
    *,
    conf: float | None = None,
    iou: float | None = None,
    cross_iou: float | None = None,
    model_path: Path | None = None,
    auto_download: bool = False,
    scout: bool = False,
    prior_level: int | None = None,
) -> DefenseScan | None:
    """Detect Clash of Clans defenses & core buildings on ``screen`` via local ONNX.

    Returns ``None`` if ``onnxruntime`` or the model file is unavailable, or if
    ``screen`` is empty. With auto_download, missing weights install in the background for later scans.
    """
    if screen is None or getattr(screen, "size", 0) == 0 or screen.ndim != 3:
        return None
    if os.environ.get("COCFARM_DISABLE_ONNX", "").strip() in ("1", "true", "yes"):
        return None
    h, w = screen.shape[:2]
    # Skip expensive inference on tiny synthetic/blank frames in unit tests
    if h < 200 or w < 200 or float(np.std(screen[::16, ::16])) < 2.0:
        return None
    path = model_path or default_model_path()
    if model_path is None and conf is None and iou is None and cross_iou is None:
        from farmbot import vision52

        if vision52.selected(path):
            try:
                result = vision52.scan(screen, exclude, scout, prior_level, path, auto_download)
                if result is not None:
                    return result
            except Exception:
                log.warning("V5.2 frame failed, trying legacy detector", exc_info=True)
    if not path.is_file():
        _check_generation(path)
        if auto_download:
            _request_model(path)
        return None
    sess = _get_session(path)
    if sess is None:
        if not _ort_broken:
            _check_generation(path)
        return None

    policy = load_policy(path)
    eff_conf = float(policy["default_conf"]) if conf is None else float(conf)
    eff_iou = float(policy["default_iou"]) if iou is None else float(iou)
    eff_ciou = float(policy["cross_iou"]) if cross_iou is None else float(cross_iou)
    eff_cls_conf = policy["class_conf"] if (conf is None and policy.get("class_conf")) else None
    inp_size = int(policy.get("input_size") or DEFAULT_INPUT_SIZE)

    padded, scale, pad = _letterbox(screen, inp_size)
    blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
    blob = np.transpose(blob, (2, 0, 1))[None, ...]

    t0 = time.perf_counter()
    inp_name = sess.get_inputs()[0].name
    try:
        with _infer_lock:  # DirectML/CUDA singleton sessions aren't thread-safe across farms
            raw = sess.run(None, {inp_name: blob})[0]
    except Exception as exc:
        # A transient provider failure during a fight must not abort result handling.
        log.warning("Defense scan unavailable on this frame: %s", exc)
        return None
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if (raw.ndim not in (2, 3) or (raw.ndim == 3 and raw.shape[0] != 1)
            or 4 + len(policy["classes"]) not in raw.shape[-2:] or not raw.size
            or not np.isfinite(raw).all()):
        log.warning("Invalid model outputs for %s", path)
        _check_generation(path)
        return None
    raw_dets = decode_yolo11_output(
        raw,
        w,
        h,
        scale,
        pad,
        conf=eff_conf,
        iou=eff_iou,
        cross_iou=eff_ciou,
        class_conf=eff_cls_conf,
        classes=policy["classes"],
        exclude=list(exclude),
        apply_caps=False,
    )
    from farmbot.coc_caps import cap_detections_with_anomalies

    # Only the pre-deployment scout gets a second pass. No crop inference
    # in the time-critical spell loop, no lower threshold for live targeting.
    if (scout and conf is None and len(raw_dets) >= 5
            and not any(d.label in ("townhall", "th13") for d in raw_dets)):
        low = decode_yolo11_output(raw, w, h, scale, pad, conf=.15, iou=eff_iou,
                                   cross_iou=eff_ciou, classes=policy["classes"],
                                   exclude=list(exclude), apply_caps=False)
        weak = [d for d in low if d.label in ("townhall", "th13")]
        if len(weak) == 1:
            extra = _scout_townhall(screen, weak, raw_dets, exclude, path)
            if extra:
                raw_dets = (*raw_dets, extra)
            elapsed_ms = (time.perf_counter() - t0) * 1000.
    dets, raw_anomalies = cap_detections_with_anomalies(raw_dets, town_hall=prior_level)
    return DefenseScan(
        detections=dets,
        elapsed_ms=elapsed_ms,
        model_name=path.stem,
        image_size=(w, h),
        raw_anomalies=raw_anomalies,
        townhall_level=prior_level,
        provider=sess.get_providers()[0] if hasattr(sess, "get_providers") else "",
    )


def scan_live(screen, exclude, scout):
    """Keep only fresh boxes. A complete, aligned scout can disprove a weak new AD."""
    level = getattr(scout, "townhall_level", None)
    if level is None:
        return scan_base(screen, exclude)
    live = scan_base(screen, exclude, prior_level=level)
    if not live or live.model_name != "v5_640" or live.image_size != scout.image_size:
        return live
    from farmbot.coc_caps import max_count_for

    known = scout.of("ad")
    if len(known) < 2 or len(known) != max_count_for("ad", level):
        return live
    # Require two independent same-position anchors. Pan/zoom invalidates the veto.
    confirmed = [d for d in live.of("ad") if d.level is not None]
    if sum(any(_box_iou(d.box, a.box) > .45 for d in confirmed) for a in known) < 2:
        return live
    kept = tuple(d for d in live.detections if d.label != "ad" or d.level is not None
                 or d.confidence >= .60 or any(_box_iou(d.box, a.box) >= .2 for a in known))
    return replace(live, detections=kept)
