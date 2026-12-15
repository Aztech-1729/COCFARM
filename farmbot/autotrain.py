"""Gated continuous-improvement pipeline for Clash of Clans tactical vision models.

Tracks balanced real-world captures (hard anomalies + clean 2-3 star positives), verifies
readiness against ``verified: true`` village-split labels (never blindly retraining on
unverified pseudo-labels or overfitting static datasets), launches local GPU / Colab-style
``scripts/train_v4.py`` jobs asynchronously under a single-flight lock, archives rollback
backups before atomic promotion, and exposes live status through ``/api/v1/autotrain``.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from farmbot import learner, model_store, tactical_vision, training_data

if TYPE_CHECKING:
    from farmbot.tactical_vision import DefenseScan

log = logging.getLogger(__name__)

POSITIVE_EXAMPLES_DIR = Path("screens/positive_examples")
MAX_POSITIVE_EXAMPLES = 120
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = ROOT / "datasets/coc_v4_local"
STATE_FILE = Path("autotrain_state.json")
DEFAULT_MIN_VERIFIED_NEW = 40
MAX_HISTORY = 40

_STATE_LOCK = threading.Lock()
_RUN_LOCK = threading.Lock()
_ACTIVE_THREAD: threading.Thread | None = None
_ACTIVE_JOB: dict[str, Any] | None = None
_CUDA_CACHE: tuple[str, float, bool] | None = None


def _count_pngs(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.rglob("*.png"))


def maybe_capture_positive_example(
    screen: np.ndarray | None,
    scan: DefenseScan | None,
    *,
    stars: int,
    damage: int | None = None,
    out_dir: Path | None = None,
    limit: int = MAX_POSITIVE_EXAMPLES,
    battle_id: str | None = None,
) -> Path | None:
    """Capture a bounded positive screenshot + detections JSON for clean 2-3 star raids."""
    if screen is None or getattr(screen, "size", 0) == 0 or scan is None or not scan.detections:
        return None
    target_dir = out_dir or POSITIVE_EXAMPLES_DIR
    try:
        payload = {
            "kind": "positive",
            "battle_id": battle_id,
            "scene": "scout",
            "stars": stars,
            "damage": damage,
            "detections": scan.to_dict(),
        }
        return learner.save_example(target_dir, screen, payload, limit)
    except Exception as exc:
        log.debug("Positive-example capture skipped: %s", exc)
        return None


def _load_state() -> dict[str, Any]:
    with _STATE_LOCK:
        if not STATE_FILE.is_file():
            return {"version": 1, "last_promoted_verified": 0, "history": []}
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("history"), list):
                return data
        except Exception:
            pass
        return {"version": 1, "last_promoted_verified": 0, "history": []}


def _save_state(state: dict[str, Any]) -> None:
    with _STATE_LOCK:
        try:
            STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = STATE_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            tmp.replace(STATE_FILE)
        except Exception as exc:
            log.debug("Could not persist autotrain state: %s", exc)


def _record_event(event: dict[str, Any]) -> None:
    ids = event.pop("ids", [])
    state = _load_state()
    hist = list(state.get("history", []))
    hist.append({"time": datetime.now().isoformat(timespec="seconds"), **event})
    state["history"] = hist[-MAX_HISTORY:]
    if event.get("verified_total") is not None and event.get("status") == "promoted":
        state["promoted_ids"] = sorted(set(state.get("promoted_ids", [])) | set(ids))
        state["last_promoted_verified"] = int(event["verified_total"])
    _save_state(state)


def find_train_python() -> str | None:
    """Locate a Python interpreter capable of running PyTorch + Ultralytics training."""
    env_py = os.environ.get("FARM_TRAIN_PYTHON", "").strip()
    if env_py:
        return str(Path(env_py).resolve()) if os.path.isfile(env_py) else None
    # Search only this project for an isolated training environment.
    candidates = [
        ROOT / ".venv-train" / "Scripts" / "python.exe",
        ROOT / ".venv-train" / "bin" / "python",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def _probe_cuda(python_exe: str | None, *, fresh=False) -> bool:
    global _CUDA_CACHE
    if not python_exe:
        return False
    now = time.monotonic()
    if not fresh and _CUDA_CACHE is not None and _CUDA_CACHE[0] == python_exe and now - _CUDA_CACHE[1] < 300.0:
        return _CUDA_CACHE[2]
    ok = False
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        out = subprocess.check_output(
            [python_exe, "-c", "import torch; print('1' if torch.cuda.is_available() else '0')"],
            stderr=subprocess.DEVNULL,
            timeout=10,
            creationflags=flags,
        )
        ok = out.strip() == b"1"
    except (OSError, subprocess.SubprocessError):
        ok = False
    _CUDA_CACHE = (python_exe, now, ok)
    return ok


def _manifest(dataset_dir):
    try:
        data = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
        items = data["items"]
        checked = [i for i in items if training_data.reviewed(i)]
        return ({i["cluster_id"] for i in checked}, {i["split"] for i in checked},
                len(items) - len(checked), int(data["village_clusters"]))
    except (OSError, ValueError, TypeError, KeyError):
        return set(), set(), 0, 0


def _base() -> Path:
    return tactical_vision.default_model_dir() / tactical_vision.MODEL_FILENAME


def promote_onnx_atomic(cand_onnx: Path, cand_meta: dict, *, model_onnx: Path | None = None,
                        expected: Path | None = None) -> Path:
    return model_store.promote(model_onnx or _base(), cand_onnx, cand_meta, expected)


def rollback_model(*, model_onnx: Path | None = None) -> dict[str, Any]:
    with _RUN_LOCK:
        if _ACTIVE_THREAD and _ACTIVE_THREAD.is_alive():
            return {"ok": False, "error": "Training in progress"}
        try:
            previous = model_store.rollback(model_onnx or _base())
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        _record_event({"status": "rolled_back", "archive": str(previous)})
        return {"ok": True, "restored": str(previous)}


_STATUS_LOCK = threading.Lock()
_STATUS: dict[str, Any] = {}
_REFRESHING = False


def _refresh_status():
    global _REFRESHING, _STATUS
    try:
        info = readiness()
        with _STATUS_LOCK:
            _STATUS = {**info, "checked_at": time.time()}
    finally:
        with _STATUS_LOCK:
            _REFRESHING = False


def cached_readiness():
    global _REFRESHING
    with _STATUS_LOCK:
        if not _REFRESHING and time.time() - _STATUS.get("checked_at", 0) > 30:
            _REFRESHING = True
            threading.Thread(target=_refresh_status, daemon=True).start()
        return {**_STATUS, "refreshing": _REFRESHING}


def readiness(
    *,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    min_verified_new: int = DEFAULT_MIN_VERIFIED_NEW,
) -> dict[str, Any]:
    """Inspect whether enough newly verified village data and GPU tooling exist to retrain."""
    state = _load_state()
    hard_n = learner.count_hard_examples()
    pos_n = _count_pngs(POSITIVE_EXAMPLES_DIR)
    ids, splits, unreviewed, clusters = _manifest(dataset_dir)
    verified = len(ids)
    complete = splits == {"train", "valid"} and (ROOT / "scripts/train_v4.py").is_file()
    complete = complete and all((dataset_dir / f).is_file() for f in ("data.yaml", "classes.txt"))
    last_ver = int(state.get("last_promoted_verified", 0))
    verified_new = len(ids - set(state.get("promoted_ids", [])))
    train_py = find_train_python()
    cuda_ok = _probe_cuda(train_py)
    running = bool(_ACTIVE_THREAD and _ACTIVE_THREAD.is_alive())
    ready = bool(not running and complete and train_py and cuda_ok and verified_new >= min_verified_new)
    return {
        "hard_examples": hard_n,
        "positive_examples": pos_n,
        "dataset_dir": str(dataset_dir),
        "verified_bases": verified,
        "unreviewed_bases": unreviewed,
        "village_clusters": clusters,
        "last_promoted_verified": last_ver,
        "verified_new": verified_new,
        "min_verified_new": min_verified_new,
        "train_python": train_py,
        "cuda_ready": cuda_ok,
        "running": running,
        "ready_to_train": ready,
        "complete": complete,
        "active_job": dict(_ACTIVE_JOB) if _ACTIVE_JOB else None,
        "archives": model_store.archives(_base()),
        "history": list(state.get("history", [])[-15:]),
    }


def _run_job(
    train_py: str,
    dataset_dir: Path,
    *,
    imgsz: int,
    epochs: int,
    batch: int,
    promote: bool,
    verified_total: int,
) -> None:
    global _ACTIVE_JOB
    script = ROOT / "scripts/train_v4.py"
    data_yaml = dataset_dir / "data.yaml"
    run_name = f"auto_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    cmd = [
        train_py,
        str(script),
        "--data",
        str(data_yaml.resolve()),
        "--imgsz",
        str(imgsz),
        "--epochs",
        str(epochs),
        "--batch",
        str(batch),
        "--name",
        run_name,
    ]
    if promote:
        cmd.append("--promote")

    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    _ACTIVE_JOB = {"name": run_name, "started": datetime.now().isoformat(timespec="seconds"), "imgsz": imgsz}
    try:
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=3600, creationflags=flags, check=False)
        report_path = ROOT / "runs/coc_v4" / run_name / "benchmark_report.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else None
        if proc.returncode != 0:
            _record_event({
                "status": "failed",
                "run_name": run_name,
                "returncode": proc.returncode,
                "error_tail": (proc.stderr or proc.stdout or "")[-400:],
            })
        elif report and report.get("gates_passed") and promote:
            _record_event({
                "status": "promoted",
                "run_name": run_name,
                "verified_total": verified_total,
                "ids": report["verified_ids"],
                "gates_passed": True,
                "candidate": report.get("candidate"),
            })
        else:
            _record_event({
                "status": "trained_rejected_gate" if report and not report.get("gates_passed") else "trained_unpromoted",
                "run_name": run_name,
                "gates_passed": bool(report and report.get("gates_passed")),
                "candidate": report.get("candidate") if report else None,
            })
    except Exception as exc:
        _record_event({"status": "failed", "run_name": run_name, "error_tail": str(exc)[:400]})
    finally:
        _ACTIVE_JOB = None


def run_cycle(
    *,
    dry_run: bool = True,
    promote: bool = False,
    force: bool = False,
    imgsz: int = 960,
    epochs: int = 40,
    batch: int = 4,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    min_verified_new: int = DEFAULT_MIN_VERIFIED_NEW,
) -> dict[str, Any]:
    """Check readiness and optionally start a single-flight gated retraining job."""
    global _ACTIVE_THREAD
    info = readiness(dataset_dir=dataset_dir, min_verified_new=min_verified_new)
    if dry_run:
        return {"ok": True, "dry_run": True, "action": "would_train" if info["ready_to_train"] or (force and info["complete"] and info["cuda_ready"] and not info["running"]) else "skip", "readiness": info}
    if not info["train_python"] or not info["cuda_ready"]:
        return {"ok": False, "error": "No CUDA training Python found (set FARM_TRAIN_PYTHON)", "readiness": info}
    if not (dataset_dir / "data.yaml").is_file():
        return {"ok": False, "error": f"Dataset data.yaml not found at {dataset_dir / 'data.yaml'}", "readiness": info}
    if info["verified_new"] < min_verified_new and not force:
        _record_event({"status": "skipped_not_enough_verified", "verified_new": info["verified_new"], "required": min_verified_new})
        return {
            "ok": False,
            "error": f"Only {info['verified_new']} newly verified bases (need {min_verified_new}); label bases or pass force=true",
            "readiness": info,
        }

    if not info["complete"]:
        return {"ok": False, "error": "Verified train and validation splits and training scripts required"}
    if not _probe_cuda(info["train_python"], fresh=True):
        return {"ok": False, "error": "CUDA unavailable at launch"}
    with _RUN_LOCK:
        if _ACTIVE_THREAD and _ACTIVE_THREAD.is_alive():
            return {"ok": False, "error": "An autotrain job is already running", "readiness": info}
        _ACTIVE_THREAD = threading.Thread(
            target=_run_job,
            args=(str(info["train_python"]), dataset_dir),
            kwargs={
                "imgsz": imgsz,
                "epochs": epochs,
                "batch": batch,
                "promote": promote,
                "verified_total": int(info["verified_bases"]),
            },
            name="coc-autotrain",
            daemon=True,
        )
        _ACTIVE_THREAD.start()
    return {"ok": True, "started": True, "promote": promote, "imgsz": imgsz, "epochs": epochs, "batch": batch}
