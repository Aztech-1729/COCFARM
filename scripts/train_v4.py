"""Train and gate-benchmark a Clash of Clans tactical v4 village detector.

Designed to run inside a CUDA training environment (e.g. ``scratch/.venv-train`` on a local
RTX 3050 A 4GB GPU with ``--batch 4`` or on Colab T4 with ``--batch 16``).

Publishes a new generation only with --promote and after passing all gates
against the active ONNX model. The original model is retained.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CORE_DEFENSES = ("townhall", "eagle", "inferno", "ad", "scattershot", "monolith", "airsweeper")


def _truth(path, classes, width, height):
    """Read independent, manually annotated YOLO boxes next to holdout PNGs."""
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cid, *coords = line.split()
        x, y, w, h = map(float, coords)
        if not (0 <= int(cid) < len(classes) and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"Invalid holdout annotation in {path}")
        boxes.append((classes[int(cid)], ((x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height)))
    return boxes


def _match(detections, boxes, scores):
    """Match each prediction at IoU >= .5 to at most one same-class object."""
    from farmbot.tactical_vision import _box_iou

    remaining = list(boxes)
    for label, _ in boxes:
        scores[label]["objects"] += 1
    for det in sorted(detections, key=lambda d: -d.confidence):
        scores[det.label]["predictions"] += 1
        overlap, index = max(((_box_iou(det.box, box), i) for i, (label, box) in enumerate(remaining)
                              if label == det.label), default=(0, -1))
        if overlap >= .5:
            scores[det.label]["matched"] += 1
            remaining.pop(index)


def benchmark(path, images, *, scout=False):
    """Use deployed preprocessing, policy, HUD masks, cross-class NMS and caps."""
    from farmbot import tactical_vision as tv
    from farmbot.config import Config
    from farmbot.game import normalize

    classes = tv.load_policy(path)["classes"]
    exclude = tv.visible_regions(Config().zone.exclude)
    scores = {name: dict(objects=0, predictions=0, matched=0) for name in classes}
    stats = dict(images=len(images), labelled=0, no_th=0, total_dets=0)
    duplicates = {"townhall": "th", "clancastle": "clancastle", "ad": "ad", "eagle": "eagle", "inferno": "inferno"}
    elapsed = []
    for frame in images:
        img = cv2.imread(str(frame))
        if img is None:
            raise ValueError(f"Cannot decode {frame}")
        img = normalize(img)
        if not elapsed:
            tv.scan_base(img, exclude, model_path=path, scout=scout)  # warm the session
        started = time.perf_counter()
        scan = tv.scan_base(img, exclude, model_path=path, scout=scout)
        elapsed.append(time.perf_counter() - started)
        if scan is None:
            raise ValueError(f"Scan failed on {frame}")
        stats["total_dets"] += len(scan.detections)
        for label, tag in duplicates.items():
            key = "dup_" + label
            stats[key] = stats.get(key, 0) + (tag + "_duplicate_anomaly" in scan.raw_anomalies)
        annotation = frame.with_suffix(".txt")
        if annotation.is_file():
            boxes = _truth(annotation, classes, img.shape[1], img.shape[0])
            # A destroyed Town Hall is not a missed observation.
            stats["no_th"] += int(any(k in ("townhall", "th13") for k, _ in boxes) and not scan.town_halls)
            _match(scan.detections, boxes, scores)
            stats["labelled"] += 1
    for row in scores.values():
        row["recall"] = row["matched"] / max(1, row["objects"])
        row["precision"] = row["matched"] / max(1, row["predictions"])
    stats["per_class"] = scores
    stats["median_us"] = round(float(np.median(elapsed)) * 1e6) if elapsed else 0
    stats["p95_us"] = round(float(np.percentile(elapsed, 95)) * 1e6) if elapsed else 0
    return stats


def runtime_improved(candidate, baseline):
    """Require real positives per critical class, with no precision or recall loss."""
    if not candidate["images"] or candidate["images"] != baseline["images"]:
        return False
    if any(s["labelled"] != s["images"] for s in (candidate, baseline)):
        return False
    if not 0 < candidate["p95_us"] <= min(250_000, 1.5 * baseline["p95_us"]):
        return False
    for label in CORE_DEFENSES:
        new, old = (s["per_class"].get(label) for s in (candidate, baseline))
        if not new or not old or new["objects"] < 5 or new["objects"] != old["objects"]:
            return False
        if new["recall"] < max(.80, old["recall"]) or new["precision"] < max(.80, old["precision"]):
            return False
    return True


def _val_metrics(pt_path: Path, data_yaml: Path, imgsz: int, batch: int, device: str, classes: list[str]) -> dict[str, object]:
    from ultralytics import YOLO

    res = YOLO(str(pt_path)).val(data=str(data_yaml), imgsz=imgsz, batch=batch, device=device, workers=0, verbose=False)
    per_cls: dict[str, float] = {}
    if hasattr(res.box, "ap_class_index") and hasattr(res.box, "r"):
        for idx, cid in enumerate(res.box.ap_class_index):
            if 0 <= int(cid) < len(classes) and classes[int(cid)] in CORE_DEFENSES:
                per_cls[classes[int(cid)]] = round(float(res.box.r[idx]), 4)
    return {
        "mAP50": round(float(res.box.map50), 4),
        "mAP50_95": round(float(res.box.map), 4),
        "precision": round(float(res.box.mp), 4),
        "recall": round(float(res.box.mr), 4),
        "core_recall": per_cls,
    }


def promotion_allowed(compatible, current, previous, raw, baseline):
    if not compatible or not previous or raw["images"] < 10 or raw["images"] != baseline["images"]:
        return False
    return (
        current["mAP50_95"] >= max(previous["mAP50_95"], 0.25)
        and current["recall"] >= max(previous["recall"], 0.5)
        and current["precision"] >= previous["precision"]
        and raw["no_th"] <= baseline["no_th"]
        and raw["no_th"] < raw["images"]
        and all(raw[key] <= baseline[key] for key in raw if key.startswith("dup_"))
        and 0 < raw["median_us"] <= 1.5 * baseline["median_us"]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and gate-benchmark CoC v4 YOLO ONNX.")
    parser.add_argument("--data", type=Path, required=True, help="Path to data.yaml")
    parser.add_argument("--model", type=str, default="yolo26s.pt", help="Pretrained detection checkpoint, e.g. yolo26s.pt or yolo11s.pt")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--lr0", type=float, default=0.0008)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--project", type=Path, default=Path("runs/coc_v4"))
    parser.add_argument("--name", type=str, default=datetime.now().strftime("v4_%Y%m%d_%H%M%S_%f"))
    parser.add_argument("--baseline-onnx", type=Path, default=None)
    parser.add_argument("--baseline-meta", type=Path, default=None)
    parser.add_argument("--heldout-dir", action="append", type=Path, default=[])
    parser.add_argument("--promote", action="store_true", help="Copy ONNX into models/ only if gates pass.")
    args = parser.parse_args()

    from farmbot import tactical_vision, training_data
    args.baseline_onnx = args.baseline_onnx or tactical_vision.default_model_path()
    args.baseline_meta = args.baseline_meta or args.baseline_onnx.with_suffix(".json")
    if args.baseline_meta.resolve() != args.baseline_onnx.with_suffix(".json").resolve():
        raise ValueError("Evaluation requires metadata paired with the baseline")
    meta = json.loads(args.baseline_meta.read_text(encoding="utf-8"))
    base_classes = list(meta["classes"])
    if args.promote:
        names = (args.data.parent / "classes.txt").read_text(encoding="utf-8").splitlines()
        if names != base_classes:
            raise ValueError("Promotion requires identical baseline classes in the same order. "
                             "Train experimental classes without --promote.")
    args.project = args.project.resolve()
    heldout_dirs = args.heldout_dir or [REPO_ROOT / "screens" / "holdout"]
    heldout_imgs = [p for d in heldout_dirs if d.is_dir() for p in sorted(d.glob("*.png"))]

    if args.promote and len(heldout_imgs) < 10:
        raise ValueError("Promotion requires at least ten independent held-out PNGs")
    if args.promote and any(not p.with_suffix(".txt").is_file() for p in heldout_imgs):
        raise ValueError("Promotion requires a manually labelled .txt beside every holdout PNG")
    args.data, samples = training_data.snapshot(args.data.parent, args.project / args.name / "verified", heldout_imgs)
    import onnxruntime as ort
    from ultralytics import YOLO

    ort.disable_telemetry_events()
    t0 = time.monotonic()
    YOLO(args.model).train(
        data=str(args.data),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        nbs=max(args.batch * 4, 32),
        device=args.device,
        amp=True,
        workers=0,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=0.02,
        cos_lr=True,
        warmup_epochs=3.0,
        # Zero mixup prevents semi-transparent overlapping roofs that create duplicate detections.
        mixup=0.0,
        mosaic=0.65,
        close_mosaic=12,
        scale=0.55,
        degrees=0.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.45,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        plots=False,
    )
    train_s = round(time.monotonic() - t0, 1)
    best_pt = args.project / args.name / "weights" / "best.pt"
    cand_onnx = Path(YOLO(str(best_pt)).export(format="onnx", imgsz=args.imgsz, simplify=True, opset=17, dynamic=False))

    sess = ort.InferenceSession(str(cand_onnx), providers=["CPUExecutionProvider"])
    in_shape = sess.get_inputs()[0].shape
    out_shape = sess.get_outputs()[0].shape
    names_by_id = YOLO(str(best_pt)).names
    expected_ch = 4 + len(names_by_id)
    compatible = (list(in_shape) == [1, 3, args.imgsz, args.imgsz] and len(out_shape) == 3
                  and out_shape[:2] == [1, expected_ch])
    if not compatible:
        raise ValueError(f"Unsupported ONNX outputs {out_shape}. Export raw one-to-many predictions.")

    cand_names = [names_by_id[i] for i in sorted(names_by_id)]
    v4_val = _val_metrics(cand_onnx, args.data, args.imgsz, 1, "cpu", cand_names)
    policy = {k: v for k, v in meta.items() if not k.startswith(("cpu_", "val_"))}
    policy.update(input_size=args.imgsz, classes=cand_names, version="4.0.0",
                  architecture=Path(args.model).stem, source="Reviewed local village split",
                  val_map50=v4_val["mAP50"], val_map50_95=v4_val["mAP50_95"])
    cand_onnx.with_suffix(".json").write_text(json.dumps(policy, indent=2, allow_nan=False), encoding="utf-8")
    v4_raw = benchmark(cand_onnx, heldout_imgs) if base_classes == cand_names else None
    v3_raw = benchmark(args.baseline_onnx, heldout_imgs) if base_classes == cand_names else None
    v3_val = _val_metrics(args.baseline_onnx, args.data, int(meta.get("input_size", 640)), 1, "cpu", base_classes) if base_classes == cand_names else None
    gates_ok = bool(v3_raw and promotion_allowed(compatible, v4_val, v3_val, v4_raw, v3_raw)
                    and runtime_improved(v4_raw, v3_raw)
                    and all(v4_val["core_recall"].get(k, 0) >= max(.8, v3_val["core_recall"].get(k, 0))
                            for k in CORE_DEFENSES))
    report = {
        "verified_ids": sorted({s["cluster"] for s in samples}),
        "train_seconds": train_s,
        "model": Path(args.model).name,
        "imgsz": args.imgsz,
        "in_shape": in_shape,
        "out_shape": out_shape,
        "compatible": compatible,
        "gates_passed": gates_ok,
        "baseline": {"val": v3_val, "runtime_heldout": v3_raw},
        "candidate": {"val": v4_val, "runtime_heldout": v4_raw},
    }
    report_path = args.project / args.name / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

    if args.promote and gates_ok:
        from farmbot import autotrain

        backup = autotrain.promote_onnx_atomic(cand_onnx, policy, expected=args.baseline_onnx)
        print(f"Promoted candidate ONNX to {args.baseline_onnx} (rollback backup: {backup})")
    elif args.promote:
        print("Skipped promotion: candidate did not pass all gates.")


if __name__ == "__main__":
    main()
