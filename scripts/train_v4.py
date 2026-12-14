"""Train and gate-benchmark a Clash of Clans tactical YOLO v4 model (640/960px, mixup=0.0).

Designed to run inside a CUDA training environment (e.g. ``scratch/.venv-train`` on a local
RTX 3050 A 4GB GPU with ``--batch 4`` or on Colab T4 with ``--batch 16``).

Never overwrites ``models/coc_defenses.onnx`` unless ``--promote`` is passed AND the candidate
passes all promotion gates against the active ONNX model.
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


def _letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    h, w = img.shape[:2]
    scale = min(size / max(w, 1), size / max(h, 1))
    nw, nh = round(w * scale), round(h * scale)
    dw, dh = (size - nw) / 2.0, (size - nh) / 2.0
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(
        r, round(dh - 0.1), round(dh + 0.1), round(dw - 0.1), round(dw + 0.1),
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    if padded.shape[:2] != (size, size):
        padded = cv2.resize(padded, (size, size))
    return padded, scale, (dw, dh)


def _eval_onnx_raw(onnx_path: Path, imgs: list[Path], classes: list[str], class_conf: dict[str, float], imgsz: int) -> dict[str, int]:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    stats = {
        "images": len(imgs),
        "no_th": 0,
        "dup_th": 0,
        "dup_cc": 0,
        "dup_ad": 0,
        "dup_eagle": 0,
        "dup_inferno": 0,
        "total_dets": 0,
    }
    elapsed = []
    for p in imgs:
        im = cv2.imread(str(p))
        if im is None:
            raise ValueError(f"Cannot decode {p}")
        h, w = im.shape[:2]
        pad, s, (dw, dh) = _letterbox(im, imgsz)
        blob = (pad[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        started = time.perf_counter()
        out = sess.run(None, {in_name: blob})[0][0].T
        elapsed.append(time.perf_counter() - started)
        boxes_xywh, cls_scores = out[:, :4], out[:, 4:]
        cids, scores = cls_scores.argmax(axis=1), cls_scores.max(axis=1)
        mask = scores >= 0.20
        boxes_xywh, cids, scores = boxes_xywh[mask], cids[mask], scores[mask]
        x1 = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2 - dw) / s
        y1 = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2 - dh) / s
        bw = boxes_xywh[:, 2] / s
        bh = boxes_xywh[:, 3] / s
        counts: dict[str, int] = {}
        for cid in np.unique(cids):
            lbl = classes[int(cid)]
            thr = float(class_conf.get(lbl, 0.28))
            cm = cids == cid
            cb = [[float(a), float(b), float(c), float(d)] for a, b, c, d in zip(x1[cm], y1[cm], bw[cm], bh[cm])]
            cs = [float(v) for v in scores[cm]]
            kept = cv2.dnn.NMSBoxes(cb, cs, thr, 0.45)
            for k in (kept.flatten().tolist() if len(kept) else []):
                cy = cb[k][1] + cb[k][3] / 2
                if cy < 0.06 * h or cy > 0.84 * h:
                    continue
                counts[lbl] = counts.get(lbl, 0) + 1
        stats["total_dets"] += sum(counts.values())
        if counts.get("townhall", 0) == 0:
            stats["no_th"] += 1
        if counts.get("townhall", 0) > 1:
            stats["dup_th"] += 1
        if counts.get("clancastle", 0) > 1:
            stats["dup_cc"] += 1
        if counts.get("ad", 0) > 4:
            stats["dup_ad"] += 1
        if counts.get("eagle", 0) > 1:
            stats["dup_eagle"] += 1
        if counts.get("inferno", 0) > 3:
            stats["dup_inferno"] += 1
    stats["median_us"] = round(float(np.median(elapsed)) * 1e6) if elapsed else 0
    return stats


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
    parser.add_argument("--model", type=str, default="yolo11s.pt", help="Base weights (yolo11s.pt / yolo11m.pt)")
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
    if args.promote and args.baseline_meta.resolve() != args.baseline_onnx.with_suffix(".json").resolve():
        raise ValueError("Promotion requires metadata paired with the active baseline")
    meta = json.loads(args.baseline_meta.read_text(encoding="utf-8"))
    base_classes = list(meta["classes"])
    if args.promote:
        names = (args.data.parent / "classes.txt").read_text(encoding="utf-8").splitlines()
        if names != base_classes:
            raise ValueError("Promotion requires identical baseline classes in the same order. "
                             "Train experimental classes without --promote.")
    class_conf = dict(meta.get("class_conf", {}))
    heldout_dirs = args.heldout_dir or [REPO_ROOT / "screens" / "holdout"]
    heldout_imgs = [p for d in heldout_dirs if d.is_dir() for p in sorted(d.glob("*.png"))]

    if args.promote and len(heldout_imgs) < 10:
        raise ValueError("Promotion requires at least ten independent held-out PNGs")
    args.data, samples = training_data.snapshot(args.data.parent, args.project / args.name / "verified", heldout_imgs)
    import onnxruntime as ort
    from ultralytics import YOLO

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
    compatible = list(in_shape) == [1, 3, args.imgsz, args.imgsz] and out_shape[1] == expected_ch

    cand_names = [names_by_id[i] for i in sorted(names_by_id)]
    v4_val = _val_metrics(cand_onnx, args.data, args.imgsz, 1, "cpu", cand_names)
    v4_raw = _eval_onnx_raw(cand_onnx, heldout_imgs, cand_names, class_conf, args.imgsz)
    v3_raw = _eval_onnx_raw(args.baseline_onnx, heldout_imgs, base_classes, class_conf, int(meta.get("input_size", 640)))
    v3_val = _val_metrics(args.baseline_onnx, args.data, int(meta.get("input_size", 640)), 1, "cpu", base_classes) if base_classes == cand_names else None
    gates_ok = promotion_allowed(compatible, v4_val, v3_val, v4_raw, v3_raw)
    report = {
        "verified_ids": sorted({s["cluster"] for s in samples}),
        "train_seconds": train_s,
        "imgsz": args.imgsz,
        "in_shape": in_shape,
        "out_shape": out_shape,
        "compatible": compatible,
        "gates_passed": gates_ok,
        "baseline": {"val": v3_val, "raw_heldout": v3_raw},
        "candidate": {"val": v4_val, "raw_heldout": v4_raw},
    }
    report_path = args.project / args.name / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

    if args.promote and gates_ok:
        from farmbot import autotrain

        meta["input_size"] = args.imgsz
        meta["classes"] = cand_names
        meta["val_map50"] = v4_val["mAP50"]
        meta["val_map50_95"] = v4_val["mAP50_95"]
        backup = autotrain.promote_onnx_atomic(cand_onnx, meta, expected=args.baseline_onnx)
        print(f"Promoted candidate ONNX to {args.baseline_onnx} (rollback backup: {backup})")
    elif args.promote:
        print("Skipped promotion: candidate did not pass all gates.")


if __name__ == "__main__":
    main()
