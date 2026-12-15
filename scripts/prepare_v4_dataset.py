"""Prepare a deduplicated, village-split dataset for Clash of Clans v4 YOLO training.

Collects real emulator frames from ``screens/hard_examples/`` and ``screens/positive_examples/``
(plus any ``--extra-dir``), removes near-duplicate screenshots, splits strictly by visual
village cluster (so identical/near-identical bases never leak across train/val), exports
draft YOLO labels flagged ``needs_review: true`` for manual correction in Label Studio,
CVAT, or Roboflow, and writes ``classes.txt``, ``data.yaml``, and ``manifest.json``.

Usage:
    .venv/Scripts/python.exe scripts/prepare_v4_dataset.py --out datasets/coc_v4_local
    .venv/Scripts/python.exe scripts/prepare_v4_dataset.py --out datasets/coc_v4_th19 --include-th19
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from farmbot.tactical_vision import default_model_path, load_policy, scan_base  # noqa: E402

TH16_TO_TH19_EXTRA_CLASSES: tuple[str, ...] = (
    "multi_archer",
    "ricochet_cannon",
    "multi_gear",
    "super_wizard",
    "firecracker_tower",
    "spiky_tower",
    "guardian_shrine",
)


def _dhash(image: np.ndarray, size: int = 8) -> int:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _cluster_bases(items: list[tuple[Path, int]], max_dist: int = 6) -> list[list[Path]]:
    """Group near-identical screenshots (same base captured multiple times) into clusters."""
    clusters: list[tuple[int, list[Path]]] = []
    for path, hval in items:
        placed = False
        for rep_h, members in clusters:
            if _hamming(hval, rep_h) <= max_dist:
                members.append(path)
                placed = True
                break
        if not placed:
            clusters.append((hval, [path]))
    return [members for _, members in clusters]


def _capture_info(path: Path) -> dict:
    try:
        info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        return info if isinstance(info, dict) else {}
    except (OSError, ValueError):
        return {}


def _group_battles(clusters):
    """Merge visual clusters linked by a battle, even across scene changes."""
    owners, groups = {}, {}
    for cluster in clusters:
        ids = {str(value) for p in cluster if (value := _capture_info(p).get("battle_id"))}
        linked = sorted({owners[k] for k in ids if k in owners})
        key = linked[0] if linked else str(cluster[0])
        members = groups.setdefault(key, [])
        members.extend(cluster)
        for other in linked[1:]:
            members.extend(groups.pop(other))
        if len(linked) > 1:
            for k, old in owners.items():
                if old in linked:
                    owners[k] = key
        for k in ids:
            owners[k] = key
    return list(groups.values())


def _write_draft_yolo_labels(
    image: np.ndarray,
    label_path: Path,
    class_to_id: dict[str, int],
    model_path: Path,
) -> dict[str, int]:
    """Export capped v3 predictions as *draft* YOLO boxes to accelerate human review."""
    h, w = image.shape[:2]
    scan = scan_base(image, model_path=model_path)
    counts: dict[str, int] = {}
    lines: list[str] = []
    if scan is not None:
        for det in scan.detections:
            cid = class_to_id.get(det.label)
            if cid is None:
                continue
            x1, y1, x2, y2 = det.box
            cx = max(0.0, min(1.0, ((x1 + x2) / 2.0) / max(w, 1)))
            cy = max(0.0, min(1.0, ((y1 + y2) / 2.0) / max(h, 1)))
            bw = max(0.0, min(1.0, (x2 - x1) / max(w, 1)))
            bh = max(0.0, min(1.0, (y2 - y1) / max(h, 1)))
            if bw <= 0.002 or bh <= 0.002:
                continue
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            counts[det.label] = counts.get(det.label, 0) + 1
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return counts


def _collect_images(dirs: list[Path]) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    found: list[Path] = []
    for folder in dirs:
        if not folder.is_dir():
            continue
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in exts:
                found.append(p)
    return found


def build_dataset(
    source_dirs: list[Path],
    out_dir: Path,
    *,
    val_ratio: float = 0.25,
    seed: int = 42,
    dedup_dist: int = 2,
    cluster_dist: int = 8,
    include_th19: bool = False,
    draft_labels: bool = True,
) -> dict[str, object]:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError("Choose an empty output folder to preserve reviewed labels")
    model_path = default_model_path()
    base_classes = list(load_policy(model_path)["classes"])
    classes = list(base_classes)
    if include_th19:
        for extra in TH16_TO_TH19_EXTRA_CLASSES:
            if extra not in classes:
                classes.append(extra)
    class_to_id = {name: i for i, name in enumerate(classes)}

    raw_paths = _collect_images(source_dirs)
    kept: list[tuple[Path, int]] = []
    all_frames = []
    skipped_dups = 0
    for path in raw_paths:
        img = cv2.imread(str(path))
        if img is None or img.size == 0:
            continue
        hval = _dhash(img)
        all_frames.append((path, hval))
        if any(_hamming(hval, prev_h) <= dedup_dist for _, prev_h in kept):
            skipped_dups += 1
            continue
        kept.append((path, hval))

    # Even discarded duplicates can connect two battles to the same village.
    groups = _group_battles(_cluster_bases(all_frames, max_dist=cluster_dist))
    retained = {p for p, _ in kept}
    clusters = [[p for p in group if p in retained] for group in groups if retained.intersection(group)]
    rng = random.Random(seed)
    rng.shuffle(clusters)
    n_val_clusters = max(1, round(len(clusters) * val_ratio)) if len(clusters) >= 4 else 0
    val_clusters = clusters[:n_val_clusters]
    train_clusters = clusters[n_val_clusters:]

    for split in ("train", "valid"):
        (out_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    manifest_items: list[dict[str, object]] = []
    total_counts: dict[str, int] = {}
    for split, groups in (("train", train_clusters), ("valid", val_clusters)):
        for members in groups:
            cluster_id = min(hashlib.sha256(p.read_bytes()).hexdigest() for p in members)
            for path in members:
                dst_img = out_dir / split / "images" / f"{hashlib.sha256(path.read_bytes()).hexdigest()}{path.suffix}"
                dst_lbl = out_dir / split / "labels" / f"{dst_img.stem}.txt"
                shutil.copy2(path, dst_img)
                draft_counts: dict[str, int] = {}
                if draft_labels:
                    img = cv2.imread(str(path))
                    if img is not None:
                        draft_counts = _write_draft_yolo_labels(img, dst_lbl, class_to_id, model_path)
                        for k, v in draft_counts.items():
                            total_counts[k] = total_counts.get(k, 0) + v
                else:
                    dst_lbl.write_text("", encoding="utf-8")
                info = _capture_info(path)
                manifest_items.append({
                    "scene": info.get("scene", "unknown"),
                    "battle_id": info.get("battle_id"),
                    "reasons": info.get("reasons", []),
                    "image": str(dst_img.relative_to(out_dir)),
                    "label": str(dst_lbl.relative_to(out_dir)),
                    "split": split,
                    "cluster_id": cluster_id,
                    "verified": False,
                    "source": str(path),
                    "needs_review": True,
                    "draft_counts": draft_counts,
                })

    (out_dir / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    names_block = "\n".join(f"- {name}" for name in classes)
    (out_dir / "data.yaml").write_text(
        f"path: {out_dir.resolve()}\ntrain: train/images\nval: valid/images\nnames:\n{names_block}\n",
        encoding="utf-8",
    )
    summary = {
        "sources": [str(d) for d in source_dirs],
        "out_dir": str(out_dir.resolve()),
        "images_scanned": len(raw_paths),
        "near_duplicates_skipped": skipped_dups,
        "village_clusters": len(clusters),
        "train_images": sum(len(g) for g in train_clusters),
        "valid_images": sum(len(g) for g in val_clusters),
        "classes_count": len(classes),
        "include_th19": include_th19,
        "draft_labels_generated": draft_labels,
        "needs_manual_review": True,
        "draft_class_counts": dict(sorted(total_counts.items())),
        "items": manifest_items,
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare village-split CoC v4 YOLO dataset.")
    parser.add_argument("--out", type=Path, default=Path("datasets/coc_v4_local"))
    parser.add_argument("--extra-dir", action="append", type=Path, default=[])
    parser.add_argument("--val-ratio", type=float, default=0.25)
    parser.add_argument("--include-th19", action="store_true", help="Append TH16-TH19 defense classes.")
    parser.add_argument("--no-draft-labels", action="store_true", help="Emit empty labels instead of drafts.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sources = [REPO_ROOT / "screens" / "hard_examples", REPO_ROOT / "screens" / "positive_examples", *args.extra_dir]
    summary = build_dataset(
        sources,
        args.out,
        val_ratio=args.val_ratio,
        seed=args.seed,
        include_th19=args.include_th19,
        draft_labels=not args.no_draft_labels,
    )
    compact = {k: v for k, v in summary.items() if k != "items"}
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
