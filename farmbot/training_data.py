"""Build isolated YOLO input from reviewed samples only."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def reviewed(item):
    return (isinstance(item, dict) and item.get("verified") is True and item.get("needs_review") is False
            and isinstance(item.get("cluster_id"), str) and item["cluster_id"] and item.get("split") in ("train", "valid"))


def snapshot(root, dest, holdouts):
    root = root.resolve()
    items = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["items"]
    classes = (root / "classes.txt").read_text(encoding="utf-8").splitlines()
    if not classes or len(set(classes)) != len(classes) or not all(classes):
        raise ValueError("Invalid class list")
    samples, clusters, hashes, visual = [], {}, set(), {}
    dest.mkdir(parents=True, exist_ok=False)

    def read(name):
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Dataset member outside dataset directory")
        return path.read_bytes()

    def check_frame(img, split):
        if img is None:
            raise ValueError("Undecodable image")
        small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
        key = int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")
        if any((other != split or split == "holdout") and (key ^ prev).bit_count() <= 8 for prev, other in visual.items()):
            raise ValueError("Duplicate holdout or overlap across splits")
        visual[key] = split

    for frame in holdouts:
        check_frame(cv2.imread(str(frame)), "holdout")
    battles = {}
    for item in items:
        if not reviewed(item):
            continue
        split, cluster = item["split"], item["cluster_id"]
        battle = item.get("battle_id")
        if battle and battles.setdefault(battle, split) != split:
            raise ValueError("Battle shared across splits")
        if clusters.setdefault(cluster, split) != split:
            raise ValueError("Village shared across splits")
        image, labels = read(item["image"]), read(item["label"])
        digest = hashlib.sha256(image).hexdigest()
        if digest in hashes:
            raise ValueError("Duplicate image")
        hashes.add(digest)
        check_frame(cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR), split)
        for line in labels.decode().splitlines():
            if not line.strip():
                continue
            cid, *values = line.split()
            xywh = [float(v) for v in values]
            if (not 0 <= int(cid) < len(classes) or len(xywh) != 4
                    or not all(0 <= x <= 1 for x in xywh) or min(xywh[2:]) <= 0):
                raise ValueError("Invalid reviewed label")
        suffix = Path(item["image"]).suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise ValueError("Unsupported image extension")
        for folder, ext, data in (("images", suffix, image), ("labels", ".txt", labels)):
            directory = dest / split / folder
            directory.mkdir(parents=True, exist_ok=True)
            (directory / (digest + ext)).write_bytes(data)
        samples.append({"cluster": cluster, "split": split, "sha256": digest,
                        "label_sha256": hashlib.sha256(labels).hexdigest()})
    if set(clusters.values()) != {"train", "valid"}:
        raise ValueError("Both splits require independently verified villages")
    (dest / "samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    yaml = dest / "data.yaml"
    yaml.write_text(json.dumps({"path": str(dest.resolve()), "train": "train/images", "val": "valid/images",
                                "names": classes}), encoding="utf-8")
    return yaml, samples
