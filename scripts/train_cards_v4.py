"""Fit a small CPU-only card recognition model from local template art."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from farmbot import card_vision, roles, tactical_vision, vision  # noqa: E402


def augment(art, rng):
    h, w = art.shape[:2]
    scale = rng.uniform(.5, 1.)
    small = cv2.resize(art, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    blurred = cv2.resize(small, (w, h))
    dx, dy = rng.uniform(-2, 2, size=2)
    moved = cv2.warpAffine(blurred, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), borderMode=cv2.BORDER_REFLECT)
    return np.clip(moved * rng.uniform(.8, 1.2) + rng.normal(0, 6, moved.shape), 0, 255).astype(np.uint8)


def fit(pictures):
    """Ridge regression on normalised colour patches. Scores are not probabilities."""
    rng = np.random.default_rng(54)
    labels = sorted(name for name, images in pictures.items() if images)
    if len(labels) < 2:
        raise ValueError("At least two labelled portrait classes required")
    rows, ids = [], []
    for i, label in enumerate(labels):
        for art in pictures[label]:
            for j in range(32):
                rows.append(card_vision.features(augment(art, rng) if j else art))
                ids.append(i)
    x = np.asarray(rows, dtype=np.float64)
    y = np.eye(len(labels))[ids]
    weights = np.linalg.solve(x.T @ x + 20 * np.eye(x.shape[1]), x.T @ y)
    return labels, weights.astype(np.float32), x.astype(np.float32)


def export(pictures, path):
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    labels, weights, x = fit(pictures)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["features", "weights"], ["scores"])], "army_bar_v4",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, len(weights)])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, len(labels)])],
        initializer=[numpy_helper.from_array(weights, "weights")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    helper.set_model_props(model, {"cards": json.dumps(labels)})
    onnx.checker.check_model(model)
    ort.disable_telemetry_events()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / card_vision.FILENAME
        onnx.save(model, staged)
        session = ort.InferenceSession(str(staged), providers=["CPUExecutionProvider"])
        for row in x[::32]:
            score = session.run(None, {"features": row[None]})[0][0]
            np.testing.assert_allclose(score, row @ weights, atol=1e-5)
        del session
        staged.replace(path)
    print(f"{len(labels)} classes, {len(x)} augmented examples, ONNX parity passed. Saved {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates", type=Path, default=ROOT / "templates")
    parser.add_argument("--out", type=Path, default=tactical_vision.default_model_dir() / card_vision.FILENAME)
    args = parser.parse_args()
    export(roles.pictures(vision.TemplateLibrary(args.templates)), args.out)
