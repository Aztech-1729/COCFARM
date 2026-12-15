"""Publish complete, validated ONNX generations through one atomic pointer."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import numpy as np


def _history(base: Path) -> list[str]:
    index = base.with_suffix(".active.json")
    if not index.exists():
        return []
    items = json.loads(index.read_text(encoding="utf-8"))
    if not isinstance(items, list) or not all(isinstance(i, str) and len(i) == 32 and i.isalnum() for i in items):
        raise ValueError("Invalid model generation index")
    return items


def _generation(base: Path, key: str) -> Path:
    return base.parent / "generations" / key / base.name


def active(base: Path) -> Path:
    items = _history(base)
    return _generation(base, items[0]) if items else base


@contextmanager
def _writer(base: Path):
    base.parent.mkdir(parents=True, exist_ok=True)
    lock = base.with_suffix(".publishing")
    try:
        handle = lock.open("x")
    except FileExistsError as exc:
        raise RuntimeError("Model publication is already in progress") from exc
    try:
        with handle:
            handle.write(str(os.getpid()))
            yield
    finally:
        lock.unlink(missing_ok=True)


def _publish(base: Path, items: list[str]) -> None:
    index = base.with_suffix(".active.json")
    with tempfile.NamedTemporaryFile(dir=base.parent, mode="w", delete=False) as out:
        json.dump(items, out)
        out.flush()
        os.fsync(out.fileno())
    Path(out.name).replace(index)


def smoke(path: Path) -> None:
    import onnxruntime as ort

    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    size, names = meta["input_size"], meta["classes"]
    if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names):
        raise ValueError("Invalid class names")
    if len(set(names)) != len(names) or type(size) is not int or not 32 <= size <= 2048:
        raise ValueError("Invalid model policy")
    ort.disable_telemetry_events()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    if inp.shape != [1, 3, size, size]:
        raise ValueError("Model and policy input sizes differ")
    pred = session.run(None, {inp.name: np.zeros(inp.shape, np.float32)})[0]
    if pred.ndim != 3 or pred.shape[:2] != (1, len(names) + 4) or not pred.size or not np.isfinite(pred).all():
        raise ValueError("Incompatible or invalid model predictions")


def promote(base: Path, candidate: Path, meta: dict, expected: Path | None = None) -> Path:
    encoded = json.dumps(meta, allow_nan=False, indent=2)
    with _writer(base):
        previous = active(base)
        if expected is not None and previous.resolve() != expected.resolve():
            raise ValueError("Baseline changed while training")
        smoke(previous)
        key = uuid4().hex
        dest = _generation(base, key)
        dest.parent.mkdir(parents=True)
        try:
            shutil.copyfile(candidate, dest)
            dest.with_suffix(".json").write_text(encoded, encoding="utf-8")
            smoke(dest)
            _publish(base, [key, *_history(base)][:6])
        except Exception:
            shutil.rmtree(dest.parent, ignore_errors=True)
            raise
        return previous


def rollback(base: Path, *, expected: Path | None = None) -> Path:
    with _writer(base):
        items = _history(base)
        if not items:
            raise ValueError("No previous generation")
        if expected is not None and _generation(base, items[0]).resolve() != expected.resolve():
            raise ValueError("Active generation changed since inference")
        previous = _generation(base, items[1]) if len(items) > 1 else base
        smoke(previous)
        _publish(base, items[1:])
        return previous


def archives(base: Path) -> list[str]:
    items = _history(base)
    return [*items[1:], "original"] if items else []
