"""Atomic file I/O helpers for JSON, NPY, and metrics manifests."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from src.core.schemas import MetricsManifest, StageMetrics


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    """Atomically write raw bytes using a temp file in the destination directory."""
    target = Path(path)
    _ensure_parent(target)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


def atomic_write_json(path: str | Path, payload: dict[str, Any] | list[Any] | BaseModel) -> Path:
    """Atomically serialize a dict, list, or Pydantic model to UTF-8 JSON."""
    data = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload
    encoded = json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")
    return atomic_write_bytes(path, encoded)


def load_json(path: str | Path) -> Any:
    """Read a UTF-8 JSON file."""
    target = Path(path)
    with target.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def atomic_write_npy(path: str | Path, array: np.ndarray) -> Path:
    """Atomically save a NumPy array to a .npy file."""
    target = Path(path)
    _ensure_parent(target)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.save(fh, array)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


def load_npy(path: str | Path) -> np.ndarray:
    """Load a NumPy array from a .npy file (allow_pickle disabled for safety)."""
    return np.load(Path(path), allow_pickle=False)


def upsert_stage_metrics(
    metrics_path: str | Path,
    scene_name: str,
    stage_metrics: StageMetrics,
) -> MetricsManifest:
    """Insert or update a stage timing/VRAM record inside metrics.json atomically."""
    target = Path(metrics_path)
    if target.is_file():
        manifest = MetricsManifest.model_validate(load_json(target))
    else:
        manifest = MetricsManifest(scene_name=scene_name)

    updated = False
    for idx, existing in enumerate(manifest.stages):
        if existing.stage == stage_metrics.stage:
            manifest.stages[idx] = stage_metrics
            updated = True
            break
    if not updated:
        manifest.stages.append(stage_metrics)

    atomic_write_json(target, manifest)
    return manifest


def update_metrics_fields(
    metrics_path: str | Path,
    scene_name: str,
    **fields: float | None,
) -> MetricsManifest:
    """Update top-level metric fields inside metrics.json while preserving stage logs."""
    target = Path(metrics_path)
    if target.is_file():
        manifest = MetricsManifest.model_validate(load_json(target))
    else:
        manifest = MetricsManifest(scene_name=scene_name)

    updated = manifest.model_copy(update=fields)
    atomic_write_json(target, updated)
    return updated


