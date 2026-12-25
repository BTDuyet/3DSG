"""M2 — Abstract interface and OpenCV c2w math helpers for camera pose estimators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from src.core.schemas import CamerasDataset

IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def list_frame_images(frames_dir: Path) -> list[Path]:
    """List supported image files in `frames_dir` sorted by filename."""
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"Frames directory not found: {frames_dir}")
    images = [
        p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(images, key=lambda p: p.name)


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    """Convert a COLMAP quaternion `[qw, qx, qy, qz]` into a 3x3 rotation matrix."""
    q = np.asarray(qvec, dtype=np.float64)
    if q.shape != (4,):
        raise ValueError(f"Expected quaternion of shape (4,), got {q.shape}")
    norm = np.linalg.norm(q)
    if norm == 0.0:
        raise ValueError("Quaternion norm must be non-zero")
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def w2c_to_c2w(rot_w2c: np.ndarray, tvec_w2c: np.ndarray) -> np.ndarray:
    """Invert rigid OpenCV world-to-camera (R, t) into 4x4 camera-to-world matrix.

    OpenCV convention: +X right, +Y down, +Z forward.
    """
    r = np.asarray(rot_w2c, dtype=np.float64)
    t = np.asarray(tvec_w2c, dtype=np.float64).reshape(3)
    if r.shape != (3, 3):
        raise ValueError(f"Expected rotation matrix of shape (3, 3), got {r.shape}")
    c2w = np.eye(4, dtype=np.float64)
    r_c2w = r.T
    c2w[:3, :3] = r_c2w
    c2w[:3, 3] = -(r_c2w @ t)
    return c2w


def is_valid_c2w(mat: np.ndarray, atol: float = 1e-3) -> bool:
    """Verify that a matrix is a proper rigid 4x4 SE(3) transformation."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        return False
    if not np.allclose(arr[3, :], [0.0, 0.0, 0.0, 1.0], atol=atol):
        return False
    rot = arr[:3, :3]
    if not np.allclose(rot.T @ rot, np.eye(3), atol=atol):
        return False
    return bool(np.isclose(np.linalg.det(rot), 1.0, atol=atol))


class BasePoseEstimator(ABC):
    """Abstract contract implemented by all camera pose estimators (COLMAP, MASt3R, etc.).

    Implementations MUST output OpenCV camera-to-world (`c2w`, 4x4, +X right, +Y down,
    +Z forward) poses saved to `out_dir/cameras.json` matching `CamerasDataset`.
    """

    @abstractmethod
    def run(
        self,
        frames_dir: Path,
        out_dir: Path,
        scene_name: str,
        skip_if_exists: bool = False,
    ) -> CamerasDataset:
        """Estimate camera poses for all images in `frames_dir` and write artifacts to `out_dir`."""
