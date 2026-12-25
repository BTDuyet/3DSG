"""M2 — COLMAP Pose Estimator adapter with pure-Python binary model parsing.

Runs COLMAP CLI (`feature_extractor` -> `sequential_matcher`/`exhaustive_matcher`
-> `mapper` -> optional `image_undistorter`), parses `cameras.bin`, `images.bin`,
and `points3D.bin` without requiring `pycolmap`, converts poses to unified OpenCV
camera-to-world (`c2w`) 4x4 matrices in `cameras.json`, and exports
`points3D_sparse.ply` atomically.
"""

from __future__ import annotations

import argparse
import shutil
import struct
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from src.core.config import PoseConfig, load_config
from src.core.io_utils import (
    atomic_write_bytes,
    atomic_write_json,
    load_json,
    upsert_stage_metrics,
)
from src.core.logging_utils import get_logger, stage_timer
from src.core.schemas import CameraFrame, CamerasDataset, StageMetrics
from src.pipeline.pose_base import BasePoseEstimator, list_frame_images, qvec_to_rotmat, w2c_to_c2w

logger = get_logger(__name__)

# COLMAP camera model registry: model_id -> (model_name, num_params)
COLMAP_CAMERA_MODELS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}

DISTORTED_MODELS = {"SIMPLE_RADIAL", "RADIAL", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"}

CommandRunner = Callable[[Sequence[str]], object]


@dataclass(frozen=True)
class ColmapCamera:
    camera_id: int
    model_name: str
    width: int
    height: int
    params: tuple[float, ...]


@dataclass(frozen=True)
class ColmapImage:
    image_id: int
    qvec: np.ndarray  # (4,) [qw, qx, qy, qz] w2c
    tvec: np.ndarray  # (3,) w2c
    camera_id: int
    name: str


@dataclass(frozen=True)
class ColmapPoint3D:
    xyz: np.ndarray  # (N, 3) float32
    rgb: np.ndarray  # (N, 3) uint8


def _read_exact(fh: BinaryIO, fmt: str) -> tuple:
    size = struct.calcsize(fmt)
    raw = fh.read(size)
    if len(raw) != size:
        raise ValueError(f"Unexpected EOF reading COLMAP binary (needed {size}, got {len(raw)})")
    return struct.unpack(fmt, raw)


def _read_c_string(fh: BinaryIO) -> str:
    chars = bytearray()
    while True:
        ch = fh.read(1)
        if not ch:
            raise ValueError("Unexpected EOF reading null-terminated string in images.bin")
        if ch == b"\x00":
            break
        chars.extend(ch)
    return chars.decode("utf-8")


def read_cameras_binary(path: str | Path) -> dict[int, ColmapCamera]:
    """Parse COLMAP `cameras.bin` into a mapping `{camera_id: ColmapCamera}`."""
    cameras: dict[int, ColmapCamera] = {}
    with Path(path).open("rb") as fh:
        (num_cameras,) = _read_exact(fh, "<Q")
        for _ in range(num_cameras):
            camera_id, model_id, width, height = _read_exact(fh, "<iiQQ")
            if model_id not in COLMAP_CAMERA_MODELS:
                raise ValueError(f"Unsupported COLMAP camera model_id={model_id}")
            model_name, num_params = COLMAP_CAMERA_MODELS[model_id]
            params = _read_exact(fh, f"<{num_params}d")
            cameras[camera_id] = ColmapCamera(
                camera_id=int(camera_id),
                model_name=model_name,
                width=int(width),
                height=int(height),
                params=tuple(float(p) for p in params),
            )
    return cameras


def read_images_binary(path: str | Path) -> dict[int, ColmapImage]:
    """Parse COLMAP `images.bin` into a mapping `{image_id: ColmapImage}`."""
    images: dict[int, ColmapImage] = {}
    with Path(path).open("rb") as fh:
        (num_images,) = _read_exact(fh, "<Q")
        for _ in range(num_images):
            image_id = _read_exact(fh, "<i")[0]
            qvec = np.array(_read_exact(fh, "<4d"), dtype=np.float64)
            tvec = np.array(_read_exact(fh, "<3d"), dtype=np.float64)
            camera_id = _read_exact(fh, "<i")[0]
            name = _read_c_string(fh)
            (num_points2d,) = _read_exact(fh, "<Q")
            # Skip (float64 x, float64 y, int64 point3D_id) = 24 bytes per 2D point
            fh.seek(num_points2d * 24, 1)
            images[int(image_id)] = ColmapImage(
                image_id=int(image_id),
                qvec=qvec,
                tvec=tvec,
                camera_id=int(camera_id),
                name=name,
            )
    return images


def read_points3d_binary(path: str | Path) -> ColmapPoint3D:
    """Parse COLMAP `points3D.bin` into dense `xyz` (float32) and `rgb` (uint8) arrays."""
    xyz_list: list[tuple[float, float, float]] = []
    rgb_list: list[tuple[int, int, int]] = []
    with Path(path).open("rb") as fh:
        (num_points,) = _read_exact(fh, "<Q")
        for _ in range(num_points):
            _pid, x, y, z, r, g, b, _err, track_len = _read_exact(fh, "<QdddBBBdQ")
            fh.seek(track_len * 8, 1)  # int32 image_id, int32 point2D_idx
            xyz_list.append((x, y, z))
            rgb_list.append((r, g, b))

    if not xyz_list:
        return ColmapPoint3D(
            xyz=np.zeros((0, 3), dtype=np.float32),
            rgb=np.zeros((0, 3), dtype=np.uint8),
        )
    return ColmapPoint3D(
        xyz=np.asarray(xyz_list, dtype=np.float32),
        rgb=np.asarray(rgb_list, dtype=np.uint8),
    )


def _extract_intrinsics(cam: ColmapCamera) -> tuple[float, float, float, float, list[float]]:
    name = cam.model_name
    p = cam.params
    if name == "SIMPLE_PINHOLE":
        return p[0], p[0], p[1], p[2], []
    if name == "PINHOLE":
        return p[0], p[1], p[2], p[3], []
    if name == "SIMPLE_RADIAL":
        return p[0], p[0], p[1], p[2], [p[3]]
    if name == "RADIAL":
        return p[0], p[0], p[1], p[2], [p[3], p[4]]
    if name == "OPENCV":
        return p[0], p[1], p[2], p[3], [p[4], p[5], p[6], p[7]]
    if name in ("OPENCV_FISHEYE", "FULL_OPENCV"):
        return p[0], p[1], p[2], p[3], list(p[4:])
    if name in ("SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        return p[0], p[0], p[1], p[2], list(p[3:])
    if name == "FOV":
        return p[0], p[1], p[2], p[3], [p[4]]
    if name == "THIN_PRISM_FISHEYE":
        return p[0], p[1], p[2], p[3], list(p[4:])
    raise ValueError(f"Cannot extract intrinsics for camera model: {name}")


def write_sparse_ply(out_path: str | Path, points: ColmapPoint3D) -> Path:
    """Atomically write sparse 3D points as a binary little-endian PLY file."""
    num_pts = int(points.xyz.shape[0])
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {num_pts}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")

    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )
    vertices = np.empty(num_pts, dtype=dtype)
    if num_pts > 0:
        vertices["x"] = points.xyz[:, 0]
        vertices["y"] = points.xyz[:, 1]
        vertices["z"] = points.xyz[:, 2]
        vertices["red"] = points.rgb[:, 0]
        vertices["green"] = points.rgb[:, 1]
        vertices["blue"] = points.rgb[:, 2]

    return atomic_write_bytes(out_path, header + vertices.tobytes())


def convert_colmap_model(
    sparse_model_dir: str | Path,
    scene_name: str,
    total_input_frames: int,
    *,
    source_estimator: str = "colmap",
) -> tuple[CamerasDataset, ColmapPoint3D]:
    """Convert a COLMAP binary sparse directory into `(CamerasDataset, ColmapPoint3D)`."""
    model_path = Path(sparse_model_dir)
    cameras_bin = model_path / "cameras.bin"
    images_bin = model_path / "images.bin"
    points_bin = model_path / "points3D.bin"

    for required in (cameras_bin, images_bin, points_bin):
        if not required.is_file():
            raise FileNotFoundError(f"Missing COLMAP binary artifact: {required}")

    cameras = read_cameras_binary(cameras_bin)
    images = read_images_binary(images_bin)
    points = read_points3d_binary(points_bin)

    sorted_images = sorted(images.values(), key=lambda im: im.name)
    frames: list[CameraFrame] = []
    camera_model_name = "SIMPLE_RADIAL"

    for idx, img in enumerate(sorted_images):
        cam = cameras[img.camera_id]
        camera_model_name = cam.model_name
        fx, fy, cx, cy, dist = _extract_intrinsics(cam)
        rot_w2c = qvec_to_rotmat(img.qvec)
        c2w = w2c_to_c2w(rot_w2c, img.tvec)
        frames.append(
            CameraFrame(
                id=idx,
                file_name=img.name,
                width=cam.width,
                height=cam.height,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
                c2w=c2w.tolist(),
                distortion=dist,
            )
        )

    denom = max(total_input_frames, len(frames), 1)
    registered_ratio = min(1.0, len(frames) / float(denom))

    dataset = CamerasDataset(
        scene_name=scene_name,
        camera_model=camera_model_name,
        source_estimator=source_estimator,
        total_input_frames=total_input_frames,
        registered_ratio=round(registered_ratio, 6),
        frames=frames,
    )
    return dataset, points


def select_largest_sparse_model(sparse_root: str | Path) -> Path:
    """Pick the COLMAP sparse reconstruction subfolder containing the most registered bytes."""
    root = Path(sparse_root)
    if not root.is_dir():
        raise FileNotFoundError(f"COLMAP sparse directory not found: {root}")
    candidates = [
        d for d in root.iterdir() if d.is_dir() and (d / "images.bin").is_file()
    ]
    if not candidates:
        raise RuntimeError(
            f"COLMAP mapper produced no valid sparse reconstruction in {root}. "
            "Check video overlap/sharpness or try exhaustive matcher / MASt3R."
        )
    return max(candidates, key=lambda d: (d / "images.bin").stat().st_size)


def _default_runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    logger.info("Running command: %s", " ".join(cmd))
    return subprocess.run(list(cmd), check=True, text=True, capture_output=False)


class ColmapPoseEstimator(BasePoseEstimator):
    """COLMAP-based camera pose estimator implementing `BasePoseEstimator`."""

    def __init__(
        self,
        cfg: PoseConfig,
        *,
        colmap_bin: str = "colmap",
        undistort: bool = True,
        single_camera: bool = True,
        runner: CommandRunner | None = None,
    ) -> None:
        self.cfg = cfg
        self.colmap_bin = colmap_bin
        self.undistort = undistort
        self.single_camera = single_camera
        self._runner = runner or _default_runner

    def _resolve_binary(self) -> str:
        # When a mock runner is injected in unit tests, skip requiring local COLMAP binary
        if self._runner is not _default_runner:
            return self.colmap_bin
        resolved = shutil.which(self.colmap_bin)
        if not resolved:
            raise RuntimeError(
                f"COLMAP executable '{self.colmap_bin}' not found on PATH. "
                "Install COLMAP on Linux/Colab (`apt-get install -y colmap`) or run M2 on Colab."
            )
        return resolved

    def _build_commands(
        self,
        exe: str,
        frames_dir: Path,
        colmap_dir: Path,
    ) -> list[list[str]]:
        db_path = colmap_dir / "database.db"
        sparse_dir = colmap_dir / "sparse"
        sparse_dir.mkdir(parents=True, exist_ok=True)

        feat_cmd = [
            exe,
            "feature_extractor",
            "--database_path",
            str(db_path),
            "--image_path",
            str(frames_dir),
            "--ImageReader.camera_model",
            self.cfg.camera_model,
            "--ImageReader.single_camera",
            "1" if self.single_camera else "0",
        ]
        matcher_subcmd = (
            "sequential_matcher" if self.cfg.matcher == "sequential" else "exhaustive_matcher"
        )
        match_cmd = [exe, matcher_subcmd, "--database_path", str(db_path)]
        mapper_cmd = [
            exe,
            "mapper",
            "--database_path",
            str(db_path),
            "--image_path",
            str(frames_dir),
            "--output_path",
            str(sparse_dir),
        ]
        return [feat_cmd, match_cmd, mapper_cmd]

    def run(
        self,
        frames_dir: Path,
        out_dir: Path,
        scene_name: str,
        skip_if_exists: bool = False,
    ) -> CamerasDataset:
        frames_path = Path(frames_dir)
        out_path = Path(out_dir)
        cameras_json = out_path / "cameras.json"
        sparse_ply = out_path / "points3D_sparse.ply"
        metrics_path = out_path / "metrics.json"

        if skip_if_exists and cameras_json.is_file() and sparse_ply.is_file():
            logger.info("[M2:pose_colmap] Outputs already exist at %s — skipping", out_path)
            upsert_stage_metrics(
                metrics_path,
                scene_name,
                StageMetrics(stage="M2_pose_colmap", duration_s=0.0, peak_vram_gb=0.0, status="skipped"),
            )
            return CamerasDataset.model_validate(load_json(cameras_json))

        input_images = list_frame_images(frames_path)
        if not input_images:
            raise FileNotFoundError(f"No frame images found in {frames_path}")

        exe = self._resolve_binary()
        colmap_dir = out_path / "colmap"
        colmap_dir.mkdir(parents=True, exist_ok=True)

        with stage_timer("M2_pose_colmap", logger=logger) as timer:
            for cmd in self._build_commands(exe, frames_path, colmap_dir):
                self._runner(cmd)

            model_dir = select_largest_sparse_model(colmap_dir / "sparse")

            if self.undistort and self.cfg.camera_model in DISTORTED_MODELS:
                undistort_dir = colmap_dir / "undistorted"
                undistort_dir.mkdir(parents=True, exist_ok=True)
                undistort_cmd = [
                    exe,
                    "image_undistorter",
                    "--image_path",
                    str(frames_path),
                    "--input_path",
                    str(model_dir),
                    "--output_path",
                    str(undistort_dir),
                    "--output_type",
                    "COLMAP",
                ]
                self._runner(undistort_cmd)
                undistorted_sparse = undistort_dir / "sparse"
                if (undistorted_sparse / "images.bin").is_file():
                    model_dir = undistorted_sparse

            dataset, points = convert_colmap_model(
                sparse_model_dir=model_dir,
                scene_name=scene_name,
                total_input_frames=len(input_images),
                source_estimator="colmap",
            )

            atomic_write_json(cameras_json, dataset)
            write_sparse_ply(sparse_ply, points)

            if dataset.registered_ratio < self.cfg.min_registered_ratio:
                logger.warning(
                    "[M2:pose_colmap] Low registration ratio: %.1f%% (%d/%d < %.1f%%). "
                    "Suggestion: re-run with `matcher: exhaustive` or switch to `pose_mast3r`.",
                    dataset.registered_ratio * 100.0,
                    len(dataset.frames),
                    len(input_images),
                    self.cfg.min_registered_ratio * 100.0,
                )
            else:
                logger.info(
                    "[M2:pose_colmap] Registered %d/%d frames (%.1f%%), %d sparse 3D points",
                    len(dataset.frames),
                    len(input_images),
                    dataset.registered_ratio * 100.0,
                    points.xyz.shape[0],
                )

        stage_metrics = timer.to_metrics("M2_pose_colmap")
        stage_metrics.extra = {
            "registered_frames": len(dataset.frames),
            "total_input_frames": len(input_images),
            "registered_ratio": dataset.registered_ratio,
            "sparse_points": int(points.xyz.shape[0]),
            "camera_model": dataset.camera_model,
        }
        upsert_stage_metrics(metrics_path, scene_name, stage_metrics)
        return dataset


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="M2: Estimate OpenCV c2w camera poses using COLMAP."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--scene", type=str, default=None, help="Override scene_name from config")
    parser.add_argument("--frames-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--matcher", choices=["sequential", "exhaustive"], default=None)
    parser.add_argument("--no-undistort", action="store_true")
    parser.add_argument("--skip-if-exists", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = load_config(args.config)
    scene_name = args.scene or cfg.scene_name
    out_dir = args.output_dir or (Path("outputs") / scene_name)
    frames_dir = args.frames_dir or (out_dir / "frames")
    pose_cfg = cfg.pose.model_copy(update={"matcher": args.matcher}) if args.matcher else cfg.pose
    estimator = ColmapPoseEstimator(pose_cfg, undistort=not args.no_undistort)
    estimator.run(
        frames_dir=frames_dir,
        out_dir=out_dir,
        scene_name=scene_name,
        skip_if_exists=args.skip_if_exists,
    )


if __name__ == "__main__":
    main()
