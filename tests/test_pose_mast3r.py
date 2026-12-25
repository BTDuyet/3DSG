"""CPU-only unit tests for Ablation 3 (`src/pipeline/pose_mast3r.py` & runner routing)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts import run_pipeline as rp
from src.core.config import PoseConfig, load_config
from src.core.io_utils import load_json
from src.core.ply_utils import load_sparse_ply
from src.core.schemas import CamerasDataset, MetricsManifest
from src.pipeline.pose_base import is_valid_c2w
from src.pipeline.pose_mast3r import (
    Mast3rPoseEstimator,
    Mast3rRawOutput,
    build_cameras_dataset_from_mast3r,
    orthonormalize_c2w,
    rescale_intrinsics,
    subsample_dense_points,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_frames(frames_dir: Path, count: int = 3, size: tuple[int, int] = (1280, 720)) -> list[Path]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i in range(count):
        p = frames_dir / f"frame_{i + 1:04d}.jpg"
        Image.new("RGB", size, color=(i * 60, 120, 200)).save(p)
        paths.append(p)
    return paths


def test_ablation_mast3r_config_valid() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "ablation_mast3r.yaml")
    assert cfg.pose.estimator == "mast3r"
    assert cfg.pose.camera_model == "PINHOLE"


def test_orthonormalize_and_rescale_intrinsics() -> None:
    # Slightly drifted rotation matrix (scaled by 1.03 + small shear)
    theta = np.deg2rad(30.0)
    r_true = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    noisy = np.eye(4, dtype=np.float64)
    noisy[:3, :3] = r_true * 1.03 + np.array([[0.0, 0.01, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    noisy[:3, 3] = [0.5, -0.2, 1.8]
    fixed = orthonormalize_c2w(noisy)
    assert is_valid_c2w(fixed)
    np.testing.assert_allclose(fixed[:3, 3], [0.5, -0.2, 1.8], atol=1e-6)

    # Rescale intrinsics from 512x288 to 1280x720 (exact 2.5x)
    fx, fy, cx, cy = rescale_intrinsics(400.0, (512, 288), (1280, 720))
    assert fx == pytest.approx(1000.0)
    assert fy == pytest.approx(1000.0)
    assert cx == pytest.approx(640.0)
    assert cy == pytest.approx(360.0)

    fx2, fy2, cx2, cy2 = rescale_intrinsics([300.0, 320.0], (512, 288), (1024, 576), (250.0, 140.0))
    assert (fx2, fy2, cx2, cy2) == pytest.approx((600.0, 640.0, 500.0, 280.0))


def test_subsample_dense_points_filters_nan_and_low_conf() -> None:
    xyz = np.array(
        [
            [0.0, 0.0, 1.0],
            [np.nan, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [2.0, 0.0, 1.0],
            [3.0, 0.0, 1.0],
            [4.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    rgb = np.full((6, 3), 200, dtype=np.uint8)
    conf = np.array([10.0, 100.0, 1.0, 2.0, 8.0, 9.0], dtype=np.float32)

    out_xyz, out_rgb = subsample_dense_points(xyz, rgb, conf=conf, conf_percentile=50.0, max_points=2)
    assert out_xyz.shape == (2, 3)
    assert out_rgb.shape == (2, 3)
    assert np.all(np.isfinite(out_xyz))


def test_build_cameras_dataset_and_estimator_run_with_skip(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    out_dir = tmp_path / "out_scene"
    img_paths = _make_frames(frames_dir, count=3, size=(1280, 720))

    def mock_backend(paths: list[Path], **kwargs: object) -> Mast3rRawOutput:
        assert kwargs["scene_graph"] == "complete"  # <= 12 images defaults to complete
        c2ws = np.stack([np.eye(4, dtype=np.float64) for _ in paths], axis=0)
        c2ws[1, :3, 3] = [0.25, 0.0, 0.0]
        c2ws[2, :3, 3] = [0.50, 0.0, 0.0]
        pts = np.random.default_rng(0).uniform(-1.0, 1.0, size=(100, 3)).astype(np.float32)
        rgb = np.full((100, 3), 180, dtype=np.uint8)
        conf = np.linspace(0.5, 5.0, 100, dtype=np.float32)
        return Mast3rRawOutput(
            image_names=[p.name for p in reversed(paths)],  # ensure sorting by filename
            c2w=c2ws[::-1],
            focals=np.full((len(paths),), 400.0, dtype=np.float64),
            proc_sizes=np.tile([[512, 288]], (len(paths), 1)),
            points_xyz=pts,
            points_rgb=rgb,
            points_conf=conf,
        )

    cfg = PoseConfig(estimator="mast3r", camera_model="PINHOLE", matcher="sequential")
    est = Mast3rPoseEstimator(cfg, device="cpu", max_sparse_points=40, backend_fn=mock_backend)
    ds = est.run(frames_dir=frames_dir, out_dir=out_dir, scene_name="mast3r_demo")

    assert ds.source_estimator == "mast3r"
    assert ds.camera_model == "PINHOLE"
    assert ds.registered_ratio == pytest.approx(1.0)
    assert [f.file_name for f in ds.frames] == [p.name for p in img_paths]
    assert ds.frames[0].fx == pytest.approx(1000.0)
    assert ds.frames[0].width == 1280 and ds.frames[0].height == 720
    assert all(is_valid_c2w(np.asarray(f.c2w)) for f in ds.frames)

    # Check artifacts on disk
    loaded_ds = CamerasDataset.model_validate(load_json(out_dir / "cameras.json"))
    assert len(loaded_ds.frames) == 3
    ply_xyz, ply_rgb = load_sparse_ply(out_dir / "points3D_sparse.ply")
    assert ply_xyz.shape == (40, 3) and ply_rgb.shape == (40, 3)

    metrics = MetricsManifest.model_validate(load_json(out_dir / "metrics.json"))
    stage = next(s for s in metrics.stages if s.stage == "M2_pose_mast3r")
    assert stage.status == "ok"
    assert stage.extra["num_sparse_points"] == 40

    # Skip if exists must not invoke backend
    called = False

    def fail_backend(*_a: object, **_kw: object) -> Mast3rRawOutput:
        nonlocal called
        called = True
        raise AssertionError("backend should not run when skip_if_exists=True")

    est_skip = Mast3rPoseEstimator(cfg, device="cpu", backend_fn=fail_backend)
    ds_skip = est_skip.run(frames_dir, out_dir, "mast3r_demo", skip_if_exists=True)
    assert not called
    assert len(ds_skip.frames) == 3
    metrics_after = MetricsManifest.model_validate(load_json(out_dir / "metrics.json"))
    stage_after = next(s for s in metrics_after.stages if s.stage == "M2_pose_mast3r")
    assert stage_after.status == "skipped"


def test_run_pipeline_routes_m2_to_mast3r_and_cli_help() -> None:
    cmds = dict(
        rp.build_stage_commands(
            config_path="configs/ablation_mast3r.yaml",
            scene_name="s_m",
            output_dir="outputs/s_m",
            stages=["m2"],
            device="cuda",
            pose_estimator="mast3r",
            scene_graph="swin-5",
            python_executable="python",
        )
    )
    assert "src.pipeline.pose_mast3r" in cmds["m2"]
    assert "--scene-graph" in cmds["m2"] and "swin-5" in cmds["m2"]
    assert "--device" in cmds["m2"] and "cuda" in cmds["m2"]
    assert "--matcher" not in cmds["m2"]

    proc = subprocess.run(
        [sys.executable, "-m", "src.pipeline.pose_mast3r", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"pose_mast3r --help failed: {proc.stderr}"


def test_missing_mast3r_package_gives_actionable_error(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    _make_frames(frames_dir, count=2, size=(640, 480))
    cfg = PoseConfig(estimator="mast3r", camera_model="PINHOLE")
    est = Mast3rPoseEstimator(cfg, device="cpu")
    with pytest.raises(RuntimeError, match="MASt3R dependencies are not installed"):
        est.run(frames_dir, tmp_path / "out", "demo")


def test_build_cameras_dataset_rejects_unknown_image() -> None:
    raw = Mast3rRawOutput(
        image_names=["missing.jpg"],
        c2w=np.eye(4, dtype=np.float64)[None, ...],
        focals=np.array([400.0]),
        proc_sizes=np.array([[512, 288]]),
        points_xyz=np.zeros((0, 3), dtype=np.float32),
        points_rgb=np.zeros((0, 3), dtype=np.uint8),
    )
    with pytest.raises(KeyError):
        build_cameras_dataset_from_mast3r(
            raw,
            scene_name="s",
            orig_sizes_by_name={"other.jpg": (640, 480)},
            total_input_frames=1,
        )
