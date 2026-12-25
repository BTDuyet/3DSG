"""CPU-only unit tests for M2 (pose_base.py & pose_colmap.py)."""

from __future__ import annotations

import logging
import struct
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from src.core.config import PoseConfig
from src.core.io_utils import load_json
from src.core.schemas import CamerasDataset, MetricsManifest
from src.pipeline.pose_base import is_valid_c2w, qvec_to_rotmat, w2c_to_c2w
from src.pipeline.pose_colmap import (
    ColmapPoint3D,
    ColmapPoseEstimator,
    convert_colmap_model,
    write_sparse_ply,
)


def _write_synthetic_colmap_model(
    model_dir: Path,
    *,
    num_images: int = 2,
    model_id: int = 4,  # OPENCV
) -> None:
    """Write minimal valid COLMAP cameras.bin, images.bin, points3D.bin files."""
    model_dir.mkdir(parents=True, exist_ok=True)

    # cameras.bin
    with (model_dir / "cameras.bin").open("wb") as fh:
        fh.write(struct.pack("<Q", 1))
        if model_id == 4:  # OPENCV: fx, fy, cx, cy, k1, k2, p1, p2
            params = (900.0, 910.0, 640.0, 360.0, -0.02, 0.01, 0.001, -0.001)
        elif model_id == 2:  # SIMPLE_RADIAL: f, cx, cy, k
            params = (850.0, 640.0, 360.0, -0.015)
        elif model_id == 1:  # PINHOLE: fx, fy, cx, cy
            params = (900.0, 900.0, 640.0, 360.0)
        else:
            raise ValueError(f"Unsupported test model_id={model_id}")
        fh.write(struct.pack("<iiQQ", 1, model_id, 1280, 720))
        fh.write(struct.pack(f"<{len(params)}d", *params))

    # images.bin
    with (model_dir / "images.bin").open("wb") as fh:
        fh.write(struct.pack("<Q", num_images))
        for i in range(num_images):
            image_id = i + 1
            if i == 0:
                qvec = (1.0, 0.0, 0.0, 0.0)
                tvec = (0.0, 0.0, 0.0)
            else:
                # 90-degree rotation around Z + translation
                s = float(np.sqrt(0.5))
                qvec = (s, 0.0, 0.0, s)
                tvec = (1.0, 2.0, 3.0)
            fh.write(struct.pack("<i", image_id))
            fh.write(struct.pack("<4d", *qvec))
            fh.write(struct.pack("<3d", *tvec))
            fh.write(struct.pack("<i", 1))  # camera_id
            fh.write(f"frame_{i + 1:04d}.jpg\x00".encode("utf-8"))
            # Add 2 dummy 2D keypoints to exercise skip seeking
            fh.write(struct.pack("<Q", 2))
            for kp in range(2):
                fh.write(struct.pack("<ddq", float(kp * 10), float(kp * 20), -1))

    # points3D.bin
    with (model_dir / "points3D.bin").open("wb") as fh:
        fh.write(struct.pack("<Q", 2))
        pts = [
            (1, 1.0, 2.0, 3.0, 255, 0, 128, 0.25, [(1, 0), (2, 1)]),
            (2, -1.5, 0.5, 4.2, 10, 200, 30, 0.50, [(1, 1)]),
        ]
        for pid, x, y, z, r, g, b, err, track in pts:
            fh.write(struct.pack("<QdddBBBdQ", pid, x, y, z, r, g, b, err, len(track)))
            for img_id, p2d_idx in track:
                fh.write(struct.pack("<ii", img_id, p2d_idx))


def test_pose_math_helpers() -> None:
    rot_id = qvec_to_rotmat(np.array([1.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(rot_id, np.eye(3), atol=1e-12)

    s = np.sqrt(0.5)
    rot_z90 = qvec_to_rotmat(np.array([s, 0.0, 0.0, s]))
    t = np.array([1.5, -2.0, 3.25])
    c2w = w2c_to_c2w(rot_z90, t)
    assert is_valid_c2w(c2w)

    w2c = np.eye(4)
    w2c[:3, :3] = rot_z90
    w2c[:3, 3] = t
    np.testing.assert_allclose(c2w @ w2c, np.eye(4), atol=1e-12)

    bad_mat = np.eye(4)
    bad_mat[0, 0] = -1.0  # reflection, det = -1
    assert not is_valid_c2w(bad_mat)


def test_convert_colmap_model_opencv_and_ply(tmp_path: Path) -> None:
    sparse_dir = tmp_path / "sparse" / "0"
    _write_synthetic_colmap_model(sparse_dir, num_images=2, model_id=4)

    dataset, points = convert_colmap_model(
        sparse_model_dir=sparse_dir,
        scene_name="test_scene",
        total_input_frames=2,
    )
    assert isinstance(dataset, CamerasDataset)
    assert dataset.camera_model == "OPENCV"
    assert dataset.registered_ratio == pytest.approx(1.0)
    assert len(dataset.frames) == 2
    assert dataset.frames[0].fx == pytest.approx(900.0)
    assert dataset.frames[0].fy == pytest.approx(910.0)
    assert len(dataset.frames[0].distortion) == 4
    for frame in dataset.frames:
        assert is_valid_c2w(np.array(frame.c2w))

    # Verify points3D parsing & PLY binary write
    assert points.xyz.shape == (2, 3)
    assert points.rgb.shape == (2, 3)
    np.testing.assert_allclose(points.xyz[0], [1.0, 2.0, 3.0], atol=1e-5)
    np.testing.assert_array_equal(points.rgb[0], [255, 0, 128])

    ply_path = tmp_path / "points3D_sparse.ply"
    write_sparse_ply(ply_path, points)
    raw = ply_path.read_bytes()
    header_end = raw.index(b"end_header\n") + len(b"end_header\n")
    header_text = raw[:header_end].decode("ascii")
    assert "element vertex 2" in header_text
    dtype = np.dtype(
        [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]
    )
    verts = np.frombuffer(raw[header_end:], dtype=dtype)
    assert len(verts) == 2
    assert verts[0]["x"] == pytest.approx(1.0)
    assert verts[1]["g"] == 200


def test_write_sparse_ply_empty(tmp_path: Path) -> None:
    empty = ColmapPoint3D(
        xyz=np.zeros((0, 3), dtype=np.float32),
        rgb=np.zeros((0, 3), dtype=np.uint8),
    )
    out = write_sparse_ply(tmp_path / "empty.ply", empty)
    assert b"element vertex 0" in out.read_bytes()


def test_colmap_estimator_mock_runner_and_low_ratio_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for i in range(4):
        (frames_dir / f"frame_{i + 1:04d}.jpg").write_bytes(b"fakejpg")

    out_dir = tmp_path / "outputs" / "mock_scene"
    commands_called: list[list[str]] = []

    def fake_runner(cmd: Sequence[str]) -> None:
        cmd_list = list(cmd)
        commands_called.append(cmd_list)
        subcmd = cmd_list[1]
        if subcmd == "mapper":
            _write_synthetic_colmap_model(out_dir / "colmap" / "sparse" / "0", num_images=2, model_id=2)
        elif subcmd == "image_undistorter":
            _write_synthetic_colmap_model(
                out_dir / "colmap" / "undistorted" / "sparse", num_images=2, model_id=1
            )

    cfg = PoseConfig(
        estimator="colmap",
        matcher="sequential",
        camera_model="SIMPLE_RADIAL",
        min_registered_ratio=0.70,
    )
    estimator = ColmapPoseEstimator(cfg, colmap_bin="colmap", undistort=True, runner=fake_runner)

    with caplog.at_level(logging.WARNING):
        dataset = estimator.run(frames_dir=frames_dir, out_dir=out_dir, scene_name="mock_scene")

    assert [c[1] for c in commands_called] == [
        "feature_extractor",
        "sequential_matcher",
        "mapper",
        "image_undistorter",
    ]
    assert dataset.camera_model == "PINHOLE"
    assert dataset.registered_ratio == pytest.approx(0.5)  # 2 / 4
    assert "Low registration ratio" in caplog.text
    assert "pose_mast3r" in caplog.text
    assert (out_dir / "cameras.json").is_file()
    assert (out_dir / "points3D_sparse.ply").is_file()
    assert list(out_dir.rglob("*.tmp")) == []

    # Verify skip_if_exists does not re-run COLMAP
    commands_called.clear()
    skipped = estimator.run(
        frames_dir=frames_dir, out_dir=out_dir, scene_name="mock_scene", skip_if_exists=True
    )
    assert commands_called == []
    assert skipped.registered_ratio == pytest.approx(0.5)
    metrics = MetricsManifest.model_validate(load_json(out_dir / "metrics.json"))
    m2 = next(s for s in metrics.stages if s.stage == "M2_pose_colmap")
    assert m2.status == "skipped"


def test_colmap_estimator_exhaustive_matcher(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for i in range(2):
        (frames_dir / f"frame_{i + 1:04d}.jpg").write_bytes(b"fakejpg")

    out_dir = tmp_path / "out_exh"
    seen: list[str] = []

    def fake_runner(cmd: Sequence[str]) -> None:
        seen.append(cmd[1])
        if cmd[1] == "mapper":
            _write_synthetic_colmap_model(out_dir / "colmap" / "sparse" / "0", num_images=2, model_id=1)

    cfg = PoseConfig(estimator="colmap", matcher="exhaustive", camera_model="PINHOLE")
    estimator = ColmapPoseEstimator(cfg, runner=fake_runner)
    dataset = estimator.run(frames_dir=frames_dir, out_dir=out_dir, scene_name="exh")
    assert seen == ["feature_extractor", "exhaustive_matcher", "mapper"]
    assert dataset.registered_ratio == pytest.approx(1.0)
