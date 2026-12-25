"""CPU-only unit tests for M3 (`ply_utils.py` & `gsplat_trainer.py`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.core.config import GsplatConfig
from src.core.io_utils import atomic_write_json, load_json
from src.core.ply_utils import (
    GaussianSplatData,
    load_gaussian_ply,
    load_sparse_ply,
    rgb_to_sh0,
    save_gaussian_ply,
    sh0_to_rgb,
)
from src.core.schemas import CameraFrame, CamerasDataset, MetricsManifest
from src.pipeline import gsplat_trainer as gt
from src.pipeline.pose_colmap import ColmapPoint3D, write_sparse_ply


def _make_dummy_splats(num_pts: int = 12, sh_degree: int = 2) -> GaussianSplatData:
    rng = np.random.default_rng(123)
    k = (sh_degree + 1) ** 2 - 1
    quats = rng.normal(size=(num_pts, 4)).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    return GaussianSplatData(
        xyz=rng.normal(size=(num_pts, 3)).astype(np.float32),
        f_dc=rng.normal(size=(num_pts, 3)).astype(np.float32),
        f_rest=rng.normal(size=(num_pts, k, 3)).astype(np.float32),
        opacity=rng.normal(size=(num_pts,)).astype(np.float32),
        scale=rng.normal(loc=-2.0, scale=0.5, size=(num_pts, 3)).astype(np.float32),
        rotation=quats,
    )


def test_rgb_sh0_roundtrip() -> None:
    rgb = np.array([[0.0, 0.5, 1.0], [0.25, 0.75, 0.1]], dtype=np.float32)
    sh0 = rgb_to_sh0(rgb)
    np.testing.assert_allclose(sh0_to_rgb(sh0), rgb, atol=1e-6)


@pytest.mark.parametrize("sh_degree", [0, 2, 3])
def test_gaussian_ply_roundtrip(tmp_path: Path, sh_degree: int) -> None:
    splats = _make_dummy_splats(num_pts=10, sh_degree=sh_degree)
    ply_path = tmp_path / f"scene_deg{sh_degree}.ply"
    save_gaussian_ply(ply_path, splats)
    assert list(tmp_path.glob("*.tmp")) == []

    loaded = load_gaussian_ply(ply_path)
    assert loaded.num_gaussians == 10
    assert loaded.sh_degree == sh_degree
    np.testing.assert_allclose(loaded.xyz, splats.xyz, atol=1e-6)
    np.testing.assert_allclose(loaded.f_dc, splats.f_dc, atol=1e-6)
    np.testing.assert_allclose(loaded.f_rest, splats.f_rest, atol=1e-6)
    np.testing.assert_allclose(loaded.opacity, splats.opacity, atol=1e-6)
    np.testing.assert_allclose(loaded.scale, splats.scale, atol=1e-6)
    np.testing.assert_allclose(loaded.rotation, splats.rotation, atol=1e-6)


def test_load_sparse_ply_from_m2_writer(tmp_path: Path) -> None:
    pts = ColmapPoint3D(
        xyz=np.array([[0.0, 1.0, 2.0], [3.0, -1.0, 0.5]], dtype=np.float32),
        rgb=np.array([[255, 128, 0], [10, 20, 30]], dtype=np.uint8),
    )
    ply_path = tmp_path / "points3D_sparse.ply"
    write_sparse_ply(ply_path, pts)

    xyz, rgb = load_sparse_ply(ply_path)
    np.testing.assert_allclose(xyz, pts.xyz, atol=1e-6)
    np.testing.assert_array_equal(rgb, pts.rgb)


def test_resolve_images_dir_prefers_undistorted(tmp_path: Path) -> None:
    out_dir = tmp_path / "scene"
    frames_dir = out_dir / "frames"
    undist_dir = out_dir / "colmap" / "undistorted" / "images"
    frames_dir.mkdir(parents=True)
    assert gt.resolve_images_dir(out_dir) == frames_dir

    undist_dir.mkdir(parents=True)
    assert gt.resolve_images_dir(out_dir) == undist_dir

    custom = tmp_path / "custom"
    assert gt.resolve_images_dir(out_dir, explicit_frames_dir=custom) == custom


def test_split_train_val_indices() -> None:
    train, val = gt.split_train_val_indices(16, eval_every_n=8)
    assert val == [0, 8]
    assert len(train) == 14

    train_small, val_small = gt.split_train_val_indices(4, eval_every_n=8)
    assert val_small == [0]
    assert train_small == [1, 2, 3]

    train_all, val_none = gt.split_train_val_indices(5, eval_every_n=1)
    assert train_all == [0, 1, 2, 3, 4]
    assert val_none == []


def test_psnr_and_ssim_numpy() -> None:
    rng = np.random.default_rng(7)
    img = rng.uniform(0.0, 1.0, size=(64, 64, 3)).astype(np.float32)
    assert np.isinf(gt.compute_psnr_np(img, img))
    assert gt.compute_ssim_np(img, img) == pytest.approx(1.0, abs=1e-6)

    noisy = np.clip(img + 0.05, 0.0, 1.0)
    assert gt.compute_psnr_np(noisy, img) > 20.0
    assert gt.compute_ssim_np(noisy, img) < 1.0


def test_init_and_cap_gaussians() -> None:
    rng = np.random.default_rng(9)
    xyz = rng.normal(size=(20, 3)).astype(np.float32)
    rgb = rng.integers(0, 256, size=(20, 3), dtype=np.uint8)
    splats = gt.init_gaussians_from_sparse(xyz, rgb, sh_degree=2, init_opacity=0.1)
    assert splats.num_gaussians == 20
    assert splats.sh_degree == 2
    assert splats.f_rest.shape == (20, 8, 3)
    np.testing.assert_allclose(splats.rotation[:, 0], 1.0)
    assert np.all(np.isfinite(splats.scale))

    # Give distinct opacities and verify cap retains the highest ones
    splats.opacity = np.arange(20, dtype=np.float32)
    capped = gt.cap_gaussians_data(splats, max_gaussians=5)
    assert capped.num_gaussians == 5
    np.testing.assert_array_equal(capped.opacity, np.array([15, 16, 17, 18, 19], dtype=np.float32))


def test_train_gsplat_orchestration_and_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "outputs" / "demo"
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True)

    identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    cameras = CamerasDataset(
        scene_name="demo",
        total_input_frames=2,
        registered_ratio=1.0,
        frames=[
            CameraFrame(
                id=i,
                file_name=f"frame_{i + 1:04d}.jpg",
                width=64,
                height=64,
                fx=50.0,
                fy=50.0,
                cx=32.0,
                cy=32.0,
                c2w=identity,
            )
            for i in range(2)
        ],
    )
    atomic_write_json(out_dir / "cameras.json", cameras)
    write_sparse_ply(
        out_dir / "points3D_sparse.ply",
        ColmapPoint3D(
            xyz=np.array([[0.0, 0.0, 2.0], [1.0, 0.0, 2.0]], dtype=np.float32),
            rgb=np.array([[200, 100, 50], [50, 100, 200]], dtype=np.uint8),
        ),
    )

    fake_trained = _make_dummy_splats(num_pts=8, sh_degree=2)
    calls = {"count": 0}

    def fake_train(**kwargs: object) -> tuple[GaussianSplatData, float, float, float, int, int]:
        calls["count"] += 1
        return fake_trained, 27.5, 0.91, 0.14, 1, 1

    monkeypatch.setattr(gt, "_run_torch_training", fake_train)

    cfg = GsplatConfig(steps=100, sh_degree=2, eval_every_n=8, max_gaussians=1000, save_ply=True)
    res = gt.train_gsplat(out_dir=out_dir, scene_name="demo", cfg=cfg, device="cpu")
    assert calls["count"] == 1
    assert res.ply_path is not None and res.ply_path.is_file()
    assert res.num_gaussians == 8
    assert res.psnr == pytest.approx(27.5)
    assert res.ssim == pytest.approx(0.91)
    assert res.lpips == pytest.approx(0.14)

    metrics = MetricsManifest.model_validate(load_json(out_dir / "metrics.json"))
    assert metrics.psnr == pytest.approx(27.5)
    assert metrics.ssim == pytest.approx(0.91)
    assert metrics.lpips == pytest.approx(0.14)
    assert metrics.ply_size_mb is not None and metrics.ply_size_mb > 0.0
    m3 = next(s for s in metrics.stages if s.stage == "M3_gsplat_trainer")
    assert m3.status == "ok"

    # Second run with skip_if_exists must not invoke training again
    res_skip = gt.train_gsplat(
        out_dir=out_dir, scene_name="demo", cfg=cfg, device="cpu", skip_if_exists=True
    )
    assert calls["count"] == 1
    assert res_skip.psnr == pytest.approx(27.5)
    metrics_after = MetricsManifest.model_validate(load_json(out_dir / "metrics.json"))
    m3_after = next(s for s in metrics_after.stages if s.stage == "M3_gsplat_trainer")
    assert m3_after.status == "skipped"
