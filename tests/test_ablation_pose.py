"""CPU-only tests for controlled Ablation 3 (`scripts/run_ablation_pose.py`)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts import run_ablation_pose as ap
from src.core.io_utils import atomic_write_json
from src.core.schemas import (
    CameraFrame,
    CamerasDataset,
    MetricsManifest,
    ScaleInfo,
    StageMetrics,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _rot_y(deg: float) -> np.ndarray:
    t = np.deg2rad(deg)
    return np.array(
        [[np.cos(t), 0.0, np.sin(t)], [0.0, 1.0, 0.0], [-np.sin(t), 0.0, np.cos(t)]],
        dtype=np.float64,
    )


def _make_cameras_dataset(
    scene_name: str,
    estimator: str,
    c2w_list: list[np.ndarray],
    names: list[str],
    total_input: int | None = None,
) -> CamerasDataset:
    frames = [
        CameraFrame(
            id=i,
            file_name=nm,
            width=1280,
            height=720,
            fx=1000.0,
            fy=1000.0,
            cx=640.0,
            cy=360.0,
            c2w=mat.tolist(),
        )
        for i, (nm, mat) in enumerate(zip(names, c2w_list, strict=True))
    ]
    denom = max(total_input or len(frames), len(frames), 1)
    return CamerasDataset(
        scene_name=scene_name,
        camera_model="PINHOLE",
        source_estimator=estimator,
        total_input_frames=denom,
        registered_ratio=len(frames) / float(denom),
        frames=frames,
    )


def _create_pose_ring(num: int = 8, radius: float = 2.0) -> list[np.ndarray]:
    mats: list[np.ndarray] = []
    for i in range(num):
        ang = 2.0 * np.pi * i / num
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = _rot_y(np.rad2deg(ang))
        c2w[:3, 3] = [radius * np.cos(ang), 0.2 * np.sin(ang), radius * np.sin(ang)]
        mats.append(c2w)
    return mats


def test_umeyama_sim3_align_exact_and_noisy() -> None:
    rng = np.random.default_rng(123)
    dst = rng.uniform(-2.0, 2.0, size=(12, 3))
    true_scale = 2.5
    true_r = _rot_y(37.0)
    true_t = np.array([1.2, -0.8, 0.4], dtype=np.float64)
    # Construct src such that true_scale * true_r @ src + true_t = dst
    src = ((dst - true_t) @ true_r) / true_scale

    est_s, est_r, est_t = ap.umeyama_sim3_align(src, dst)
    assert est_s == pytest.approx(true_scale, rel=1e-6)
    np.testing.assert_allclose(est_r, true_r, atol=1e-6)
    np.testing.assert_allclose(est_t, true_t, atol=1e-6)
    assert np.linalg.det(est_r) == pytest.approx(1.0, abs=1e-6)

    with pytest.raises(ValueError):
        ap.umeyama_sim3_align(src[:2], dst[:2])


def test_compute_pose_agreement_exact_sim3_and_noise() -> None:
    col_mats = _create_pose_ring(num=8, radius=2.0)
    names = [f"frame_{i + 1:04d}.jpg" for i in range(8)]

    # Apply exact inverse Sim(3): COLMAP = 0.5 * R @ MASt3R + t
    s_col_from_mas = 0.5
    r_col_from_mas = _rot_y(-42.0)
    t_col_from_mas = np.array([0.3, -0.4, 1.1], dtype=np.float64)

    mas_mats: list[np.ndarray] = []
    for c2w in col_mats:
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = r_col_from_mas.T @ c2w[:3, :3]
        m[:3, 3] = (r_col_from_mas.T @ (c2w[:3, 3] - t_col_from_mas)) / s_col_from_mas
        mas_mats.append(m)

    col_ds = _make_cameras_dataset("s", "colmap", col_mats, names)
    mas_ds = _make_cameras_dataset("s", "mast3r", mas_mats, names)
    pa = ap.compute_pose_agreement(col_ds, mas_ds, colmap_scale_m=0.4)
    assert pa["num_common_frames"] == 8
    assert pa["sim3_scale"] == pytest.approx(0.5, rel=1e-5)
    assert pa["ate_rmse_units"] == pytest.approx(0.0, abs=1e-5)
    assert pa["ate_rmse_cm"] == pytest.approx(0.0, abs=1e-3)
    assert pa["rot_err_mean_deg"] == pytest.approx(0.0, abs=1e-3)

    # Inject a known 0.1 unit translation shift on one camera center (orthogonal outlier)
    mas_mats_noisy = [m.copy() for m in mas_mats]
    mas_mats_noisy[0][:3, 3] += np.array([0.2, 0.0, 0.0])
    mas_ds_noisy = _make_cameras_dataset("s", "mast3r", mas_mats_noisy, names)
    pa_noisy = ap.compute_pose_agreement(col_ds, mas_ds_noisy, colmap_scale_m=0.4)
    assert pa_noisy["ate_rmse_units"] > 0.01
    assert pa_noisy["ate_rmse_cm"] is not None and pa_noisy["ate_rmse_cm"] > 0.4


def test_compare_colmap_vs_mast3r_and_save_reports(tmp_path: Path) -> None:
    col_dir = tmp_path / "demo_colmap"
    mas_dir = tmp_path / "demo_mast3r"
    col_dir.mkdir()
    mas_dir.mkdir()

    col_mats = _create_pose_ring(num=6, radius=1.5)
    names = [f"frame_{i + 1:04d}.jpg" for i in range(6)]
    atomic_write_json(
        col_dir / "cameras.json",
        _make_cameras_dataset("demo_colmap", "colmap", col_mats[:5], names[:5], total_input=6),
    )
    atomic_write_json(
        mas_dir / "cameras.json",
        _make_cameras_dataset("demo_mast3r", "mast3r", col_mats, names, total_input=6),
    )
    atomic_write_json(
        col_dir / "scale_info.json",
        ScaleInfo(method="aruco", scale_factor=0.5, num_observations=10),
    )
    atomic_write_json(
        col_dir / "metrics.json",
        MetricsManifest(
            scene_name="demo_colmap",
            psnr=29.2,
            ssim=0.91,
            lpips=0.11,
            stages=[
                StageMetrics(
                    stage="M2_pose_colmap",
                    duration_s=85.0,
                    peak_vram_gb=0.0,
                    extra={"num_sparse_points": 12450},
                ),
                StageMetrics(stage="M3_gsplat", duration_s=420.0, peak_vram_gb=6.8),
            ],
        ),
    )
    atomic_write_json(
        mas_dir / "metrics.json",
        MetricsManifest(
            scene_name="demo_mast3r",
            psnr=27.8,
            ssim=0.88,
            lpips=0.15,
            stages=[
                StageMetrics(
                    stage="M2_pose_mast3r",
                    duration_s=38.0,
                    peak_vram_gb=11.4,
                    extra={"num_sparse_points": 50000},
                ),
                StageMetrics(stage="M3_gsplat", duration_s=410.0, peak_vram_gb=7.1),
            ],
        ),
    )

    summary = ap.compare_colmap_vs_mast3r(col_dir, mas_dir)
    md = ap.format_ablation3_markdown(summary)
    assert "COLMAP" in md and "MASt3R" in md
    assert "29.2" in md and "27.8" in md
    assert "Sim(3) Umeyama" in md

    md_p, csv_p, json_p = ap.save_ablation3_outputs(summary, tmp_path / "report")
    assert md_p.is_file() and csv_p.is_file() and json_p.is_file()
    assert "M2_pose_colmap" not in csv_p.read_text(encoding="utf-8")
    assert "COLMAP" in csv_p.read_text(encoding="utf-8")
    assert "MASt3R" in csv_p.read_text(encoding="utf-8")


def test_prepare_shared_frames_and_command_builder(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    (shared / "frames").mkdir(parents=True)
    (shared / "frames" / "frame_0001.jpg").write_bytes(b"img")
    (shared / "frames_meta.json").write_text("{}", encoding="utf-8")

    variant = tmp_path / "variant"
    ap.prepare_shared_frames(shared, variant)
    assert (variant / "frames" / "frame_0001.jpg").is_file()
    assert (variant / "frames_meta.json").is_file()

    cmds = ap.build_ablation3_commands(
        scene_name="desk",
        shared_dir=shared,
        colmap_dir=tmp_path / "desk_colmap",
        mast3r_dir=tmp_path / "desk_mast3r",
        colmap_config=Path("configs/default.yaml"),
        mast3r_config=Path("configs/ablation_mast3r.yaml"),
        video_path=Path("data/raw/desk.mp4"),
        device="cuda",
        steps=7000,
        scene_graph="swin-5",
        skip_if_exists=True,
        python_executable="python",
    )
    step_names = [name for name, _ in cmds]
    assert step_names == ["M1_shared_ingest", "M2_COLMAP", "M3_COLMAP", "M2_MASt3R", "M3_MASt3R"]
    cmd_map = dict(cmds)
    assert "src.pipeline.pose_colmap" in cmd_map["M2_COLMAP"]
    assert "src.pipeline.pose_mast3r" in cmd_map["M2_MASt3R"]
    assert "--scene-graph" in cmd_map["M2_MASt3R"]
    assert "--steps" in cmd_map["M3_COLMAP"] and "7000" in cmd_map["M3_MASt3R"]


def test_run_ablation_pose_cli_help_and_dry_run() -> None:
    p_help = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_ablation_pose.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_help.returncode == 0, p_help.stderr

    p_dry = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_ablation_pose.py"),
            "--video",
            "data/raw/demo.mp4",
            "--scene",
            "demo",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_dry.returncode == 0, p_dry.stderr
