"""CPU-only unit tests for Phase 6 (`scripts/run_pipeline.py`, `scripts/evaluate.py`, Colab notebook)."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts import evaluate as ev
from scripts import run_pipeline as rp
from src.core.io_utils import atomic_write_json, atomic_write_npy, load_json
from src.core.ply_utils import GaussianSplatData, save_gaussian_ply
from src.core.schemas import (
    MetricsManifest,
    Object3D,
    ObjectsManifest,
    ScaleInfo,
    StageMetrics,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _build_eval_scene(
    scene_dir: Path,
    *,
    scene_name: str = "eval_box",
    scale_factor: float = 0.5,
    psnr: float = 27.4,
    duration_s: float = 120.0,
    peak_vram_gb: float = 6.5,
) -> Path:
    scene_dir.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(0.0, 1.0, 5, dtype=np.float32)
    gx, gy, gz = np.meshgrid(grid, grid, grid, indexing="ij")
    cube1 = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)  # x in [0, 1]
    cube2 = cube1 + np.array([3.0, 0.0, 0.0], dtype=np.float32)  # x in [3, 4]
    xyz = np.vstack([cube1, cube2])
    n = xyz.shape[0]
    rot = np.zeros((n, 4), dtype=np.float32)
    rot[:, 0] = 1.0

    splats = GaussianSplatData(
        xyz=xyz,
        f_dc=np.zeros((n, 3), dtype=np.float32),
        f_rest=np.zeros((n, 0, 3), dtype=np.float32),
        opacity=np.full((n,), 2.0, dtype=np.float32),
        scale=np.full((n, 3), -2.0, dtype=np.float32),
        rotation=rot,
    )
    save_gaussian_ply(scene_dir / "scene.ply", splats)

    sem_ids = np.zeros((n,), dtype=np.int32)
    sem_ids[:125] = 1
    sem_ids[125:250] = 2
    atomic_write_npy(scene_dir / "semantic_ids.npy", sem_ids)

    embeddings = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    atomic_write_npy(scene_dir / "embeddings.npy", embeddings)

    manifest = ObjectsManifest(
        scene_name=scene_name,
        num_gaussians=n,
        scale_factor=scale_factor,
        objects=[
            Object3D(
                object_id=1,
                num_gaussians=125,
                embedding_index=0,
                centroid_scene=[0.5, 0.5, 0.5],
                centroid_m=[0.25, 0.25, 0.25],
                bbox_min_m=[0.0, 0.0, 0.0],
                bbox_max_m=[0.5, 0.5, 0.5],
                dimensions_cm=[50.0, 50.0, 50.0],
            ),
            Object3D(
                object_id=2,
                num_gaussians=125,
                embedding_index=1,
                centroid_scene=[3.5, 0.5, 0.5],
                centroid_m=[1.75, 0.25, 0.25],
                bbox_min_m=[1.5, 0.0, 0.0],
                bbox_max_m=[2.0, 0.5, 0.5],
                dimensions_cm=[50.0, 50.0, 50.0],
            ),
        ],
    )
    atomic_write_json(scene_dir / "objects.json", manifest)
    atomic_write_json(
        scene_dir / "scale_info.json",
        ScaleInfo(method="aruco", scale_factor=scale_factor, num_observations=8),
    )
    atomic_write_json(
        scene_dir / "metrics.json",
        MetricsManifest(
            scene_name=scene_name,
            psnr=psnr,
            ssim=0.89,
            lpips=0.14,
            render_fps=45.0,
            stages=[
                StageMetrics(stage="M3_gsplat", duration_s=duration_s, peak_vram_gb=peak_vram_gb)
            ],
        ),
    )
    return scene_dir


# ---------------------------------------------------------------------------
# scripts/run_pipeline.py tests
# ---------------------------------------------------------------------------


def test_parse_stage_list_and_command_builder() -> None:
    assert rp.parse_stage_list("all") == list(rp.ALL_STAGES)
    assert rp.parse_stage_list("m6a, m5, m5") == ["m5", "m6a"]
    with pytest.raises(ValueError):
        rp.parse_stage_list("m1,invalid")

    with pytest.raises(ValueError):
        rp.build_stage_commands(
            config_path="configs/default.yaml",
            scene_name="s",
            output_dir="outputs/s",
            stages=["m1"],
            video_path=None,
        )

    cmds = rp.build_stage_commands(
        config_path="configs/default.yaml",
        scene_name="demo",
        output_dir="outputs/demo",
        stages=rp.ALL_STAGES,
        video_path="data/raw/demo.mp4",
        device="cuda",
        steps=7000,
        matcher="exhaustive",
        checkpoint_dir="checkpoints",
        scale_method="metric_depth",
        render_depths=True,
        skip_if_exists=True,
        python_executable="python",
    )
    assert [s for s, _ in cmds] == list(rp.ALL_STAGES)
    cmd_map = dict(cmds)
    assert "--video" in cmd_map["m1"]
    assert "--matcher" in cmd_map["m2"] and "exhaustive" in cmd_map["m2"]
    assert "--steps" in cmd_map["m3"] and "7000" in cmd_map["m3"]
    assert "--checkpoint-dir" in cmd_map["m4"]
    assert "--render-depths" in cmd_map["m5"]
    assert "--method" in cmd_map["m6a"] and "metric_depth" in cmd_map["m6a"]
    assert all("--skip-if-exists" in c for _, c in cmds)


def test_run_pipeline_dry_run_and_cli_help() -> None:
    elapsed = rp.run_pipeline([("m5", [sys.executable, "-c", "raise SystemExit(1)"])], dry_run=True)
    assert elapsed >= 0.0

    for script in ("scripts/run_pipeline.py", "scripts/evaluate.py"):
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / script), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{script} --help failed: {proc.stderr}"


# ---------------------------------------------------------------------------
# scripts/evaluate.py tests
# ---------------------------------------------------------------------------


def test_compute_binary_iou_and_2d_mask_eval(tmp_path: Path) -> None:
    pred = np.zeros((10, 10), dtype=np.uint8)
    gt = np.zeros((10, 10), dtype=np.uint8)
    pred[:5, :10] = 255  # 50 px
    gt[2:7, :10] = 255  # 50 px, overlap 30, union 70
    assert ev.compute_binary_iou(pred > 0, gt > 0) == pytest.approx(30.0 / 70.0, abs=1e-5)

    p_pred = tmp_path / "pred.png"
    p_gt = tmp_path / "gt.png"
    cv2.imwrite(str(p_pred), pred)
    cv2.imwrite(str(p_gt), gt)
    res = ev.evaluate_2d_mask_miou([{"pred": str(p_pred), "gt": str(p_gt)}])
    assert res["miou"] == pytest.approx(30.0 / 70.0 * 100.0, abs=1e-2)


def test_evaluate_scene_metrics_and_update(tmp_path: Path) -> None:
    scene_dir = _build_eval_scene(tmp_path / "scene_a", scale_factor=0.5)

    # Save a 3D GT mask matching object 1 exactly (IoU = 1.0)
    gt_mask_path = tmp_path / "obj1_gt.npy"
    gt_mask = np.zeros((250,), dtype=bool)
    gt_mask[:125] = True
    atomic_write_npy(gt_mask_path, gt_mask)

    def mock_encoder(text: str) -> np.ndarray:
        if "chair" in text.lower():
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)

    report = ev.evaluate_scene(
        scene_dir,
        gt_distances=[
            {"obj_a": 1, "obj_b": 2, "distance_cm": 102.0, "mode": "surface_to_surface"},
            {"obj_a": 1, "obj_b": 2, "distance_cm": 150.0, "mode": "center_to_center"},
        ],
        gt_queries=[
            {"query": "chair", "gt_object_id": 1, "gt_mask_npy": str(gt_mask_path)},
            {"query": "table", "gt_object_id": 2},
        ],
        text_encoder=mock_encoder,
        update_metrics=True,
    )
    # surface_to_surface pred=100.0 (err=2.0 cm), center_to_center pred=150.0 (err=0.0 cm) -> MAE=1.0 cm
    assert report["distance_mae_cm"] == pytest.approx(1.0, abs=1e-2)
    assert report["acc_at_1"] == pytest.approx(100.0)
    assert report["acc_at_3"] == pytest.approx(100.0)
    assert report["miou"] == pytest.approx(100.0)
    assert report["total_duration_min"] == pytest.approx(2.0)
    assert report["peak_vram_gb"] == pytest.approx(6.5)
    assert report["ply_size_mb"] is not None and report["ply_size_mb"] > 0

    updated = MetricsManifest.model_validate(load_json(scene_dir / "metrics.json"))
    assert updated.distance_mae_cm == pytest.approx(1.0, abs=1e-2)
    assert updated.miou == pytest.approx(100.0)


def test_ablation_comparison_markdown_and_csv(tmp_path: Path) -> None:
    d1 = _build_eval_scene(tmp_path / "run_a", scene_name="run_a", psnr=26.1, peak_vram_gb=5.2)
    d2 = _build_eval_scene(tmp_path / "run_b", scene_name="run_b", psnr=28.4, peak_vram_gb=7.8)

    rows = ev.compare_ablation_runs([("low_vram", d1), ("default", d2)])
    md = ev.format_ablation_markdown(rows)
    assert "| low_vram |" in md
    assert "| default |" in md
    assert "26.1" in md and "28.4" in md

    csv_path = ev.write_ablation_csv(tmp_path / "ablation.csv", rows)
    csv_text = csv_path.read_text(encoding="utf-8")
    assert "low_vram" in csv_text and "default" in csv_text


# ---------------------------------------------------------------------------
# Colab notebook & repo docs sanity checks
# ---------------------------------------------------------------------------


def test_colab_notebook_valid_json_and_python_syntax() -> None:
    nb_path = REPO_ROOT / "notebooks" / "colab_pipeline.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 8

    for idx, cell in enumerate(data["cells"]):
        if cell["cell_type"] != "code":
            continue
        lines = []
        for raw_line in cell["source"]:
            stripped = raw_line.lstrip()
            if stripped.startswith(("!", "%")):
                indent = raw_line[: len(raw_line) - len(stripped)]
                lines.append(f"{indent}pass\n" if indent else "\n")
            else:
                lines.append(raw_line)
        ast.parse("".join(lines), filename=f"colab_pipeline_cell_{idx}.py")


def test_dockerfile_and_readme_present() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "EXPOSE 8000 8080" in dockerfile
    assert "uvicorn" in dockerfile

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "scripts/run_pipeline.py" in readme
    assert "scripts/evaluate.py" in readme
    assert "notebooks/colab_pipeline.ipynb" in readme
