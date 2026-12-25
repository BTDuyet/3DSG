"""CPU-only unit tests for Phase 0 core configs, schemas, logging, and atomic I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from src.core import (
    CameraFrame,
    CamerasDataset,
    FrameMeta,
    FramesMetadata,
    MeasureRequest,
    MeasureResponse,
    MetricsManifest,
    Object3D,
    ObjectsManifest,
    QueryRequest,
    QueryResponse,
    ScaleInfo,
    atomic_write_json,
    atomic_write_npy,
    get_peak_vram_gb,
    load_config,
    load_json,
    load_npy,
    stage_timer,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"


@pytest.mark.parametrize(
    "config_name",
    ["default.yaml", "low_vram.yaml", "eval_lerf.yaml"],
)
def test_load_all_yaml_configs(config_name: str) -> None:
    cfg = load_config(CONFIGS_DIR / config_name)
    assert cfg.scene_name
    assert cfg.ingest.max_frames > 0
    assert cfg.gsplat.steps > 0
    assert 0.0 <= cfg.pose.min_registered_ratio <= 1.0
    assert cfg.scale.marker_size_m > 0.0


def test_low_vram_config_is_lighter_than_default() -> None:
    default_cfg = load_config(CONFIGS_DIR / "default.yaml")
    low_cfg = load_config(CONFIGS_DIR / "low_vram.yaml")
    assert low_cfg.ingest.max_long_edge < default_cfg.ingest.max_long_edge
    assert low_cfg.gsplat.max_gaussians < default_cfg.gsplat.max_gaussians
    assert low_cfg.gsplat.steps < default_cfg.gsplat.steps


def test_load_missing_config_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_config(CONFIGS_DIR / "does_not_exist.yaml")


def test_camera_frame_and_dataset_roundtrip() -> None:
    identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    cam = CameraFrame(
        id=0,
        file_name="frame_0001.jpg",
        width=1280,
        height=720,
        fx=900.0,
        fy=900.0,
        cx=640.0,
        cy=360.0,
        c2w=identity,
    )
    dataset = CamerasDataset(
        scene_name="desk_demo_01",
        total_input_frames=100,
        registered_ratio=0.92,
        frames=[cam],
    )
    restored = CamerasDataset.model_validate_json(dataset.model_dump_json())
    assert restored == dataset


def test_camera_frame_rejects_bad_c2w_shape() -> None:
    with pytest.raises(ValidationError):
        CameraFrame(
            id=0,
            file_name="frame_0001.jpg",
            width=1280,
            height=720,
            fx=900.0,
            fy=900.0,
            cx=640.0,
            cy=360.0,
            c2w=[[1.0, 0.0], [0.0, 1.0]],
        )


def test_scale_info_validation() -> None:
    info = ScaleInfo(
        method="aruco",
        scale_factor=0.4285,
        unit="meter",
        num_observations=18,
        std_error_ratio=0.018,
    )
    assert info.method == "aruco"
    assert info.scale_factor == pytest.approx(0.4285)

    with pytest.raises(ValidationError):
        ScaleInfo(method="aruco", scale_factor=-1.0)

    with pytest.raises(ValidationError):
        ScaleInfo(method="invalid_method", scale_factor=0.5)  # type: ignore[arg-type]


def test_objects_manifest_matches_spec_example() -> None:
    obj = Object3D(
        object_id=3,
        num_gaussians=18420,
        embedding_index=2,
        centroid_scene=[0.41, -0.12, 1.85],
        centroid_m=[0.176, -0.051, 0.793],
        bbox_min_m=[-0.04, -0.32, 0.52],
        bbox_max_m=[0.39, 0.21, 1.05],
        dimensions_cm=[43.0, 53.0, 53.0],
        top_views=["frame_0012.jpg", "frame_0034.jpg", "frame_0058.jpg"],
    )
    manifest = ObjectsManifest(
        scene_name="desk_demo_01",
        num_gaussians=412580,
        scale_factor=0.4285,
        objects=[obj],
    )
    restored = ObjectsManifest.model_validate_json(manifest.model_dump_json())
    assert restored.objects[0].object_id == 3
    assert restored.objects[0].dimensions_cm == [43.0, 53.0, 53.0]


def test_object3d_rejects_background_id_and_negative_dims() -> None:
    with pytest.raises(ValidationError):
        Object3D(
            object_id=0,
            num_gaussians=100,
            embedding_index=0,
            centroid_scene=[0.0, 0.0, 0.0],
            centroid_m=[0.0, 0.0, 0.0],
            bbox_min_m=[0.0, 0.0, 0.0],
            bbox_max_m=[1.0, 1.0, 1.0],
            dimensions_cm=[10.0, 10.0, 10.0],
        )

    with pytest.raises(ValidationError):
        Object3D(
            object_id=1,
            num_gaussians=100,
            embedding_index=0,
            centroid_scene=[0.0, 0.0, 0.0],
            centroid_m=[0.0, 0.0, 0.0],
            bbox_min_m=[0.0, 0.0, 0.0],
            bbox_max_m=[1.0, 1.0, 1.0],
            dimensions_cm=[-1.0, 10.0, 10.0],
        )


def test_frames_metadata_and_api_contracts() -> None:
    fm = FramesMetadata(
        scene_name="desk_demo_01",
        video_path="data/raw/desk.mp4",
        source_fps=30.0,
        total_video_frames=900,
        num_selected_frames=1,
        max_long_edge=1280,
        frames=[
            FrameMeta(
                index=0,
                source_frame_idx=0,
                file_name="frame_0001.jpg",
                width=1280,
                height=720,
                laplacian_var=142.5,
                timestamp_s=0.0,
            )
        ],
    )
    assert fm.num_selected_frames == 1

    q_req = QueryRequest(text="wooden chair", top_k=3)
    q_res = QueryResponse(scene_name="desk_demo_01", query=q_req.text, hits=[])
    assert q_res.query == "wooden chair"

    m_req = MeasureRequest(obj_a=1, obj_b=2)
    m_res = MeasureResponse(
        scene_name="desk_demo_01",
        obj_a=m_req.obj_a,
        obj_b=m_req.obj_b,
        mode=m_req.mode,
        distance_m=0.742,
        distance_cm=74.2,
        point_a_m=[0.0, 0.0, 0.0],
        point_b_m=[0.742, 0.0, 0.0],
    )
    assert m_res.distance_cm == pytest.approx(74.2)


def test_atomic_io_json_and_npy(tmp_path: Path) -> None:
    manifest = MetricsManifest(scene_name="desk_demo_01", psnr=28.4, ssim=0.89)
    json_path = tmp_path / "metrics.json"
    atomic_write_json(json_path, manifest)
    assert MetricsManifest.model_validate(load_json(json_path)) == manifest

    arr = np.array([0, 1, 2, 2, 0, 3], dtype=np.int32)
    npy_path = tmp_path / "semantic_ids.npy"
    atomic_write_npy(npy_path, arr)
    loaded = load_npy(npy_path)
    assert loaded.dtype == np.int32
    np.testing.assert_array_equal(loaded, arr)

    # Ensure no lingering temp files
    assert list(tmp_path.glob("*.tmp")) == []


def test_stage_timer_cpu_fallback() -> None:
    with stage_timer("unit_test_stage") as state:
        _ = sum(range(1000))
    metrics = state.to_metrics("unit_test_stage")
    assert metrics.status == "ok"
    assert metrics.duration_s >= 0.0
    assert metrics.peak_vram_gb >= 0.0
    assert get_peak_vram_gb() >= 0.0
