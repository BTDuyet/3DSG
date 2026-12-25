"""CPU-only unit tests for M6 (`scale_calibration.py`, `spatial_reasoning.py`, `generate_aruco.py`)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.generate_aruco import build_printable_a4_sheet, save_aruco_png
from src.core.config import ScaleConfig
from src.core.io_utils import atomic_write_json, atomic_write_npy, load_json
from src.core.ply_utils import GaussianSplatData, save_gaussian_ply
from src.core.schemas import (
    CameraFrame,
    CamerasDataset,
    MetricsManifest,
    Object3D,
    ObjectsManifest,
    ScaleInfo,
)
from src.pipeline import scale_calibration as sc
from src.pipeline.spatial_reasoning import SpatialReasoningEngine


def _look_at_c2w(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Build OpenCV c2w (+X right, +Y down, +Z forward) looking from cam_pos to target."""
    forward = target - cam_pos
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = right
    c2w[:3, 1] = down
    c2w[:3, 2] = forward
    c2w[:3, 3] = cam_pos
    return c2w


def _project_points(cam: CameraFrame, pts_3d: np.ndarray) -> np.ndarray:
    w2c = np.linalg.inv(np.asarray(cam.c2w, dtype=np.float64))
    p_cam = pts_3d @ w2c[:3, :3].T + w2c[:3, 3]
    u = cam.fx * (p_cam[:, 0] / p_cam[:, 2]) + cam.cx
    v = cam.fy * (p_cam[:, 1] / p_cam[:, 2]) + cam.cy
    return np.stack([u, v], axis=-1)


def _build_two_box_scene(scene_dir: Path, scale_factor: float = 0.5) -> Path:
    """Create a synthetic scene with two unit cubes separated along +X by 2.0 scene units.

    Cube 1: x in [0, 1], y in [0, 1], z in [0, 1]  (center x = 0.5)
    Cube 2: x in [3, 4], y in [0, 1], z in [0, 1]  (center x = 3.5)
    At scale_factor = 0.5 m/unit:
      - center_to_center = 3.0 * 0.5 = 1.5 m = 150.0 cm
      - surface_to_surface = 2.0 * 0.5 = 1.0 m = 100.0 cm
    """
    scene_dir.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(0.0, 1.0, 5, dtype=np.float32)
    gx, gy, gz = np.meshgrid(grid, grid, grid, indexing="ij")
    cube1 = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)  # 125 pts
    cube2 = cube1 + np.array([3.0, 0.0, 0.0], dtype=np.float32)  # 125 pts
    bg = np.array([[10.0, 10.0, 10.0], [-5.0, -5.0, 0.0]], dtype=np.float32)
    xyz = np.vstack([cube1, cube2, bg])
    n = xyz.shape[0]
    rot = np.zeros((n, 4), dtype=np.float32)
    rot[:, 0] = 1.0

    splats = GaussianSplatData(
        xyz=xyz,
        f_dc=np.zeros((n, 3), dtype=np.float32),
        f_rest=np.zeros((n, 8, 3), dtype=np.float32),
        opacity=np.full((n,), 3.0, dtype=np.float32),
        scale=np.full((n, 3), -3.0, dtype=np.float32),
        rotation=rot,
    )
    save_gaussian_ply(scene_dir / "scene.ply", splats)

    sem_ids = np.zeros((n,), dtype=np.int32)
    sem_ids[:125] = 1
    sem_ids[125:250] = 2
    atomic_write_npy(scene_dir / "semantic_ids.npy", sem_ids)

    # 3 embeddings: index 0 -> obj 1 ("chair"), index 1 -> dropped 2D obj, index 2 -> obj 2 ("table")
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.9, 0.4359, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    atomic_write_npy(scene_dir / "embeddings.npy", embeddings)

    manifest = ObjectsManifest(
        scene_name="two_boxes",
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
                top_views=["frame_0001.jpg"],
            ),
            Object3D(
                object_id=2,
                num_gaussians=125,
                embedding_index=2,
                centroid_scene=[3.5, 0.5, 0.5],
                centroid_m=[1.75, 0.25, 0.25],
                bbox_min_m=[1.5, 0.0, 0.0],
                bbox_max_m=[2.0, 0.5, 0.5],
                dimensions_cm=[50.0, 50.0, 50.0],
                top_views=["frame_0002.jpg"],
            ),
        ],
    )
    atomic_write_json(scene_dir / "objects.json", manifest)
    atomic_write_json(
        scene_dir / "scale_info.json",
        ScaleInfo(method="aruco", scale_factor=scale_factor, num_observations=10, std_error_ratio=0.01),
    )
    return scene_dir


# ---------------------------------------------------------------------------
# ArUco generation & detection tests
# ---------------------------------------------------------------------------


def test_generate_and_detect_aruco_marker(tmp_path: Path) -> None:
    sheet = build_printable_a4_sheet(marker_id=0, dict_name="DICT_4X4_50", marker_size_cm=10.0, dpi=150)
    corners = sc.detect_aruco_corners(sheet, dict_name="DICT_4X4_50", marker_id=0)
    assert corners is not None
    assert corners.shape == (4, 2)
    # Wrong ID must not match
    assert sc.detect_aruco_corners(sheet, dict_name="DICT_4X4_50", marker_id=7) is None

    out_png = save_aruco_png(
        tmp_path / "aruco.png", marker_id=3, dict_name="DICT_4X4_50", marker_size_cm=10.0, dpi=150
    )
    assert out_png.is_file()
    img = cv2.imread(str(out_png), cv2.IMREAD_GRAYSCALE)
    assert sc.detect_aruco_corners(img, dict_name="DICT_4X4_50", marker_id=3) is not None


# ---------------------------------------------------------------------------
# M6a — scale_calibration.py tests
# ---------------------------------------------------------------------------


def test_triangulate_aruco_scale_exact_synthetic() -> None:
    # Square marker of side 0.25 scene units centered at origin on Z=0 plane
    s = 0.125
    square_3d = np.array(
        [[-s, -s, 0.0], [s, -s, 0.0], [s, s, 0.0], [-s, s, 0.0]],
        dtype=np.float64,
    )
    target = np.array([0.0, 0.0, 0.0])
    cam_positions = [
        np.array([-0.6, 0.1, 1.5]),
        np.array([0.0, -0.2, 1.6]),
        np.array([0.6, 0.1, 1.5]),
    ]
    detections: list[tuple[CameraFrame, np.ndarray]] = []
    for idx, pos in enumerate(cam_positions):
        cam = CameraFrame(
            id=idx,
            file_name=f"frame_{idx + 1:04d}.jpg",
            width=1280,
            height=720,
            fx=1000.0,
            fy=1000.0,
            cx=640.0,
            cy=360.0,
            c2w=_look_at_c2w(pos, target).tolist(),
        )
        uv = _project_points(cam, square_3d)
        detections.append((cam, uv))

    # True physical marker side = 0.10 m, scene side = 0.25 -> scale_factor = 0.40 m/unit
    info = sc.triangulate_aruco_scale(detections, marker_size_m=0.10)
    assert info.method == "aruco"
    assert info.scale_factor == pytest.approx(0.40, abs=1e-4)
    assert info.std_error_ratio < 1e-4
    assert info.num_observations == 3


def test_estimate_metric_depth_scale_robust_to_outliers() -> None:
    rng = np.random.default_rng(5)
    rendered = rng.uniform(0.5, 4.0, size=(40, 40)).astype(np.float32)
    metric = rendered * 2.5
    # Inject 5% corrupt outlier pixels
    metric[:4, :5] = 19.0
    info = sc.estimate_metric_depth_scale([metric, metric], [rendered, rendered])
    assert info.method == "metric_depth"
    assert info.scale_factor == pytest.approx(2.5, rel=1e-3)
    assert info.num_observations == 2


def test_calibrate_scale_manual_rescales_objects_and_skips(tmp_path: Path) -> None:
    scene_dir = _build_two_box_scene(tmp_path / "scene_manual", scale_factor=0.5)
    cfg = ScaleConfig(method="manual")
    info = sc.calibrate_scale(
        scene_dir, "two_boxes", cfg, manual_scale_factor=1.0
    )
    assert info.method == "manual"
    assert info.scale_factor == pytest.approx(1.0)

    manifest = ObjectsManifest.model_validate(load_json(scene_dir / "objects.json"))
    assert manifest.scale_factor == pytest.approx(1.0)
    # Cube 1 dimensions double from 50 cm to 100 cm
    assert manifest.objects[0].dimensions_cm == pytest.approx([100.0, 100.0, 100.0], abs=1e-2)
    assert manifest.objects[0].centroid_m == pytest.approx([0.5, 0.5, 0.5], abs=1e-4)

    # Skip if exists
    info_skip = sc.calibrate_scale(
        scene_dir, "two_boxes", cfg, manual_scale_factor=9.0, skip_if_exists=True
    )
    assert info_skip.scale_factor == pytest.approx(1.0)
    metrics = MetricsManifest.model_validate(load_json(scene_dir / "metrics.json"))
    m6a = next(s for s in metrics.stages if s.stage == "M6a_scale_calibration")
    assert m6a.status == "skipped"


def test_calibrate_scale_aruco_fallback_to_metric_depth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene_dir = _build_two_box_scene(tmp_path / "scene_fb", scale_factor=1.0)
    frames_dir = scene_dir / "frames"
    frames_dir.mkdir()
    blank = np.full((64, 64, 3), 255, dtype=np.uint8)
    for i in range(2):
        cv2.imwrite(str(frames_dir / f"frame_{i + 1:04d}.jpg"), blank)
    cams = CamerasDataset(
        scene_name="two_boxes",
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
                c2w=np.eye(4).tolist(),
            )
            for i in range(2)
        ],
    )
    atomic_write_json(scene_dir / "cameras.json", cams)

    fake_rendered = [np.full((64, 64), 2.0, dtype=np.float32)] * 2
    fake_metric = [np.full((64, 64), 0.8, dtype=np.float32)] * 2

    import src.pipeline.gsplat_trainer as gt_mod

    monkeypatch.setattr(
        gt_mod, "render_views_rgb_and_depth", lambda *a, **kw: ([], fake_rendered)
    )
    monkeypatch.setattr(
        sc, "_predict_depth_anything_v2_metric", lambda *a, **kw: fake_metric
    )

    info = sc.calibrate_scale(scene_dir, "two_boxes", ScaleConfig(method="aruco"), device="cpu")
    assert info.method == "metric_depth"
    assert info.scale_factor == pytest.approx(0.4, abs=1e-4)


# ---------------------------------------------------------------------------
# M6b — spatial_reasoning.py tests
# ---------------------------------------------------------------------------


def test_spatial_reasoning_query_and_distance(tmp_path: Path) -> None:
    scene_dir = _build_two_box_scene(tmp_path / "scene_sr", scale_factor=0.5)

    def mock_encoder(text: str) -> np.ndarray:
        if "chair" in text.lower():
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        if "table" in text.lower():
            return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    engine = SpatialReasoningEngine(scene_dir, text_encoder=mock_encoder)

    # Open-vocabulary query: dropped embedding index 1 must NOT appear
    res_chair = engine.query("wooden chair", top_k=3, score_threshold=0.22)
    assert len(res_chair.hits) == 1
    assert res_chair.hits[0].object_id == 1
    assert res_chair.hits[0].score == pytest.approx(1.0)

    res_table = engine.query("table", top_k=3, score_threshold=0.22)
    assert len(res_table.hits) == 1
    assert res_table.hits[0].object_id == 2

    res_miss = engine.query("banana", top_k=3, score_threshold=0.5)
    assert res_miss.hits == []

    # Center-to-center: (3.5 - 0.5) * 0.5 = 1.5 m = 150.0 cm
    d_c2c = engine.measure_distance(1, 2, mode="center_to_center")
    assert d_c2c.distance_m == pytest.approx(1.5, abs=1e-4)
    assert d_c2c.distance_cm == pytest.approx(150.0, abs=1e-2)

    # Surface-to-surface: closest faces x=1.0 and x=3.0 -> 2.0 * 0.5 = 1.0 m = 100.0 cm
    d_s2s = engine.measure_distance(1, 2, mode="surface_to_surface")
    assert d_s2s.distance_m == pytest.approx(1.0, abs=1e-4)
    assert d_s2s.distance_cm == pytest.approx(100.0, abs=1e-2)
    assert d_s2s.point_a_m[0] == pytest.approx(0.5, abs=1e-4)
    assert d_s2s.point_b_m[0] == pytest.approx(1.5, abs=1e-4)

    # Self-distance = 0
    d_self = engine.measure_distance(1, 1)
    assert d_self.distance_cm == pytest.approx(0.0)

    # Unknown object raises KeyError
    with pytest.raises(KeyError):
        engine.measure_distance(1, 999)

    mask = engine.get_object_gaussian_mask(1)
    assert mask.shape == (252,)
    assert int(np.count_nonzero(mask)) == 125
