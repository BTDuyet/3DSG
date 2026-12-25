"""CPU-only tests for Phase 5 (M7): FastAPI backend (`src/api/app.py`) & Viser helpers (`src/viewer/viser_app.py`)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.core.io_utils import atomic_write_json, atomic_write_npy
from src.core.ply_utils import GaussianSplatData, rgb_to_sh0, save_gaussian_ply
from src.core.schemas import (
    MeasureResponse,
    MetricsManifest,
    Object3D,
    ObjectsManifest,
    ScaleInfo,
)
from src.viewer.viser_app import (
    build_bbox_line_segments,
    build_scene_render_buffers,
    compute_measurement_segment,
    format_distance_label,
    format_object_option,
    quaternions_and_scales_to_covariances,
    resolve_render_mode,
)


def _create_synthetic_scene(scene_dir: Path, *, scene_name: str = "two_boxes", scale_factor: float = 0.5) -> Path:
    """Create a synthetic two-cube scene (125 pts each + 2 background pts) on disk."""
    scene_dir.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(0.0, 1.0, 5, dtype=np.float32)
    gx, gy, gz = np.meshgrid(grid, grid, grid, indexing="ij")
    cube1 = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)  # x in [0, 1]
    cube2 = cube1 + np.array([3.0, 0.0, 0.0], dtype=np.float32)  # x in [3, 4]
    bg = np.array([[10.0, 10.0, 10.0], [-5.0, -5.0, 0.0]], dtype=np.float32)
    xyz = np.vstack([cube1, cube2, bg])
    n = xyz.shape[0]

    rgb = np.full((n, 3), 0.5, dtype=np.float32)
    rot = np.zeros((n, 4), dtype=np.float32)
    rot[:, 0] = 1.0

    splats = GaussianSplatData(
        xyz=xyz,
        f_dc=rgb_to_sh0(rgb),
        f_rest=np.zeros((n, 8, 3), dtype=np.float32),
        opacity=np.full((n,), 2.0, dtype=np.float32),  # sigmoid ~ 0.88
        scale=np.full((n, 3), -2.0, dtype=np.float32),
        rotation=rot,
    )
    save_gaussian_ply(scene_dir / "scene.ply", splats)

    sem_ids = np.zeros((n,), dtype=np.int32)
    sem_ids[:125] = 1
    sem_ids[125:250] = 2
    atomic_write_npy(scene_dir / "semantic_ids.npy", sem_ids)

    embeddings = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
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
                top_views=["frame_0001.jpg"],
                label="chair",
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
                top_views=["frame_0002.jpg"],
            ),
        ],
    )
    atomic_write_json(scene_dir / "objects.json", manifest)
    atomic_write_json(
        scene_dir / "scale_info.json",
        ScaleInfo(method="aruco", scale_factor=scale_factor, num_observations=12, std_error_ratio=0.01),
    )
    return scene_dir


def _mock_encoder(text: str) -> np.ndarray:
    lower = text.lower()
    if "chair" in lower:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    if "table" in lower:
        return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)


# ---------------------------------------------------------------------------
# M7a — FastAPI endpoint tests
# ---------------------------------------------------------------------------


def test_health_and_scenes_discovery(tmp_path: Path) -> None:
    _create_synthetic_scene(tmp_path / "demo_scene", scene_name="demo_scene")
    # Incomplete directory must be ignored by GET /scenes
    incomplete = tmp_path / "partial_scene"
    incomplete.mkdir()
    (incomplete / "scene.ply").write_bytes(b"incomplete")

    app = create_app(tmp_path, text_encoder_factory=lambda _sid: _mock_encoder)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["scenes_count"] == 1
    assert body["device"] == "cpu"

    scenes = client.get("/scenes")
    assert scenes.status_code == 200
    data = scenes.json()
    assert len(data) == 1
    assert data[0]["scene_id"] == "demo_scene"
    assert data[0]["num_gaussians"] == 252
    assert data[0]["num_objects"] == 2
    assert data[0]["scale_method"] == "aruco"


def test_objects_scale_and_metrics_endpoints(tmp_path: Path) -> None:
    scene_dir = _create_synthetic_scene(tmp_path / "demo_scene")
    app = create_app(tmp_path, text_encoder_factory=lambda _sid: _mock_encoder)
    client = TestClient(app)

    objs = client.get("/scenes/demo_scene/objects")
    assert objs.status_code == 200
    assert len(objs.json()["objects"]) == 2

    scale = client.get("/scenes/demo_scene/scale")
    assert scale.status_code == 200
    assert scale.json()["method"] == "aruco"
    assert scale.json()["scale_factor"] == pytest.approx(0.5)

    # Absent metrics.json -> 404
    assert client.get("/scenes/demo_scene/metrics").status_code == 404

    # Present metrics.json -> 200
    atomic_write_json(
        scene_dir / "metrics.json",
        MetricsManifest(scene_name="demo_scene", psnr=28.5, ssim=0.91),
    )
    metrics = client.get("/scenes/demo_scene/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["psnr"] == pytest.approx(28.5)


def test_query_and_measure_endpoints(tmp_path: Path) -> None:
    _create_synthetic_scene(tmp_path / "demo_scene", scale_factor=0.5)
    app = create_app(tmp_path, text_encoder_factory=lambda _sid: _mock_encoder)
    client = TestClient(app)

    q_chair = client.post(
        "/scenes/demo_scene/query",
        json={"text": "wooden chair", "top_k": 3, "score_threshold": 0.22},
    )
    assert q_chair.status_code == 200
    hits = q_chair.json()["hits"]
    assert len(hits) == 1
    assert hits[0]["object_id"] == 1
    assert hits[0]["score"] == pytest.approx(1.0)

    q_miss = client.post(
        "/scenes/demo_scene/query",
        json={"text": "banana", "top_k": 3, "score_threshold": 0.5},
    )
    assert q_miss.status_code == 200
    assert q_miss.json()["hits"] == []

    # center_to_center: (3.5 - 0.5) * 0.5 = 1.5 m = 150.0 cm
    m_c2c = client.post(
        "/scenes/demo_scene/measure",
        json={"obj_a": 1, "obj_b": 2, "mode": "center_to_center"},
    )
    assert m_c2c.status_code == 200
    assert m_c2c.json()["distance_cm"] == pytest.approx(150.0, abs=1e-2)

    # surface_to_surface: (3.0 - 1.0) * 0.5 = 1.0 m = 100.0 cm
    m_s2s = client.post(
        "/scenes/demo_scene/measure",
        json={"obj_a": 1, "obj_b": 2, "mode": "surface_to_surface"},
    )
    assert m_s2s.status_code == 200
    assert m_s2s.json()["distance_cm"] == pytest.approx(100.0, abs=1e-2)

    # Self-distance = 0
    m_self = client.post(
        "/scenes/demo_scene/measure",
        json={"obj_a": 1, "obj_b": 1, "mode": "surface_to_surface"},
    )
    assert m_self.status_code == 200
    assert m_self.json()["distance_cm"] == pytest.approx(0.0)


def test_api_error_handling_and_path_safety(tmp_path: Path) -> None:
    _create_synthetic_scene(tmp_path / "demo_scene")

    def missing_encoder(_text: str) -> np.ndarray:
        raise ImportError("torch not installed")

    app = create_app(tmp_path, text_encoder_factory=lambda _sid: missing_encoder)
    client = TestClient(app)

    # Missing encoder -> 503 Service Unavailable
    q_err = client.post("/scenes/demo_scene/query", json={"text": "chair"})
    assert q_err.status_code == 503

    # Missing scene -> 404
    assert client.get("/scenes/nonexistent/objects").status_code == 404

    # Incomplete scene -> 404
    partial = tmp_path / "partial"
    partial.mkdir()
    assert client.get("/scenes/partial/objects").status_code == 404

    # Unknown object -> 404
    m_404 = client.post(
        "/scenes/demo_scene/measure",
        json={"obj_a": 1, "obj_b": 999},
    )
    assert m_404.status_code == 404

    # Invalid mode -> 422
    m_422 = client.post(
        "/scenes/demo_scene/measure",
        json={"obj_a": 1, "obj_b": 2, "mode": "invalid_mode"},
    )
    assert m_422.status_code == 422

    # Path traversal blocked (400 or 404)
    trav = client.get("/scenes/..%2Fsecret/objects")
    assert trav.status_code in (400, 404)
    trav_dot = client.get("/scenes/..secret/objects")
    assert trav_dot.status_code == 400


# ---------------------------------------------------------------------------
# M7b — Pure-CPU Viser helper tests
# ---------------------------------------------------------------------------


def test_quaternions_and_scales_to_covariances() -> None:
    # 90 deg rotation around Z: w=cos(pi/4), z=sin(pi/4)
    c = float(np.sqrt(0.5))
    q = np.array([[c, 0.0, 0.0, c], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    log_s = np.log(np.array([[2.0, 1.0, 0.5], [1.0, 1.0, 1.0]], dtype=np.float32))
    cov = quaternions_and_scales_to_covariances(q, log_s, scale_factor=0.5)

    assert cov.shape == (2, 3, 3)
    # After 90 deg Z rotation, local X (2*0.5=1.0) maps to Y, local Y (1*0.5=0.5) maps to X
    expected_0 = np.diag([0.25, 1.0, 0.0625])
    np.testing.assert_allclose(cov[0], expected_0, atol=1e-5)
    # Zero quaternion falls back safely to identity
    expected_1 = np.diag([0.25, 0.25, 0.25])
    np.testing.assert_allclose(cov[1], expected_1, atol=1e-5)
    # Symmetric check
    np.testing.assert_allclose(cov, cov.swapaxes(-1, -2), atol=1e-6)


def test_build_scene_render_buffers_modes_and_downsampling() -> None:
    n = 10
    xyz = np.arange(n * 3, dtype=np.float32).reshape(n, 3)
    rot = np.zeros((n, 4), dtype=np.float32)
    rot[:, 0] = 1.0
    splats = GaussianSplatData(
        xyz=xyz,
        f_dc=rgb_to_sh0(np.full((n, 3), 0.4, dtype=np.float32)),
        f_rest=np.zeros((n, 0, 3), dtype=np.float32),
        opacity=np.zeros((n,), dtype=np.float32),  # sigmoid == 0.5
        scale=np.zeros((n, 3), dtype=np.float32),
        rotation=rot,
    )
    sem_ids = np.array([0, 0, 1, 1, 1, 2, 2, 0, 0, 0], dtype=np.int32)

    # Reset keeps all points untouched
    buf_reset = build_scene_render_buffers(splats, sem_ids, mode="reset", scale_factor=0.5)
    assert buf_reset.centers_m.shape == (10, 3)
    np.testing.assert_allclose(buf_reset.centers_m, xyz * 0.5)
    np.testing.assert_allclose(buf_reset.opacities, 0.5, atol=1e-5)

    # Highlight boosts selected opacity to 1.0, tints color, dims background by bg_opacity
    buf_hl = build_scene_render_buffers(
        splats,
        sem_ids,
        mode="highlight",
        selected_object_ids=[1],
        bg_opacity=0.2,
        include_covariances=True,
    )
    assert buf_hl.covariances_m is not None and buf_hl.covariances_m.shape == (10, 3, 3)
    assert np.allclose(buf_hl.opacities[sem_ids == 1], 1.0)
    assert np.allclose(buf_hl.opacities[sem_ids != 1], 0.1, atol=1e-5)
    assert not np.allclose(buf_hl.colors_rgb[sem_ids == 1], buf_reset.colors_rgb[sem_ids == 1])
    np.testing.assert_allclose(buf_hl.colors_rgb[sem_ids == 0], buf_reset.colors_rgb[sem_ids == 0])

    # Isolate keeps only selected object Gaussians
    buf_iso = build_scene_render_buffers(splats, sem_ids, mode="isolate", selected_object_ids=[1, 2])
    assert buf_iso.visible_indices.tolist() == [2, 3, 4, 5, 6]

    # Empty isolate returns 0 points cleanly
    buf_iso_empty = build_scene_render_buffers(splats, sem_ids, mode="isolate", selected_object_ids=[])
    assert buf_iso_empty.centers_m.shape == (0, 3)

    # Hide removes selected object Gaussians
    buf_hide = build_scene_render_buffers(splats, sem_ids, mode="hide", selected_object_ids=[1])
    assert buf_hide.visible_indices.tolist() == [0, 1, 5, 6, 7, 8, 9]

    # Deterministic downsampling cap
    buf_cap = build_scene_render_buffers(splats, sem_ids, mode="reset", max_points=4, seed=7)
    buf_cap_2 = build_scene_render_buffers(splats, sem_ids, mode="reset", max_points=4, seed=7)
    assert buf_cap.visible_indices.shape == (4,)
    np.testing.assert_array_equal(buf_cap.visible_indices, buf_cap_2.visible_indices)


def test_bbox_measurement_and_viewer_helpers() -> None:
    segs = build_bbox_line_segments([0.0, 0.0, 0.0], [1.0, 2.0, 3.0])
    assert segs.shape == (12, 2, 3)
    assert format_distance_label(74.24) == "74.2 cm"

    measure = MeasureResponse(
        scene_name="s",
        obj_a=1,
        obj_b=2,
        mode="surface_to_surface",
        distance_m=0.742,
        distance_cm=74.2,
        point_a_m=[0.0, 0.0, 0.0],
        point_b_m=[0.742, 0.0, 0.0],
    )
    seg, mid, label = compute_measurement_segment(measure)
    assert seg.shape == (1, 2, 3)
    np.testing.assert_allclose(mid, [0.371, 0.0, 0.0], atol=1e-5)
    assert label == "74.2 cm"

    obj = Object3D(
        object_id=3,
        num_gaussians=120,
        embedding_index=0,
        centroid_scene=[0.0, 0.0, 0.0],
        centroid_m=[0.0, 0.0, 0.0],
        bbox_min_m=[0.0, 0.0, 0.0],
        bbox_max_m=[1.0, 1.0, 1.0],
        dimensions_cm=[100.0, 100.0, 100.0],
        label="desk",
    )
    assert format_object_option(obj) == "ID 3: desk (120 pts)"

    assert resolve_render_mode("auto", SimpleNamespace(add_gaussian_splats=object())) == "splat"
    assert resolve_render_mode("auto", SimpleNamespace()) == "point_cloud"
    with pytest.raises(RuntimeError):
        resolve_render_mode("splat", SimpleNamespace())


def test_phase5_cli_help() -> None:
    for mod in ("src.api.app", "src.viewer.viser_app"):
        proc = subprocess.run(
            [sys.executable, "-m", mod, "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{mod} --help failed: {proc.stderr}"
