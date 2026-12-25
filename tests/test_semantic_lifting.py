"""CPU-only synthetic unit tests for M4 (`semantic_2d.py`) and M5 (`semantic_lifting.py`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.core.config import LiftingConfig, Semantic2DConfig
from src.core.io_utils import atomic_write_json, load_json, load_npy
from src.core.ply_utils import GaussianSplatData, save_gaussian_ply
from src.core.schemas import CameraFrame, CamerasDataset, MetricsManifest, ObjectsManifest
from src.pipeline import semantic_2d as s2d
from src.pipeline import semantic_lifting as sl


def _make_identity_camera(cam_id: int, file_name: str, w: int = 100, h: int = 100) -> CameraFrame:
    return CameraFrame(
        id=cam_id,
        file_name=file_name,
        width=w,
        height=h,
        fx=100.0,
        fy=100.0,
        cx=w / 2.0,
        cy=h / 2.0,
        c2w=[
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )


def _make_splats(xyz: np.ndarray, opacity_logit: float = 3.0) -> GaussianSplatData:
    n = xyz.shape[0]
    rot = np.zeros((n, 4), dtype=np.float32)
    rot[:, 0] = 1.0
    return GaussianSplatData(
        xyz=xyz.astype(np.float32),
        f_dc=np.zeros((n, 3), dtype=np.float32),
        f_rest=np.zeros((n, 8, 3), dtype=np.float32),
        opacity=np.full((n,), opacity_logit, dtype=np.float32),
        scale=np.full((n, 3), -3.0, dtype=np.float32),
        rotation=rot,
    )


# ---------------------------------------------------------------------------
# M4 — semantic_2d.py pure-CPU tests
# ---------------------------------------------------------------------------


def test_mask_png_uint16_roundtrip(tmp_path: Path) -> None:
    mask = np.zeros((32, 32), dtype=np.uint16)
    mask[5:15, 5:15] = 3
    mask[20:30, 10:25] = 400
    path = tmp_path / "mask_0001.png"
    s2d.save_mask_png(path, mask)
    loaded = s2d.load_mask_png(path)
    assert loaded.dtype == np.uint16
    np.testing.assert_array_equal(loaded, mask)
    assert list(tmp_path.glob("*.tmp")) == []


def test_filter_2d_tracks_drops_small_and_short_tracks() -> None:
    masks = []
    for f_idx in range(4):
        m = np.zeros((100, 100), dtype=np.uint16)
        # Object 1: large (400 px = 4%), present in all 4 frames -> KEEP
        m[10:30, 10:30] = 1
        # Object 2: tiny (4 px = 0.04%) -> DROP
        m[0:2, 0:2] = 2
        # Object 3: large (400 px), only in 2 frames (< 3) -> DROP
        if f_idx < 2:
            m[50:70, 50:70] = 3
        masks.append(m)

    cleaned, valid_ids = s2d.filter_2d_tracks(
        masks, min_mask_area_ratio=0.002, min_track_frames=3
    )
    assert valid_ids == [1]
    for m in cleaned:
        assert set(np.unique(m).tolist()).issubset({0, 1})


def test_aggregate_l2_embeddings_is_unit_norm() -> None:
    feats = np.array([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0]], dtype=np.float32)
    agg = s2d.aggregate_l2_embeddings(feats)
    assert agg.shape == (3,)
    assert np.linalg.norm(agg) == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(agg, [np.sqrt(0.5), np.sqrt(0.5), 0.0], atol=1e-6)


def test_select_top_object_crops(tmp_path: Path) -> None:
    img_dir = tmp_path / "frames"
    img_dir.mkdir()
    names = ["frame_0001.jpg", "frame_0002.jpg", "frame_0003.jpg"]
    for i, nm in enumerate(names):
        arr = np.full((64, 64, 3), 50 * (i + 1), dtype=np.uint8)
        Image.fromarray(arr).save(img_dir / nm)

    m0 = np.zeros((64, 64), dtype=np.uint16)
    m0[10:20, 10:20] = 1  # area 100
    m1 = np.zeros((64, 64), dtype=np.uint16)
    m1[10:40, 10:40] = 1  # area 900 (largest)
    m2 = np.zeros((64, 64), dtype=np.uint16)
    m2[10:30, 10:30] = 1  # area 400 (2nd)

    crops, top_views = s2d.select_top_object_crops(
        img_dir, names, [m0, m1, m2], object_ids=[1], crops_per_object=2
    )
    assert top_views[1] == ["frame_0002.jpg", "frame_0003.jpg"]
    assert len(crops[1]) == 2


def test_run_semantic_2d_orchestration_and_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "scene"
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True)
    for i in range(3):
        Image.fromarray(np.full((64, 64, 3), 100, dtype=np.uint8)).save(
            frames_dir / f"frame_{i + 1:04d}.jpg"
        )
    cams = CamerasDataset(
        scene_name="demo",
        total_input_frames=3,
        registered_ratio=1.0,
        frames=[_make_identity_camera(i, f"frame_{i + 1:04d}.jpg", 64, 64) for i in range(3)],
    )
    atomic_write_json(out_dir / "cameras.json", cams)

    def fake_sam2(**kwargs: object) -> list[np.ndarray]:
        masks = []
        for _ in range(3):
            m = np.zeros((64, 64), dtype=np.uint16)
            m[10:30, 10:30] = 1
            masks.append(m)
        return masks

    def fake_vlm(**kwargs: object) -> tuple[np.ndarray, int]:
        vec = np.zeros((1, 16), dtype=np.float32)
        vec[0, 0] = 1.0
        return vec, 16

    monkeypatch.setattr(s2d, "_run_sam2_tracking", fake_sam2)
    monkeypatch.setattr(s2d, "_encode_crops_with_vlm", fake_vlm)

    cfg = Semantic2DConfig(min_mask_area_ratio=0.002, min_track_frames=3, crops_per_object=2)
    res = s2d.run_semantic_2d(out_dir, "demo", cfg, device="cpu")
    assert res.num_frames == 3
    assert res.num_objects == 1
    assert res.embedding_dim == 16
    emb = load_npy(out_dir / "embeddings.npy")
    assert emb.shape == (1, 16)
    assert emb.dtype == np.float32

    # Second run skips cleanly
    def fail_sam2(**kwargs: object) -> list[np.ndarray]:
        raise AssertionError("Should have skipped SAM 2")

    monkeypatch.setattr(s2d, "_run_sam2_tracking", fail_sam2)
    res_skip = s2d.run_semantic_2d(out_dir, "demo", cfg, device="cpu", skip_if_exists=True)
    assert res_skip.num_objects == 1
    metrics = MetricsManifest.model_validate(load_json(out_dir / "metrics.json"))
    m4 = next(s for s in metrics.stages if s.stage == "M4_semantic_2d")
    assert m4.status == "skipped"


# ---------------------------------------------------------------------------
# M5 — semantic_lifting.py synthetic 3D tests
# ---------------------------------------------------------------------------


def test_lifting_separates_two_objects_and_depth_check_blocks_occlusion() -> None:
    rng = np.random.default_rng(42)
    # Object 1 (left, z=2.0): projects around u=25, v=50
    obj1_pts = rng.normal(loc=[-0.5, 0.0, 2.0], scale=0.03, size=(40, 3))
    # Object 2 (right, z=2.0): projects around u=75, v=50
    obj2_pts = rng.normal(loc=[0.5, 0.0, 2.0], scale=0.03, size=(40, 3))
    # Occluded background wall points DIRECTLY behind Object 1 (z=5.0)
    bg_behind = rng.normal(loc=[-0.5 * (5.0 / 2.0), 0.0, 5.0], scale=0.04, size=(20, 3))

    xyz = np.vstack([obj1_pts, obj2_pts, bg_behind])
    splats = _make_splats(xyz)

    # 3 views from origin (same pose for clean exact synthetic projection)
    cams = CamerasDataset(
        scene_name="synth",
        total_input_frames=3,
        registered_ratio=1.0,
        frames=[_make_identity_camera(i, f"frame_{i + 1:04d}.jpg", 100, 100) for i in range(3)],
    )
    mask = np.zeros((100, 100), dtype=np.uint16)
    mask[35:65, 10:40] = 1  # left object
    mask[35:65, 60:90] = 2  # right object
    depth = np.full((100, 100), 2.0, dtype=np.float32)

    cfg = LiftingConfig(
        depth_check=True,
        depth_tolerance=0.08,
        min_vote_ratio=0.40,
        knn_smooth_k=0,
        min_gaussians_per_object=10,
    )

    # WITHOUT depth check: occluded points behind Object 1 wrongly get labeled 1
    ids_no_depth = sl.lift_2d_masks_to_3d(
        splats, cams, [mask] * 3, cfg, depth_maps=[depth] * 3, apply_depth_check=False, apply_dbscan=False
    )
    assert np.all(ids_no_depth[80:] == 1)

    # WITH depth check: occluded points stay background (0)!
    ids_depth = sl.lift_2d_masks_to_3d(
        splats, cams, [mask] * 3, cfg, depth_maps=[depth] * 3, apply_depth_check=True, apply_dbscan=False
    )
    assert np.all(ids_depth[:40] == 1)
    assert np.all(ids_depth[40:80] == 2)
    assert np.all(ids_depth[80:] == 0)


def test_lifting_min_vote_ratio_rejects_ambiguous_votes() -> None:
    # Single point seen across 3 views: 1 view object 1, 2 views background (0) -> ratio = 1/3 < 0.4
    xyz = np.tile(np.array([[0.0, 0.0, 2.0]], dtype=np.float32), (20, 1))
    splats = _make_splats(xyz)
    cams = CamerasDataset(
        scene_name="ambig",
        total_input_frames=3,
        registered_ratio=1.0,
        frames=[_make_identity_camera(i, f"frame_{i + 1:04d}.jpg", 100, 100) for i in range(3)],
    )
    m_obj = np.zeros((100, 100), dtype=np.uint16)
    m_obj[40:60, 40:60] = 5
    m_bg = np.zeros((100, 100), dtype=np.uint16)

    cfg = LiftingConfig(
        depth_check=False,
        min_vote_ratio=0.40,
        knn_smooth_k=0,
        min_gaussians_per_object=1,
    )
    ids = sl.lift_2d_masks_to_3d(
        splats, cams, [m_obj, m_bg, m_bg], cfg, apply_dbscan=False
    )
    assert np.all(ids == 0)


def test_knn_majority_smooth_cleans_isolated_noise() -> None:
    rng = np.random.default_rng(11)
    xyz = rng.normal(loc=0.0, scale=0.05, size=(40, 3)).astype(np.float32)
    labels = np.ones((40,), dtype=np.int32)
    labels[0] = 2  # single mislabeled point inside object 1
    labels[1] = 0  # single mislabeled background speck

    smoothed = sl.knn_majority_smooth(xyz, labels, k=9)
    assert smoothed[0] == 1
    assert smoothed[1] == 1
    assert np.all(smoothed == 1)


def test_dbscan_removes_detached_floater_outliers() -> None:
    rng = np.random.default_rng(17)
    main_cluster = rng.normal(loc=[0.0, 0.0, 2.0], scale=0.02, size=(50, 3)).astype(np.float32)
    floaters = np.array(
        [[5.0, 5.0, 5.0], [5.01, 5.0, 5.0], [10.0, -4.0, 2.0]],
        dtype=np.float32,
    )
    xyz = np.vstack([main_cluster, floaters])
    labels = np.full((53,), 3, dtype=np.int32)

    cleaned = sl.filter_object_outliers_dbscan(xyz, labels, min_samples=5)
    assert np.all(cleaned[:50] == 3)
    assert np.all(cleaned[50:] == 0)


def test_run_semantic_lifting_end_to_end_and_skip(tmp_path: Path) -> None:
    out_dir = tmp_path / "outputs" / "synth_lift"
    masks_dir = out_dir / "masks_2d"
    masks_dir.mkdir(parents=True)

    rng = np.random.default_rng(21)
    obj_pts = rng.normal(loc=[0.0, 0.0, 2.0], scale=0.05, size=(200, 3))
    tiny_obj_pts = rng.normal(loc=[0.8, 0.0, 2.0], scale=0.02, size=(20, 3))
    xyz = np.vstack([obj_pts, tiny_obj_pts]).astype(np.float32)
    save_gaussian_ply(out_dir / "scene.ply", _make_splats(xyz))

    cams = CamerasDataset(
        scene_name="synth_lift",
        total_input_frames=2,
        registered_ratio=1.0,
        frames=[_make_identity_camera(i, f"frame_{i + 1:04d}.jpg", 100, 100) for i in range(2)],
    )
    atomic_write_json(out_dir / "cameras.json", cams)

    mask = np.zeros((100, 100), dtype=np.uint16)
    mask[30:70, 30:70] = 1  # center object (200 points -> KEEP)
    mask[40:60, 80:100] = 2  # tiny object (20 points < 150 -> DROP)
    for i in range(2):
        s2d.save_mask_png(masks_dir / f"mask_{i + 1:04d}.png", mask)

    atomic_write_json(
        out_dir / "object_crops_meta.json",
        {
            "scene_name": "synth_lift",
            "frame_to_mask": {"frame_0001.jpg": "mask_0001.png", "frame_0002.jpg": "mask_0002.png"},
            "objects": [
                {"object_id": 1, "embedding_index": 0, "top_views": ["frame_0001.jpg"]},
                {"object_id": 2, "embedding_index": 1, "top_views": ["frame_0002.jpg"]},
            ],
        },
    )

    cfg = LiftingConfig(
        depth_check=False,
        min_vote_ratio=0.40,
        knn_smooth_k=8,
        min_gaussians_per_object=150,
    )
    manifest = sl.run_semantic_lifting(out_dir, "synth_lift", cfg, device="cpu")
    assert isinstance(manifest, ObjectsManifest)
    assert manifest.num_gaussians == 220
    assert [o.object_id for o in manifest.objects] == [1]
    assert manifest.objects[0].embedding_index == 0
    assert manifest.objects[0].top_views == ["frame_0001.jpg"]

    sem_ids = load_npy(out_dir / "semantic_ids.npy")
    assert sem_ids.dtype == np.int32
    assert sem_ids.shape == (220,)
    assert np.count_nonzero(sem_ids == 1) == 200
    assert np.count_nonzero(sem_ids == 2) == 0

    # Verify skip_if_exists
    manifest_skip = sl.run_semantic_lifting(
        out_dir, "synth_lift", cfg, device="cpu", skip_if_exists=True
    )
    assert len(manifest_skip.objects) == 1
    metrics = MetricsManifest.model_validate(load_json(out_dir / "metrics.json"))
    m5 = next(s for s in metrics.stages if s.stage == "M5_semantic_lifting")
    assert m5.status == "skipped"
