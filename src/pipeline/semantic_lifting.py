"""M5 — Object-Centric 2D -> 3D Semantic Lifting.

Projects 3D Gaussian centers into calibrated OpenCV camera views, performs optional
rendered-depth consistency filtering to block through-wall label bleed, runs
opacity-weighted multi-view voting, applies KNN majority smoothing and DBSCAN outlier
removal, and saves:
  - `semantic_ids.npy`: `(N_gaussians,)` `int32` (`0 = background`) — NO per-Gaussian 512d vectors!
  - `objects.json`: `ObjectsManifest` linking each valid 3D object to its `embedding_index`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from src.core.config import LiftingConfig, load_config
from src.core.io_utils import (
    atomic_write_json,
    atomic_write_npy,
    load_json,
    upsert_stage_metrics,
)
from src.core.logging_utils import get_logger, stage_timer
from src.core.ply_utils import GaussianSplatData, load_gaussian_ply
from src.core.schemas import (
    CamerasDataset,
    Object3D,
    ObjectsManifest,
    ScaleInfo,
    StageMetrics,
)
from src.pipeline.semantic_2d import load_mask_png

logger = get_logger(__name__)


def compute_robust_bbox(
    points: np.ndarray,
    low_pct: float = 2.0,
    high_pct: float = 98.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute percentile-clipped AABB `(bbox_min, bbox_max, centroid)` for a 3D point set."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        raise ValueError(f"Expected non-empty (N, 3) array, got shape {pts.shape}")
    bbox_min = np.percentile(pts, low_pct, axis=0)
    bbox_max = np.percentile(pts, high_pct, axis=0)
    centroid = np.mean(pts, axis=0)
    return bbox_min, bbox_max, centroid


def knn_majority_smooth(
    xyz: np.ndarray,
    labels: np.ndarray,
    k: int = 16,
    *,
    chunk_size: int = 50_000,
) -> np.ndarray:
    """Smooth discrete `int32` semantic labels using K-nearest-neighbor majority voting.

    Ties preserve the point's existing label whenever it participates in the tie.
    """
    pts = np.asarray(xyz, dtype=np.float32)
    cur = np.asarray(labels, dtype=np.int32).copy()
    n = int(pts.shape[0])
    if k <= 1 or n <= 1:
        return cur

    eff_k = min(k, n)
    tree = cKDTree(pts)
    smoothed = cur.copy()

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        _, nn_idx = tree.query(pts[start:end], k=eff_k)
        if nn_idx.ndim == 1:
            nn_idx = nn_idx[:, None]
        nb_labels = cur[nn_idx]  # (B, eff_k)

        for offset in range(end - start):
            row = nb_labels[offset]
            uniq, counts = np.unique(row, return_counts=True)
            max_cnt = int(counts.max())
            top_candidates = uniq[counts == max_cnt]
            own = cur[start + offset]
            if own in top_candidates:
                smoothed[start + offset] = own
            else:
                smoothed[start + offset] = int(top_candidates[0])

    return smoothed


def _dbscan_cluster(points: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """Pure-SciPy DBSCAN clustering returning `-1` for noise and `0..C-1` for clusters."""
    n = int(points.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.int32)
    tree = cKDTree(points)
    neighbors = tree.query_ball_point(points, r=eps)
    is_core = np.array([len(nb) >= min_samples for nb in neighbors], dtype=bool)
    labels = np.full(n, -1, dtype=np.int32)
    visited_core = np.zeros(n, dtype=bool)
    cluster_id = 0

    for i in range(n):
        if not is_core[i] or visited_core[i]:
            continue
        queue = [i]
        visited_core[i] = True
        labels[i] = cluster_id
        head = 0
        while head < len(queue):
            cur = queue[head]
            head += 1
            for nb in neighbors[cur]:
                if labels[nb] == -1:
                    labels[nb] = cluster_id
                if is_core[nb] and not visited_core[nb]:
                    visited_core[nb] = True
                    queue.append(nb)
        cluster_id += 1

    return labels


def filter_object_outliers_dbscan(
    xyz: np.ndarray,
    labels: np.ndarray,
    *,
    dbscan_eps: float | None = None,
    min_samples: int = 5,
    min_cluster_fraction: float = 0.20,
) -> np.ndarray:
    """Suppress detached floater clusters per object using DBSCAN, resetting outliers to `0`."""
    pts = np.asarray(xyz, dtype=np.float32)
    cleaned = np.asarray(labels, dtype=np.int32).copy()
    obj_ids = np.unique(cleaned)

    for oid in obj_ids.tolist():
        if oid <= 0:
            continue
        idx = np.flatnonzero(cleaned == oid)
        if idx.shape[0] < max(min_samples * 2, 10):
            continue
        obj_pts = pts[idx]

        if dbscan_eps is None:
            tree = cKDTree(obj_pts)
            dists, _ = tree.query(obj_pts, k=min(4, obj_pts.shape[0]))
            nn_d = dists[:, 1] if dists.ndim == 2 and dists.shape[1] > 1 else dists.reshape(-1)
            eps = max(float(np.median(nn_d)) * 4.0, 1e-4)
        else:
            eps = float(dbscan_eps)

        c_labels = _dbscan_cluster(obj_pts, eps=eps, min_samples=min_samples)
        valid_clusters = [c for c in np.unique(c_labels).tolist() if c >= 0]
        if not valid_clusters:
            continue
        counts = {c: int(np.count_nonzero(c_labels == c)) for c in valid_clusters}
        max_size = max(counts.values())
        keep_clusters = {
            c for c, cnt in counts.items() if cnt >= max(min_samples, int(max_size * min_cluster_fraction))
        }
        keep_mask = np.isin(c_labels, list(keep_clusters))
        cleaned[idx[~keep_mask]] = 0

    return cleaned


def lift_2d_masks_to_3d(
    splats: GaussianSplatData,
    cameras: CamerasDataset,
    masks_2d: list[np.ndarray],
    cfg: LiftingConfig,
    *,
    depth_maps: list[np.ndarray] | None = None,
    apply_depth_check: bool | None = None,
    apply_knn_smooth: bool | None = None,
    apply_dbscan: bool = True,
    dbscan_eps: float | None = None,
    dbscan_min_samples: int = 5,
) -> np.ndarray:
    """Lift 2D `uint16` label maps onto 3D Gaussians via opacity-weighted multi-view voting.

    Returns:
        `semantic_ids`: `np.ndarray` of shape `(N_gaussians,)`, dtype `int32` (`0 = background`).
    """
    n_gaussians = splats.num_gaussians
    if n_gaussians == 0:
        return np.zeros((0,), dtype=np.int32)
    if len(masks_2d) != len(cameras.frames):
        raise ValueError(
            f"Expected {len(cameras.frames)} masks matching cameras, got {len(masks_2d)}"
        )
    if depth_maps is not None and len(depth_maps) != len(cameras.frames):
        raise ValueError(
            f"Expected {len(cameras.frames)} depth maps matching cameras, got {len(depth_maps)}"
        )

    use_depth = cfg.depth_check if apply_depth_check is None else apply_depth_check
    if use_depth and depth_maps is None:
        logger.warning(
            "[M5:semantic_lifting] depth_check=True but no depth maps provided; "
            "proceeding without depth consistency filtering."
        )
        use_depth = False
    use_knn = (cfg.knn_smooth_k > 1) if apply_knn_smooth is None else apply_knn_smooth

    # Compact palette mapping: column 0 is reserved for background (id=0)
    positive_ids_set: set[int] = set()
    for mask in masks_2d:
        uniq = np.unique(mask)
        for val in uniq.tolist():
            if val > 0:
                positive_ids_set.add(int(val))

    if not positive_ids_set:
        return np.zeros((n_gaussians,), dtype=np.int32)

    palette = np.array([0] + sorted(positive_ids_set), dtype=np.int32)
    max_id = int(palette[-1])
    id_to_col = np.zeros(max_id + 1, dtype=np.int32)
    for col, oid in enumerate(palette.tolist()):
        id_to_col[oid] = col

    votes = np.zeros((n_gaussians, len(palette)), dtype=np.float32)
    xyz = np.asarray(splats.xyz, dtype=np.float64)
    weights = splats.activated_opacity.astype(np.float32)
    all_indices = np.arange(n_gaussians, dtype=np.int64)

    for view_idx, cam in enumerate(cameras.frames):
        mask = np.asarray(masks_2d[view_idx], dtype=np.uint16)
        h, w = mask.shape[:2]
        if (w, h) != (cam.width, cam.height):
            raise ValueError(
                f"Mask {view_idx} shape ({w}x{h}) does not match camera ({cam.width}x{cam.height})"
            )

        w2c = np.linalg.inv(np.asarray(cam.c2w, dtype=np.float64))
        pts_cam = xyz @ w2c[:3, :3].T + w2c[:3, 3]
        z = pts_cam[:, 2]
        front = z > 1e-4
        if not np.any(front):
            continue

        idx_f = all_indices[front]
        xf = pts_cam[front, 0]
        yf = pts_cam[front, 1]
        zf = z[front]

        u = np.rint(cam.fx * (xf / zf) + cam.cx).astype(np.int64)
        v = np.rint(cam.fy * (yf / zf) + cam.cy).astype(np.int64)
        in_bounds = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if not np.any(in_bounds):
            continue

        idx_in = idx_f[in_bounds]
        u_in = u[in_bounds]
        v_in = v[in_bounds]
        z_in = zf[in_bounds]

        if use_depth and depth_maps is not None:
            d_map = np.asarray(depth_maps[view_idx], dtype=np.float64)
            d_render = d_map[v_in, u_in]
            valid_d = (d_render > 1e-6) & (
                np.abs(z_in - d_render) <= cfg.depth_tolerance * np.maximum(d_render, 1e-6)
            )
            if not np.any(valid_d):
                continue
            idx_in = idx_in[valid_d]
            u_in = u_in[valid_d]
            v_in = v_in[valid_d]

        sampled_ids = mask[v_in, u_in]
        cols = id_to_col[sampled_ids]
        np.add.at(votes, (idx_in, cols), weights[idx_in])

    # Argmax vote with minimum confidence ratio check
    total_vote = votes.sum(axis=1)
    best_col = np.argmax(votes, axis=1)
    best_vote = votes[all_indices, best_col]
    best_id = palette[best_col]
    ratio = best_vote / np.maximum(total_vote, 1e-12)

    semantic_ids = np.where(
        (total_vote > 0.0) & (best_id > 0) & (ratio >= cfg.min_vote_ratio),
        best_id,
        0,
    ).astype(np.int32)

    if use_knn and cfg.knn_smooth_k > 1:
        semantic_ids = knn_majority_smooth(splats.xyz, semantic_ids, k=cfg.knn_smooth_k)

    if apply_dbscan:
        semantic_ids = filter_object_outliers_dbscan(
            splats.xyz,
            semantic_ids,
            dbscan_eps=dbscan_eps,
            min_samples=dbscan_min_samples,
        )

    # Filter objects with fewer than min_gaussians_per_object surviving Gaussians
    uniq_ids, counts = np.unique(semantic_ids, return_counts=True)
    for oid, cnt in zip(uniq_ids.tolist(), counts.tolist()):
        if oid > 0 and cnt < cfg.min_gaussians_per_object:
            semantic_ids[semantic_ids == oid] = 0

    return semantic_ids


def build_objects_manifest(
    scene_name: str,
    splats: GaussianSplatData,
    semantic_ids: np.ndarray,
    *,
    crop_meta: dict[str, Any] | None = None,
    scale_factor: float = 1.0,
) -> ObjectsManifest:
    """Construct `ObjectsManifest` from lifted `semantic_ids` and optional crop metadata."""
    meta_lookup: dict[int, dict[str, Any]] = {}
    if crop_meta:
        for entry in crop_meta.get("objects", []):
            meta_lookup[int(entry["object_id"])] = entry

    uniq_ids, counts = np.unique(semantic_ids, return_counts=True)
    objects: list[Object3D] = []
    fallback_emb_idx = 0

    for oid, cnt in zip(uniq_ids.tolist(), counts.tolist()):
        if oid <= 0:
            continue
        pts = splats.xyz[semantic_ids == oid]
        bbox_min_s, bbox_max_s, centroid_s = compute_robust_bbox(pts, low_pct=2.0, high_pct=98.0)
        bbox_min_m = bbox_min_s * scale_factor
        bbox_max_m = bbox_max_s * scale_factor
        centroid_m = centroid_s * scale_factor
        dims_cm = np.maximum(bbox_max_m - bbox_min_m, 0.0) * 100.0

        info = meta_lookup.get(oid, {})
        emb_idx = int(info.get("embedding_index", fallback_emb_idx))
        top_views = list(info.get("top_views", []))
        fallback_emb_idx += 1

        objects.append(
            Object3D(
                object_id=int(oid),
                num_gaussians=int(cnt),
                embedding_index=emb_idx,
                centroid_scene=[round(float(v), 6) for v in centroid_s],
                centroid_m=[round(float(v), 6) for v in centroid_m],
                bbox_min_m=[round(float(v), 6) for v in bbox_min_m],
                bbox_max_m=[round(float(v), 6) for v in bbox_max_m],
                dimensions_cm=[round(float(v), 3) for v in dims_cm],
                top_views=top_views,
            )
        )

    return ObjectsManifest(
        scene_name=scene_name,
        num_gaussians=splats.num_gaussians,
        scale_factor=float(scale_factor),
        objects=objects,
    )


def run_semantic_lifting(
    out_dir: str | Path,
    scene_name: str,
    cfg: LiftingConfig,
    *,
    device: str = "cuda",
    render_depths: bool = False,
    depth_maps: list[np.ndarray] | None = None,
    apply_depth_check: bool | None = None,
    apply_knn_smooth: bool | None = None,
    apply_dbscan: bool = True,
    skip_if_exists: bool = False,
) -> ObjectsManifest:
    """Run M5 2D->3D semantic lifting and write `semantic_ids.npy` + `objects.json` atomically."""
    out_path = Path(out_dir)
    semantic_ids_path = out_path / "semantic_ids.npy"
    objects_path = out_path / "objects.json"
    metrics_path = out_path / "metrics.json"
    ply_path = out_path / "scene.ply"
    cameras_path = out_path / "cameras.json"
    masks_dir = out_path / "masks_2d"
    crop_meta_path = out_path / "object_crops_meta.json"
    scale_info_path = out_path / "scale_info.json"

    if skip_if_exists and semantic_ids_path.is_file() and objects_path.is_file():
        logger.info("[M5:semantic_lifting] Outputs already exist at %s — skipping", out_path)
        upsert_stage_metrics(
            metrics_path,
            scene_name,
            StageMetrics(
                stage="M5_semantic_lifting", duration_s=0.0, peak_vram_gb=0.0, status="skipped"
            ),
        )
        return ObjectsManifest.model_validate(load_json(objects_path))

    for required in (ply_path, cameras_path, masks_dir):
        if not required.exists():
            raise FileNotFoundError(f"Required M5 input not found: {required}")

    splats = load_gaussian_ply(ply_path)
    cameras = CamerasDataset.model_validate(load_json(cameras_path))
    crop_meta = load_json(crop_meta_path) if crop_meta_path.is_file() else None
    frame_to_mask: dict[str, str] = crop_meta.get("frame_to_mask", {}) if crop_meta else {}

    masks_2d: list[np.ndarray] = []
    for idx, cam in enumerate(cameras.frames):
        mask_name = frame_to_mask.get(cam.file_name, f"mask_{idx + 1:04d}.png")
        masks_2d.append(load_mask_png(masks_dir / mask_name))

    scale_factor = 1.0
    if scale_info_path.is_file():
        scale_factor = ScaleInfo.model_validate(load_json(scale_info_path)).scale_factor

    with stage_timer("M5_semantic_lifting", logger=logger) as timer:
        resolved_depths = depth_maps
        want_depth = cfg.depth_check if apply_depth_check is None else apply_depth_check
        if resolved_depths is None and want_depth and render_depths:
            from src.pipeline.gsplat_trainer import render_views_rgb_and_depth

            _, resolved_depths = render_views_rgb_and_depth(splats, cameras, device=device)

        semantic_ids = lift_2d_masks_to_3d(
            splats=splats,
            cameras=cameras,
            masks_2d=masks_2d,
            cfg=cfg,
            depth_maps=resolved_depths,
            apply_depth_check=apply_depth_check,
            apply_knn_smooth=apply_knn_smooth,
            apply_dbscan=apply_dbscan,
        )
        atomic_write_npy(semantic_ids_path, semantic_ids)

        manifest = build_objects_manifest(
            scene_name=scene_name,
            splats=splats,
            semantic_ids=semantic_ids,
            crop_meta=crop_meta,
            scale_factor=scale_factor,
        )
        atomic_write_json(objects_path, manifest)

    labeled_count = int(np.count_nonzero(semantic_ids > 0))
    stage_metrics = timer.to_metrics("M5_semantic_lifting")
    stage_metrics.extra = {
        "num_gaussians": splats.num_gaussians,
        "labeled_gaussians": labeled_count,
        "num_objects": len(manifest.objects),
        "depth_check_used": bool(want_depth and resolved_depths is not None),
        "knn_smooth_k": cfg.knn_smooth_k,
    }
    upsert_stage_metrics(metrics_path, scene_name, stage_metrics)

    logger.info(
        "[M5:semantic_lifting] Labeled %d/%d Gaussians across %d 3D objects -> %s",
        labeled_count,
        splats.num_gaussians,
        len(manifest.objects),
        objects_path,
    )
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="M5: Lift 2D semantic masks onto 3D Gaussians via weighted voting."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--scene", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--render-depths",
        action="store_true",
        help="Render depth maps via gsplat (GPU) for occlusion-aware depth check.",
    )
    parser.add_argument("--no-depth-check", action="store_true")
    parser.add_argument("--no-knn-smooth", action="store_true")
    parser.add_argument("--no-dbscan", action="store_true")
    parser.add_argument("--skip-if-exists", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = load_config(args.config)
    scene_name = args.scene or cfg.scene_name
    out_dir = args.output_dir or (Path("outputs") / scene_name)
    run_semantic_lifting(
        out_dir=out_dir,
        scene_name=scene_name,
        cfg=cfg.lifting,
        device=args.device or cfg.device,
        render_depths=args.render_depths,
        apply_depth_check=False if args.no_depth_check else None,
        apply_knn_smooth=False if args.no_knn_smooth else None,
        apply_dbscan=not args.no_dbscan,
        skip_if_exists=args.skip_if_exists,
    )


if __name__ == "__main__":
    main()
