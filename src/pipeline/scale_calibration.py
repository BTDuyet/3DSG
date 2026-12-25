"""M6a — Metric Scale Calibration (ArUco Marker Priority + Depth Anything V2 Metric Fallback).

Recovers `scale_factor` (meters per scene unit) from unscaled COLMAP/3DGS scenes:
  1. Primary: OpenCV ArUco marker (`DICT_4X4_50`) detected across multiple views and
     triangulated in 3D via multi-view DLT to obtain the median marker side length.
  2. Fallback: Depth Anything V2 Metric comparing predicted metric depth against
     rendered 3DGS depth across keyframes (median scale ratio).
  3. Manual override: accepts an explicit positive `scale_factor`.

Writes `outputs/<scene>/scale_info.json` atomically and rescales `objects.json`
metric fields (`centroid_m`, `bbox_min_m`, `bbox_max_m`, `dimensions_cm`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.core.config import ScaleConfig, load_config
from src.core.io_utils import atomic_write_json, load_json, upsert_stage_metrics
from src.core.logging_utils import get_logger, stage_timer
from src.core.schemas import CameraFrame, CamerasDataset, ObjectsManifest, ScaleInfo, StageMetrics
from src.pipeline.gsplat_trainer import resolve_images_dir

logger = get_logger(__name__)


def get_aruco_dictionary(dict_name: str) -> Any:
    """Resolve an OpenCV ArUco predefined dictionary name such as `DICT_4X4_50`."""
    if not hasattr(cv2, "aruco"):
        raise RuntimeError(
            "OpenCV build does not include `cv2.aruco`. "
            "Install `opencv-python-headless` / `opencv-contrib-python-headless` >= 4.7."
        )
    if not hasattr(cv2.aruco, dict_name):
        raise ValueError(f"Unknown ArUco dictionary: {dict_name}")
    dict_id = getattr(cv2.aruco, dict_name)
    return cv2.aruco.getPredefinedDictionary(dict_id)


def detect_aruco_corners(
    image_gray: np.ndarray,
    dict_name: str = "DICT_4X4_50",
    marker_id: int = 0,
) -> np.ndarray | None:
    """Detect the 4 `(u, v)` corners of `marker_id` in a grayscale image, or return `None`."""
    aruco_dict = get_aruco_dictionary(dict_name)
    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        corners_list, ids, _ = detector.detectMarkers(image_gray)
    else:
        params = cv2.aruco.DetectorParameters_create()
        corners_list, ids, _ = cv2.aruco.detectMarkers(
            image_gray, aruco_dict, parameters=params
        )

    if ids is None or len(ids) == 0:
        return None
    flat_ids = ids.reshape(-1)
    matches = np.flatnonzero(flat_ids == marker_id)
    if matches.size == 0:
        return None
    # Pick the largest detection if duplicates somehow exist
    best_idx = int(matches[0])
    if matches.size > 1:
        best_idx = int(
            max(matches, key=lambda idx: cv2.contourArea(corners_list[int(idx)].reshape(-1, 2)))
        )
    return np.asarray(corners_list[best_idx], dtype=np.float64).reshape(4, 2)


def _camera_projection_matrix(cam: CameraFrame) -> tuple[np.ndarray, np.ndarray]:
    k_mat = np.array(
        [[cam.fx, 0.0, cam.cx], [0.0, cam.fy, cam.cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    w2c = np.linalg.inv(np.asarray(cam.c2w, dtype=np.float64))
    return k_mat @ w2c[:3, :], w2c


def _triangulate_point_dlt(
    observations: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> np.ndarray | None:
    """Triangulate a 3D point from >= 2 observations `(P_3x4, w2c_4x4, uv_2)` using DLT."""
    if len(observations) < 2:
        return None
    rows: list[np.ndarray] = []
    for p_mat, _w2c, uv in observations:
        u, v = float(uv[0]), float(uv[1])
        rows.append(u * p_mat[2, :] - p_mat[0, :])
        rows.append(v * p_mat[2, :] - p_mat[1, :])
    a_mat = np.stack(rows, axis=0)
    _, _, vt = np.linalg.svd(a_mat)
    x_hom = vt[-1]
    if abs(float(x_hom[3])) < 1e-10:
        return None
    pt_3d = x_hom[:3] / x_hom[3]
    if not np.all(np.isfinite(pt_3d)):
        return None

    # Require positive depth (cheirality) in all observing cameras
    for _p_mat, w2c, _uv in observations:
        cam_pt = w2c[:3, :3] @ pt_3d + w2c[:3, 3]
        if cam_pt[2] <= 1e-6:
            return None
    return pt_3d


def _baseline_angle_deg(cam_a: CameraFrame, cam_b: CameraFrame, pt_3d: np.ndarray) -> float:
    c_a = np.asarray(cam_a.c2w, dtype=np.float64)[:3, 3]
    c_b = np.asarray(cam_b.c2w, dtype=np.float64)[:3, 3]
    v_a = pt_3d - c_a
    v_b = pt_3d - c_b
    na = float(np.linalg.norm(v_a))
    nb = float(np.linalg.norm(v_b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    cos_ang = float(np.clip(np.dot(v_a, v_b) / (na * nb), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_ang)))


def _reprojection_error_px(p_mat: np.ndarray, pt_3d: np.ndarray, uv: np.ndarray) -> float:
    hom = p_mat @ np.append(pt_3d, 1.0)
    if abs(float(hom[2])) < 1e-10:
        return float("inf")
    proj = hom[:2] / hom[2]
    return float(np.linalg.norm(proj - uv))


def triangulate_aruco_scale(
    detections: list[tuple[CameraFrame, np.ndarray]],
    marker_size_m: float,
    *,
    min_baseline_deg: float = 2.0,
    max_reproj_err_px: float = 5.0,
) -> ScaleInfo:
    """Estimate metric `scale_factor` from multi-view ArUco corner detections `(cam, corners_4x2)`.

    Computes pairwise triangulated marker edge lengths across well-separated camera pairs
    and returns the robust median scale factor (`marker_size_m / d_scene`) and relative std error.
    """
    if marker_size_m <= 0.0:
        raise ValueError(f"marker_size_m must be positive, got {marker_size_m}")
    if len(detections) < 2:
        raise ValueError(
            f"ArUco triangulation requires >= 2 views detecting the marker, got {len(detections)}"
        )

    projs = [_camera_projection_matrix(cam) for cam, _ in detections]
    edge_scales: list[float] = []
    edge_pairs = ((0, 1), (1, 2), (2, 3), (3, 0))

    n = len(detections)
    for i in range(n):
        cam_i, corners_i = detections[i]
        p_i, w2c_i = projs[i]
        for j in range(i + 1, n):
            cam_j, corners_j = detections[j]
            p_j, w2c_j = projs[j]

            pts_3d: list[np.ndarray] = []
            valid_quad = True
            for c_idx in range(4):
                pt = _triangulate_point_dlt(
                    [(p_i, w2c_i, corners_i[c_idx]), (p_j, w2c_j, corners_j[c_idx])]
                )
                if pt is None:
                    valid_quad = False
                    break
                if _baseline_angle_deg(cam_i, cam_j, pt) < min_baseline_deg:
                    valid_quad = False
                    break
                err_i = _reprojection_error_px(p_i, pt, corners_i[c_idx])
                err_j = _reprojection_error_px(p_j, pt, corners_j[c_idx])
                if max(err_i, err_j) > max_reproj_err_px:
                    valid_quad = False
                    break
                pts_3d.append(pt)

            if not valid_quad:
                continue

            for a_idx, b_idx in edge_pairs:
                d_scene = float(np.linalg.norm(pts_3d[b_idx] - pts_3d[a_idx]))
                if d_scene > 1e-6 and np.isfinite(d_scene):
                    edge_scales.append(marker_size_m / d_scene)

    if not edge_scales:
        raise ValueError(
            "No valid ArUco triangulation pairs passed baseline and reprojection checks."
        )

    scales_arr = np.asarray(edge_scales, dtype=np.float64)
    median_scale = float(np.median(scales_arr))
    std_err_ratio = float(np.std(scales_arr) / max(median_scale, 1e-12))

    # Count unique camera frames contributing or pairwise edge observations
    return ScaleInfo(
        method="aruco",
        scale_factor=round(median_scale, 6),
        unit="meter",
        num_observations=len(detections),
        std_error_ratio=round(std_err_ratio, 6),
    )


def estimate_metric_depth_scale(
    metric_depths: list[np.ndarray],
    rendered_depths: list[np.ndarray],
) -> ScaleInfo:
    """Estimate `scale_factor` from median ratio `metric_depth / rendered_depth` across frames."""
    if len(metric_depths) != len(rendered_depths) or not metric_depths:
        raise ValueError("metric_depths and rendered_depths must be non-empty lists of equal length")

    frame_medians: list[float] = []
    for d_metric, d_render in zip(metric_depths, rendered_depths):
        dm = np.asarray(d_metric, dtype=np.float64)
        dr = np.asarray(d_render, dtype=np.float64)
        if dm.shape != dr.shape:
            raise ValueError(f"Depth shape mismatch: {dm.shape} vs {dr.shape}")
        valid = np.isfinite(dm) & np.isfinite(dr) & (dm > 0.05) & (dm < 20.0) & (dr > 1e-4)
        if np.count_nonzero(valid) < 50:
            continue
        ratios = dm[valid] / dr[valid]
        lo, hi = np.percentile(ratios, [10.0, 90.0])
        trimmed = ratios[(ratios >= lo) & (ratios <= hi)]
        if trimmed.size > 0:
            frame_medians.append(float(np.median(trimmed)))

    if not frame_medians:
        raise ValueError("No valid overlapping depth pixels found for metric depth calibration.")

    arr = np.asarray(frame_medians, dtype=np.float64)
    med = float(np.median(arr))
    std_err_ratio = float(np.std(arr) / max(med, 1e-12))
    return ScaleInfo(
        method="metric_depth",
        scale_factor=round(med, 6),
        unit="meter",
        num_observations=len(frame_medians),
        std_error_ratio=round(std_err_ratio, 6),
    )


def _predict_depth_anything_v2_metric(
    images_dir: Path,
    cameras: CamerasDataset,
    frame_indices: list[int],
    *,
    device: str = "cuda",
    model_id: str = "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf",
) -> list[np.ndarray]:
    """Lazily run Depth Anything V2 Metric on selected keyframes (GPU/Colab)."""
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Metric depth fallback requires `torch` and `transformers` (run on Google Colab)."
        ) from exc

    dev = torch.device(device if (not device.startswith("cuda") or torch.cuda.is_available()) else "cpu")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to(dev).eval()
    results: list[np.ndarray] = []

    with torch.no_grad():
        for idx in frame_indices:
            cam = cameras.frames[idx]
            with Image.open(images_dir / cam.file_name) as img:
                rgb = img.convert("RGB")
            inputs = processor(images=rgb, return_tensors="pt").to(dev)
            outputs = model(**inputs)
            pred = outputs.predicted_depth
            interp = torch.nn.functional.interpolate(
                pred.unsqueeze(1),
                size=(cam.height, cam.width),
                mode="bicubic",
                align_corners=False,
            )
            results.append(interp[0, 0].cpu().numpy().astype(np.float32))

    del model, processor
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return results


def apply_scale_to_objects(objects_path: str | Path, scale_factor: float) -> ObjectsManifest | None:
    """Update metric fields in `objects.json` using the calibrated `scale_factor`."""
    target = Path(objects_path)
    if not target.is_file():
        return None
    manifest = ObjectsManifest.model_validate(load_json(target))
    ratio = scale_factor / max(manifest.scale_factor, 1e-12)
    updated_objs = []
    for obj in manifest.objects:
        centroid_m = [round(v * scale_factor, 6) for v in obj.centroid_scene]
        bbox_min_m = [round(v * ratio, 6) for v in obj.bbox_min_m]
        bbox_max_m = [round(v * ratio, 6) for v in obj.bbox_max_m]
        dims_cm = [round(max(hi - lo, 0.0) * 100.0, 3) for lo, hi in zip(bbox_min_m, bbox_max_m)]
        updated_objs.append(
            obj.model_copy(
                update={
                    "centroid_m": centroid_m,
                    "bbox_min_m": bbox_min_m,
                    "bbox_max_m": bbox_max_m,
                    "dimensions_cm": dims_cm,
                }
            )
        )
    updated = manifest.model_copy(
        update={"scale_factor": float(scale_factor), "objects": updated_objs}
    )
    atomic_write_json(target, updated)
    return updated


def calibrate_scale(
    out_dir: str | Path,
    scene_name: str,
    cfg: ScaleConfig,
    *,
    frames_dir: str | Path | None = None,
    device: str = "cuda",
    manual_scale_factor: float | None = None,
    num_depth_keyframes: int = 12,
    skip_if_exists: bool = False,
) -> ScaleInfo:
    """Run M6a metric scale calibration, write `scale_info.json`, and update `objects.json`."""
    out_path = Path(out_dir)
    scale_path = out_path / "scale_info.json"
    objects_path = out_path / "objects.json"
    cameras_path = out_path / "cameras.json"
    metrics_path = out_path / "metrics.json"

    if skip_if_exists and scale_path.is_file():
        logger.info("[M6a:scale_calibration] Output already exists at %s — skipping", scale_path)
        upsert_stage_metrics(
            metrics_path,
            scene_name,
            StageMetrics(
                stage="M6a_scale_calibration", duration_s=0.0, peak_vram_gb=0.0, status="skipped"
            ),
        )
        return ScaleInfo.model_validate(load_json(scale_path))

    with stage_timer("M6a_scale_calibration", logger=logger) as timer:
        if cfg.method == "manual":
            if manual_scale_factor is None or manual_scale_factor <= 0.0:
                raise ValueError("manual_scale_factor must be > 0 when scale.method == 'manual'")
            scale_info = ScaleInfo(
                method="manual",
                scale_factor=round(float(manual_scale_factor), 6),
                unit="meter",
                num_observations=1,
                std_error_ratio=0.0,
            )
        else:
            if not cameras_path.is_file():
                raise FileNotFoundError(f"cameras.json not found: {cameras_path}")
            images_dir = resolve_images_dir(out_path, frames_dir)
            if not images_dir.is_dir():
                raise FileNotFoundError(f"Images directory not found: {images_dir}")
            cameras = CamerasDataset.model_validate(load_json(cameras_path))

            scale_info = None
            if cfg.method == "aruco":
                detections: list[tuple[CameraFrame, np.ndarray]] = []
                for cam in cameras.frames:
                    img_path = images_dir / cam.file_name
                    if not img_path.is_file():
                        continue
                    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                    if gray is None:
                        continue
                    corners = detect_aruco_corners(
                        gray, dict_name=cfg.aruco_dict, marker_id=cfg.aruco_marker_id
                    )
                    if corners is not None:
                        detections.append((cam, corners))

                if len(detections) >= 2:
                    try:
                        scale_info = triangulate_aruco_scale(
                            detections, marker_size_m=cfg.marker_size_m
                        )
                    except ValueError as exc:
                        logger.warning(
                            "[M6a:scale_calibration] ArUco triangulation failed (%s); "
                            "falling back to metric_depth.",
                            exc,
                        )
                else:
                    logger.warning(
                        "[M6a:scale_calibration] Detected ArUco ID=%d in %d frame(s) (< 2); "
                        "falling back to Depth Anything V2 Metric.",
                        cfg.aruco_marker_id,
                        len(detections),
                    )

            if scale_info is None:
                from src.core.ply_utils import load_gaussian_ply
                from src.pipeline.gsplat_trainer import render_views_rgb_and_depth

                ply_path = out_path / "scene.ply"
                if not ply_path.is_file():
                    raise FileNotFoundError(
                        f"scene.ply required for metric_depth calibration fallback: {ply_path}"
                    )
                k = min(num_depth_keyframes, len(cameras.frames))
                indices = np.linspace(0, len(cameras.frames) - 1, k, dtype=int).tolist()
                splats = load_gaussian_ply(ply_path)
                _, rendered_depths = render_views_rgb_and_depth(
                    splats, cameras, device=device, frame_indices=indices
                )
                metric_depths = _predict_depth_anything_v2_metric(
                    images_dir, cameras, indices, device=device
                )
                scale_info = estimate_metric_depth_scale(metric_depths, rendered_depths)

        atomic_write_json(scale_path, scale_info)
        apply_scale_to_objects(objects_path, scale_info.scale_factor)

    stage_metrics = timer.to_metrics("M6a_scale_calibration")
    stage_metrics.extra = {
        "method": scale_info.method,
        "scale_factor": scale_info.scale_factor,
        "num_observations": scale_info.num_observations,
        "std_error_ratio": scale_info.std_error_ratio,
    }
    upsert_stage_metrics(metrics_path, scene_name, stage_metrics)

    logger.info(
        "[M6a:scale_calibration] method=%s | scale_factor=%.6f m/unit | obs=%d | std_err=%.4f",
        scale_info.method,
        scale_info.scale_factor,
        scale_info.num_observations,
        scale_info.std_error_ratio,
    )
    return scale_info


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="M6a: Calibrate metric scene scale (ArUco priority + Depth Anything V2 fallback)."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--scene", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--frames-dir", type=Path, default=None)
    parser.add_argument("--method", choices=["aruco", "metric_depth", "manual"], default=None)
    parser.add_argument("--manual-scale", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--skip-if-exists", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = load_config(args.config)
    scene_name = args.scene or cfg.scene_name
    out_dir = args.output_dir or (Path("outputs") / scene_name)
    scale_cfg = cfg.scale.model_copy(update={"method": args.method}) if args.method else cfg.scale
    calibrate_scale(
        out_dir=out_dir,
        scene_name=scene_name,
        cfg=scale_cfg,
        frames_dir=args.frames_dir,
        device=args.device or cfg.device,
        manual_scale_factor=args.manual_scale,
        skip_if_exists=args.skip_if_exists,
    )


if __name__ == "__main__":
    main()
