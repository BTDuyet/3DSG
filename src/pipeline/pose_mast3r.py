"""M2 (Ablation 3 Plugin) — MASt3R Pose Estimator implementing `BasePoseEstimator`.

Provides an optional, learning-based pose estimator alternative to COLMAP for
low-texture scenes and Ablation 3 (`COLMAP` vs `MASt3R` compute/time/VRAM/PSNR trade-off).

All heavy GPU imports (`torch`, `mast3r`, `dust3r`) are lazy inside
`_run_mast3r_inference(...)` so Windows CPU environments can import and unit-test
all conversion/output helpers cleanly without CUDA or `naver/mast3r` installed.

Outputs the exact same disk contract as `ColmapPoseEstimator`:
  - `outputs/<scene>/cameras.json` (`CamerasDataset`, OpenCV `c2w` 4x4, `source_estimator="mast3r"`)
  - `outputs/<scene>/points3D_sparse.ply` (binary little-endian sparse cloud for 3DGS init)
  - `outputs/<scene>/metrics.json` (stage `M2_pose_mast3r` timing + peak CUDA VRAM)
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from src.core.config import PoseConfig, load_config
from src.core.io_utils import atomic_write_json, load_json, upsert_stage_metrics
from src.core.logging_utils import get_logger, stage_timer
from src.core.schemas import CameraFrame, CamerasDataset, StageMetrics
from src.pipeline.pose_base import BasePoseEstimator, is_valid_c2w, list_frame_images
from src.pipeline.pose_colmap import ColmapPoint3D, write_sparse_ply

logger = get_logger(__name__)

DEFAULT_MAST3R_MODEL = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"


@dataclass(frozen=True)
class Mast3rRawOutput:
    """Normalized output returned by MASt3R inference (or CPU unit-test mocks).

    All arrays are NumPy on CPU:
      - `image_names`: list of length `M` matching filenames in `frames_dir`.
      - `c2w`: `(M, 4, 4)` float64 OpenCV camera-to-world matrices.
      - `focals`: `(M,)` or `(M, 2)` float64 focal lengths measured at `proc_sizes`.
      - `principal_points`: optional `(M, 2)` float64 `(cx, cy)` measured at `proc_sizes`.
      - `proc_sizes`: `(M, 2)` int `(width_proc, height_proc)` used during MASt3R inference.
      - `points_xyz`: `(P, 3)` float32 3D points in the same world coordinate frame.
      - `points_rgb`: `(P, 3)` uint8 colors in `[0, 255]`.
      - `points_conf`: optional `(P,)` float32 confidence scores.
    """

    image_names: list[str]
    c2w: np.ndarray
    focals: np.ndarray
    proc_sizes: np.ndarray
    points_xyz: np.ndarray
    points_rgb: np.ndarray
    principal_points: np.ndarray | None = None
    points_conf: np.ndarray | None = None


Mast3rBackendFn = Callable[..., Mast3rRawOutput]


def orthonormalize_c2w(mat: np.ndarray) -> np.ndarray:
    """Project a near-rigid 4x4 matrix onto proper SE(3) via SVD polar decomposition."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        raise ValueError(f"Expected finite 4x4 matrix, got shape {arr.shape}")
    u, _, vt = np.linalg.svd(arr[:3, :3])
    rot = u @ vt
    if np.linalg.det(rot) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot
    out[:3, 3] = arr[:3, 3]
    return out


def rescale_intrinsics(
    focal: float | Sequence[float] | np.ndarray,
    proc_size: tuple[int, int],
    orig_size: tuple[int, int],
    principal_point: tuple[float, float] | None = None,
) -> tuple[float, float, float, float]:
    """Rescale `(fx, fy, cx, cy)` from MASt3R inference resolution to original frame size."""
    w_proc, h_proc = float(proc_size[0]), float(proc_size[1])
    w_orig, h_orig = float(orig_size[0]), float(orig_size[1])
    if w_proc <= 0 or h_proc <= 0 or w_orig <= 0 or h_orig <= 0:
        raise ValueError(f"Invalid image sizes: proc={proc_size}, orig={orig_size}")

    f_arr = np.asarray(focal, dtype=np.float64).reshape(-1)
    if f_arr.size == 1:
        fx_proc = fy_proc = float(f_arr[0])
    elif f_arr.size >= 2:
        fx_proc, fy_proc = float(f_arr[0]), float(f_arr[1])
    else:
        raise ValueError("Focal length must have 1 or 2 entries.")

    if principal_point is not None:
        cx_proc, cy_proc = float(principal_point[0]), float(principal_point[1])
    else:
        cx_proc, cy_proc = w_proc * 0.5, h_proc * 0.5

    sx = w_orig / w_proc
    sy = h_orig / h_proc
    return fx_proc * sx, fy_proc * sy, cx_proc * sx, cy_proc * sy


def subsample_dense_points(
    xyz: np.ndarray,
    rgb: np.ndarray,
    *,
    conf: np.ndarray | None = None,
    conf_percentile: float = 40.0,
    max_points: int = 50_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter non-finite / low-confidence MASt3R dense points and cap count deterministically."""
    pts = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    cols = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
    if pts.shape[0] != cols.shape[0]:
        raise ValueError(f"Point count mismatch: xyz={pts.shape[0]}, rgb={cols.shape[0]}")
    if pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)

    valid = np.all(np.isfinite(pts), axis=1)
    if conf is not None:
        c = np.asarray(conf, dtype=np.float32).reshape(-1)
        if c.shape[0] != pts.shape[0]:
            raise ValueError(f"Confidence length mismatch: conf={c.shape[0]}, xyz={pts.shape[0]}")
        valid &= np.isfinite(c)
        if np.any(valid):
            thresh = float(np.percentile(c[valid], np.clip(conf_percentile, 0.0, 99.0)))
            valid &= c >= thresh

    pts = pts[valid]
    cols = cols[valid]
    if max_points > 0 and pts.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(pts.shape[0], size=max_points, replace=False)
        idx.sort()
        pts = pts[idx]
        cols = cols[idx]
    return np.ascontiguousarray(pts, np.float32), np.ascontiguousarray(cols, np.uint8)


def build_cameras_dataset_from_mast3r(
    raw: Mast3rRawOutput,
    *,
    scene_name: str,
    orig_sizes_by_name: dict[str, tuple[int, int]],
    total_input_frames: int,
) -> CamerasDataset:
    """Convert raw MASt3R poses/intrinsics into a validated OpenCV `c2w` `CamerasDataset`."""
    m = len(raw.image_names)
    if raw.c2w.shape != (m, 4, 4):
        raise ValueError(f"Expected c2w shape ({m}, 4, 4), got {raw.c2w.shape}")
    if raw.proc_sizes.shape != (m, 2):
        raise ValueError(f"Expected proc_sizes shape ({m}, 2), got {raw.proc_sizes.shape}")

    indexed = sorted(range(m), key=lambda i: raw.image_names[i])
    frames: list[CameraFrame] = []
    for frame_id, idx in enumerate(indexed):
        name = raw.image_names[idx]
        if name not in orig_sizes_by_name:
            raise KeyError(f"Image '{name}' from MASt3R output not found in frames directory.")
        w_orig, h_orig = orig_sizes_by_name[name]
        p_size = (int(raw.proc_sizes[idx, 0]), int(raw.proc_sizes[idx, 1]))
        pp = (
            (float(raw.principal_points[idx, 0]), float(raw.principal_points[idx, 1]))
            if raw.principal_points is not None
            else None
        )
        fx, fy, cx, cy = rescale_intrinsics(raw.focals[idx], p_size, (w_orig, h_orig), pp)
        c2w = orthonormalize_c2w(raw.c2w[idx])
        if not is_valid_c2w(c2w):
            raise ValueError(f"Failed to produce valid SE(3) c2w matrix for frame '{name}'.")

        frames.append(
            CameraFrame(
                id=frame_id,
                file_name=name,
                width=w_orig,
                height=h_orig,
                fx=float(fx),
                fy=float(fy),
                cx=float(cx),
                cy=float(cy),
                c2w=c2w.tolist(),
                distortion=[],
            )
        )

    denom = max(total_input_frames, len(frames), 1)
    registered_ratio = min(1.0, len(frames) / float(denom))
    return CamerasDataset(
        scene_name=scene_name,
        camera_model="PINHOLE",
        source_estimator="mast3r",
        total_input_frames=total_input_frames,
        registered_ratio=round(registered_ratio, 6),
        frames=frames,
    )


def _select_scene_graph(matcher: str, num_images: int, override: str | None) -> str:
    if override:
        return override
    if matcher == "exhaustive" or num_images <= 12:
        return "complete"
    # Windowed graph keeps runtime/VRAM bounded on Colab T4/L4 for 50-160 frames
    return "swin-5"


def _run_mast3r_inference(
    image_paths: list[Path],
    *,
    cache_dir: Path,
    model_name: str,
    device: str,
    image_size: int,
    scene_graph: str,
    lr1: float,
    niter1: int,
    lr2: float,
    niter2: int,
) -> Mast3rRawOutput:
    """Lazy-imported GPU runner wrapping official `naver/mast3r` `sparse_global_alignment`."""
    try:
        import torch
        from dust3r.utils.image import load_images
        from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
        from mast3r.image_pairs import make_pairs
        from mast3r.model import AsymmetricMASt3R
    except ImportError as exc:
        raise RuntimeError(
            "MASt3R dependencies are not installed in this environment. "
            "Install `naver/mast3r` (and its `dust3r` submodule) on Linux/Colab CUDA "
            "before running `pose_mast3r.py` (see notebooks/colab_pipeline.ipynb)."
        ) from exc

    run_device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    file_strs = [str(p) for p in image_paths]
    logger.info(
        "Loading MASt3R '%s' on %s (n_images=%d, size=%d, scene_graph=%s)",
        model_name,
        run_device,
        len(file_strs),
        image_size,
        scene_graph,
    )
    model = AsymmetricMASt3R.from_pretrained(model_name).to(run_device)
    imgs = load_images(file_strs, size=image_size)
    pairs = make_pairs(imgs, scene_graph=scene_graph, symmetrize=True)

    cache_dir.mkdir(parents=True, exist_ok=True)
    scene = sparse_global_alignment(
        filelist=file_strs,
        pairs_in=pairs,
        cache_path=str(cache_dir),
        model=model,
        device=run_device,
        lr1=lr1,
        niter1=niter1,
        lr2=lr2,
        niter2=niter2,
    )

    c2w = scene.get_im_poses().detach().cpu().numpy().astype(np.float64)
    focals = scene.get_focals().detach().cpu().numpy().astype(np.float64)
    pp = None
    if hasattr(scene, "get_principal_points"):
        pp = scene.get_principal_points().detach().cpu().numpy().astype(np.float64)

    proc_sizes = np.array(
        [[int(im["true_shape"][0, 1]), int(im["true_shape"][0, 0])] for im in imgs],
        dtype=np.int32,
    )

    pts3d_list, _, conf_list = scene.get_dense_pts3d()
    xyz_parts: list[np.ndarray] = []
    rgb_parts: list[np.ndarray] = []
    conf_parts: list[np.ndarray] = []
    for idx, (pts_t, conf_t) in enumerate(zip(pts3d_list, conf_list, strict=True)):
        pts_np = pts_t.detach().cpu().numpy().reshape(-1, 3).astype(np.float32)
        conf_np = conf_t.detach().cpu().numpy().reshape(-1).astype(np.float32)
        # Convert normalized [-1, 1] image tensor back to uint8 RGB matching pixel count
        img_chw = imgs[idx]["img"][0].detach().cpu().numpy()
        rgb_np = np.clip((img_chw.transpose(1, 2, 0) * 0.5 + 0.5) * 255.0, 0.0, 255.0)
        rgb_flat = rgb_np.reshape(-1, 3).astype(np.uint8)
        xyz_parts.append(pts_np)
        rgb_parts.append(rgb_flat)
        conf_parts.append(conf_np)

    return Mast3rRawOutput(
        image_names=[p.name for p in image_paths],
        c2w=c2w,
        focals=focals,
        principal_points=pp,
        proc_sizes=proc_sizes,
        points_xyz=np.concatenate(xyz_parts, axis=0) if xyz_parts else np.zeros((0, 3), np.float32),
        points_rgb=np.concatenate(rgb_parts, axis=0) if rgb_parts else np.zeros((0, 3), np.uint8),
        points_conf=(
            np.concatenate(conf_parts, axis=0) if conf_parts else np.zeros((0,), np.float32)
        ),
    )


class Mast3rPoseEstimator(BasePoseEstimator):
    """MASt3R-based camera pose estimator implementing `BasePoseEstimator`."""

    def __init__(
        self,
        cfg: PoseConfig,
        *,
        model_name: str = DEFAULT_MAST3R_MODEL,
        device: str = "cuda",
        image_size: int = 512,
        scene_graph: str | None = None,
        max_sparse_points: int = 50_000,
        conf_percentile: float = 40.0,
        lr1: float = 0.07,
        niter1: int = 300,
        lr2: float = 0.01,
        niter2: int = 100,
        seed: int = 42,
        backend_fn: Mast3rBackendFn | None = None,
    ) -> None:
        self.cfg = cfg
        self.model_name = model_name
        self.device = device
        self.image_size = image_size
        self.scene_graph = scene_graph
        self.max_sparse_points = max_sparse_points
        self.conf_percentile = conf_percentile
        self.lr1 = lr1
        self.niter1 = niter1
        self.lr2 = lr2
        self.niter2 = niter2
        self.seed = seed
        self._backend_fn = backend_fn or _run_mast3r_inference

    def run(
        self,
        frames_dir: Path,
        out_dir: Path,
        scene_name: str,
        skip_if_exists: bool = False,
    ) -> CamerasDataset:
        frames_path = Path(frames_dir)
        out_path = Path(out_dir)
        cameras_json = out_path / "cameras.json"
        sparse_ply = out_path / "points3D_sparse.ply"
        metrics_path = out_path / "metrics.json"

        if skip_if_exists and cameras_json.is_file() and sparse_ply.is_file():
            logger.info("[M2:pose_mast3r] Outputs already exist at %s — skipping", out_path)
            upsert_stage_metrics(
                metrics_path,
                scene_name,
                StageMetrics(
                    stage="M2_pose_mast3r",
                    duration_s=0.0,
                    peak_vram_gb=0.0,
                    status="skipped",
                ),
            )
            return CamerasDataset.model_validate(load_json(cameras_json))

        image_paths = list_frame_images(frames_path)
        if not image_paths:
            raise FileNotFoundError(f"No frame images found in {frames_path}")

        orig_sizes: dict[str, tuple[int, int]] = {}
        for img_path in image_paths:
            with Image.open(img_path) as im:
                orig_sizes[img_path.name] = (im.width, im.height)

        graph = _select_scene_graph(self.cfg.matcher, len(image_paths), self.scene_graph)
        cache_dir = out_path / "mast3r_cache"

        with stage_timer("M2_pose_mast3r", logger=logger) as timer:
            raw = self._backend_fn(
                image_paths,
                cache_dir=cache_dir,
                model_name=self.model_name,
                device=self.device,
                image_size=self.image_size,
                scene_graph=graph,
                lr1=self.lr1,
                niter1=self.niter1,
                lr2=self.lr2,
                niter2=self.niter2,
            )
            dataset = build_cameras_dataset_from_mast3r(
                raw,
                scene_name=scene_name,
                orig_sizes_by_name=orig_sizes,
                total_input_frames=len(image_paths),
            )
            pts_xyz, pts_rgb = subsample_dense_points(
                raw.points_xyz,
                raw.points_rgb,
                conf=raw.points_conf,
                conf_percentile=self.conf_percentile,
                max_points=self.max_sparse_points,
                seed=self.seed,
            )
            atomic_write_json(cameras_json, dataset)
            write_sparse_ply(sparse_ply, ColmapPoint3D(xyz=pts_xyz, rgb=pts_rgb))

        if dataset.registered_ratio < self.cfg.min_registered_ratio:
            logger.warning(
                "Low registration ratio (%.1f%% < %.1f%%) from MASt3R on scene '%s'.",
                dataset.registered_ratio * 100.0,
                self.cfg.min_registered_ratio * 100.0,
                scene_name,
            )

        upsert_stage_metrics(
            metrics_path,
            scene_name,
            StageMetrics(
                stage="M2_pose_mast3r",
                duration_s=round(timer.duration_s, 3),
                peak_vram_gb=round(timer.peak_vram_gb, 3),
                status="ok",
                extra={
                    "estimator": "mast3r",
                    "model_name": self.model_name,
                    "scene_graph": graph,
                    "image_size": self.image_size,
                    "num_registered": len(dataset.frames),
                    "total_input_frames": dataset.total_input_frames,
                    "registered_ratio": dataset.registered_ratio,
                    "num_sparse_points": int(pts_xyz.shape[0]),
                },
            ),
        )
        return dataset


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="M2 (Ablation 3): Estimate OpenCV c2w camera poses using MASt3R."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/ablation_mast3r.yaml"))
    parser.add_argument("--scene", type=str, default=None, help="Override scene_name from config.")
    parser.add_argument("--frames-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None, help="Override device (cuda/cpu).")
    parser.add_argument("--model", type=str, default=DEFAULT_MAST3R_MODEL)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument(
        "--scene-graph",
        type=str,
        default=None,
        help="MASt3R pair graph (e.g. 'swin-5', 'logwin-5', 'complete').",
    )
    parser.add_argument("--max-sparse-points", type=int, default=50_000)
    parser.add_argument("--conf-percentile", type=float, default=40.0)
    parser.add_argument("--skip-if-exists", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg = load_config(args.config)
    scene_name = args.scene or cfg.scene_name
    out_dir = args.output_dir or (Path("outputs") / scene_name)
    frames_dir = args.frames_dir or (out_dir / "frames")
    device = args.device or cfg.device

    estimator = Mast3rPoseEstimator(
        cfg.pose,
        model_name=args.model,
        device=device,
        image_size=args.image_size,
        scene_graph=args.scene_graph,
        max_sparse_points=args.max_sparse_points,
        conf_percentile=args.conf_percentile,
        seed=cfg.seed,
    )
    estimator.run(
        frames_dir=frames_dir,
        out_dir=out_dir,
        scene_name=scene_name,
        skip_if_exists=args.skip_if_exists,
    )


if __name__ == "__main__":
    main()
