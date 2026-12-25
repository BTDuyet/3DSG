"""M3 — Core 3D Gaussian Splatting Trainer (`gsplat`) & Evaluation.

Initializes Gaussians from `points3D_sparse.ply`, trains on OpenCV `c2w` views from
`cameras.json` using `L = (1 - lambda) * L1 + lambda * (1 - SSIM)` (`lambda = 0.2`),
holds out `1 / eval_every_n` images for PSNR/SSIM/LPIPS validation, exports standard
3DGS `scene.ply` atomically, and updates `metrics.json`.

All heavy GPU imports (`torch`, `gsplat`, `lpips`) are lazy so CPU environments
(e.g., Windows local dev & unit tests) can import and test pure helpers safely.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.core.config import GsplatConfig, load_config
from src.core.io_utils import load_json, update_metrics_fields, upsert_stage_metrics
from src.core.logging_utils import get_logger, stage_timer
from src.core.ply_utils import (
    GaussianSplatData,
    load_sparse_ply,
    rgb_to_sh0,
    save_gaussian_ply,
)
from src.core.schemas import CamerasDataset, MetricsManifest, StageMetrics

logger = get_logger(__name__)

DEFAULT_SSIM_LAMBDA = 0.2


@dataclass(frozen=True)
class TrainingResult:
    """Summary returned by `train_gsplat`."""

    scene_name: str
    ply_path: Path | None
    num_gaussians: int
    psnr: float | None
    ssim: float | None
    lpips: float | None
    ply_size_mb: float | None
    num_train_views: int
    num_val_views: int


def resolve_images_dir(out_dir: str | Path, explicit_frames_dir: str | Path | None = None) -> Path:
    """Select the image directory matching `cameras.json` intrinsics.

    If `explicit_frames_dir` is omitted, prefers COLMAP's undistorted images directory
    (`out_dir/colmap/undistorted/images`) when present, otherwise `out_dir/frames`.
    """
    if explicit_frames_dir is not None:
        return Path(explicit_frames_dir)
    base = Path(out_dir)
    undistorted = base / "colmap" / "undistorted" / "images"
    if undistorted.is_dir():
        return undistorted
    return base / "frames"


def split_train_val_indices(num_frames: int, eval_every_n: int) -> tuple[list[int], list[int]]:
    """Split view indices into `(train_indices, val_indices)` holding out every N-th view."""
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    if eval_every_n <= 1 or num_frames < 2:
        return list(range(num_frames)), []
    val_indices = [i for i in range(num_frames) if i % eval_every_n == 0]
    train_indices = [i for i in range(num_frames) if i % eval_every_n != 0]
    # Guarantee train split is never empty on tiny datasets
    if not train_indices:
        train_indices = val_indices[1:]
        val_indices = val_indices[:1]
    return train_indices, val_indices


def compute_psnr_np(pred_01: np.ndarray, gt_01: np.ndarray) -> float:
    """Compute PSNR (dB) between two float images in `[0, 1]`."""
    diff = np.asarray(pred_01, dtype=np.float64) - np.asarray(gt_01, dtype=np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10(1.0 / mse))


def compute_ssim_np(pred_01: np.ndarray, gt_01: np.ndarray, sigma: float = 1.5) -> float:
    """Compute mean structural similarity (SSIM) on HxWxC images in `[0, 1]`."""
    from scipy.ndimage import gaussian_filter

    x = np.asarray(pred_01, dtype=np.float64)
    y = np.asarray(gt_01, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"SSIM shape mismatch: {x.shape} vs {y.shape}")
    if x.ndim == 2:
        x = x[..., None]
        y = y[..., None]

    c1 = 0.01**2
    c2 = 0.03**2
    scores: list[float] = []
    for ch in range(x.shape[2]):
        xc = x[..., ch]
        yc = y[..., ch]
        mu_x = gaussian_filter(xc, sigma=sigma)
        mu_y = gaussian_filter(yc, sigma=sigma)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sigma_x2 = np.maximum(0.0, gaussian_filter(xc * xc, sigma=sigma) - mu_x2)
        sigma_y2 = np.maximum(0.0, gaussian_filter(yc * yc, sigma=sigma) - mu_y2)
        sigma_xy = gaussian_filter(xc * yc, sigma=sigma) - mu_xy
        num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
        scores.append(float(np.mean(num / den)))
    return float(np.mean(scores))


def compute_initial_scales_log(xyz: np.ndarray, k: int = 3) -> np.ndarray:
    """Estimate initial isotropic log-scales from mean KNN distances."""
    from scipy.spatial import cKDTree

    pts = np.asarray(xyz, dtype=np.float64)
    n = pts.shape[0]
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if n <= 1:
        return np.full((n, 3), math.log(0.01), dtype=np.float32)

    query_k = min(k + 1, n)
    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=query_k)
    mean_d = np.mean(dists[:, 1:], axis=1)
    clamped = np.clip(mean_d, 1e-5, 1e2)
    log_s = np.log(clamped).astype(np.float32)
    return np.repeat(log_s[:, None], 3, axis=1)


def init_gaussians_from_sparse(
    xyz: np.ndarray,
    rgb_uint8: np.ndarray,
    sh_degree: int = 2,
    init_opacity: float = 0.1,
) -> GaussianSplatData:
    """Build initial `GaussianSplatData` from sparse COLMAP points."""
    pts = np.asarray(xyz, dtype=np.float32)
    n = int(pts.shape[0])
    rgb_01 = np.asarray(rgb_uint8, dtype=np.float32) / 255.0
    f_dc = rgb_to_sh0(rgb_01)
    num_rest = (sh_degree + 1) ** 2 - 1
    f_rest = np.zeros((n, num_rest, 3), dtype=np.float32)

    p = float(np.clip(init_opacity, 1e-4, 1.0 - 1e-4))
    opacity_logit = math.log(p / (1.0 - p))
    opacity = np.full((n,), opacity_logit, dtype=np.float32)

    scale = compute_initial_scales_log(pts, k=3)
    rotation = np.zeros((n, 4), dtype=np.float32)
    if n > 0:
        rotation[:, 0] = 1.0  # identity quaternion [w, x, y, z]

    return GaussianSplatData(
        xyz=pts,
        f_dc=f_dc,
        f_rest=f_rest,
        opacity=opacity,
        scale=scale,
        rotation=rotation,
    )


def cap_gaussians_data(splats: GaussianSplatData, max_gaussians: int) -> GaussianSplatData:
    """Keep at most `max_gaussians` highest-opacity Gaussians to protect memory/size."""
    if max_gaussians <= 0:
        raise ValueError("max_gaussians must be positive")
    if splats.num_gaussians <= max_gaussians:
        return splats
    keep = np.argpartition(splats.opacity, -max_gaussians)[-max_gaussians:]
    keep.sort()
    return splats.subset(keep)


def compute_scene_scale(cameras: CamerasDataset) -> float:
    """Compute camera-rig radius used to scale Adam learning rates and densification."""
    if not cameras.frames:
        return 1.0
    centers = np.stack([np.asarray(f.c2w, dtype=np.float64)[:3, 3] for f in cameras.frames], axis=0)
    mean_center = centers.mean(axis=0, keepdims=True)
    dists = np.linalg.norm(centers - mean_center, axis=1)
    return float(max(1.1 * float(np.max(dists)), 1e-3))


def _load_image_uint8(path: Path, expected_w: int, expected_h: int) -> np.ndarray:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if rgb.size != (expected_w, expected_h):
            rgb = rgb.resize((expected_w, expected_h), Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.uint8)


def _create_gaussian_window(window_size: int, sigma: float, channels: int, torch_mod: Any) -> Any:
    coords = torch_mod.arange(window_size, dtype=torch_mod.float32) - window_size // 2
    g = torch_mod.exp(-(coords**2) / (2.0 * sigma**2))
    g = g / g.sum()
    window_2d = g[:, None] @ g[None, :]
    return window_2d.expand(channels, 1, window_size, window_size).contiguous()


def _torch_ssim(pred_bchw: Any, gt_bchw: Any, window_size: int = 11) -> Any:
    import torch
    import torch.nn.functional as F

    channels = int(pred_bchw.shape[1])
    window = _create_gaussian_window(window_size, 1.5, channels, torch).to(
        device=pred_bchw.device, dtype=pred_bchw.dtype
    )
    pad = window_size // 2
    mu_x = F.conv2d(pred_bchw, window, padding=pad, groups=channels)
    mu_y = F.conv2d(gt_bchw, window, padding=pad, groups=channels)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sigma_x2 = F.conv2d(pred_bchw * pred_bchw, window, padding=pad, groups=channels) - mu_x2
    sigma_y2 = F.conv2d(gt_bchw * gt_bchw, window, padding=pad, groups=channels) - mu_y2
    sigma_xy = F.conv2d(pred_bchw * gt_bchw, window, padding=pad, groups=channels) - mu_xy
    c1 = 0.01**2
    c2 = 0.03**2
    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    return (num / den).mean()


def _import_gpu_stack() -> tuple[Any, Any, Any]:
    """Lazily import `torch`, `rasterization`, and `DefaultStrategy` from `gsplat`."""
    try:
        import torch
        from gsplat import rasterization
        from gsplat.strategy import DefaultStrategy
    except ImportError as exc:
        raise RuntimeError(
            "M3 (gsplat_trainer) requires `torch` and `gsplat` on a CUDA GPU environment. "
            "Run this stage on Google Colab after installing `pip install -e '.[colab]'`."
        ) from exc
    return torch, rasterization, DefaultStrategy


def render_views_rgb_and_depth(
    splats: GaussianSplatData,
    cameras: CamerasDataset,
    *,
    device: str = "cuda",
    frame_indices: list[int] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Render RGB (`uint8 HxWx3`) and expected depth (`float32 HxW`) for selected camera views.

    Used by M5 (`semantic_lifting.py` depth check) and M6 (`scale_calibration.py`).
    """
    torch, rasterization, _ = _import_gpu_stack()
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for gsplat rendering, but no GPU is available.")

    dev = torch.device(device)
    means = torch.from_numpy(splats.xyz).to(dev, dtype=torch.float32)
    quats = torch.nn.functional.normalize(
        torch.from_numpy(splats.rotation).to(dev, dtype=torch.float32), dim=-1
    )
    scales = torch.exp(torch.from_numpy(splats.scale).to(dev, dtype=torch.float32))
    opacities = torch.sigmoid(torch.from_numpy(splats.opacity).to(dev, dtype=torch.float32))
    sh0 = torch.from_numpy(splats.f_dc[:, None, :]).to(dev, dtype=torch.float32)
    shN = torch.from_numpy(splats.f_rest).to(dev, dtype=torch.float32)
    colors = torch.cat([sh0, shN], dim=1) if shN.shape[1] > 0 else sh0
    sh_degree = splats.sh_degree

    indices = frame_indices if frame_indices is not None else list(range(len(cameras.frames)))
    rgb_list: list[np.ndarray] = []
    depth_list: list[np.ndarray] = []

    with torch.no_grad():
        for idx in indices:
            cam = cameras.frames[idx]
            c2w = torch.tensor(cam.c2w, device=dev, dtype=torch.float32)
            viewmat = torch.linalg.inv(c2w).unsqueeze(0)
            k_mat = torch.tensor(
                [[cam.fx, 0.0, cam.cx], [0.0, cam.fy, cam.cy], [0.0, 0.0, 1.0]],
                device=dev,
                dtype=torch.float32,
            ).unsqueeze(0)
            renders, _alphas, _info = rasterization(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmats=viewmat,
                Ks=k_mat,
                width=cam.width,
                height=cam.height,
                sh_degree=sh_degree,
                render_mode="RGB+ED",
                packed=False,
            )
            rgb = torch.clamp(renders[0, ..., :3], 0.0, 1.0)
            depth = renders[0, ..., 3]
            rgb_list.append((rgb.cpu().numpy() * 255.0).round().astype(np.uint8))
            depth_list.append(depth.cpu().numpy().astype(np.float32))

    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return rgb_list, depth_list


def _run_torch_training(
    init_splats: GaussianSplatData,
    cameras: CamerasDataset,
    images_dir: Path,
    cfg: GsplatConfig,
    *,
    device: str,
    seed: int,
    ssim_lambda: float,
) -> tuple[GaussianSplatData, float | None, float | None, float | None, int, int]:
    torch, rasterization, DefaultStrategy = _import_gpu_stack()
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device requested for M3 training, but torch.cuda.is_available() is False. "
            "Run on Google Colab GPU (T4/L4) or pass --device cpu (very slow)."
        )

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    train_idx, val_idx = split_train_val_indices(len(cameras.frames), cfg.eval_every_n)
    scene_scale = compute_scene_scale(cameras)

    # Preload uint8 images on CPU RAM and move one view per step to GPU to save VRAM
    images_cpu: list[np.ndarray] = []
    viewmats_list: list[np.ndarray] = []
    ks_list: list[np.ndarray] = []
    for cam in cameras.frames:
        img_path = images_dir / cam.file_name
        if not img_path.is_file():
            raise FileNotFoundError(f"Training image not found: {img_path}")
        images_cpu.append(_load_image_uint8(img_path, cam.width, cam.height))
        c2w = np.asarray(cam.c2w, dtype=np.float32)
        viewmats_list.append(np.linalg.inv(c2w))
        ks_list.append(
            np.array(
                [[cam.fx, 0.0, cam.cx], [0.0, cam.fy, cam.cy], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )
        )

    params = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(
                torch.from_numpy(init_splats.xyz).to(dev, dtype=torch.float32)
            ),
            "scales": torch.nn.Parameter(
                torch.from_numpy(init_splats.scale).to(dev, dtype=torch.float32)
            ),
            "quats": torch.nn.Parameter(
                torch.from_numpy(init_splats.rotation).to(dev, dtype=torch.float32)
            ),
            "opacities": torch.nn.Parameter(
                torch.from_numpy(init_splats.opacity).to(dev, dtype=torch.float32)
            ),
            "sh0": torch.nn.Parameter(
                torch.from_numpy(init_splats.f_dc[:, None, :]).to(dev, dtype=torch.float32)
            ),
            "shN": torch.nn.Parameter(
                torch.from_numpy(init_splats.f_rest).to(dev, dtype=torch.float32)
            ),
        }
    )

    optimizers: dict[str, Any] = {
        "means": torch.optim.Adam([params["means"]], lr=1.6e-4 * scene_scale, eps=1e-15),
        "scales": torch.optim.Adam([params["scales"]], lr=5e-3, eps=1e-15),
        "quats": torch.optim.Adam([params["quats"]], lr=1e-3, eps=1e-15),
        "opacities": torch.optim.Adam([params["opacities"]], lr=5e-2, eps=1e-15),
        "sh0": torch.optim.Adam([params["sh0"]], lr=2.5e-3, eps=1e-15),
        "shN": torch.optim.Adam([params["shN"]], lr=2.5e-3 / 20.0, eps=1e-15),
    }
    means_lr_init = 1.6e-4 * scene_scale
    means_lr_final = 1.6e-6 * scene_scale
    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizers["means"],
        gamma=(means_lr_final / max(means_lr_init, 1e-12)) ** (1.0 / max(cfg.steps, 1)),
    )

    strategy = DefaultStrategy(verbose=False)
    strategy.check_sanity(params, optimizers)
    strategy_state = strategy.initialize_state(scene_scale=scene_scale)

    rng = np.random.default_rng(seed)
    sh_degree_interval = 1000
    log_every = max(1, cfg.steps // 10)

    for step in range(cfg.steps):
        frame_idx = int(rng.choice(train_idx))
        cam = cameras.frames[frame_idx]
        gt = torch.from_numpy(images_cpu[frame_idx]).to(dev, dtype=torch.float32) / 255.0
        viewmat = torch.from_numpy(viewmats_list[frame_idx]).to(dev).unsqueeze(0)
        k_mat = torch.from_numpy(ks_list[frame_idx]).to(dev).unsqueeze(0)

        colors = torch.cat([params["sh0"], params["shN"]], dim=1) if cfg.sh_degree > 0 else params["sh0"]
        active_sh = min(cfg.sh_degree, step // sh_degree_interval)

        renders, _alphas, info = rasterization(
            means=params["means"],
            quats=torch.nn.functional.normalize(params["quats"], dim=-1),
            scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]),
            colors=colors,
            viewmats=viewmat,
            Ks=k_mat,
            width=cam.width,
            height=cam.height,
            sh_degree=active_sh,
            render_mode="RGB",
            packed=False,
        )
        pred = torch.clamp(renders[0], 0.0, 1.0)
        l1_loss = torch.nn.functional.l1_loss(pred, gt)
        pred_bchw = pred.permute(2, 0, 1).unsqueeze(0)
        gt_bchw = gt.permute(2, 0, 1).unsqueeze(0)
        ssim_val = _torch_ssim(pred_bchw, gt_bchw)
        loss = (1.0 - ssim_lambda) * l1_loss + ssim_lambda * (1.0 - ssim_val)

        allow_refine = int(params["means"].shape[0]) < cfg.max_gaussians
        if allow_refine:
            strategy.step_pre_backward(
                params=params,
                optimizers=optimizers,
                state=strategy_state,
                step=step,
                info=info,
            )

        loss.backward()

        if allow_refine:
            strategy.step_post_backward(
                params=params,
                optimizers=optimizers,
                state=strategy_state,
                step=step,
                info=info,
                packed=False,
            )

        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        scheduler.step()

        if (step + 1) % log_every == 0 or step == cfg.steps - 1:
            logger.info(
                "[M3:gsplat] step %d/%d | loss=%.4f | l1=%.4f | ssim=%.4f | gaussians=%d",
                step + 1,
                cfg.steps,
                float(loss.item()),
                float(l1_loss.item()),
                float(ssim_val.item()),
                int(params["means"].shape[0]),
            )

    # Evaluation on held-out validation views
    psnr_mean: float | None = None
    ssim_mean: float | None = None
    lpips_mean: float | None = None

    if val_idx:
        lpips_fn = None
        try:
            import lpips as lpips_pkg  # type: ignore[import-not-found]

            lpips_fn = lpips_pkg.LPIPS(net="alex").to(dev).eval()
        except ImportError:
            logger.warning("[M3:gsplat] `lpips` not installed; skipping LPIPS evaluation.")

        psnrs: list[float] = []
        ssims: list[float] = []
        lpipss: list[float] = []
        with torch.no_grad():
            for idx in val_idx:
                cam = cameras.frames[idx]
                gt = torch.from_numpy(images_cpu[idx]).to(dev, dtype=torch.float32) / 255.0
                viewmat = torch.from_numpy(viewmats_list[idx]).to(dev).unsqueeze(0)
                k_mat = torch.from_numpy(ks_list[idx]).to(dev).unsqueeze(0)
                colors = (
                    torch.cat([params["sh0"], params["shN"]], dim=1)
                    if cfg.sh_degree > 0
                    else params["sh0"]
                )
                renders, _alphas, _info = rasterization(
                    means=params["means"],
                    quats=torch.nn.functional.normalize(params["quats"], dim=-1),
                    scales=torch.exp(params["scales"]),
                    opacities=torch.sigmoid(params["opacities"]),
                    colors=colors,
                    viewmats=viewmat,
                    Ks=k_mat,
                    width=cam.width,
                    height=cam.height,
                    sh_degree=cfg.sh_degree,
                    render_mode="RGB",
                    packed=False,
                )
                pred = torch.clamp(renders[0], 0.0, 1.0)
                mse = float(torch.mean((pred - gt) ** 2).item())
                psnrs.append(float("inf") if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse))
                pred_bchw = pred.permute(2, 0, 1).unsqueeze(0)
                gt_bchw = gt.permute(2, 0, 1).unsqueeze(0)
                ssims.append(float(_torch_ssim(pred_bchw, gt_bchw).item()))
                if lpips_fn is not None:
                    score = lpips_fn(pred_bchw * 2.0 - 1.0, gt_bchw * 2.0 - 1.0)
                    lpipss.append(float(score.item()))

        finite_psnrs = [v for v in psnrs if math.isfinite(v)]
        psnr_mean = round(float(np.mean(finite_psnrs)), 4) if finite_psnrs else None
        ssim_mean = round(float(np.mean(ssims)), 4) if ssims else None
        lpips_mean = round(float(np.mean(lpipss)), 4) if lpipss else None

    trained = GaussianSplatData(
        xyz=params["means"].detach().cpu().numpy().astype(np.float32),
        f_dc=params["sh0"].detach().cpu().numpy()[:, 0, :].astype(np.float32),
        f_rest=params["shN"].detach().cpu().numpy().astype(np.float32),
        opacity=params["opacities"].detach().cpu().numpy().astype(np.float32),
        scale=params["scales"].detach().cpu().numpy().astype(np.float32),
        rotation=torch.nn.functional.normalize(params["quats"].detach(), dim=-1)
        .cpu()
        .numpy()
        .astype(np.float32),
    )
    trained = cap_gaussians_data(trained, cfg.max_gaussians)

    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return trained, psnr_mean, ssim_mean, lpips_mean, len(train_idx), len(val_idx)


def train_gsplat(
    out_dir: str | Path,
    scene_name: str,
    cfg: GsplatConfig,
    *,
    frames_dir: str | Path | None = None,
    device: str = "cuda",
    seed: int = 42,
    ssim_lambda: float = DEFAULT_SSIM_LAMBDA,
    skip_if_exists: bool = False,
) -> TrainingResult:
    """Run M3 3D Gaussian Splatting training, validation, and atomic `scene.ply` export."""
    out_path = Path(out_dir)
    ply_path = out_path / "scene.ply"
    metrics_path = out_path / "metrics.json"
    cameras_path = out_path / "cameras.json"
    sparse_ply_path = out_path / "points3D_sparse.ply"

    if skip_if_exists and ply_path.is_file() and ply_path.stat().st_size > 0:
        logger.info("[M3:gsplat_trainer] Output already exists at %s — skipping", ply_path)
        upsert_stage_metrics(
            metrics_path,
            scene_name,
            StageMetrics(stage="M3_gsplat_trainer", duration_s=0.0, peak_vram_gb=0.0, status="skipped"),
        )
        existing = (
            MetricsManifest.model_validate(load_json(metrics_path))
            if metrics_path.is_file()
            else MetricsManifest(scene_name=scene_name)
        )
        return TrainingResult(
            scene_name=scene_name,
            ply_path=ply_path,
            num_gaussians=0,
            psnr=existing.psnr,
            ssim=existing.ssim,
            lpips=existing.lpips,
            ply_size_mb=round(ply_path.stat().st_size / (1024**2), 3),
            num_train_views=0,
            num_val_views=0,
        )

    if not cameras_path.is_file():
        raise FileNotFoundError(f"cameras.json not found: {cameras_path}")
    if not sparse_ply_path.is_file():
        raise FileNotFoundError(f"points3D_sparse.ply not found: {sparse_ply_path}")

    images_dir = resolve_images_dir(out_path, frames_dir)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    cameras = CamerasDataset.model_validate(load_json(cameras_path))
    if not cameras.frames:
        raise ValueError(f"cameras.json contains 0 registered camera frames: {cameras_path}")

    xyz, rgb = load_sparse_ply(sparse_ply_path)
    if xyz.shape[0] == 0:
        raise ValueError(f"points3D_sparse.ply contains 0 points: {sparse_ply_path}")

    init_splats = init_gaussians_from_sparse(xyz, rgb, sh_degree=cfg.sh_degree)
    init_splats = cap_gaussians_data(init_splats, cfg.max_gaussians)

    with stage_timer("M3_gsplat_trainer", logger=logger) as timer:
        trained, psnr, ssim, lpips_val, n_train, n_val = _run_torch_training(
            init_splats=init_splats,
            cameras=cameras,
            images_dir=images_dir,
            cfg=cfg,
            device=device,
            seed=seed,
            ssim_lambda=ssim_lambda,
        )
        saved_ply: Path | None = None
        ply_size_mb: float | None = None
        if cfg.save_ply:
            saved_ply = save_gaussian_ply(ply_path, trained)
            ply_size_mb = round(saved_ply.stat().st_size / (1024**2), 3)

    stage_metrics = timer.to_metrics("M3_gsplat_trainer")
    stage_metrics.extra = {
        "steps": cfg.steps,
        "sh_degree": cfg.sh_degree,
        "num_gaussians": trained.num_gaussians,
        "num_train_views": n_train,
        "num_val_views": n_val,
        "images_dir": str(images_dir),
    }
    upsert_stage_metrics(metrics_path, scene_name, stage_metrics)
    update_metrics_fields(
        metrics_path,
        scene_name,
        psnr=psnr,
        ssim=ssim,
        lpips=lpips_val,
        ply_size_mb=ply_size_mb,
    )

    logger.info(
        "[M3:gsplat_trainer] Finished: %d Gaussians | PSNR=%s dB | SSIM=%s | LPIPS=%s | PLY=%s MB",
        trained.num_gaussians,
        psnr,
        ssim,
        lpips_val,
        ply_size_mb,
    )
    return TrainingResult(
        scene_name=scene_name,
        ply_path=saved_ply,
        num_gaussians=trained.num_gaussians,
        psnr=psnr,
        ssim=ssim,
        lpips=lpips_val,
        ply_size_mb=ply_size_mb,
        num_train_views=n_train,
        num_val_views=n_val,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="M3: Train 3D Gaussian Splatting model with gsplat and export scene.ply."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--scene", type=str, default=None, help="Override scene_name from config")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--frames-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None, help="Override device (cuda/cpu)")
    parser.add_argument("--steps", type=int, default=None, help="Override gsplat.steps")
    parser.add_argument("--skip-if-exists", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = load_config(args.config)
    scene_name = args.scene or cfg.scene_name
    out_dir = args.output_dir or (Path("outputs") / scene_name)
    gsplat_cfg = cfg.gsplat.model_copy(update={"steps": args.steps}) if args.steps else cfg.gsplat
    device = args.device or cfg.device
    train_gsplat(
        out_dir=out_dir,
        scene_name=scene_name,
        cfg=gsplat_cfg,
        frames_dir=args.frames_dir,
        device=device,
        seed=cfg.seed,
        skip_if_exists=args.skip_if_exists,
    )


if __name__ == "__main__":
    main()
