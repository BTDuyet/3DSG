"""Ablation 3 — Controlled `COLMAP` vs `MASt3R` Pose Estimator Benchmark.

Runs `M1` (`video_ingest.py`) ONCE so both estimators receive the exact same
keyframes, then branches into two isolated directories:
  - `<outputs_root>/<scene>_colmap/` (`M2` COLMAP + optional `M3` gsplat)
  - `<outputs_root>/<scene>_mast3r/` (`M2` MASt3R + optional `M3` gsplat)

Computes:
  1. Side-by-side estimator comparison (`registered_ratio`, `M2` time & peak VRAM,
     `num_sparse_points`, plus `PSNR` / `SSIM` / `LPIPS` / total time when M3 ran).
  2. Umeyama **Sim(3)** trajectory alignment (`MASt3R -> COLMAP`):
     `ATE RMSE`, `ATE Median`, `ATE % of scene extent`, optional `ATE cm`,
     and geodesic rotation angle error (mean/median degrees).

Exports `ablation_pose.md`, `ablation_pose.csv`, and `ablation_pose.json`.

Usage:
    # Controlled end-to-end run on Colab / Linux CUDA (M1 once -> COLMAP & MASt3R -> M3)
    PYTHONPATH=/content/mast3r:/content/mast3r/dust3r \
    python scripts/run_ablation_pose.py \
        --video data/raw/desk_demo_01.mp4 \
        --scene desk_demo_01 \
        --device cuda \
        --skip-if-exists

    # Compare two existing runs without re-training (works on Windows CPU)
    python scripts/run_ablation_pose.py \
        --compare-only \
        --colmap-dir outputs/desk_demo_01_colmap \
        --mast3r-dir outputs/desk_demo_01_mast3r \
        --out-dir outputs/ablation_pose
"""

from __future__ import annotations

import argparse
import csv
import io
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core.io_utils import atomic_write_bytes, atomic_write_json, load_json  # noqa: E402
from src.core.logging_utils import get_logger  # noqa: E402
from src.core.schemas import CamerasDataset, MetricsManifest, ScaleInfo  # noqa: E402

logger = get_logger(__name__)


def umeyama_sim3_align(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute optimal Sim(3) transform `(scale, R, t)` mapping `src_pts` to `dst_pts`.

    Minimizes `sum || scale * R @ src_i + t - dst_i ||^2` with `R in SO(3)` (det(R) = +1).
    Reference: Umeyama (1991), IEEE TPAMI.
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) arrays, got {src.shape} and {dst.shape}")
    n = src.shape[0]
    if n < 3:
        raise ValueError(f"Need at least 3 corresponding points for Sim(3) alignment, got {n}")

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    var_src = float(np.sum(src_c * src_c) / n)
    if var_src <= 1e-12:
        raise ValueError("Source camera centers are degenerate (zero variance).")

    cov = (dst_c.T @ src_c) / n  # (3, 3)
    u, s_vals, vt = np.linalg.svd(cov)
    d = np.ones(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        d[-1] = -1.0

    rot = u @ np.diag(d) @ vt
    scale = float(np.sum(s_vals * d) / var_src)
    tvec = mu_dst - scale * (rot @ mu_src)
    return scale, rot, tvec


def _geodesic_rotation_error_deg(r_pred: np.ndarray, r_ref: np.ndarray) -> float:
    """Geodesic SO(3) angle error in degrees between two 3x3 rotation matrices."""
    r_rel = r_pred.T @ r_ref
    cos_theta = float(np.clip((np.trace(r_rel) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def compute_pose_agreement(
    colmap_ds: CamerasDataset,
    mast3r_ds: CamerasDataset,
    *,
    colmap_scale_m: float | None = None,
) -> dict[str, Any]:
    """Align MASt3R poses to COLMAP via Sim(3) and compute ATE & rotation error metrics."""
    col_by_name = {f.file_name: f for f in colmap_ds.frames}
    mas_by_name = {f.file_name: f for f in mast3r_ds.frames}
    common_names = sorted(set(col_by_name.keys()) & set(mas_by_name.keys()))
    if len(common_names) < 3:
        raise ValueError(
            f"Need >= 3 common registered frames between COLMAP and MASt3R, got {len(common_names)}"
        )

    c_col = np.array([np.asarray(col_by_name[nm].c2w, dtype=np.float64)[:3, 3] for nm in common_names])
    c_mas = np.array([np.asarray(mas_by_name[nm].c2w, dtype=np.float64)[:3, 3] for nm in common_names])
    r_col = [np.asarray(col_by_name[nm].c2w, dtype=np.float64)[:3, :3] for nm in common_names]
    r_mas = [np.asarray(mas_by_name[nm].c2w, dtype=np.float64)[:3, :3] for nm in common_names]

    scale, rot_align, t_align = umeyama_sim3_align(c_mas, c_col)
    c_mas_aligned = (scale * (c_mas @ rot_align.T)) + t_align
    trans_errors = np.linalg.norm(c_mas_aligned - c_col, axis=1)

    rot_errors_deg = np.array(
        [
            _geodesic_rotation_error_deg(rot_align @ r_m, r_c)
            for r_m, r_c in zip(r_mas, r_col, strict=True)
        ],
        dtype=np.float64,
    )

    scene_extent = float(np.linalg.norm(c_col.max(axis=0) - c_col.min(axis=0)))
    ate_rmse = float(np.sqrt(np.mean(trans_errors * trans_errors)))
    ate_median = float(np.median(trans_errors))
    ate_pct = (ate_rmse / scene_extent * 100.0) if scene_extent > 1e-9 else 0.0
    ate_cm = (ate_rmse * colmap_scale_m * 100.0) if colmap_scale_m is not None else None

    return {
        "num_common_frames": len(common_names),
        "colmap_registered": len(colmap_ds.frames),
        "mast3r_registered": len(mast3r_ds.frames),
        "sim3_scale": round(scale, 6),
        "colmap_scene_extent": round(scene_extent, 6),
        "ate_rmse_units": round(ate_rmse, 6),
        "ate_median_units": round(ate_median, 6),
        "ate_rmse_pct_extent": round(ate_pct, 3),
        "ate_rmse_cm": round(ate_cm, 3) if ate_cm is not None else None,
        "rot_err_mean_deg": round(float(np.mean(rot_errors_deg)), 3),
        "rot_err_median_deg": round(float(np.median(rot_errors_deg)), 3),
    }


def extract_variant_summary(variant_label: str, scene_dir: str | Path, stage_name: str) -> dict[str, Any]:
    """Read M2 + optional M3 metrics for one Ablation 3 run directory."""
    root = Path(scene_dir)
    cam_path = root / "cameras.json"
    metrics_path = root / "metrics.json"
    ply_path = root / "scene.ply"

    cams = CamerasDataset.model_validate(load_json(cam_path)) if cam_path.is_file() else None
    metrics = MetricsManifest.model_validate(load_json(metrics_path)) if metrics_path.is_file() else None

    m2_duration_s: float | None = None
    m2_vram_gb: float | None = None
    num_sparse_pts: int | None = None
    total_duration_min: float | None = None
    peak_vram_gb: float | None = None

    if metrics is not None:
        total_duration_min = round(sum(s.duration_s for s in metrics.stages) / 60.0, 3)
        peak_vram_gb = round(max((s.peak_vram_gb for s in metrics.stages), default=0.0), 3)
        for s in metrics.stages:
            if s.stage == stage_name:
                m2_duration_s = round(s.duration_s, 3)
                m2_vram_gb = round(s.peak_vram_gb, 3)
                raw_pts = s.extra.get("num_sparse_points")
                if raw_pts is not None:
                    num_sparse_pts = int(raw_pts)
                break

    ply_size_mb = (
        round(ply_path.stat().st_size / (1024.0 * 1024.0), 3) if ply_path.is_file() else None
    )

    return {
        "variant": variant_label,
        "estimator": cams.source_estimator if cams else variant_label.lower(),
        "registered_frames": len(cams.frames) if cams else None,
        "total_input_frames": cams.total_input_frames if cams else None,
        "registered_ratio_pct": round(cams.registered_ratio * 100.0, 2) if cams else None,
        "m2_duration_s": m2_duration_s,
        "m2_vram_gb": m2_vram_gb,
        "num_sparse_points": num_sparse_pts,
        "psnr": metrics.psnr if metrics else None,
        "ssim": metrics.ssim if metrics else None,
        "lpips": metrics.lpips if metrics else None,
        "total_duration_min": total_duration_min,
        "peak_vram_gb": peak_vram_gb,
        "ply_size_mb": ply_size_mb,
    }


def compare_colmap_vs_mast3r(
    colmap_dir: str | Path,
    mast3r_dir: str | Path,
) -> dict[str, Any]:
    """Build full Ablation 3 summary comparing completed COLMAP and MASt3R directories."""
    col_root = Path(colmap_dir)
    mas_root = Path(mast3r_dir)

    col_summary = extract_variant_summary("COLMAP", col_root, "M2_pose_colmap")
    mas_summary = extract_variant_summary("MASt3R", mas_root, "M2_pose_mast3r")

    pose_agreement: dict[str, Any] | None = None
    col_cam_path = col_root / "cameras.json"
    mas_cam_path = mas_root / "cameras.json"
    if col_cam_path.is_file() and mas_cam_path.is_file():
        col_ds = CamerasDataset.model_validate(load_json(col_cam_path))
        mas_ds = CamerasDataset.model_validate(load_json(mas_cam_path))
        col_scale_m: float | None = None
        scale_path = col_root / "scale_info.json"
        if scale_path.is_file():
            col_scale_m = ScaleInfo.model_validate(load_json(scale_path)).scale_factor
        pose_agreement = compute_pose_agreement(col_ds, mas_ds, colmap_scale_m=col_scale_m)

    return {
        "colmap_dir": str(col_root),
        "mast3r_dir": str(mas_root),
        "variants": [col_summary, mas_summary],
        "pose_agreement": pose_agreement,
    }


_VARIANT_COLUMNS: tuple[tuple[str, str], ...] = (
    ("variant", "Estimator"),
    ("registered_ratio_pct", "Reg (%)"),
    ("m2_duration_s", "M2 Time (s)"),
    ("m2_vram_gb", "M2 VRAM (GB)"),
    ("num_sparse_points", "Sparse Pts"),
    ("psnr", "PSNR (dB)"),
    ("ssim", "SSIM"),
    ("lpips", "LPIPS"),
    ("total_duration_min", "Total (min)"),
    ("peak_vram_gb", "Peak VRAM (GB)"),
    ("ply_size_mb", "PLY (MB)"),
)


def _fmt(val: Any) -> str:
    if val is None:
        return "-"
    if isinstance(val, float):
        return f"{val:.3f}".rstrip("0").rstrip(".") if val != 0 else "0"
    return str(val)


def format_ablation3_markdown(summary: dict[str, Any]) -> str:
    """Format Ablation 3 comparison + Sim(3) pose agreement as Markdown tables."""
    lines = ["### Ablation 3 — COLMAP vs MASt3R", ""]
    lines.append("| " + " | ".join(title for _, title in _VARIANT_COLUMNS) + " |")
    lines.append("| " + " | ".join("---" for _ in _VARIANT_COLUMNS) + " |")
    for row in summary["variants"]:
        lines.append("| " + " | ".join(_fmt(row.get(k)) for k, _ in _VARIANT_COLUMNS) + " |")

    pa = summary.get("pose_agreement")
    if pa is not None:
        lines.extend(
            [
                "",
                "### Pose Trajectory Agreement (Sim(3) Umeyama: MASt3R → COLMAP)",
                "",
                "| Common Frames | Sim(3) Scale | ATE RMSE (units) | ATE (% extent) | ATE (cm) | Rot Err Mean (°) | Rot Err Median (°) |",
                "| --- | --- | --- | --- | --- | --- | --- |",
                "| "
                + " | ".join(
                    [
                        _fmt(pa["num_common_frames"]),
                        _fmt(pa["sim3_scale"]),
                        _fmt(pa["ate_rmse_units"]),
                        _fmt(pa["ate_rmse_pct_extent"]),
                        _fmt(pa["ate_rmse_cm"]),
                        _fmt(pa["rot_err_mean_deg"]),
                        _fmt(pa["rot_err_median_deg"]),
                    ]
                )
                + " |",
            ]
        )
    return "\n".join(lines)


def write_ablation3_csv(path: str | Path, variants: list[dict[str, Any]]) -> Path:
    """Atomically save COLMAP vs MASt3R variant metrics as CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([key for key, _ in _VARIANT_COLUMNS])
    for row in variants:
        writer.writerow(["" if row.get(k) is None else row.get(k) for k, _ in _VARIANT_COLUMNS])
    return atomic_write_bytes(path, buf.getvalue().encode("utf-8"))


def save_ablation3_outputs(summary: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path, Path]:
    """Write `ablation_pose.md`, `ablation_pose.csv`, and `ablation_pose.json` atomically."""
    target = Path(out_dir)
    md_path = target / "ablation_pose.md"
    csv_path = target / "ablation_pose.csv"
    json_path = target / "ablation_pose.json"
    atomic_write_bytes(md_path, (format_ablation3_markdown(summary) + "\n").encode("utf-8"))
    write_ablation3_csv(csv_path, summary["variants"])
    atomic_write_json(json_path, summary)
    return md_path, csv_path, json_path


def prepare_shared_frames(shared_dir: Path, variant_dir: Path) -> None:
    """Copy extracted `frames/` and `frames_meta.json` into a variant dir if absent."""
    src_frames = shared_dir / "frames"
    dst_frames = variant_dir / "frames"
    if not src_frames.is_dir():
        raise FileNotFoundError(f"Shared frames directory not found: {src_frames}")
    variant_dir.mkdir(parents=True, exist_ok=True)
    if not dst_frames.is_dir():
        shutil.copytree(src_frames, dst_frames)
    src_meta = shared_dir / "frames_meta.json"
    dst_meta = variant_dir / "frames_meta.json"
    if src_meta.is_file() and not dst_meta.is_file():
        shutil.copy2(src_meta, dst_meta)


def build_ablation3_commands(
    *,
    scene_name: str,
    shared_dir: Path,
    colmap_dir: Path,
    mast3r_dir: Path,
    colmap_config: Path,
    mast3r_config: Path,
    video_path: Path | None,
    device: str,
    steps: int | None = None,
    scene_graph: str | None = None,
    pose_only: bool = False,
    skip_if_exists: bool = False,
    python_executable: str | None = None,
) -> list[tuple[str, list[str]]]:
    """Build controlled subprocess commands sharing identical M1 keyframes."""
    py = python_executable or sys.executable
    plan: list[tuple[str, list[str]]] = []

    if video_path is not None:
        m1_cmd = [
            py,
            "-m",
            "src.pipeline.video_ingest",
            "--config",
            str(colmap_config),
            "--scene",
            scene_name,
            "--output-dir",
            str(shared_dir),
            "--video",
            str(video_path),
        ]
        if skip_if_exists:
            m1_cmd.append("--skip-if-exists")
        plan.append(("M1_shared_ingest", m1_cmd))

    def _m2_m3(label: str, module: str, cfg_path: Path, out_dir: Path, extra_m2: list[str]) -> None:
        common = [
            "--config",
            str(cfg_path),
            "--scene",
            f"{scene_name}_{label.lower()}",
            "--output-dir",
            str(out_dir),
            "--frames-dir",
            str(out_dir / "frames"),
        ]
        if skip_if_exists:
            common.append("--skip-if-exists")
        plan.append((f"M2_{label}", [py, "-m", module, *common, *extra_m2]))
        if not pose_only:
            m3_cmd = [py, "-m", "src.pipeline.gsplat_trainer", *common, "--device", device]
            if steps is not None:
                m3_cmd.extend(["--steps", str(steps)])
            plan.append((f"M3_{label}", m3_cmd))

    _m2_m3("COLMAP", "src.pipeline.pose_colmap", colmap_config, colmap_dir, [])
    mast3r_extra = ["--device", device]
    if scene_graph:
        mast3r_extra.extend(["--scene-graph", scene_graph])
    _m2_m3("MASt3R", "src.pipeline.pose_mast3r", mast3r_config, mast3r_dir, mast3r_extra)
    return plan


def _run_commands(
    commands: Sequence[tuple[str, list[str]]],
    *,
    shared_dir: Path,
    colmap_dir: Path,
    mast3r_dir: Path,
    dry_run: bool,
) -> None:
    for step_name, cmd in commands:
        if step_name == "M2_COLMAP" and not dry_run:
            prepare_shared_frames(shared_dir, colmap_dir)
        elif step_name == "M2_MASt3R" and not dry_run:
            prepare_shared_frames(shared_dir, mast3r_dir)

        logger.info("[%s] %s", step_name, " ".join(shlex.quote(tok) for tok in cmd))
        if dry_run:
            continue
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"Ablation 3 step '{step_name}' failed (exit={proc.returncode}) after {elapsed:.1f}s."
            )
        logger.info("[%s] completed in %.1fs", step_name, elapsed)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run controlled Ablation 3 experiment: COLMAP vs MASt3R."
    )
    parser.add_argument("--scene", type=str, default="desk_demo_01")
    parser.add_argument("--video", type=Path, default=None, help="Input video for shared M1.")
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--shared-dir", type=Path, default=None, help="Dir holding shared M1 frames.")
    parser.add_argument("--colmap-dir", type=Path, default=None)
    parser.add_argument("--mast3r-dir", type=Path, default=None)
    parser.add_argument("--colmap-config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--mast3r-config", type=Path, default=Path("configs/ablation_mast3r.yaml"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--steps", type=int, default=None, help="Override M3 gsplat steps for both.")
    parser.add_argument("--scene-graph", type=str, default=None, help="Override MASt3R scene graph.")
    parser.add_argument("--pose-only", action="store_true", help="Skip M3 gsplat training.")
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Skip running stages and only compare existing colmap_dir/mast3r_dir artifacts.",
    )
    parser.add_argument("--skip-if-exists", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for ablation_pose.{md,csv,json} (default: outputs/ablation_pose_<scene>).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    shared_dir = args.shared_dir or (args.outputs_root / f"{args.scene}_shared_m1")
    colmap_dir = args.colmap_dir or (args.outputs_root / f"{args.scene}_colmap")
    mast3r_dir = args.mast3r_dir or (args.outputs_root / f"{args.scene}_mast3r")
    report_dir = args.out_dir or (args.outputs_root / f"ablation_pose_{args.scene}")

    if not args.compare_only:
        if args.video is None and not (shared_dir / "frames").is_dir() and not args.dry_run:
            raise SystemExit(
                f"Provide --video or an existing shared frames directory at {shared_dir / 'frames'}."
            )
        commands = build_ablation3_commands(
            scene_name=args.scene,
            shared_dir=shared_dir,
            colmap_dir=colmap_dir,
            mast3r_dir=mast3r_dir,
            colmap_config=args.colmap_config,
            mast3r_config=args.mast3r_config,
            video_path=args.video,
            device=args.device,
            steps=args.steps,
            scene_graph=args.scene_graph,
            pose_only=args.pose_only,
            skip_if_exists=args.skip_if_exists,
        )
        _run_commands(
            commands,
            shared_dir=shared_dir,
            colmap_dir=colmap_dir,
            mast3r_dir=mast3r_dir,
            dry_run=args.dry_run,
        )
        if args.dry_run:
            logger.info("Dry run finished (%d steps planned).", len(commands))
            return

    summary = compare_colmap_vs_mast3r(colmap_dir, mast3r_dir)
    md_text = format_ablation3_markdown(summary)
    print(md_text)
    md_path, csv_path, json_path = save_ablation3_outputs(summary, report_dir)
    logger.info("Saved Ablation 3 reports: %s, %s, %s", md_path, csv_path, json_path)


if __name__ == "__main__":
    main()
