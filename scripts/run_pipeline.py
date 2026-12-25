"""End-to-end CLI orchestrator for offline stages M1 -> M6a.

Runs each stage in a fresh Python subprocess so GPU VRAM (CUDA context + model weights)
is fully released between heavy stages (`gsplat`, `SAM 2`, `SigLIP`, `Depth Anything V2`).

Usage:
    python scripts/run_pipeline.py --config configs/default.yaml --video data/raw/desk.mp4 --skip-if-exists
    python scripts/run_pipeline.py --config configs/default.yaml --stages m4,m5,m6a --skip-if-exists
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core.config import load_config  # noqa: E402
from src.core.logging_utils import get_logger  # noqa: E402

logger = get_logger(__name__)

ALL_STAGES: tuple[str, ...] = ("m1", "m2", "m3", "m4", "m5", "m6a")


def parse_stage_list(raw: str | None) -> list[str]:
    """Validate and normalize a comma-separated list of stage names."""
    if not raw or raw.strip().lower() == "all":
        return list(ALL_STAGES)
    chosen = [part.strip().lower() for part in raw.split(",") if part.strip()]
    invalid = [s for s in chosen if s not in ALL_STAGES]
    if invalid:
        raise ValueError(f"Unknown stage(s): {invalid}. Valid stages: {list(ALL_STAGES)}")
    # Keep canonical order and drop duplicates
    return [s for s in ALL_STAGES if s in set(chosen)]


def build_stage_commands(
    *,
    config_path: str | Path,
    scene_name: str,
    output_dir: str | Path,
    stages: Sequence[str],
    video_path: str | Path | None = None,
    device: str | None = None,
    steps: int | None = None,
    pose_estimator: str = "colmap",
    matcher: str | None = None,
    scene_graph: str | None = None,
    checkpoint_dir: str | Path | None = None,
    scale_method: str | None = None,
    manual_scale: float | None = None,
    render_depths: bool = False,
    skip_if_exists: bool = False,
    python_executable: str | None = None,
) -> list[tuple[str, list[str]]]:
    """Build exact subprocess CLI invocations for the requested pipeline stages."""
    py = python_executable or sys.executable
    cfg = str(config_path)
    out = str(output_dir)
    common = ["--config", cfg, "--scene", scene_name, "--output-dir", out]
    if skip_if_exists:
        common.append("--skip-if-exists")

    plan: list[tuple[str, list[str]]] = []
    for stage in stages:
        if stage == "m1":
            if video_path is None:
                raise ValueError("--video is required when stage 'm1' is included.")
            cmd = [py, "-m", "src.pipeline.video_ingest", *common, "--video", str(video_path)]
        elif stage == "m2":
            if pose_estimator == "mast3r":
                cmd = [py, "-m", "src.pipeline.pose_mast3r", *common]
                if device:
                    cmd.extend(["--device", device])
                if scene_graph:
                    cmd.extend(["--scene-graph", scene_graph])
            elif pose_estimator == "colmap":
                cmd = [py, "-m", "src.pipeline.pose_colmap", *common]
                if matcher:
                    cmd.extend(["--matcher", matcher])
            else:
                raise ValueError(
                    f"Unsupported pose estimator '{pose_estimator}'. Expected 'colmap' or 'mast3r'."
                )
        elif stage == "m3":
            cmd = [py, "-m", "src.pipeline.gsplat_trainer", *common]
            if device:
                cmd.extend(["--device", device])
            if steps is not None:
                cmd.extend(["--steps", str(steps)])
        elif stage == "m4":
            cmd = [py, "-m", "src.pipeline.semantic_2d", *common]
            if device:
                cmd.extend(["--device", device])
            if checkpoint_dir is not None:
                cmd.extend(["--checkpoint-dir", str(checkpoint_dir)])
        elif stage == "m5":
            cmd = [py, "-m", "src.pipeline.semantic_lifting", *common]
            if device:
                cmd.extend(["--device", device])
            if render_depths:
                cmd.append("--render-depths")
        elif stage == "m6a":
            cmd = [py, "-m", "src.pipeline.scale_calibration", *common]
            if device:
                cmd.extend(["--device", device])
            if scale_method:
                cmd.extend(["--method", scale_method])
            if manual_scale is not None:
                cmd.extend(["--manual-scale", str(manual_scale)])
        else:
            raise ValueError(f"Unsupported stage: {stage}")
        plan.append((stage, cmd))
    return plan


def run_pipeline(
    commands: Sequence[tuple[str, list[str]]],
    *,
    dry_run: bool = False,
) -> float:
    """Execute planned stage commands sequentially in isolated subprocesses."""
    t_start = time.perf_counter()
    for stage, cmd in commands:
        printable = " ".join(shlex.quote(tok) for tok in cmd)
        logger.info("[%s] %s", stage.upper(), printable)
        if dry_run:
            continue
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"Stage '{stage}' failed with exit code {proc.returncode} after {elapsed:.1f}s."
            )
        logger.info("[%s] completed in %.1fs", stage.upper(), elapsed)
    return time.perf_counter() - t_start


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 3DGS-Semantic offline pipeline stages (M1 -> M6a) in isolated subprocesses."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--video", type=Path, default=None, help="Input video for M1.")
    parser.add_argument("--scene", type=str, default=None, help="Override scene_name in YAML.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output scene directory (default: outputs/<scene_name>).",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default="all",
        help="Comma-separated subset of stages: m1,m2,m3,m4,m5,m6a (default: all).",
    )
    parser.add_argument("--device", type=str, default=None, help="Override device (cuda/cpu).")
    parser.add_argument("--steps", type=int, default=None, help="Override gsplat.steps for M3.")
    parser.add_argument(
        "--estimator",
        choices=["colmap", "mast3r"],
        default=None,
        help="Override pose.estimator for M2 ('colmap' default, 'mast3r' for Ablation 3).",
    )
    parser.add_argument(
        "--matcher",
        choices=["sequential", "exhaustive"],
        default=None,
        help="Override COLMAP matcher for M2.",
    )
    parser.add_argument(
        "--scene-graph",
        type=str,
        default=None,
        help="Override MASt3R pair graph for M2 (e.g. 'swin-5', 'complete').",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory holding SAM 2 checkpoints for M4.",
    )
    parser.add_argument(
        "--scale-method",
        choices=["aruco", "metric_depth", "manual"],
        default=None,
        help="Override scale calibration method for M6a.",
    )
    parser.add_argument(
        "--manual-scale",
        type=float,
        default=None,
        help="Explicit meters-per-scene-unit override when --scale-method=manual.",
    )
    parser.add_argument(
        "--render-depths",
        action="store_true",
        help="Pass --render-depths to M5 (recommended on CUDA when lifting.depth_check=true).",
    )
    parser.add_argument("--skip-if-exists", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print stage commands without executing them.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg = load_config(args.config)
    scene_name = args.scene or cfg.scene_name
    output_dir = args.output_dir or (Path("outputs") / scene_name)
    device = args.device or cfg.device
    stages = parse_stage_list(args.stages)

    pose_estimator = args.estimator or cfg.pose.estimator

    commands = build_stage_commands(
        config_path=args.config,
        scene_name=scene_name,
        output_dir=output_dir,
        stages=stages,
        video_path=args.video,
        device=device,
        steps=args.steps,
        pose_estimator=pose_estimator,
        matcher=args.matcher,
        scene_graph=args.scene_graph,
        checkpoint_dir=args.checkpoint_dir,
        scale_method=args.scale_method,
        manual_scale=args.manual_scale,
        render_depths=args.render_depths,
        skip_if_exists=args.skip_if_exists,
    )
    total_s = run_pipeline(commands, dry_run=args.dry_run)
    if args.dry_run:
        logger.info("Dry run finished (%d stages planned).", len(commands))
    else:
        logger.info(
            "Pipeline finished for scene '%s' (%d stages) in %.1fs (%.2f min).",
            scene_name,
            len(commands),
            total_s,
            total_s / 60.0,
        )


if __name__ == "__main__":
    main()
